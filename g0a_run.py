"""Run the frozen G0a validation experiment in three explicitly gated phases."""

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from omegaconf import OmegaConf
import torch

from g0a_data import evaluate_batch, iter_batches, load_records
from g0a_sampler import keyed_noise, sample_motion_latent, sampler_self_check
from g0a_stats import (
    mm_prompt_indices,
    motion_metrics,
    noise_motion_self_check,
    summarize_g0a,
    synthetic_motion_self_check,
)
from mld.config import get_module_config
from mld.data.get_data import get_dataset
from mld.models.modeltype.mld import MLD
from mld.models.modeltype.vae import VAE
from mld.utils.utils import set_seed


GATE_COMMIT = "99da094"
UPSTREAM_COMMIT = "81c06368c17b056713deef2e9f6483f3172eea42"
PRIMARY = 1234
BATCH = 32
MM_REPEATS = 8
GENERATION_SECONDS = 100 * 60
STUDENT = "motionlcm_t2m"
TEACHER = "mld_t2m"
VAE_CONFIG = "vae"
ORIGINAL = (699, 399, 299, 299)
CHANGED = (699, 399, 299, 199)


@dataclass(frozen=True)
class Run:
    id: str
    model: str
    seed: int | None = PRIMARY
    schedule: tuple[int, ...] | None = None
    guidance: float | None = None
    gamma: float = 1.0
    mm: bool = False

    @property
    def cache_key(self) -> str:
        return self.id if self.seed is None else f"{self.id}-{self.seed}"


RUNS = (
    Run("S2", STUDENT, PRIMARY, (699, 299), 12.5, mm=True),
    Run("S2", STUDENT, 4321, (699, 299), 12.5, mm=True),
    Run("S4", STUDENT, PRIMARY, ORIGINAL, 13.5, mm=True),
    Run("P-A1", STUDENT, PRIMARY, ORIGINAL, 12.5, mm=True),
    Run("P-A0", STUDENT, PRIMARY, ORIGINAL, 12.5, 0.0, True),
    Run("P-B1", STUDENT, PRIMARY, CHANGED, 12.5, mm=True),
    Run("P-B1", STUDENT, 4321, CHANGED, 12.5, mm=True),
    Run("P-B0", STUDENT, PRIMARY, CHANGED, 12.5, 0.0, True),
    Run("P-B0", STUDENT, 4321, CHANGED, 12.5, 0.0, True),
    Run("S1", STUDENT, PRIMARY, (799,), 8.0),
    Run("A1", VAE_CONFIG, None),
    Run("A1s", VAE_CONFIG, PRIMARY),
    Run("T50", TEACHER, PRIMARY, guidance=7.5),
)


def revision() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_for(model_name: str, output_dir: Path, *, split: str = "val"):
    cfg = OmegaConf.load(Path("configs") / f"{model_name}.yaml")
    cfg.model = get_module_config(cfg.model, cfg.model.target, "configs")
    cfg.TEST.SPLIT = split
    cfg.TEST.REPLICATION_TIMES = 1
    cfg.TEST.NUM_WORKERS = 0
    cfg.TEST.PERSISTENT_WORKERS = False
    cfg.TEST.DO_MM_TEST = False  # Use the frozen lite implementation.
    cfg.optimize = False
    cfg.output_dir = str(output_dir.resolve())  # The upstream test entrypoint supplies this interpolation.
    return cfg


def load_model(model_name: str, device: torch.device, output_dir: Path, *, split: str = "val"):
    cfg = config_for(model_name, output_dir, split=split)
    state = torch.load(cfg.TEST.CHECKPOINTS, map_location="cpu")["state_dict"]
    key = "denoiser.time_embedding.cond_proj.weight"
    if key in state:
        cfg.model.denoiser.params.time_cond_proj_dim = state[key].shape[1]
    cfg.model.is_controlnet = False
    data = get_dataset(cfg)
    model_class = VAE if model_name == VAE_CONFIG else MLD
    model = model_class(cfg, data)
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)


def release_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def posterior_mean(model, batch: dict, device: torch.device):
    motion = batch["motion"].to(device)
    mask = batch["mask"].to(device)
    posterior = model.vae.posterior(motion, mask)
    return posterior, posterior.mean.permute(1, 0, 2)


def generate_batch(model, run: Run, batch: dict, device: torch.device, repeat: int = 0):
    mask = batch["mask"].to(device)
    if run.model == VAE_CONFIG:
        posterior, latent = posterior_mean(model, batch, device)
        if run.id == "A1s":
            noise = keyed_noise(
                batch["ids"], run.seed, 0, "vae_enc", latent.shape[1:],
                device=device, dtype=latent.dtype,
            )
            latent = latent + posterior.stddev.permute(1, 0, 2) * noise
        return latent, model.vae.decode(latent, mask)

    texts = batch["text"]
    if model.do_classifier_free_guidance:
        texts = texts + [""] * len(texts)
    conditions = model.text_encoder(texts)
    latent = sample_motion_latent(
        model, conditions, batch["length"], batch["ids"], run.seed, repeat,
        schedule=run.schedule, guidance=run.guidance, gamma=run.gamma,
    )
    return latent, model.vae.decode(latent / model.vae_scale_factor, mask)


def evaluated(model, batch: dict, latent: torch.Tensor, motion: torch.Tensor) -> dict:
    text, embedding, joints = evaluate_batch(model, batch, motion)
    norm = torch.linalg.vector_norm(latent.flatten(start_dim=1), dim=1).cpu().numpy()
    return {
        "ids": np.asarray(batch["ids"]), "text_embedding": text,
        "motion_embedding": embedding, "latent_norm": norm,
        **motion_metrics(joints, batch["length"]),
    }


def truth_batch(model, batch: dict, device: torch.device) -> dict:
    _, latent = posterior_mean(model, batch, device)
    return evaluated(model, batch, latent, batch["motion"])


def timing_batch(model, run: Run, batch: dict, device: torch.device, repeat: int = 0):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    latent, motion = generate_batch(model, run, batch, device, repeat)
    torch.cuda.synchronize(device)
    return latent, motion, time.perf_counter() - start


def check_deadline(deadline: float) -> None:
    if time.perf_counter() >= deadline:
        raise TimeoutError("G0a generation reached the 100-minute limit.")


def save_cache(path: Path, arrays: dict) -> dict:
    for name, value in arrays.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"Non-finite values in {path.name}:{name}")
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as out:
        np.savez_compressed(out, **arrays)
    tmp.rename(path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def merge_batches(batches: list[dict]) -> dict:
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}


def count_calls(run: Run) -> tuple[int, int]:
    if run.model == TEACHER:
        return 100, 50  # Classifier-free guidance uses two branches per DDIM update.
    if run.model == VAE_CONFIG:
        return 0, 0
    return len(run.schedule), 3 if run.id == "P-A0" else len(run.schedule)


def run_one(model, run: Run, records, mm_records, device, dest: Path, deadline: float) -> dict:
    print(f"{run.cache_key}: start", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    seconds = []
    batches = []
    for index, batch in enumerate(iter_batches(records, BATCH), start=1):
        check_deadline(deadline)
        latent, motion, elapsed = timing_batch(model, run, batch, device)
        seconds.append(elapsed)
        batches.append(evaluated(model, batch, latent, motion))
        if index % 10 == 0:
            print(f"{run.cache_key}: {index} batches", flush=True)

    arrays = merge_batches(batches)
    if run.mm:
        repeats = []
        for repeat in range(MM_REPEATS):
            check_deadline(deadline)
            parts = []
            for batch in iter_batches(mm_records, BATCH):
                latent, motion = generate_batch(model, run, batch, device, repeat)
                _, embedding, _ = evaluate_batch(model, batch, motion)
                parts.append(embedding)
            repeats.append(np.concatenate(parts))
        arrays["mm_embedding"] = np.stack(repeats, axis=1)
        arrays["mm_ids"] = np.asarray([row.id for row in mm_records])

    check_deadline(deadline)
    calls, updates = count_calls(run)
    measurements = {
        "model_calls_per_sample": calls, "effective_updates": updates,
        "sec_per_batch": float(np.mean(seconds)),
        "peak_mem_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
    }
    arrays.update({name: np.asarray(value) for name, value in measurements.items()})
    cache = save_cache(dest / f"{run.cache_key}.npz", arrays)
    result = {"id": run.id, "seed": run.seed, "cache": cache, **measurements}
    write_json(dest / f"{run.cache_key}.json", result)
    print(f"{run.cache_key}: cache saved; {result['sec_per_batch']:.3f} s/batch", flush=True)
    return result


def self_check(records, device: torch.device, output_dir: Path) -> dict:
    started = time.perf_counter()
    batch = next(iter_batches(records[:BATCH], BATCH))
    load_seconds = 0.0
    timings = {}
    student = None
    for name in (STUDENT, VAE_CONFIG, TEACHER):
        start_load = time.perf_counter()
        model = load_model(name, device, output_dir)
        load_seconds += time.perf_counter() - start_load
        for run in RUNS:
            if run.model != name or run.seed == 4321:
                continue
            start = time.perf_counter()
            latent, motion, _ = timing_batch(model, run, batch, device)
            row = evaluated(model, batch, latent, motion)
            if not all(np.isfinite(value).all() for key, value in row.items() if key != "ids"):
                raise ValueError(f"Non-finite values in 32-sample self-check for {run.id}.")
            timings[run.id] = time.perf_counter() - start
            print(f"self-check {run.id}: {timings[run.id]:.3f} s", flush=True)

            if run.id == "A1":
                truth = truth_batch(model, batch, device)
                joints = model.feats2joints(batch["motion"].to(device)).cpu().numpy()
                noise = keyed_noise(
                    batch["ids"], PRIMARY, 0, "metric_noise", joints.shape[1:], device=device,
                ).cpu().numpy()
                noise_result = noise_motion_self_check(joints, batch["length"], noise)
                diagnostic = {
                    label: {
                        "jerk_med": float(np.median(values["jerk"])),
                        **{key: float(np.mean(values[key])) for key in (
                            "skate_ratio", "contact_cover", "mean_speed",
                        )},
                    }
                    for label, values in (("ground_truth", truth), ("A1", row))
                }

        if name == STUDENT:
            conditions = model.text_encoder(batch["text"])
            student = sampler_self_check(model, conditions, batch["length"], batch["ids"], PRIMARY)
        del model
        release_gpu()

    synthetic = synthetic_motion_self_check()
    val_batches = (len(records) + BATCH - 1) // BATCH
    estimate = load_seconds + val_batches * timings["A1"]  # Conservatively allow an extra A1-sized GT pass.
    for run in RUNS:
        estimate += (val_batches + (MM_REPEATS if run.mm else 0)) * timings[run.id]
    return {
        "commit": revision(), "gate_commit": GATE_COMMIT, "sample_ids": batch["ids"],
        "seed": PRIMARY, "sampler": student, "synthetic_kinematics": synthetic,
        "noise_kinematics": noise_result, "reference_kinematics": diagnostic,
        "sec_full_batch_including_evaluator": timings, "sec_model_loading": load_seconds,
        "estimated_generation_sec": estimate, "generation_budget_sec": GENERATION_SECONDS,
        "elapsed_sec": time.perf_counter() - started,
        "passed": bool(student["passed"] and estimate <= GENERATION_SECONDS),
    }


def generate(records, device, dest: Path) -> None:
    started = time.perf_counter()
    deadline = started + GENERATION_SECONDS
    mm_records = [records[index] for index in mm_prompt_indices(len(records))]
    outputs = []
    for model_name in (STUDENT, VAE_CONFIG, TEACHER):
        check_deadline(deadline)
        model = load_model(model_name, device, dest)
        if model_name == VAE_CONFIG:
            truth = []
            for batch in iter_batches(records, BATCH):
                check_deadline(deadline)
                truth.append(truth_batch(model, batch, device))
            truth_cache = save_cache(dest / "ground-truth.npz", merge_batches(truth))
        for run in RUNS:
            if run.model == model_name:
                outputs.append(run_one(model, run, records, mm_records, device, dest, deadline))
        del model
        release_gpu()

    check_deadline(deadline)
    write_json(dest / "generation.json", {
        "commit": revision(), "gate_commit": GATE_COMMIT, "N": len(records),
        "ground_truth": truth_cache, "runs": outputs,
        "mm_ids": [record.id for record in mm_records],
        "elapsed_sec": time.perf_counter() - started,
    })


def collect_statistics(dest: Path) -> None:
    started = time.monotonic()
    generation = json.loads((dest / "generation.json").read_text(encoding="utf-8"))
    if generation["commit"] != revision() or generation["gate_commit"] != GATE_COMMIT:
        raise ValueError("Generation provenance no longer identifies this code and GATE.")
    for cache in [generation["ground_truth"], *(item["cache"] for item in generation["runs"])]:
        path = dest / Path(cache["path"]).name
        if path.stat().st_size != cache["bytes"] or sha256_file(path) != cache["sha256"]:
            raise ValueError(f"Cache checksum or size differs from generation manifest: {path}.")
    truth_file = dest / "ground-truth.npz"
    with np.load(truth_file, allow_pickle=False) as truth:
        ids = truth["ids"]
        text = truth["text_embedding"]
    run_files = {(run.id, run.seed): dest / f"{run.cache_key}.npz" for run in RUNS}
    for path in run_files.values():
        with np.load(path, allow_pickle=False) as cache:
            if not np.array_equal(ids, cache["ids"]) or not np.allclose(text, cache["text_embedding"], atol=1e-6):
                raise ValueError(f"Cache row alignment differs from ground truth in {path}.")
            if "mm_ids" in cache and not np.array_equal(cache["mm_ids"], ids[mm_prompt_indices(len(ids))]):
                raise ValueError(f"MultiModality prompts differ from the frozen set in {path}.")
    stats = summarize_g0a(
        ids, text, truth_file, run_files, include_a0=True, bootstrap_seed=PRIMARY,
        deadline_monotonic=started + 20 * 60,
    )
    elapsed = time.monotonic() - started
    if elapsed >= 20 * 60:
        raise TimeoutError(f"G0a statistics took {elapsed:.2f} s, over the 20-minute limit.")
    write_json(dest / "result.json", {
        "generation": generation, "stats_elapsed_sec": elapsed, "statistics": stats,
    })


def record_config(dest: Path) -> None:
    weights = {}
    for name in (STUDENT, TEACHER, VAE_CONFIG):
        cfg = config_for(name, dest)
        path = Path(cfg.TEST.CHECKPOINTS)
        weights[name] = {"path": str(path), "sha256": sha256_file(path)}
        OmegaConf.save(cfg, dest / f"{name}.yaml")
    write_json(dest / "config.json", {
        "gate_commit": GATE_COMMIT, "upstream_commit": UPSTREAM_COMMIT,
        "commit": revision(), "split": "val", "batch_size": BATCH, "dtype": "float32",
        "workers": 0, "persistent_workers": False, "weights": weights,
        "batch_padding": "zero padding to each batch maximum; valid frames determined by fixed-record mask",
        "runs": [asdict(run) for run in RUNS], "also_run": {"id": "A0", "seed": PRIMARY},
        "mm_repeats": MM_REPEATS, "bootstrap_seed": PRIMARY,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    })


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("self-check", "generate", "statistics"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if args.phase == "statistics":
        collect_statistics(dest)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("The validated CUDA runtime is required for G0a.")
    device = torch.device("cuda")
    set_seed(PRIMARY)
    if args.phase == "self-check":
        record_config(dest)
        records = load_records(config_for(STUDENT, dest))
        result = self_check(records, device, dest)
        write_json(dest / "self-check.json", result)
        if not result["passed"]:
            raise RuntimeError("G0a self-check or throughput gate failed; see self-check.json.")
        print(f"Self-check passed; estimated generation {result['estimated_generation_sec'] / 60:.1f} min", flush=True)
        return

    result = json.loads((dest / "self-check.json").read_text(encoding="utf-8"))
    if not result["passed"] or result["commit"] != revision() or result["gate_commit"] != GATE_COMMIT:
        raise RuntimeError("A passing self-check of this exact implementation and GATE is required.")
    if (dest / "generation.json").exists() or any(dest.glob("*.npz")):
        raise RuntimeError("Generation artifacts already exist in this directory.")
    records = load_records(config_for(STUDENT, dest))
    generate(records, device, dest)


if __name__ == "__main__":
    main()
