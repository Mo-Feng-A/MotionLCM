"""Generate the frozen HumanML3D test confirmation rows and latency evidence."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from g0a_data import evaluate_batch, iter_batches, load_records
from g0a_run import (
    BATCH, CHANGED, MM_REPEATS, ORIGINAL, STUDENT, TEACHER, UPSTREAM_COMMIT,
    VAE_CONFIG, config_for, load_model, posterior_mean, release_gpu, revision,
    sha256_file, write_json,
)
from g0a_sampler import sample_motion_latent
from g0a_stats import mm_prompt_indices
from mld.utils.utils import set_seed
from x1_first import evaluate_x1_batch
from x1_metrics import _clusters
from x1_sampling import (
    finish_student, finish_teacher, restart_s4, restart_self_check,
    sample_teacher_ddim, validate_restart_models,
)


GATE_COMMIT = "b210198"
SEEDS = (1234, 4321, 2026)
WARMUP_BATCHES = 1
TIMED_BATCHES = 20
LATENCY_KEYS = ("text_encode", "denoise", "decode", "vae_encode", "batch_total")


@dataclass(frozen=True)
class Arm:
    id: str
    model: str
    calls: int
    updates: int
    schedule: tuple[int, ...] | None = None
    guidance: float | None = None
    restart: int | None = None

    @property
    def mm(self):
        return self.model != VAE_CONFIG


CONTROLS = (Arm("GT", VAE_CONFIG, 0, 0), Arm("A1", VAE_CONFIG, 0, 0))
STUDENT_ARMS = (
    Arm("S4", STUDENT, 4, 4, ORIGINAL, 13.5),
    Arm("P-B1", STUDENT, 4, 4, CHANGED, 12.5),
    Arm("B-4-w7.5", STUDENT, 4, 4, ORIGINAL, 7.5),
)
RESTART_ARMS = (
    Arm("E-99", STUDENT, 5, 5, ORIGINAL, 13.5, 99),
    Arm("Es-99", STUDENT, 5, 5, ORIGINAL, 13.5, 99),
)
TEACHER_ARMS = (
    Arm("T50", TEACHER, 100, 50, guidance=7.5),
    Arm("A-w12.5", TEACHER, 100, 50, guidance=12.5),
    Arm("A-n4", TEACHER, 8, 4, guidance=7.5),
)
ARMS = (*CONTROLS, *STUDENT_ARMS, *RESTART_ARMS, *TEACHER_ARMS)


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("X1 test confirmation reached its one-hour budget.")


def _write_manifest(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _save_cache(path, arrays):
    # The joint tensors dominate these caches. Uncompressed NumPy output keeps
    # the registered one-hour budget available for sampling and paired inference.
    temporary = path.with_suffix(".part")
    with temporary.open("xb") as stream:
        np.savez(stream, **arrays)
    temporary.rename(path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


class BatchTimer:
    def __init__(self, active, device):
        self.device = device
        self.active = active
        self.timings = {}
        if active:
            torch.cuda.synchronize(device)
            self.started = time.perf_counter()

    def phase(self, key, function):
        if not self.active:
            return function()
        started = time.perf_counter()
        value = function()
        torch.cuda.synchronize(self.device)
        self.timings[key] = time.perf_counter() - started
        return value

    def finish(self):
        if self.active:
            self.timings["batch_total"] = time.perf_counter() - self.started
        return self.timings


def _generate_batch(model, teacher, arm, batch, seed, repeat, device, *, measure=False):
    timer = BatchTimer(measure, device)
    mask = batch["mask"].to(device)
    if arm.model == VAE_CONFIG:
        _, latent = timer.phase("vae_encode", lambda: posterior_mean(model, batch, device))
        motion = (batch["motion"].to(device) if arm.id == "GT"
                  else timer.phase("decode", lambda: model.vae.decode(latent, mask)))
    else:
        ids, captions = batch["ids"], batch["text"]

        def encode_text():
            text = captions + [""] * len(ids) if arm.model == TEACHER else captions
            conditions = model.text_encoder(text)
            teacher_conditions = teacher.text_encoder(captions) if arm.id == "E-99" else None
            return conditions, teacher_conditions

        conditions, teacher_conditions = timer.phase("text_encode", encode_text)

        def denoise():
            if arm.model == TEACHER:
                return sample_teacher_ddim(model, conditions, ids, seed, repeat,
                                           steps=arm.updates, guidance=arm.guidance)
            sample = sample_motion_latent(model, conditions, batch["length"], ids, seed, repeat,
                                          schedule=arm.schedule, guidance=arm.guidance)
            if arm.restart is None:
                return sample
            restart = restart_s4(model.scheduler, sample, ids, seed, repeat, timestep=arm.restart)
            if arm.id == "E-99":
                return finish_teacher(teacher, teacher_conditions, restart)
            return finish_student(model, conditions, restart, ids, seed, repeat)

        latent = timer.phase("denoise", denoise)
        if measure:
            # Prepare the mask before timing decoder kernels and latent scaling.
            torch.cuda.synchronize(device)
        motion = timer.phase("decode", lambda: model.vae.decode(latent / model.vae_scale_factor, mask))
    return latent, motion, timer.finish()


def _run_arm(model, teacher, arm, records, mm_records, seed, device, output, deadline):
    cache_key = f"{arm.id}-{seed}"
    print(f"{cache_key}: start", flush=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    max_length = max(row.length for row in records)
    ids = np.asarray([row.id for row in records])
    count = len(records)
    arrays = {"ids": ids}
    times = []
    restart_probe = None
    offset = 0
    for index, batch in enumerate(iter_batches(records, BATCH)):
        _deadline(deadline)
        measure = WARMUP_BATCHES <= index < WARMUP_BATCHES + TIMED_BATCHES
        if measure and len(batch["ids"]) != BATCH:
            raise ValueError("Latency measurement requires 20 full batches after warmup.")
        latent, motion, timings = _generate_batch(model, teacher, arm, batch, seed, 0, device,
                                                  measure=measure)
        if index == 0 and arm.id == "S4" and seed == SEEDS[0]:
            restart_probe = (latent.detach(), batch["ids"])
        evaluated = evaluate_x1_batch(model, batch, latent, motion, max_length)
        end = offset + len(evaluated["ids"])
        if not np.array_equal(ids[offset:end], evaluated.pop("ids")):
            raise ValueError(f"Evaluator ID order differs in {cache_key}.")
        for field, value in evaluated.items():
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite values in {cache_key}:{field} at batch {index + 1}.")
            if field not in arrays:
                arrays[field] = np.empty((count, *value.shape[1:]), dtype=value.dtype)
            arrays[field][offset:end] = value
        offset = end
        if measure:
            times.append(timings)
        if (index + 1) % 25 == 0:
            print(f"{cache_key}: {index + 1} batches", flush=True)

    if offset != count or len(times) != TIMED_BATCHES:
        raise ValueError(f"Incomplete sample or latency coverage for {cache_key}.")
    if arm.mm:
        batch = next(iter_batches(mm_records, BATCH))
        embeddings = []
        for repeat in range(MM_REPEATS):
            _deadline(deadline)
            _, motion, _ = _generate_batch(model, teacher, arm, batch, seed, repeat, device)
            _, embedding, _ = evaluate_batch(model, batch, motion)
            if not np.isfinite(embedding).all():
                raise ValueError(f"Non-finite MM embeddings in {cache_key} repeat {repeat}.")
            embeddings.append(embedding)
        arrays["mm_embedding"] = np.stack(embeddings, axis=1)
        arrays["mm_ids"] = np.asarray(batch["ids"])

    phases = {
        key: float(np.mean([row[key] for row in times])) if key in times[0] else None
        for key in LATENCY_KEYS
    }
    scalars = {
        "model_calls_per_sample": arm.calls, "effective_updates": arm.updates,
        "sec_per_batch": phases["batch_total"],
        "peak_mem_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
    }
    arrays.update({name: np.asarray(value) for name, value in scalars.items()})
    _deadline(deadline)
    cache = _save_cache(output / f"{cache_key}.npz", arrays)
    result = {"id": arm.id, "seed": seed, "samples": count, "cache": cache,
              "elapsed_sec": time.monotonic() - started, "latency_sec": phases,
              "latency_per_batch_sec": times, **scalars}
    return result, restart_probe


def _configuration(output, records, mm_records, device):
    weight_manifest = Path(__file__).resolve().parent.parent / "g0a-20261211-dfcae2e" / "config.json"
    reference_weights = json.loads(weight_manifest.read_text(encoding="utf-8"))["weights"]
    weights = {}
    for name in (VAE_CONFIG, STUDENT, TEACHER):
        cfg = config_for(name, output, split="test")
        path = Path(cfg.TEST.CHECKPOINTS)
        actual_hash = sha256_file(path)
        if actual_hash != reference_weights[name]["sha256"]:
            raise ValueError(f"{name} weights differ from the frozen G0a checkpoint.")
        weights[name] = {"path": str(path.resolve()), "sha256": actual_hash}
        OmegaConf.save(cfg, output / f"{name}.yaml")
    return {
        "gate_commit": GATE_COMMIT, "implementation_commit": revision(),
        "upstream_commit": UPSTREAM_COMMIT, "split": "test", "sample_count": len(records),
        "seeds": list(SEEDS), "batch_size": BATCH, "dtype": "float32",
        "seeds_are_generation_seeds": True, "fixed_records": True,
        "mm_prompt_count": len(mm_records), "mm_repeats": MM_REPEATS,
        "mm_deterministic_controls": "not applicable", "warmup_batches": WARMUP_BATCHES,
        "timed_batches": TIMED_BATCHES,
        "timing": "First full batch warms up each configuration and seed. CUDA-synchronized wall times use the next 20 full batches of the registered generation; evaluator and cache I/O excluded.",
        "arms": [asdict(arm) for arm in ARMS], "weights": weights,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
    }


@torch.inference_mode()
def generate(output: Path, deadline: float) -> dict:
    """Run all 30 rows once and retain provenance after every completed row."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "generation.json"
    if manifest_path.exists() or any(output.glob("*.npz")):
        raise FileExistsError("Use a fresh X1 confirmation output directory.")
    started = time.monotonic()
    manifest = {"status": "running", "gate_commit": GATE_COMMIT, "runs": []}
    _write_manifest(manifest_path, manifest)
    try:
        _deadline(deadline)
        if not torch.cuda.is_available():
            raise RuntimeError("X1 test confirmation requires the validated CUDA environment.")
        device = torch.device("cuda")
        set_seed(SEEDS[0])
        records = load_records(config_for(STUDENT, output, split="test"), split="test")
        ids = np.asarray([record.id for record in records])
        bases = _clusters(ids)
        mm_records = [records[index] for index in mm_prompt_indices(len(records))]
        mm_bases = _clusters(np.asarray([row.id for row in mm_records]))
        config = _configuration(output, records, mm_records, device)
        config["base_action_clusters"] = len(bases)
        config["mm_base_action_clusters"] = len(mm_bases)
        write_json(output / "config.json", config)
        manifest.update({"implementation_commit": config["implementation_commit"],
                         "split": "test", "sample_count": len(records),
                         "seeds": list(SEEDS), "base_action_clusters": len(bases)})
        _write_manifest(manifest_path, manifest)

        restart_probe = None

        def execute(model, teacher, arms):
            nonlocal restart_probe
            for arm in arms:
                for seed in SEEDS:
                    manifest["active"] = {"id": arm.id, "seed": seed}
                    _write_manifest(manifest_path, manifest)
                    result, probe = _run_arm(model, teacher, arm, records, mm_records, seed,
                                             device, output, deadline)
                    if probe is not None:
                        restart_probe = probe
                    manifest["runs"].append(result)
                    manifest["elapsed_sec"] = time.monotonic() - started
                    _write_manifest(manifest_path, manifest)
                    print(f"{arm.id}-{seed}: done in {result['elapsed_sec']:.1f}s", flush=True)

        vae = load_model(VAE_CONFIG, device, output, split="test")
        execute(vae, None, CONTROLS)
        del vae
        release_gpu()
        _deadline(deadline)
        student = load_model(STUDENT, device, output, split="test")
        execute(student, None, STUDENT_ARMS)
        _deadline(deadline)
        teacher = load_model(TEACHER, device, output, split="test")
        validate_restart_models(student, teacher)
        latent, probe_ids = restart_probe
        check = restart_self_check(teacher.scheduler, latent, probe_ids)
        del latent, restart_probe
        write_json(output / "e-self-check.json", check)
        execute(student, teacher, RESTART_ARMS)
        del student
        release_gpu()
        execute(teacher, teacher, TEACHER_ARMS)
        del teacher
        release_gpu()
        _deadline(deadline)
        manifest.pop("active", None)
        manifest.update({"status": "complete", "elapsed_sec": time.monotonic() - started})
    except BaseException as error:
        manifest.update({"status": "failed", "elapsed_sec": time.monotonic() - started,
                         "error": {"type": type(error).__name__, "message": str(error)}})
        raise
    finally:
        _write_manifest(manifest_path, manifest)
    return manifest
