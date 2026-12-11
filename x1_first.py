"""Run and report the registered X1 7.5 guidance arm before any other X1 arm."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from g0a_data import evaluate_batch, iter_batches, load_records
from g0a_run import (
    BATCH, MM_REPEATS, ORIGINAL, PRIMARY, STUDENT, UPSTREAM_COMMIT, Run,
    config_for, load_model, merge_batches, release_gpu, revision, save_cache,
    sha256_file, timing_batch, write_json,
)
from g0a_sampler import keyed_noise
from g0a_stats import mm_prompt_indices, motion_metrics
from mld.utils.utils import set_seed
from x1_metrics import hf_ratio, hf_self_check, summarize_first


GATE_COMMIT = "654ae7f"
BASE_COMMIT = "dfcae2e41b976e550d1508482f7c62bad47ef4f8"
BASE_DELIVERY = "0f211aeb8d7e708a9dcaba821f5662356425291a"
FIRST = Run("B-4-w7.5", STUDENT, PRIMARY, ORIGINAL, 7.5, mm=True)
REFERENCE_FILES = {
    "GT": "ground-truth.npz", "S4": "S4-1234.npz", "T50": "T50-1234.npz",
}


def verify_reference_caches(base_dir: Path, records) -> dict:
    source = json.loads((base_dir / "generation.json").read_text(encoding="utf-8"))
    if source["commit"] != BASE_COMMIT or source["N"] != len(records):
        raise ValueError("G0a reference manifest has a different code revision or number of records.")
    reference = {"GT": source["ground_truth"]}
    for run in source["runs"]:
        if run["id"] in ("S4", "T50") and run["seed"] == PRIMARY:
            reference[run["id"]] = run["cache"]
    ids = np.asarray([record.id for record in records])
    text = None
    for name, filename in REFERENCE_FILES.items():
        path = base_dir / filename
        manifest = reference[name]
        if path.stat().st_size != manifest["bytes"] or sha256_file(path) != manifest["sha256"]:
            raise ValueError(f"G0a reference checksum differs for {name}.")
        with np.load(path, allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], ids):
                raise ValueError(f"Fixed validation records differ from G0a for {name}.")
            if text is None:
                text = cache["text_embedding"]
            elif not np.array_equal(cache["text_embedding"], text):
                raise ValueError(f"Reference text embeddings differ for {name}.")
    return reference


def evaluate_x1_batch(model, batch, latent, motion, max_length) -> dict:
    text, embedding, joints = evaluate_batch(model, batch, motion)
    lengths = batch["length"]
    joint_padding = max_length - joints.shape[1]
    return {
        "ids": np.asarray(batch["ids"]),
        "lengths": np.asarray(lengths),
        "text_embedding": text,
        "motion_embedding": embedding,
        "joints": np.pad(joints, ((0, 0), (0, joint_padding), (0, 0), (0, 0))),
        "latent_norm": torch.linalg.vector_norm(latent.flatten(start_dim=1), dim=1).cpu().numpy(),
        "hf_ratio": hf_ratio(joints, lengths),
        **motion_metrics(joints, lengths),
    }


def measure_arm(model, records, run_batch, dest, cache_name, *, mm, calls, deadline) -> dict:
    max_length = max(record.length for record in records)
    torch.cuda.reset_peak_memory_stats()
    batches = []
    seconds = []
    for index, batch in enumerate(iter_batches(records, BATCH), 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("X1 exhausted its budget during generation.")
        latent, motion, elapsed = run_batch(batch, repeat=0)
        batches.append(evaluate_x1_batch(model, batch, latent, motion, max_length))
        seconds.append(elapsed)
        if index % 10 == 0:
            print(f"{cache_name}: {index} batches", flush=True)

    arrays = merge_batches(batches)
    if mm:
        mm_records = [records[index] for index in mm_prompt_indices(len(records))]
        batch = next(iter_batches(mm_records, BATCH))
        repetitions = []
        for repeat in range(MM_REPEATS):
            if time.monotonic() >= deadline:
                raise TimeoutError("X1 exhausted its budget during MModality Lite generation.")
            _, motion, _ = run_batch(batch, repeat=repeat)
            _, embedding, _ = evaluate_batch(model, batch, motion)
            repetitions.append(embedding)
        arrays["mm_embedding"] = np.stack(repetitions, axis=1)
        arrays["mm_ids"] = np.asarray(batch["ids"])

    measurements = {
        "model_calls_per_sample": calls,
        "sec_per_batch": float(np.mean(seconds)),
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }
    arrays.update({name: np.asarray(value) for name, value in measurements.items()})
    saved = save_cache(dest / f"{cache_name}.npz", arrays)
    return {"cache": saved, **measurements}


def make_first_cache(base_dir: Path, dest: Path, deadline: float) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("X1 requires the validated CUDA environment.")
    set_seed(PRIMARY)
    device = torch.device("cuda")
    cfg = config_for(STUDENT, dest)
    source_config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    weight = Path(cfg.TEST.CHECKPOINTS)
    actual_weight = sha256_file(weight)
    if actual_weight != source_config["weights"][STUDENT]["sha256"]:
        raise ValueError("The X1 student checkpoint differs from the G0a checkpoint.")
    records = load_records(cfg)
    reference = verify_reference_caches(base_dir, records)
    model = load_model(STUDENT, device, dest)
    batch = next(iter_batches(records, BATCH))
    joints = model.feats2joints(batch["motion"].to(device)).cpu().numpy()
    noise = keyed_noise(
        batch["ids"], PRIMARY, 0, "x1_hf_self_check", joints.shape[1:], device=device,
    ).cpu().numpy()
    check = hf_self_check(joints, batch["length"], noise)
    write_json(dest / "first-self-check.json", {"ids": batch["ids"], "seed": PRIMARY, **check})
    if not check["passed"]:
        raise RuntimeError("The registered high-frequency noise monotonicity check failed.")
    write_json(dest / "first-config.json", {
        "gate_commit": GATE_COMMIT, "implementation_commit": revision(),
        "upstream_commit": UPSTREAM_COMMIT, "g0a_delivery_commit": BASE_DELIVERY,
        "g0a_implementation_commit": BASE_COMMIT, "split": "val", "samples": len(records),
        "model": STUDENT, "checkpoint": str(weight), "checkpoint_sha256": actual_weight,
        "seed": FIRST.seed, "schedule": list(FIRST.schedule), "nominal_guidance": FIRST.guidance,
        "guidance_embedding": FIRST.guidance - 1, "gamma": FIRST.gamma, "batch_size": BATCH,
        "dtype": "float32", "num_workers": 0, "persistent_workers": False,
        "repetitions": 1, "mm_repeats": MM_REPEATS, "references": reference,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
    })
    started = time.monotonic()
    measurements = measure_arm(
        model, records, lambda batch, repeat: timing_batch(model, FIRST, batch, device, repeat),
        dest, "first", mm=True, calls=4, deadline=deadline,
    )
    write_json(dest / "first-generation.json", {
        "implementation_commit": revision(), "elapsed_sec": time.monotonic() - started,
        **measurements,
    })
    del model
    release_gpu()


def analyze_first(base_dir: Path, dest: Path, deadline: float) -> None:
    start = time.monotonic()
    with np.load(dest / "first.npz", allow_pickle=False) as generated, np.load(
        base_dir / REFERENCE_FILES["GT"], allow_pickle=False,
    ) as truth:
        ids = generated["ids"]
        if not np.array_equal(truth["ids"], ids) or not np.array_equal(
            generated["text_embedding"], truth["text_embedding"],
        ):
            raise ValueError("First-arm data are not paired with G0a references.")
    analyzed = summarize_first(
        ids, base_dir / REFERENCE_FILES["GT"], dest / "first.npz",
        base_dir / REFERENCE_FILES["S4"], base_dir / REFERENCE_FILES["T50"],
        deadline_monotonic=deadline,
    )
    write_json(dest / "first-result.json", {
        "gate_commit": GATE_COMMIT, "implementation_commit": revision(),
        "stats_elapsed_sec": time.monotonic() - start, "statistics": analyzed,
    })


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.glob("first-*")) or (dest / "first.npz").exists():
        raise FileExistsError("The first X1 arm has already started in this directory.")
    deadline = time.monotonic() + 2 * 60 * 60
    make_first_cache(args.reference.resolve(), dest, deadline)
    analyze_first(args.reference.resolve(), dest, deadline)


if __name__ == "__main__":
    main()
