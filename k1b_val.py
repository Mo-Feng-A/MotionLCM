"""Evaluate the two registered K1b F0 repeats, on validation only."""

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from g0a_data import load_records
from g0a_run import (
    BATCH, MM_REPEATS, PRIMARY, STUDENT, VAE_CONFIG, Run, config_for,
    load_model, posterior_mean, revision, sha256_file, timing_batch, write_json,
)
from g0a_sampler import OFFICIAL_STUDENT
from k1_g1_eval import CHECKPOINTS, STEPS, load_json
from mld.utils.utils import set_seed
from x1_first import measure_arm
from x1_metrics import summarize_x1
from x1_run import timed


GATE = "fc2aeed5cd6d5192ba27c63a3fc4a85ee45d60d0"
TRAIN_SEEDS = (4321, 2026)
TRAIN_BUDGET_SECONDS = 90 * 60
EVAL_BUDGET_SECONDS = 60 * 60
WEIGHTS = "online_state_dict"
F0 = "F0"


def training_manifests(root):
    runs = {}
    for seed in TRAIN_SEEDS:
        path = root / f"train-{seed}" / "result.json"
        run = load_json(path)
        protocol = {"split": "train", "validation_split": "val", "seed": seed,
                    "workers": 0, "persistent_workers": False, "batch_size": 128,
                    "precision": "float32", "caption_encoding": "UTF-8"}
        if (run["status"] != "complete" or run["gate_commit"] != GATE
                or set(run["arms"]) != {F0} or run["evaluation_weights"] != WEIGHTS
                or any(run["data_protocol"][field] != value for field, value in protocol.items())):
            raise ValueError(f"Training seed {seed} lacks a matching completed K1b manifest.")
        arm = run["arms"][F0]
        if (arm["status"] != "complete" or arm["updates_completed"] != STEPS
                or arm["kinematic_scale"] != 0 or arm["calibration_batches_completed"] != 50
                or tuple(row["step"] for row in arm["checkpoints"]) != CHECKPOINTS
                or arm["final_checkpoint"] != arm["checkpoints"][-1]):
            raise ValueError(f"Training seed {seed} lacks the registered F0 final checkpoint.")
        runs[seed] = (path, run)
    if sum(run["elapsed_seconds"] for _, run in runs.values()) > TRAIN_BUDGET_SECONDS:
        raise TimeoutError("K1b training exceeded the combined 1.5 GPU-hour budget.")
    if len({run["code_commit"] for _, run in runs.values()}) != 1:
        raise ValueError("The two K1b training seeds used different code revisions.")
    if len({run["assets"]["frozen_teacher"]["sha256"] for _, run in runs.values()}) != 1:
        raise ValueError("The two K1b training seeds used different frozen teachers.")
    return runs


def checked_online_weights(seed, run):
    entry = run["arms"][F0]["final_checkpoint"]
    path = Path(entry["path"])
    if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Final checkpoint for seed {seed} differs from its manifest.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"arm": F0, "step": STEPS, "seed": seed, "gate_commit": GATE,
                "code_commit": run["code_commit"], "evaluation_weights": WEIGHTS,
                "base_sha256": run["assets"]["student_and_ema"]["sha256"],
                "teacher_sha256": run["assets"]["frozen_teacher"]["sha256"],
                "kinematic_scale": 0}
    if any(saved[key] != value or entry[key] != value for key, value in expected.items()):
        raise ValueError(f"Final checkpoint provenance disagrees for seed {seed}.")
    return saved[WEIGHTS]


def f0_name(seed):
    return f"F0-{seed}-4"


def check_stage_one(stats):
    pairs = {row["lhs"]: row for row in stats["comparisons"]}
    outcomes = []
    for seed in TRAIN_SEEDS:
        pair = pairs[f0_name(seed)]
        if pair["rhs"] != "S4" or (pair["lhs_seed"], pair["rhs_seed"]) != (PRIMARY, PRIMARY):
            raise ValueError(f"Validation comparison for seed {seed} is not paired against S4.")
        delta, ci = pair["delta"], pair["ci90"]
        for metric in ("jerk_gap", "skate_ratio"):
            if ci[metric] is None or pair["valid_bootstrap_replicates"][metric] != 1000:
                raise ValueError(f"Incomplete paired 90% interval for seed {seed}, metric {metric}.")
        conditions = {"jerk_gap_delta_le_minus_0_10": delta["jerk_gap"] <= -0.10,
                      "jerk_gap_ci90_upper_lt_zero": ci["jerk_gap"][1] < 0,
                      "skate_ratio_ci90_upper_lt_zero": ci["skate_ratio"][1] < 0}
        outcomes.append({"training_seed": seed, "config_id": pair["lhs"],
                         "conditions": conditions, "passed": all(conditions.values())})
    return outcomes


@torch.inference_mode()
def evaluate(root, output):
    started = time.monotonic()
    deadline = started + EVAL_BUDGET_SECONDS
    runs = training_manifests(root)
    set_seed(PRIMARY)
    device = torch.device("cuda")
    cfg = config_for(STUDENT, output)
    student_path = Path(cfg.TEST.CHECKPOINTS)
    student_sha = sha256_file(student_path)
    if any(run["assets"]["student_and_ema"]["sha256"] != student_sha for _, run in runs.values()):
        raise ValueError("Published S4 checkpoint differs from the training initialization.")

    records = load_records(cfg)
    if len(records) != 1400:
        raise ValueError(f"K1b expected 1,400 fixed validation records, found {len(records)}.")
    ids = np.asarray([record.id for record in records])
    schedule, guidance = OFFICIAL_STUDENT["S4"]
    vae_path = Path(config_for(VAE_CONFIG, output).TEST.CHECKPOINTS)
    evaluator_path = Path(cfg.model.t2m_path) / "t2m" / "text_mot_match" / "model" / "finest.tar"
    config = {
        "gate_commit": GATE, "evaluation_code_commit": revision(), "split": "val",
        "sample_count": len(records), "generation_seed": PRIMARY, "training_seeds": TRAIN_SEEDS,
        "batch_size": BATCH, "num_workers": 0, "persistent_workers": False,
        "schedule": schedule, "nominal_guidance": guidance, "guidance_embedding": guidance - 1,
        "gamma": 1.0, "dtype": "float32", "mm_repeats": MM_REPEATS,
        "bootstrap_replicates": 1000, "ci_level": 0.90, "evaluation_budget_seconds": EVAL_BUDGET_SECONDS,
        "train_budget_seconds": TRAIN_BUDGET_SECONDS,
        "training_manifest_elapsed_seconds": sum(run["elapsed_seconds"] for _, run in runs.values()),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "assets": {name: {"path": str(path.resolve()), "sha256": sha}
                   for name, path, sha in (
                       ("published_s4", student_path, student_sha),
                       ("gt_vae", vae_path, sha256_file(vae_path)),
                       ("tm2t_evaluator", evaluator_path, sha256_file(evaluator_path)),
                   )},
        "trained": {str(seed): {"training_code_commit": run["code_commit"],
                                "training_result": str(path),
                                "training_result_sha256": sha256_file(path),
                                "final_checkpoint": run["arms"][F0]["final_checkpoint"]}
                    for seed, (path, run) in runs.items()},
        "command_argv": [sys.executable, "-u", "-m", "k1b_val", *sys.argv[1:]],
        "working_directory": str(Path.cwd()),
    }
    write_json(output / "config.json", config)
    vae = load_model(VAE_CONFIG, device, output)

    def truth_batch(batch, repeat):
        _, latent = posterior_mean(vae, batch, device)
        return latent, batch["motion"].to(device)

    truth = measure_arm(vae, records, timed(truth_batch, device), output, "GT",
                        mm=False, calls=0, deadline=deadline)
    del vae
    torch.cuda.empty_cache()
    model = load_model(STUDENT, device, output)
    caches, measurements = {}, []
    for seed in (None, *TRAIN_SEEDS):
        name = "S4" if seed is None else f0_name(seed)
        if seed is not None:
            model.denoiser.load_state_dict(checked_online_weights(seed, runs[seed][1]), strict=True)
        params = Run(name, STUDENT, PRIMARY, schedule, guidance, mm=True)
        measurement = measure_arm(
            model, records, lambda batch, repeat: timing_batch(model, params, batch, device, repeat),
            output, name, mm=True, calls=len(schedule), deadline=deadline,
        )
        caches[name, PRIMARY] = output / f"{name}.npz"
        measurements.append({"id": name, "training_seed": seed, "seed": PRIMARY, **measurement})
        print(f"{name}: cache saved", flush=True)
    del model
    torch.cuda.empty_cache()
    generation = {**config, "truth": truth, "runs": measurements,
                  "inference_elapsed_seconds": time.monotonic() - started}
    write_json(output / "generation.json", generation)
    comparisons = [((f0_name(seed), PRIMARY), ("S4", PRIMARY)) for seed in TRAIN_SEEDS]
    stats = summarize_x1(ids, output / "GT.npz", caches, comparisons, deadline_monotonic=deadline)
    decisions = check_stage_one(stats)
    elapsed = time.monotonic() - started
    if elapsed >= EVAL_BUDGET_SECONDS:
        raise TimeoutError("K1b exhausted its 1-hour evaluation budget during validation.")
    passed = all(row["passed"] for row in decisions)
    write_json(output / "result.json", {**generation, "status": "pass" if passed else "stop",
                                       "test_authorized": passed, "evaluation_elapsed_seconds": elapsed,
                                       "statistics": stats, "conditions": decisions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use a fresh path for final-only validation artifacts.")
    try:
        evaluate(args.training_root.resolve(), output)
    except Exception as error:
        write_json(output / "failure.json", {"error_type": type(error).__name__, "error": str(error),
                                            "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
