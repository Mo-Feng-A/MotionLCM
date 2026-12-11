"""Run K1b on test only after both registered F0 validation repeats pass."""

import argparse
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from omegaconf import OmegaConf
import torch

from g0a_data import load_records
from g0a_run import (
    BATCH, CHANGED, PRIMARY, STUDENT, UPSTREAM_COMMIT, VAE_CONFIG, Run, config_for, load_model,
    revision, sha256_file, timing_batch, write_json,
)
from g0a_sampler import OFFICIAL_STUDENT
from k1_g1_eval import GATE_COMMIT as G1_GATE, checked_final_checkpoint, load_json
from k1b_test_stats import ANCHOR, SEEDS, SETTINGS, analyze
from k1b_val import (
    EVAL_BUDGET_SECONDS, F0, GATE, WEIGHTS, check_stage_one, checked_online_weights,
    training_manifests,
)
from mld.utils.utils import set_seed
from x1_first import measure_arm


X1_ARTIFACTS = "424f394ebffab68cfdc6c7e5525ed5c0f8967e08"
X1_CODE = "e7c05475cf707f0f73866a4865168f508c787449"
G1_CODE = "d363586adf84c693fecec23fda65d8ecfb197983"
G1_ARTIFACTS = "8612e4ac382f5854248861ea398d301b2e908f7e"
TEST_RECORDS = 4198
SCHEDULES = {**OFFICIAL_STUDENT, "P-B1": (CHANGED, 12.5)}


def _authorize(val_path, val_wall, training_root):
    val_result = load_json(val_path)
    if (val_result["gate_commit"] != GATE or val_result["status"] != "pass"
            or val_result["test_authorized"] is not True or val_result["split"] != "val"
            or val_result["generation_seed"] != PRIMARY or val_result["sample_count"] != 1400
            or val_result["schedule"] != list(SCHEDULES[ANCHOR][0])
            or val_result["nominal_guidance"] != SCHEDULES[ANCHOR][1]):
        raise ValueError("Test requires a passing result from the frozen K1b validation stage.")
    stats = val_result["statistics"]
    if (stats["sample_count"] != 1400 or stats["bootstrap_replicates"] != 1000
            or stats["bootstrap_seed"] != PRIMARY or len(stats["comparisons"]) != len(SEEDS) - 1):
        raise ValueError("Validation does not contain the two registered paired decisions.")
    checks = check_stage_one(stats)
    if checks != val_result["conditions"] or not all(row["passed"] for row in checks):
        raise ValueError("The two K1b validation decisions must both pass before accessing test.")

    val_elapsed = val_result["evaluation_elapsed_seconds"]
    if (not math.isfinite(val_wall) or not math.isfinite(val_elapsed)
            or not 0 < val_elapsed <= val_wall < EVAL_BUDGET_SECONDS):
        raise ValueError("Validation timing cannot establish remaining time in the evaluation budget.")

    repeats = training_manifests(training_root)
    for seed, (path, run) in repeats.items():
        record = val_result["trained"][str(seed)]
        if (Path(record["training_result"]).resolve() != path.resolve()
                or record["training_result_sha256"] != sha256_file(path)
                or record["final_checkpoint"] != run["arms"][F0]["final_checkpoint"]):
            raise ValueError(f"Training seed {seed} does not match the checkpoint assessed on val.")
    return val_result, repeats


def _published_g1(root):
    path = root / "result.json"
    run = load_json(path)
    arm = run["arms"][F0]
    if (run["status"] != "complete" or run["gate_commit"] != G1_GATE or run["code_commit"] != G1_CODE
            or run["evaluation_weights"] != WEIGHTS or run["data_protocol"]["seed"] != PRIMARY
            or arm["calibration_batches_completed"] != 50 or arm["kinematic_scale"] != 0
            or arm["final_checkpoint"] != arm["checkpoints"][-1]):
        raise ValueError("Test requires the original final G1 F0 checkpoint at training seed 1234.")
    return path, run


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("K1b exhausted the combined one-hour evaluation budget during test.")


def _reference_paths(experiment, assets, deadline):
    config_path = experiment / "config.json"
    manifest_path = experiment / "generation.json"
    config, manifest = load_json(config_path), load_json(manifest_path)
    anchor = next(row for row in config["arms"] if row["id"] == ANCHOR)
    schedule, guide = SCHEDULES[ANCHOR]
    if (config["split"] != "test" or config["implementation_commit"] != X1_CODE
            or config["seeds"] != list(SEEDS) or config["sample_count"] != TEST_RECORDS
            or config["batch_size"] != BATCH or config["dtype"] != "float32"
            or anchor["schedule"] != list(schedule) or anchor["guidance"] != guide
            or anchor["calls"] != len(schedule) or anchor["restart"] is not None
            or config["weights"][STUDENT]["sha256"] != assets["published_s4"]["sha256"]
            or config["weights"][VAE_CONFIG]["sha256"] != assets["gt_vae"]["sha256"]):
        raise ValueError("The X1 reference config differs from the frozen K1b test protocol.")
    wanted = {(name, seed) for name in ("GT", ANCHOR) for seed in SEEDS}
    paths, cache_records = {}, []
    for run in manifest["runs"]:
        key = (run["id"], run["seed"])
        if key not in wanted:
            continue
        _check_deadline(deadline)
        entry, path = run["cache"], Path(run["cache"]["path"])
        calls = 0 if key[0] == "GT" else len(schedule)
        if (key in paths or run["samples"] != TEST_RECORDS or run["model_calls_per_sample"] != calls
                or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]):
            raise ValueError(f"X1 reference cache does not match its manifest: {key}.")
        paths[key] = path
        cache_records.append({"setting": key[0], "generation_seed": key[1], "cache": entry})
    if set(paths) != wanted:
        raise ValueError("X1 reference cache matrix lacks registered GT or S4 rows.")
    provenance = {
        "delivery_commit": X1_ARTIFACTS, "implementation_commit": X1_CODE,
        "config_path": str(config_path), "config_sha256": sha256_file(config_path),
        "generation_manifest_path": str(manifest_path), "generation_manifest_sha256": sha256_file(manifest_path),
        "caches": cache_records,
    }
    return paths, provenance


def _record_assets(cfg, output, val_result, train_runs):
    student_path = Path(cfg.TEST.CHECKPOINTS)
    vae_path = Path(config_for(VAE_CONFIG, output, split="test").TEST.CHECKPOINTS)
    evaluator_path = Path(cfg.model.t2m_path) / "t2m" / "text_mot_match" / "model" / "finest.tar"
    assets = {}
    for name, path in (("published_s4", student_path), ("gt_vae", vae_path),
                       ("tm2t_evaluator", evaluator_path)):
        digest = sha256_file(path)
        if digest != val_result["assets"][name]["sha256"]:
            raise ValueError(f"Stage 2 changed the {name} asset used for validation.")
        assets[name] = {"path": str(path.resolve()), "sha256": digest}
    if any(run["assets"]["student_and_ema"]["sha256"] != assets["published_s4"]["sha256"]
           for _, run in train_runs.values()):
        raise ValueError("An F0 run did not start from the published S4 denoiser.")
    return assets


@torch.inference_mode()
def evaluate(args):
    started = time.monotonic()
    val_result, repeats = _authorize(args.val_result, args.validation_wall_seconds, args.training_root)
    remaining = EVAL_BUDGET_SECONDS - args.validation_wall_seconds
    deadline = started + remaining
    train_runs = {PRIMARY: _published_g1(args.g1_training), **repeats}

    set_seed(PRIMARY)
    device = torch.device("cuda")
    cfg = config_for(STUDENT, args.output, split="test")
    assets = _record_assets(cfg, args.output, val_result, train_runs)
    ref_paths, references = _reference_paths(args.x1_experiment, assets, deadline)
    records = load_records(cfg, split="test")
    ids = np.asarray([record.id for record in records])
    lengths = np.asarray([record.length for record in records])
    if len(ids) != TEST_RECORDS:
        raise ValueError(f"Expected {TEST_RECORDS} fixed test records, found {len(ids)}.")
    for path in ref_paths.values():
        _check_deadline(deadline)
        with np.load(path, allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], ids) or not np.array_equal(cache["lengths"], lengths):
                raise ValueError(f"Test IDs or lengths disagree with the frozen X1 cache: {path}.")

    config = {
        "gate_commit": GATE, "stage": 2, "split": "test", "sample_count": TEST_RECORDS,
        "upstream_commit": UPSTREAM_COMMIT, "evaluation_code_commit": revision(),
        "training_seeds": SEEDS, "generation_seeds": SEEDS, "h3_primary_training_seed": PRIMARY,
        "batch_size": BATCH, "workers": 0, "persistent_workers": False, "dtype": "float32",
        "gamma": 1.0, "training_weights": WEIGHTS,
        "settings": [{"setting": key, "schedule": SCHEDULES[key][0],
                      "nominal_guidance": SCHEDULES[key][1], "participates_in_h3": key == ANCHOR}
                     for key in SETTINGS],
        "evaluation_budget_seconds": EVAL_BUDGET_SECONDS,
        "validation_wall_seconds": args.validation_wall_seconds,
        "test_budget_remaining_seconds": remaining,
        "validation_result_path": str(args.val_result),
        "validation_result_sha256": sha256_file(args.val_result),
        "validation_conditions": val_result["conditions"], "source_g1_delivery_commit": G1_ARTIFACTS,
        "bootstrap_replicates": 1000, "ci_level": 0.95, "bootstrap_seed": PRIMARY,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "assets": assets, "reused_x1_reference": references,
        "trained": {str(seed): {"training_code_commit": run["code_commit"],
                                "training_result": str(path), "training_result_sha256": sha256_file(path),
                                "final_checkpoint": run["arms"][F0]["final_checkpoint"]}
                    for seed, (path, run) in train_runs.items()},
        "command_argv": [sys.executable, "-u", "-m", "k1b_test", *sys.argv[1:]],
        "working_directory": str(Path.cwd()),
    }
    OmegaConf.save(cfg, args.output / "motionlcm_t2m.yaml")
    write_json(args.output / "config.json", config)

    model = load_model(STUDENT, device, args.output, split="test")
    if model.do_classifier_free_guidance:
        raise ValueError("The frozen MotionLCM V2 student requires embedded guidance.")
    samples, measured = {}, []
    for seed, (_, run) in train_runs.items():
        _check_deadline(deadline)
        weights = (checked_final_checkpoint(run["arms"][F0], F0, run) if seed == PRIMARY
                   else checked_online_weights(seed, run))
        model.denoiser.load_state_dict(weights, strict=True)
        del weights
        for setting in SETTINGS:
            schedule, guide = SCHEDULES[setting]
            for gen in SEEDS:
                _check_deadline(deadline)
                name = f"F0-{seed}-{setting}-{gen}"
                params = Run(name, STUDENT, gen, schedule, guide)
                observation = measure_arm(
                    model, records, lambda batch, repeat: timing_batch(model, params, batch, device, repeat),
                    args.output, name, mm=False, calls=len(schedule), deadline=deadline,
                )
                cache_path = Path(observation["cache"]["path"])
                samples[seed, setting, gen] = cache_path
                measured.append({"id": name, "training_seed": seed, "setting": setting,
                                 "generation_seed": gen, "schedule": schedule, "guidance": guide, **observation})
                write_json(args.output / f"{name}.json", measured[-1])
                print(f"{name}: cache saved", flush=True)
    del model
    torch.cuda.empty_cache()
    _check_deadline(deadline)
    generation = {**config, "runs": measured, "inference_elapsed_seconds": time.monotonic() - started}
    write_json(args.output / "generation.json", generation)

    statistics = analyze(ref_paths, samples, ids, lengths, deadline)
    _check_deadline(deadline)
    elapsed = time.monotonic() - started
    write_json(args.output / "result.json", {
        **generation, "status": "complete", "evaluation_elapsed_seconds": elapsed,
        "combined_evaluation_elapsed_seconds": args.validation_wall_seconds + elapsed,
        "statistics": statistics,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--val-result", required=True, type=Path)
    parser.add_argument("--validation-wall-seconds", required=True, type=float)
    parser.add_argument("--g1-training", required=True, type=Path)
    parser.add_argument("--x1-experiment", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for name in ("training_root", "val_result", "g1_training", "x1_experiment", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a fresh path for the conditional K1b test evaluation.")
    try:
        evaluate(args)
    except Exception as error:
        write_json(args.output / "failure.json", {
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()

