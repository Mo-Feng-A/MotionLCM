"""Evaluate only K1's final online denoisers under the frozen validation protocol."""

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from g0a_data import load_records
from g0a_run import (
    BATCH, PRIMARY, STUDENT, VAE_CONFIG, Run, config_for, load_model, revision,
    sha256_file, timing_batch, write_json,
)
from g0a_sampler import OFFICIAL_STUDENT
from mld.utils.utils import set_seed
from x1_first import measure_arm
from x1_metrics import summarize_x1
from x1_run import timed


GATE_COMMIT = "b210198"
ARMS = ("F0", "F1", "F2", "F3")
ANCHORS = ("S1", "S2", "S4")
STEPS = 4511
CHECKPOINTS = (903, 1805, 2707, 3609, STEPS)
BUDGET_SECONDS = 4 * 60 * 60


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_final_checkpoint(state, arm, config):
    if (state["status"] != "complete" or state["updates_completed"] != STEPS
            or state["elapsed_seconds"] > 3600
            or tuple(item["step"] for item in state["checkpoints"]) != CHECKPOINTS):
        raise ValueError(f"{arm} did not complete the frozen G1 checkpoint schedule within budget.")
    entry = state["final_checkpoint"]
    path = Path(entry["path"])
    if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
        raise ValueError(f"The final {arm} checkpoint differs from its manifest.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"arm": arm, "step": STEPS, "seed": PRIMARY, "gate_commit": GATE_COMMIT,
                "code_commit": config["code_commit"], "evaluation_weights": "online_state_dict",
                "base_sha256": config["assets"]["student_and_ema"]["sha256"]}
    if any(saved[key] != value or entry[key] != value for key, value in expected.items()):
        raise ValueError(f"{arm} checkpoint provenance disagrees with the frozen run.")
    return saved["online_state_dict"]


def compare_controls(stats):
    pairs = {(row["lhs"], row["rhs"]): row for row in stats["comparisons"]}
    points = {row["config_id"]: row for row in stats["rows"]}
    decisions = []
    for arm in ARMS[1:]:
        name = f"{arm}-4"
        base = pairs[name, "S4"]
        extra = pairs[name, "F0-4"]
        point_mm = points["S4"]["mmodality_lite"]
        methods = {
            "jerk_vs_published": base["ci90"]["jerk_gap"][1] < 0,
            "jerk_vs_F0": extra["ci90"]["jerk_gap"][1] < 0,
            "skate_vs_published": base["ci90"]["skate_ratio"][1] < 0,
            "skate_vs_F0": extra["ci90"]["skate_ratio"][1] < 0,
            "speed_guardrail": abs(base["delta"]["mean_speed_relative_change"]) <= 0.10,
            "contact_guardrail": abs(base["delta"]["contact_cover_relative_change"]) <= 0.10,
            "r3_lower_limit": base["ci90"]["r3"][0] >= -0.010,
            "fid_point_limit": base["delta"]["fid"] <= 0.03,
            "mm_point_guardrail": base["delta"]["mmodality_lite"] >= -0.10 * point_mm,
        }
        decisions.append({"arm": arm, "conditions": methods, "meets_all": all(methods.values())})
    return decisions


@torch.inference_mode()
def evaluate(training_dir, output):
    started = time.monotonic()
    run = load_json(training_dir / "result.json")
    if (run["status"] != "complete" or run["gate_commit"] != GATE_COMMIT
            or set(run["arms"]) != set(ARMS) or run["evaluation_weights"] != "online_state_dict"):
        raise ValueError("K1 G1 evaluation requires four completed training arms and the registered weight type.")
    deadline = started + BUDGET_SECONDS - run["elapsed_seconds"]
    set_seed(PRIMARY)
    device = torch.device("cuda")
    cfg = config_for(STUDENT, output)
    if sha256_file(Path(cfg.TEST.CHECKPOINTS)) != run["assets"]["student_and_ema"]["sha256"]:
        raise ValueError("Published student checkpoint differs from the training initialization.")
    records = load_records(cfg)
    ids = np.asarray([record.id for record in records])
    vae = load_model(VAE_CONFIG, device, output)

    def truth_batch(batch, repeat):
        motion = batch["motion"].to(device)
        posterior = vae.vae.posterior(motion, batch["mask"].to(device))
        return posterior.mean.permute(1, 0, 2), motion

    truth_cache = measure_arm(
        vae, records, timed(truth_batch, device), output, "GT", mm=False, calls=0, deadline=deadline,
    )
    del vae
    torch.cuda.empty_cache()
    truth = output / "GT.npz"
    caches = {}
    generation = {"gate_commit": GATE_COMMIT, "training_code_commit": run["code_commit"],
                  "evaluation_code_commit": revision(), "truth": truth_cache, "runs": []}
    model = load_model(STUDENT, device, output)
    for arm in ("published", *ARMS):
        if arm != "published":
            state = checked_final_checkpoint(run["arms"][arm], arm, run)
            model.denoiser.load_state_dict(state, strict=True)
            del state
        for anchor in ANCHORS:
            schedule, guidance = OFFICIAL_STUDENT[anchor]
            name = anchor if arm == "published" else f"{arm}-{len(schedule)}"
            params = Run(name, STUDENT, PRIMARY, schedule, guidance, mm=True)
            measurement = measure_arm(
                model, records, lambda batch, repeat: timing_batch(model, params, batch, device, repeat),
                output, name, mm=True, calls=len(schedule), deadline=deadline,
            )
            caches[name, PRIMARY] = output / f"{name}.npz"
            generation["runs"].append({"id": name, "seed": PRIMARY, "arm": arm,
                                      "schedule": list(schedule), "guidance": guidance, **measurement})
            print(f"{name}: cache saved", flush=True)
    del model
    torch.cuda.empty_cache()
    if time.monotonic() >= deadline:
        raise TimeoutError("K1 G1 reached the total GPU budget during final-only inference.")
    generation["inference_elapsed_seconds"] = time.monotonic() - started
    write_json(output / "generation.json", generation)

    comparisons = []
    for arm in ARMS:
        for anchor in ANCHORS:
            steps = len(OFFICIAL_STUDENT[anchor][0])
            lhs = (f"{arm}-{steps}", PRIMARY)
            comparisons.append((lhs, (anchor, PRIMARY)))
            if arm != "F0":
                comparisons.append((lhs, (f"F0-{steps}", PRIMARY)))
    stats = summarize_x1(ids, truth, caches, comparisons)
    for row in stats["rows"]:
        row["effective_updates"] = row["model_calls_per_sample"]
    elapsed = time.monotonic() - started
    write_json(output / "result.json", {**generation, "evaluation_elapsed_seconds": elapsed,
                                      "statistics": stats, "conditions": compare_controls(stats)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use a fresh path for final-only evaluation artifacts.")
    try:
        evaluate(args.training.resolve(), output)
    except Exception as error:
        write_json(output / "failure.json", {"error_type": type(error).__name__, "error": str(error),
                                            "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
