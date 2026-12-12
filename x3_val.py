"""Run the frozen X3 A1 validation matrix, with checks before selection."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from g0a_data import iter_batches, load_records
from g0a_run import STUDENT, TEACHER, config_for, load_model, posterior_mean, release_gpu, revision, sha256_file
from mld.utils.utils import set_seed
from x1_first import measure_arm
from x1_metrics import summarize_x1
from x1_run import timed
from x1_sampling import sample_teacher_ddim, validate_restart_models
from x3_sampling import ARMS, BASES, GATE, restart_latent, sample_base, teacher_finish


SEED = 1234
SAMPLE_COUNT = 1400
BATCH = 32
BUDGET_SECONDS = 1500
REFERENCE = "experiments/x1-20261211/result.json"


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def select_candidates(stats):
    points = {row["config_id"]: row for row in stats["rows"]}
    pairs = {(row["lhs"], row["rhs"]): row for row in stats["comparisons"]}
    candidates = []
    for name, arm in ARMS.items():
        if arm.timestep is None:
            continue
        point, pair = points[name], pairs[name, "S4"]
        if point["model_calls_per_sample"] != arm.calls or pair["seed"] != SEED:
            raise ValueError(f"Unexpected A1 call count or seed for {name}.")
        delta, ci = pair["delta"], pair["ci90"]
        if pair["valid_bootstrap_replicates"]["skate_ratio"] != 1000:
            raise ValueError(f"{name} lacks the registered 1,000 paired bootstrap draws.")
        conditions = {
            "jerk_gap": delta["jerk_gap"] <= -0.25,
            "skate_ratio": ci["skate_ratio"][1] < 0,
            "guardrails": all(abs(delta[f"{key}_relative_change"]) <= 0.10
                              for key in ("mean_speed", "contact_cover")),
            "r3": delta["r3"] >= -0.010,
            "fid": delta["fid"] <= 0.03,
            "calls": arm.calls <= 5,
        }
        candidates.append({"id": name, "calls": arm.calls, "conditions": conditions,
                           "eligible": all(conditions.values()), "jerk_gap": point["jerk_gap"]})
    shortlist = sorted((row for row in candidates if row["eligible"]),
                       key=lambda row: (row["calls"], row["jerk_gap"]))
    if len(shortlist) > 1 and all(shortlist[0][key] == shortlist[1][key] for key in ("calls", "jerk_gap")):
        raise ValueError("Two A1 candidates tied exactly on both frozen ranking keys.")
    return candidates, shortlist[0]["id"] if shortlist else None


def _reference_jerk(repo):
    path = repo / REFERENCE
    data = json.loads(path.read_text(encoding="utf-8"))
    matches = [row for row in data["statistics"]["rows"] if row["config_id"] == "E-99" and row["seed"] == SEED]
    if len(matches) != 1 or not math.isfinite(matches[0]["jerk_gap"]):
        raise ValueError("Historical E-99 validation reference is missing or ambiguous.")
    return {"path": str(path), "sha256": sha256_file(path), "jerk_gap": matches[0]["jerk_gap"]}


def _s3_self_check(student, batch):
    conditions = student.text_encoder(batch["text"])
    trace = []
    sample_base(student, conditions, batch, "S4", SEED, 0, trace=trace)
    s3 = sample_base(student, conditions, batch, "S3", SEED, 0)
    expected = trace[2]["denoised"]
    return {"passed": torch.equal(s3, expected), "max_abs_error": float((s3 - expected).abs().max()),
            "samples": len(batch["ids"]), "seed": SEED, "compared_to": "S4 third denoised estimate"}


def _motion_batch(student, teacher, arm, batch, repeat, device):
    if arm.base is None:
        conditions = teacher.text_encoder(batch["text"] + [""] * len(batch["ids"]))
        latent = sample_teacher_ddim(teacher, conditions, batch["ids"], SEED, repeat, steps=50, guidance=7.5)
        decoder = teacher
    else:
        conditions = student.text_encoder(batch["text"])
        latent = sample_base(student, conditions, batch, arm.base, SEED, repeat)
        if arm.timestep is not None:
            restart = restart_latent(student, latent, batch["ids"], SEED, repeat, arm.timestep)
            teacher_text = batch["text"] + [""] * len(batch["ids"]) if arm.cfg else batch["text"]
            latent = teacher_finish(teacher, teacher.text_encoder(teacher_text), restart, cfg=arm.cfg)
        decoder = student
    return latent, decoder.vae.decode(latent / decoder.vae_scale_factor, batch["mask"].to(device))


@torch.inference_mode()
def evaluate(repo, output, result, deadline):
    device = torch.device("cuda")
    set_seed(SEED)
    cfg = config_for(STUDENT, output)
    records = load_records(cfg)
    ids = np.asarray([row.id for row in records])
    if len(ids) != SAMPLE_COUNT:
        raise ValueError(f"Expected 1,400 fixed val records, got {len(ids)}.")
    student = load_model(STUDENT, device, output)
    teacher = load_model(TEACHER, device, output)
    validate_restart_models(student, teacher)
    result.update(runtime={"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                           "cuda": torch.version.cuda},
                  assets={name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                          for name, path in (("student", Path(student.cfg.TEST.CHECKPOINTS)),
                                             ("teacher", Path(teacher.cfg.TEST.CHECKPOINTS)))},
                  generation_arms=[{**asdict(arm), "calls": arm.calls} for arm in ARMS.values()],
                  base_schedules=BASES, reference_e99=_reference_jerk(repo))
    result["phase"] = "selfcheck_s3"
    result["self_checks"]["s3"] = _s3_self_check(student, next(iter_batches(records, BATCH)))
    publish(output / "result.json", result)
    if not result["self_checks"]["s3"]["passed"]:
        raise ValueError("S3 output is not elementwise identical to S4's third denoised estimate.")

    def truth(batch, _repeat):
        _, latent = posterior_mean(student, batch, device)
        return latent, batch["motion"].to(device)

    result["phase"] = "selfcheck_e99"
    publish(output / "result.json", result)
    result["truth"] = measure_arm(
        student, records, timed(truth, device), output, "GT", mm=False, calls=0, deadline=deadline,
    )

    def measure(name):
        arm = ARMS[name]

        def run(batch, repeat):
            return _motion_batch(student, teacher, arm, batch, repeat, device)

        model = teacher if arm.base is None else student
        measurement = measure_arm(model, records, timed(run, device), output, name,
                                  mm=True, calls=arm.calls, deadline=deadline)
        result["runs"].append({"id": name, "seed": SEED, **measurement})
        publish(output / "result.json", result)
        return output / f"{name}.npz"

    e99 = measure("E-99")
    with np.load(output / "GT.npz", allow_pickle=False) as gt, np.load(e99, allow_pickle=False) as sample:
        if not np.array_equal(gt["ids"], sample["ids"]):
            raise ValueError("E-99 and GT do not have matched records.")
        observed = abs(math.log(float(np.median(sample["jerk"])) / float(np.median(gt["jerk"]))))
    reference = result["reference_e99"]["jerk_gap"]
    error = abs(reference - observed)
    result["self_checks"]["e99"] = {"passed": error <= 0.005, "reference_jerk_gap": reference,
                                    "observed_jerk_gap": observed, "absolute_error": error}
    publish(output / "result.json", result)
    if not result["self_checks"]["e99"]["passed"]:
        raise ValueError(f"E-99 validation jerk_gap drift {error:.8g} exceeded 0.005.")

    result["phase"] = "generation"
    caches = {("E-99", SEED): e99}
    for name in ARMS:
        if name != "E-99":
            caches[name, SEED] = measure(name)
    # Drop model and data references before cached CPU statistics.
    del measure, truth, student, teacher, records
    release_gpu()
    result["phase"] = "statistics"
    publish(output / "result.json", result)
    comparisons = [((name, SEED), ("S4", SEED)) for name, arm in ARMS.items() if arm.timestep is not None]
    stats = summarize_x1(ids, output / "GT.npz", caches, comparisons,
                         deadline_monotonic=deadline, blas_threads=4)
    for row in stats["rows"]:
        arm = ARMS.get(row["config_id"])
        if arm is not None:
            row["effective_updates"] = arm.calls - int(arm.cfg) if arm.base is not None else 50
    candidates, selected = select_candidates(stats)
    result.update(status="complete", phase="finished", statistics=stats, candidates=candidates,
                  selected_candidate=selected, test_authorized=selected not in {None, "E-99"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use a fresh X3 A1 output directory.")
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    result = {"status": "running", "phase": "preflight", "gate_commit": GATE, "code_commit": revision(),
              "split": "val", "seed": SEED, "sample_count": SAMPLE_COUNT, "batch_size": BATCH,
              "workers": 0, "persistent_workers": False, "budget_seconds": BUDGET_SECONDS,
              "working_directory": str(Path.cwd()), "command_argv": [sys.executable, "-u", "-m", "x3_val",
                                                                      *sys.argv[1:]],
              "runs": [], "self_checks": {}, "test_authorized": False}
    publish(output / "result.json", result)
    try:
        evaluate(args.repo.resolve(), output, result, deadline)
        if time.monotonic() >= deadline:
            raise TimeoutError("X3 A1 reached its 25-minute budget.")
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="blocked", test_authorized=False, stopped_reason=str(error),
                      failure_type=type(error).__name__, traceback=traceback.format_exc())
        traceback.print_exc()
    result["elapsed_seconds"] = time.monotonic() - started
    publish(output / "result.json", result)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
