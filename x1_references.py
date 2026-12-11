"""Rebuild the two missing G0a joint caches and certify all three reference replays."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from g0a_data import load_records
from g0a_run import PRIMARY, STUDENT, TEACHER, VAE_CONFIG, Run, config_for, generate_batch
from g0a_run import load_model, release_gpu, revision, sha256_file, write_json
from g0a_stats import fid
from mld.utils.utils import set_seed
from x1_first import measure_arm, verify_reference_caches
from x1_run import REFERENCE_GATE, read_json, remaining_deadline, timed, validated_file


REBUILDS = (Run("A1", VAE_CONFIG, None), Run("T50", TEACHER, PRIMARY, guidance=7.5))


def certify(cache_path, original_path, gt_embedding, recorded_fid):
    with np.load(cache_path, allow_pickle=False) as replay, np.load(original_path, allow_pickle=False) as original:
        if not np.array_equal(replay["ids"], original["ids"]):
            raise ValueError(f"Rebuilt IDs differ for {original_path.name}.")
        if not np.array_equal(replay["text_embedding"], original["text_embedding"]):
            raise ValueError(f"Rebuilt text embeddings differ for {original_path.name}.")
        embedding = replay["motion_embedding"].astype(np.float64)
        base_jerk = original["jerk"]
        jerk_abs = np.abs(replay["jerk"] - base_jerk)
        relative = np.divide(jerk_abs, np.abs(base_jerk), out=np.zeros_like(jerk_abs), where=base_jerk != 0)
        relative[(base_jerk == 0) & (jerk_abs != 0)] = np.finfo(relative.dtype).max
        measured_fid = fid(embedding, gt_embedding)
        measurements = {
            "g0a_fid": recorded_fid, "rebuilt_fid": measured_fid,
            "fid_abs_diff": abs(measured_fid - recorded_fid),
            "motion_embedding_max_abs_diff": float(np.max(np.abs(embedding - original["motion_embedding"]))),
            "jerk_max_relative_diff": float(np.max(relative)),
            "skate_ratio_max_abs_diff": float(np.max(np.abs(replay["skate_ratio"] - original["skate_ratio"]))),
        }
    thresholds = {"fid_abs_diff": 1e-6, "motion_embedding_max_abs_diff": 1e-4,
                  "jerk_max_relative_diff": 1e-4, "skate_ratio_max_abs_diff": 1e-4}
    return {**measurements, "thresholds": thresholds,
            "passed": all(measurements[name] < limit for name, limit in thresholds.items())}


@torch.inference_mode()
def rebuild(base_dir, dest):
    started = time.monotonic()
    deadline = remaining_deadline(dest, for_statistics=True)
    report_path = dest / "reference-rebuild.json"
    if report_path.exists() or any(dest.glob("*-joints-rebuild.npz")):
        raise RuntimeError("X1 reference rebuild already started in this directory.")
    records = load_records(config_for(STUDENT, dest))
    verify_reference_caches(base_dir, records)
    reference_config = read_json(base_dir / "config.json")
    base_gen = read_json(base_dir / "generation.json")
    old_manifest = {(row["id"], row["seed"]): row["cache"] for row in base_gen["runs"]}
    old_points = {(row["config_id"], row["seed"]): row for row in
                  read_json(base_dir / "result.json")["statistics"]["rows"]}
    with np.load(base_dir / "ground-truth.npz", allow_pickle=False) as truth:
        gt_embedding = truth["motion_embedding"]
    device = torch.device("cuda")
    generated = read_json(dest / "remaining-generation.json")
    s4_replay = generated["s4_replay"]
    report = {"authorization_commit": REFERENCE_GATE, "implementation_commit": revision(),
              "generation_commit": generated["implementation_commit"], "checks": {}}

    def check(name, seed, path, evidence):
        original = base_dir / Path(old_manifest[name, seed]["path"]).name
        validated_file(original, old_manifest[name, seed])
        metrics = certify(path, original, gt_embedding, old_points[name, seed]["fid"])
        report["checks"][name] = {"seed": seed, "cache": evidence, **metrics}
        print(f"{name}: {json.dumps(metrics)}", flush=True)
        if not metrics["passed"]:
            report.update(passed=False, elapsed_sec=time.monotonic() - started)
            write_json(report_path, report)
            raise ValueError(f"{name} failed frozen G0a consistency limits. See {report_path}.")

    check("S4", PRIMARY, validated_file(Path(s4_replay["path"]), s4_replay), s4_replay)
    set_seed(PRIMARY)
    for run in REBUILDS:
        weight = reference_config["weights"][run.model]
        if sha256_file(Path(weight["path"])) != weight["sha256"]:
            raise ValueError(f"The {run.id} checkpoint differs from G0a.")
        model = load_model(run.model, device, dest)
        measurement = measure_arm(
            model, records, timed(lambda batch, repeat: generate_batch(model, run, batch, device, repeat), device),
            dest, f"{run.id}-joints-rebuild", mm=False, calls=0 if run.id == "A1" else 100,
            deadline=deadline,
        )
        evidence = measurement["cache"]
        check(run.id, run.seed, Path(evidence["path"]), evidence)
        del model
        release_gpu()
    report.update(passed=True, elapsed_sec=time.monotonic() - started)
    write_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rebuild(args.reference.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
