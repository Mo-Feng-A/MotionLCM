"""Paired X4 validation summaries from fixed caches, without a model reload."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits
from g0a_stats import _estimates, _fid_reference, _retrieval_values, PRIMARY_SEED, GROUP_SIZE
from x1_metrics import _cache_fields, _clusters, _row_cache, X1_BOOTSTRAP_REPLICATES

ROOT = Path(__file__).resolve().parents[1] / "x4-20261213" / "val"
METRICS = ("fid", "r3", "jerk_gap", "jerk_log_ratio", "jerk_med", "jerk_p90",
           "skate_ratio", "mean_speed", "contact_cover", "hf_ratio", "hf_over_gt")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as inp:
        for block in iter(lambda: inp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def level(delta_t50, delta_a1):
    largest = max(delta_t50, delta_a1)
    if largest >= 0.030:
        return "operator_shift"
    if largest < 0.015:
        return "student_state"
    return "inconclusive"


def design(block, cfg):
    arms, pairs = ["GT", "S4"], []
    if block == "A":
        arms.append("T50")
        for row in cfg["checkpoints"]:
            for family in row["available_weights"]:
                name = f"F0-{row['seed']}-{row['step']}-{family}"
                arms.append(name)
                if family == "online" and row["step"] == 4511:
                    arms.append(name + "-E-99")
                    pairs.append((name + "-E-99", name))
    elif block == "B":
        arms.extend(["T50", "A1"])
        for name in ("T50", "A1", "S4"):
            arms.append(name + "-E-99")
            pairs.append((name + "-E-99", name))
    elif block == "D":
        arms.append("S3")
        pairs.append(("S4", "S3"))
        for origin in ("A1", "S4"):
            for t in (99, 199, 299):
                prefix = f"{origin}-t{t}-"
                arms.extend(prefix + k for k in ("student", "teacher", "cfg"))
                pairs.extend((prefix + "student", prefix + k) for k in ("teacher", "cfg"))
    return arms, pairs


def interval(arr):
    require(np.isfinite(arr).all(), "nonfinite X4 statistic")
    return dict(point=float(arr[0]), ci90=np.quantile(arr[1:], [.05, .95]).tolist())


def summary(folder, workers):
    tic = time.perf_counter()
    block = folder.name
    manifest = read(folder / "generation.json")
    cfg = read(folder / "config.json")
    require(manifest["status"] == "complete" and manifest["block"] == block, "incomplete block")
    require(manifest["split"] == cfg["split"] == "val" and manifest["seed"] == PRIMARY_SEED,
            "X4 requires val seed 1234")
    require(digest(folder / "config.json") == manifest["config"]["sha256"], "wrong config")
    expected, pairs = design(block, cfg)
    require([row['id'] for row in manifest["runs"]] == expected, "unexpected arm list")
    caches = {}
    for row in manifest["runs"]:
        name, cache = row["id"], row["cache"]
        path = folder / (name + ".npz")
        require(path.stat().st_size == cache["bytes"] and digest(path) == cache["sha256"], str(path))
        fields = _cache_fields(path)
        with np.load(path, allow_pickle=False) as src:
            lengths = src["lengths"]
        if name == "GT":
            ids, text, frozen = fields["ids"], fields["text_embedding"], lengths
            require(len(ids) == 1400 and ids.tolist() == sorted(set(ids)), "invalid fixed val IDs")
        require(np.array_equal(lengths, frozen), f"length mismatch {name}")
        caches[name] = _row_cache(fields, ids=ids, text=text, expected_mm=False)
        require('hf_ratio' in caches[name], f"missing HF: {name}")
    n = len(ids)
    cluster = _clusters(ids)
    groups = np.random.RandomState(PRIMARY_SEED).permutation(n)[:n // GROUP_SIZE * GROUP_SIZE]
    groups = groups.reshape(-1, GROUP_SIZE)
    gt = caches["GT"]
    recall = {k: _retrieval_values(text, v["motion_embedding"], groups) for k, v in caches.items()}
    draws = np.random.RandomState(PRIMARY_SEED).randint(len(cluster), size=(X1_BOOTSTRAP_REPLICATES, len(cluster)))
    indices = np.vstack((np.arange(n), cluster[draws].reshape(-1, n)))

    def estimate(idx):
        ref = _fid_reference(gt["motion_embedding"][idx])
        med, p90 = np.quantile(gt["jerk"][idx], [.50, .90])
        hf = np.median(gt["hf_ratio"][idx])
        row = []
        for name, data in caches.items():
            val = _estimates(data, recall[name], idx, med, p90, ref)
            val["jerk_log_ratio"] = np.log(val["jerk_med"] / med)
            val["hf_ratio"] = np.median(data["hf_ratio"][idx])
            val["hf_over_gt"] = val["hf_ratio"] / hf
            row.append([val[key] for key in METRICS])
        return row

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        matrix = []
        for i, row in enumerate(pool.map(estimate, indices)):
            matrix.append(row)
            if i % 100 == 0:
                print(f"{block} {i}/1000 {time.perf_counter()-tic:.1f}s", flush=True)
    values = np.asarray(matrix)
    vectors = {name: {key: values[:, i, j] for j, key in enumerate(METRICS)}
               for i, name in enumerate(caches)}
    rows = {name: {key: interval(val) for key, val in metrics.items()} for name, metrics in vectors.items()}
    comparisons = []
    for lhs, rhs in pairs:
        changes = {k: vectors[lhs][k] - vectors[rhs][k] for k in METRICS}
        for key in ("contact_cover", "mean_speed"):
            changes[key + "_relative_change"] = changes[key] / vectors[rhs][key]
        comparisons.append(dict(lhs=lhs, rhs=rhs, delta={k: interval(v) for k, v in changes.items()}))
    result = dict(block=block, status="complete", split="val", records=n, base_action_clusters=len(cluster),
                  retrieval_count=groups.size, seed=PRIMARY_SEED, replicates=X1_BOOTSTRAP_REPLICATES,
                  bootstrap="Common paired base-action draws, original + mirror. Percentile 5/95. "
                            "Recompute GT and all estimates in each draw. Keep retrieval groups fixed.",
                  hf_over_gt="median per-ID HF / median GT HF, coordinate-wise fractions as in X1",
                  generation_sha256=digest(folder / "generation.json"), rows=rows, comparisons=comparisons,
                  code_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  seconds=time.perf_counter()-tic, threads=workers)
    if block == "B":
        point = {p["rhs"]: p["delta"]["fid"]["point"] for p in comparisons}
        result["interpretation"] = dict(rule="max(T50, A1) >= 0.030 operator, < 0.015 student, else inconclusive",
                     fid_deltas=point, verdict=level(point["T50"], point["A1"]),
                     caveat="Point rule only. Paired intervals can be wide. Not a causal test.")
    with (folder / "result.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", nargs="+", choices=list("ABD"))
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    for b in args.blocks:
        summary(args.root.resolve() / b, args.threads)
