"""Registered X2 v1 paired contrasts, reusing the exact X1 test bootstrap."""

from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from g0a_stats import (
    DIVERSITY_TIMES, GROUP_SIZE, MM_PROMPTS, MM_REPEATS, PRIMARY_SEED,
    TIMING_KEYS, _retrieval_values, mm_prompt_indices,
)
from k1b_test_stats import _clusters, _expand_clusters, _weighted_fid, _weighted_fid_reference
from mld.models.metrics.utils import calculate_diversity_np
from x1_metrics import X1_BOOTSTRAP_REPLICATES, _difference, _estimate, _fid_reference, _row_cache
from x1_robustness import FOOT_HEIGHTS, HORIZONTAL_DISPLACEMENTS, _measure_cache


CONFIGS = ("GT", "A1", "T50", "S4", "L-199", "E-99", "Es-99", "A-n4")
SEEDS = (1234, 4321, 2026)
SAMPLE_COUNT = 4198
TIMED = {"S4", "E-99", "T50"}
CONTRASTS = (
    ("G-prime", "S4", "T50"),
    ("A3-prime", "S4", "A-n4"),
    ("H1-prime", "L-199", "S4"),
    ("H2-prime", "E-99", "S4"),
    ("H2-teacher-prime", "E-99", "Es-99"),
)


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("X2 v1 statistics reached the shared stage-2 deadline.")


def _verified_paths(output, manifest, deadline):
    expected = {(config, seed) for config in CONFIGS for seed in SEEDS}
    paths = {}
    for run in manifest["runs"]:
        _check_deadline(deadline)
        key = (run["id"], run["seed"])
        if key not in expected or key in paths or run["samples"] != SAMPLE_COUNT:
            raise ValueError(f"Unknown, duplicate, or incomplete registered X2 cache: {key}.")
        record = run["cache"]
        path = Path(record["path"])
        path = path if path.is_absolute() else output / path
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Cache size differs from generation manifest: {path}.")
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024**2), b""):
                _check_deadline(deadline)
                digest.update(block)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Cache SHA-256 differs from generation manifest: {path}.")
        paths[key] = (path, run)
    if paths.keys() != expected:
        raise ValueError(f"Missing registered X2 caches: {sorted(expected - paths.keys())}.")
    return paths


def _latency(run):
    phases = run["latency_sec"]
    if run["id"] not in TIMED:
        if phases is not None or run["sec_per_batch"] is not None:
            raise ValueError(f"Latency was only registered for S4, E-99 and T50, got {run['id']}.")
        return None
    required = ("text_encode", "denoise", "decode", "batch_total")
    if (not isinstance(phases, dict)
            or any(phases.get(part) is None or not np.isfinite(phases[part]) or phases[part] < 0 for part in required)
            or len(run.get("latency_per_batch_sec", [])) != 20):
        raise ValueError(f"Missing registered 20-batch phase timing for {run['id']}.")
    return phases


def _rows(paths, ids, lengths, text, deadline):
    gt = _row_cache(paths["GT", SEEDS[0]][0], ids=ids, text=text, expected_mm=False)
    gt_median = np.median(gt["jerk"])
    gt_p90 = np.quantile(gt["jerk"], 0.90)
    if gt_median <= 0 or gt_p90 <= 0:
        raise ValueError("Test ground-truth jerk ratio denominator must be positive.")
    reference = _fid_reference(gt["motion_embedding"])
    permutation = np.random.RandomState(PRIMARY_SEED).permutation(len(ids))
    count = len(ids) // GROUP_SIZE * GROUP_SIZE
    retrieval_groups = permutation[:count].reshape(-1, GROUP_SIZE)
    active = {name for _, lhs, rhs in CONTRASTS for name in (lhs, rhs)}
    all_ids, all_prompts = np.arange(len(ids)), np.arange(MM_PROMPTS)
    points, samples = {}, {}
    for config in CONFIGS:
        for seed in SEEDS:
            _check_deadline(deadline)
            key = (config, seed)
            path, run = paths[key]
            with np.load(path, allow_pickle=False) as cache:
                if not np.array_equal(lengths, cache["lengths"]):
                    raise ValueError(f"Cache lengths do not match frozen test records: {path}.")
            data = _row_cache(path, ids=ids, text=text, expected_mm=config not in ("GT", "A1"))
            if "hf_ratio" not in data:
                raise ValueError(f"Cache lacks the registered HF metric: {path}.")
            if config == "GT" and not all(np.array_equal(gt[name], data[name]) for name in (
                "motion_embedding", "jerk", "skate_ratio", "mean_speed", "contact_cover", "latent_norm", "hf_ratio",
            )):
                raise ValueError(f"Deterministic GT differs across generation seeds: {path}.")
            retrieval = _retrieval_values(text, data["motion_embedding"], retrieval_groups)
            point = _estimate(data, retrieval, all_ids, all_prompts, gt_median, gt_p90, reference)
            if point["jerk_med"] <= 0:
                raise ValueError(f"Undefined signed log jerk ratio for {key}.")
            point["jerk_log_ratio"] = float(np.log(point["jerk_med"] / gt_median))
            point["diversity"] = float(calculate_diversity_np(
                data["motion_embedding"], DIVERSITY_TIMES, rng=np.random.RandomState(PRIMARY_SEED),
            ))
            point.update({name: run.get(name, data[name]) for name in TIMING_KEYS})
            point["latency_sec"] = _latency(run)
            points[key] = point
            if config in active:
                samples[key] = (data, retrieval[:, 2])
    return gt, points, samples, count


def _bootstrap_point(data, r3, indices, prompts, gt_median, selection, reference):
    hits = r3[indices]
    hits = hits[np.isfinite(hits)]
    jerk = np.median(data["jerk"][indices])
    if not len(hits) or jerk <= 0 or gt_median <= 0:
        raise ArithmeticError("Undefined R@3 or jerk ratio inside a paired bootstrap draw.")
    signed_jerk = float(np.log(jerk / gt_median))
    return {
        "fid": _weighted_fid(data["motion_embedding"], *selection, reference),
        "r3": float(hits.mean()),
        "jerk_gap": abs(signed_jerk),
        "jerk_log_ratio": signed_jerk,
        "skate_ratio": float(data["skate_ratio"][indices].mean()),
        "mean_speed": float(data["mean_speed"][indices].mean()),
        "contact_cover": float(data["contact_cover"][indices].mean()),
        "mmodality_lite": float(data["mm_per_prompt"][prompts].mean()),
        "hf_ratio": float(np.median(data["hf_ratio"][indices])),
    }


def _paired_difference(left, right):
    return {**_difference(left, right), "jerk_log_ratio": left["jerk_log_ratio"] - right["jerk_log_ratio"]}


def _mean_delta(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in rows[0]}


def _paired_intervals(points, samples, truth, groups, mm_groups, deadline):
    rng = np.random.RandomState(PRIMARY_SEED)
    repeats = X1_BOOTSTRAP_REPLICATES
    draw_groups = rng.randint(len(groups), size=(repeats, len(groups)))
    draw_mm_groups = rng.randint(len(mm_groups), size=(repeats, len(mm_groups)))
    observed = {
        code: [_paired_difference(points[left, seed], points[right, seed]) for seed in SEEDS]
        for code, left, right in CONTRASTS
    }
    draws = {code: {name: np.empty((repeats, len(SEEDS))) for name in rows[0]}
             for code, rows in observed.items()}

    for index, (picked, picked_mm) in enumerate(zip(draw_groups, draw_mm_groups)):
        _check_deadline(deadline)
        indices = _expand_clusters(groups, picked)
        prompts = _expand_clusters(mm_groups, picked_mm)
        weights = np.bincount(indices, minlength=len(truth["jerk"]))
        selected = np.flatnonzero(weights)
        selection = (selected, weights[selected].astype(np.float64), len(indices) - 1)
        gt_median = np.median(truth["jerk"][indices])
        reference = _weighted_fid_reference(truth["motion_embedding"], *selection)
        estimates = {
            key: _bootstrap_point(data, r3, indices, prompts, gt_median, selection, reference)
            for key, (data, r3) in samples.items()
        }
        for code, left, right in CONTRASTS:
            for column, seed in enumerate(SEEDS):
                delta = _paired_difference(estimates[left, seed], estimates[right, seed])
                for name, values in draws[code].items():
                    values[index, column] = delta[name]
        if (index + 1) % 100 == 0:
            print(f"X2 v1 test paired bootstrap: {index + 1}/{repeats}", flush=True)

    quantiles = [0.025, 0.975]
    return [
        {"id": code, "lhs": left, "rhs": right,
         "per_seed": [{"seed": seed, "delta": point,
                       "ci95": {name: np.quantile(values[:, index], quantiles).tolist()
                                for name, values in draws[code].items()}}
                      for index, (seed, point) in enumerate(zip(SEEDS, observed[code]))],
         "delta": _mean_delta(observed[code]),
         "ci95": {name: np.quantile(values.mean(axis=1), quantiles).tolist() for name, values in draws[code].items()},
         "valid_bootstrap_replicates": {name: repeats for name in draws[code]},
         }
        for code, left, right in CONTRASTS
    ]


def _decisions(contrasts, s4_jerk_gap):
    rows = {row["id"]: row for row in contrasts}
    metrics = ("jerk_gap", "skate_ratio")
    criteria = {
        name: {key: rows[name]["ci95"][key][0] > 0 for key in metrics}
        for name in ("G-prime", "A3-prime")
    }
    reasons = []
    if not all(criteria["G-prime"].values()):
        reasons.append("G-prime did not establish the student-teacher kinematic gap.")
    if s4_jerk_gap < 0.10:
        reasons.append("Mean S4 jerk_gap across the three seeds is below 0.10.")

    limits = {"H1-prime": (0.10, 0.03), "H2-prime": (0.40, 0.08)}
    for name, (fraction, fid_limit) in limits.items():
        point, ci = rows[name]["delta"], rows[name]["ci95"]
        criteria[name] = {
            "jerk_gap": ci["jerk_gap"][1] < 0 and point["jerk_gap"] <= -fraction * s4_jerk_gap,
            "skate_ratio": ci["skate_ratio"][1] < 0,
            "guardrails": all(abs(point[f"{key}_relative_change"]) <= 0.10
                              for key in ("mean_speed", "contact_cover")),
            "r3": ci["r3"][0] >= -0.010,
            "fid": point["fid"] <= fid_limit,
        }
    criteria["H2-prime"]["teacher_specific"] = all(
        rows["H2-teacher-prime"]["ci95"][key][1] < 0 for key in metrics
    )

    output = {}
    for name, checks in criteria.items():
        applicable = name not in limits or not reasons
        established = all(checks.values()) if applicable else None
        decision = {"conditions": checks, "applicable": applicable, "established": established,
                    "status": ("established" if established else
                               "not_established" if applicable else "not_applicable")}
        if name in limits:
            fraction, fid_limit = limits[name]
            decision.update(s4_jerk_gap_mean=s4_jerk_gap, max_jerk_gap_delta=-fraction * s4_jerk_gap,
                            max_fid_delta=fid_limit, inapplicability_reasons=reasons)
        output[name] = decision
    return output


def _robustness(paths, ids, lengths, deadline):
    comparisons = [row for row in CONTRASTS if row[0] != "A3-prime"]
    active = {name for _, left, right in comparisons for name in (left, right)}
    labels = [f"skate_grid/{height:.2f}/{movement:.3f}" for height in FOOT_HEIGHTS
              for movement in HORIZONTAL_DISPLACEMENTS]
    labels.append("ground_q05/skate_ratio")
    scores = {}
    for name in CONFIGS:
        if name not in active:
            continue
        for seed in SEEDS:
            _check_deadline(deadline)
            data, missing = _measure_cache(paths[name, seed][0])
            if missing or not np.array_equal(data["ids"], ids) or not np.array_equal(data["lengths"], lengths):
                raise ValueError(f"Missing or misaligned robustness inputs: {name}, {seed}.")
            variants = [*data["skate_grid"].mean(axis=0).ravel(), data["skate_q05"].mean()]
            scores[name, seed] = {**{key: float(value) for key, value in zip(labels, variants)},
                                  "default": float(data["skate_ratio"].mean())}

    def directions(values):
        same = {label: bool(np.sign(values[label]) == np.sign(values["default"])) for label in labels}
        return {"delta": values, "same_direction": same, "all_same_direction": all(same.values())}

    output = {}
    for code, left, right in comparisons:
        per_seed = [{key: scores[left, seed][key] - scores[right, seed][key] for key in ("default", *labels)}
                    for seed in SEEDS]
        output[code] = {"lhs": left, "rhs": right,
                        "per_seed": [{"seed": seed, **directions(row)} for seed, row in zip(SEEDS, per_seed)],
                        "mean_across_seeds": directions(_mean_delta(per_seed))}
    return output


def _aggregate_rows(points):
    def mean_if_defined(values):
        return None if any(value is None for value in values) else float(np.mean(values))

    rows = []
    for config in CONFIGS:
        seeds = [points[config, seed] for seed in SEEDS]
        combined = {}
        for name, first in seeds[0].items():
            if name == "latency_sec" and first is not None:
                combined[name] = {part: mean_if_defined([row[name][part] for row in seeds]) for part in first}
            else:
                combined[name] = mean_if_defined([row[name] for row in seeds])
        rows.append({"config_id": config, **combined})
    return rows


def summarize(output: Path, manifest: dict, *, deadline: float) -> dict:
    """Verify and analyze the frozen three-seed stage-2 generation receipts."""
    started = time.monotonic()
    if manifest.get("status") != "complete" or manifest.get("paired_replays_verified") is not True:
        raise ValueError("X2 statistics require complete generation with verified matched restart tensors.")
    paths = _verified_paths(Path(output), manifest, deadline)
    with np.load(paths["GT", SEEDS[0]][0], allow_pickle=False) as source:
        ids = np.asarray(source["ids"], dtype=str)
        lengths = source["lengths"]
        text = np.asarray(source["text_embedding"], dtype=np.float64)
    if ids.shape != (SAMPLE_COUNT,) or ids.tolist() != sorted(set(ids)):
        raise ValueError("X2 v1 requires exactly 4,198 sorted, unique test IDs.")
    if text.ndim != 2 or len(text) != len(ids) or not np.isfinite(text).all():
        raise ValueError("Invalid common text embedding matrix.")

    groups = _clusters(ids)
    mm_groups = _clusters(ids[mm_prompt_indices(len(ids))])
    blas_threads = 4
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        truth, points, samples, retrieval_count = _rows(paths, ids, lengths, text, deadline)
        robustness = _robustness(paths, ids, lengths, deadline)
        contrasts = _paired_intervals(points, samples, truth, groups, mm_groups, deadline)
    _check_deadline(deadline)
    s4_jerk_gap = float(np.mean([points["S4", seed]["jerk_gap"] for seed in SEEDS]))
    return {
        "sample_count": len(ids), "retrieval_count": retrieval_count,
        "seeds": list(SEEDS),
        "rows": [{"config_id": name, "seed": seed, **row} for (name, seed), row in points.items()],
        "aggregate_rows": _aggregate_rows(points), "contrasts": contrasts,
        "decisions": _decisions(contrasts, s4_jerk_gap), "robustness": robustness,
        "bootstrap": {
            "base_action_clusters": len(groups), "mm_base_action_clusters": len(mm_groups),
            "mm_prompt_count": MM_PROMPTS, "mm_repeats_per_prompt": MM_REPEATS,
            "replicates": X1_BOOTSTRAP_REPLICATES, "seed": PRIMARY_SEED,
            "percentile_interval": [2.5, 97.5], "shared_draws_across_seeds": True,
            "aggregation": "mean of seed-specific paired estimates in each replicate",
            "fid": "exact float64 sample-covariance FID with integer replicate weights",
            "blas_threads": blas_threads,
        },
        "stats_elapsed_sec": time.monotonic() - started,
    }
