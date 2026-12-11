"""Registered three-seed X1 test contrasts computed from generation caches."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import linalg
from scipy.linalg.blas import dsyrk, dtrmm
from threadpoolctl import threadpool_limits

from g0a_stats import (
    DIVERSITY_TIMES,
    GROUP_SIZE,
    MM_PROMPTS,
    MM_REPEATS,
    PRIMARY_SEED,
    TIMING_KEYS,
    _nonnegative_eigenvalues,
    _retrieval_values,
    mm_prompt_indices,
)
from mld.models.metrics.utils import calculate_diversity_np
from x1_metrics import (
    X1_BOOTSTRAP_REPLICATES,
    _cache_fields,
    _difference,
    _estimate,
    _fid_reference,
    _row_cache,
)
from x1_robustness import FOOT_HEIGHTS, HORIZONTAL_DISPLACEMENTS, _measure_cache


CONFIGS = ("GT", "A1", "S4", "P-B1", "E-99", "Es-99", "T50", "B-4-w7.5", "A-w12.5", "A-n4")
SEEDS = (1234, 4321, 2026)
CONTRASTS = (
    ("H1", "P-B1", "S4"),
    ("H2", "E-99", "S4"),
    ("H2-teacher", "E-99", "Es-99"),
    ("A1", "B-4-w7.5", "T50"),
    ("A2", "S4", "A-w12.5"),
    ("A3", "S4", "A-n4"),
)


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("X1 test confirmation reached the shared one-hour deadline")


def _clusters(ids):
    groups = {}
    for index, action_id in enumerate(ids):
        groups.setdefault(action_id.removeprefix("M"), []).append(index)
    if any(len(group) > 2 for group in groups.values()):
        raise ValueError("A base-action cluster has more than the original and mirror")
    padded = np.full((len(groups), 2), -1, dtype=np.int64)
    for index, members in enumerate(groups.values()):
        padded[index, :len(members)] = members
    return padded


def _expand_clusters(groups, sampled_clusters):
    indices = groups[sampled_clusters].ravel()
    return indices[indices >= 0]


def _weighted_moments(rows, selected, weights, denominator):
    values = rows[selected]
    mean = (weights @ values) / (denominator + 1)
    centered = (values - mean) * np.sqrt(weights)[:, None]
    # The integer weights recreate the repeated rows in the cluster bootstrap.
    covariance = dsyrk(1 / denominator, np.asfortranarray(centered.T), lower=True)
    return mean, covariance


def _weighted_fid_reference(rows, selected, weights, denominator):
    mean, covariance = _weighted_moments(rows, selected, weights, denominator)
    try:
        factor = linalg.cholesky(covariance, lower=True, check_finite=False)
        return mean, np.trace(covariance), factor, True
    except linalg.LinAlgError:
        values, vectors = linalg.eigh(covariance, lower=True, check_finite=False)
        factor = vectors * np.sqrt(_nonnegative_eigenvalues(values))
        return mean, np.trace(covariance), factor, False


def _weighted_fid(rows, selected, weights, denominator, reference):
    mean, lower_covariance = _weighted_moments(rows, selected, weights, denominator)
    ref_mean, ref_trace, factor, triangular = reference
    covariance = lower_covariance + np.tril(lower_covariance, -1).T
    if triangular:
        right = dtrmm(1, factor, covariance, side=1, lower=True)
        product = dtrmm(1, factor, right, lower=True, trans_a=True, overwrite_b=True)
    else:
        product = factor.T @ covariance @ factor
    values = linalg.eigvalsh(product, check_finite=False, driver="evd")
    cross_trace = np.sqrt(_nonnegative_eigenvalues(values)).sum()
    diff = mean - ref_mean
    return float(max(0, diff @ diff + np.trace(lower_covariance) + ref_trace - 2 * cross_trace))


def _verified_paths(output, deadline):
    manifest = json.loads((output / "generation.json").read_text(encoding="utf-8-sig"))
    by_key = {}
    for run in manifest["runs"]:
        _check_deadline(deadline)
        key = (run["id"], int(run["seed"]))
        if key in by_key:
            raise ValueError(f"Duplicate cache in generation manifest: {key}")
        record = run["cache"]
        path = Path(record["path"])
        if not path.is_absolute():
            path = output / path
        if path.stat().st_size != record["bytes"]:
            raise IOError(f"Cache size differs from generation manifest: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise IOError(f"Cache hash differs from generation manifest: {path}")
        by_key[key] = (path, run)
    expected = {(name, seed) for name in CONFIGS for seed in SEEDS}
    if by_key.keys() != expected:
        raise ValueError(f"Unexpected cache keys. Missing {sorted(expected - by_key.keys())}; "
                         f"extra {sorted(by_key.keys() - expected)}")
    return by_key


def _point_rows(paths, ids, text, deadline):
    reference_path = paths["GT", SEEDS[0]][0]
    with np.load(reference_path, allow_pickle=False) as cache:
        lengths = cache["lengths"]
    gt = _row_cache(reference_path, ids=ids, text=text, expected_mm=False)
    gt_med = np.median(gt["jerk"])
    gt_p90 = np.quantile(gt["jerk"], 0.90)
    if gt_med <= 0 or gt_p90 <= 0:
        raise ValueError("Test ground-truth jerk has an undefined ratio denominator")
    reference = _fid_reference(gt["motion_embedding"])
    permutation = np.random.RandomState(PRIMARY_SEED).permutation(len(ids))
    count = len(ids) // GROUP_SIZE * GROUP_SIZE
    groups = permutation[:count].reshape(-1, GROUP_SIZE)
    active = {name for _, left, right in CONTRASTS for name in (left, right)}
    points, samples = {}, {}
    full_indices, prompts = np.arange(len(ids)), np.arange(MM_PROMPTS)
    for name in CONFIGS:
        for seed in SEEDS:
            _check_deadline(deadline)
            key = (name, seed)
            path, run = paths[key]
            with np.load(path, allow_pickle=False) as cache:
                if not np.array_equal(lengths, cache["lengths"]):
                    raise ValueError(f"Cache lengths do not match the frozen rows: {path}")
            prepared = _row_cache(_cache_fields(path), ids=ids, text=text,
                                  expected_mm=name not in ("GT", "A1"))
            if "hf_ratio" not in prepared:
                raise ValueError(f"Cache lacks the registered HF metric: {path}")
            if name == "GT" and not all(np.array_equal(gt[field], prepared[field])
                                       for field in ("motion_embedding", "jerk", "skate_ratio",
                                                     "contact_cover", "mean_speed", "latent_norm", "hf_ratio")):
                raise ValueError(f"Deterministic GT differs across seeds: {path}")
            retrieval = _retrieval_values(text, prepared["motion_embedding"], groups)
            row = _estimate(prepared, retrieval, full_indices, prompts, gt_med, gt_p90, reference)
            row["diversity"] = float(calculate_diversity_np(
                prepared["motion_embedding"], DIVERSITY_TIMES, rng=np.random.RandomState(PRIMARY_SEED)))
            row.update({key: run.get(key, prepared[key]) for key in TIMING_KEYS})
            row["latency_sec"] = run["latency_sec"]
            points[key] = row
            if name in active:
                samples[key] = (prepared, retrieval[:, 2])
    return gt, points, samples, count, lengths


def _bootstrap_point(data, r3, indices, prompts, gt_median, selection, reference):
    available_r3 = r3[indices]
    available_r3 = available_r3[np.isfinite(available_r3)]
    if not len(available_r3):
        raise ArithmeticError("Bootstrap replicate excluded all frozen retrieval groups")
    median_jerk = np.median(data["jerk"][indices])
    if median_jerk <= 0 or gt_median <= 0:
        raise ArithmeticError("Invalid jerk-gap denominator inside a bootstrap replicate")
    return {
        "fid": _weighted_fid(data["motion_embedding"], *selection, reference),
        "r3": float(available_r3.mean()),
        "jerk_gap": float(abs(np.log(median_jerk / gt_median))),
        "skate_ratio": float(data["skate_ratio"][indices].mean()),
        "mean_speed": float(data["mean_speed"][indices].mean()),
        "contact_cover": float(data["contact_cover"][indices].mean()),
        "mmodality_lite": float(data["mm_per_prompt"][prompts].mean()),
        "hf_ratio": float(np.median(data["hf_ratio"][indices])),
    }


def _mean_delta(rows):
    keys = tuple(rows[0])
    if any(tuple(row) != keys for row in rows):
        raise ValueError("The same contrast yielded different metrics across seeds")
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in keys}


def _paired_intervals(points, samples, gt, groups, mm_groups, deadline):
    rng = np.random.RandomState(PRIMARY_SEED)
    repeats = X1_BOOTSTRAP_REPLICATES
    draw_groups = rng.randint(len(groups), size=(repeats, len(groups)))
    draw_mm = rng.randint(len(mm_groups), size=(repeats, len(mm_groups)))
    observed = {}
    draws = {}
    for code, left, right in CONTRASTS:
        observed[code] = [_difference(points[left, seed], points[right, seed]) for seed in SEEDS]
        draws[code] = {metric: np.empty((repeats, len(SEEDS))) for metric in observed[code][0]}

    for draw, (picked, picked_mm) in enumerate(zip(draw_groups, draw_mm)):
        _check_deadline(deadline)
        ids = _expand_clusters(groups, picked)
        prompts = _expand_clusters(mm_groups, picked_mm)
        weights = np.bincount(ids, minlength=len(gt["jerk"]))
        selected = np.flatnonzero(weights)
        selection = (selected, weights[selected].astype(np.float64), len(ids) - 1)
        gt_median = np.median(gt["jerk"][ids])
        reference = _weighted_fid_reference(gt["motion_embedding"], *selection)
        estimates = {name_seed: _bootstrap_point(data, r3, ids, prompts, gt_median, selection, reference)
                     for name_seed, (data, r3) in samples.items()}
        for code, left, right in CONTRASTS:
            for column, seed in enumerate(SEEDS):
                deltas = _difference(estimates[left, seed], estimates[right, seed])
                for metric, values in draws[code].items():
                    values[draw, column] = deltas[metric]
        if (draw + 1) % 100 == 0:
            print(f"X1 test paired bootstrap: {draw + 1}/{repeats}", flush=True)

    quantiles = [0.025, 0.975]
    return [
        {
            "id": code, "lhs": left, "rhs": right,
            "per_seed": [{"seed": seed, "delta": point,
                          "ci95": {metric: np.quantile(values[:, index], quantiles).tolist()
                                   for metric, values in draws[code].items()}}
                         for index, (seed, point) in enumerate(zip(SEEDS, observed[code]))],
            "delta": _mean_delta(observed[code]),
            "ci95": {metric: np.quantile(values.mean(axis=1), quantiles).tolist()
                     for metric, values in draws[code].items()},
            "valid_bootstrap_replicates": {metric: repeats for metric in draws[code]},
        }
        for code, left, right in CONTRASTS
    ]


def _decisions(contrasts):
    rows = {row["id"]: row for row in contrasts}
    h1, h2, teacher = (rows[name] for name in ("H1", "H2", "H2-teacher"))

    def hypothesis(row, min_jerk, max_fid):
        point, interval = row["delta"], row["ci95"]
        return {
            "jerk_gap": interval["jerk_gap"][1] < 0 and point["jerk_gap"] <= min_jerk,
            "skate_ratio": interval["skate_ratio"][1] < 0,
            "guardrails": all(abs(point[f"{key}_relative_change"]) <= 0.10
                              for key in ("mean_speed", "contact_cover")),
            "r3": interval["r3"][0] >= -0.010,
            "fid": point["fid"] <= max_fid,
        }

    criteria = {"H1": hypothesis(h1, -0.05, 0.03), "H2": hypothesis(h2, -0.25, 0.08)}
    criteria["H2"]["teacher_specific"] = all(teacher["ci95"][key][1] < 0
                                             for key in ("jerk_gap", "skate_ratio"))
    for name in ("A1", "A2", "A3"):
        criteria[name] = {key: rows[name]["ci95"][key][0] > 0 for key in ("jerk_gap", "skate_ratio")}
    return {name: {"conditions": checks, "established": all(checks.values())}
            for name, checks in criteria.items()}


def _robustness(paths, ids, lengths, deadline):
    labels = [f"skate_grid/{height:.2f}/{movement:.3f}" for height in FOOT_HEIGHTS
              for movement in HORIZONTAL_DISPLACEMENTS]
    labels.append("ground_q05/skate_ratio")
    observed = {}
    for name in ("S4", "P-B1", "E-99", "Es-99"):
        for seed in SEEDS:
            _check_deadline(deadline)
            data, absent = _measure_cache(paths[name, seed][0])
            if absent or not np.array_equal(data["ids"], ids) or not np.array_equal(data["lengths"], lengths):
                raise ValueError(f"Missing or misaligned robustness inputs: {name}, {seed}")
            scores = [*data["skate_grid"].mean(axis=0).ravel(), data["skate_q05"].mean()]
            observed[name, seed] = {**{key: float(value) for key, value in zip(labels, scores)},
                                    "default": float(data["skate_ratio"].mean())}

    result = {}
    for code, left, right in CONTRASTS[:3]:
        seed_values = [{key: observed[left, seed][key] - observed[right, seed][key]
                        for key in ("default", *labels)} for seed in SEEDS]
        aggregate = _mean_delta(seed_values)

        def interpretations(values):
            match = {label: bool(np.sign(values[label]) == np.sign(values["default"])) for label in labels}
            return {"delta": values, "same_direction": match, "all_same_direction": all(match.values())}

        result[code] = {
            "lhs": left, "rhs": right,
            "per_seed": [{"seed": seed, **interpretations(values)} for seed, values in zip(SEEDS, seed_values)],
            "mean_across_seeds": interpretations(aggregate),
        }
    return result


def _aggregate_rows(points):
    def mean_if_defined(values):
        return None if any(value is None for value in values) else float(np.mean(values))

    rows = []
    for config in CONFIGS:
        seeds = [points[config, seed] for seed in SEEDS]
        combined = {}
        for name, first_value in seeds[0].items():
            if name == "latency_sec":
                combined[name] = {stage: mean_if_defined([row[name][stage] for row in seeds])
                                  for stage in first_value}
            else:
                values = [row[name] for row in seeds]
                combined[name] = mean_if_defined(values)
        rows.append({"config_id": config, **combined})
    return rows


def analyze(output, deadline):
    """Return exact frozen test summaries and the six registered paired contrasts."""
    started = time.monotonic()
    output = Path(output)
    paths = _verified_paths(output, deadline)
    with np.load(paths["GT", SEEDS[0]][0], allow_pickle=False) as baseline:
        ids = np.asarray(baseline["ids"], dtype=str)
        text = np.asarray(baseline["text_embedding"], dtype=np.float64)
    if ids.ndim != 1 or len(ids) <= DIVERSITY_TIMES or ids.tolist() != sorted(set(ids)):
        raise ValueError("The X1 test confirmation requires sorted, unique fixed test IDs")
    if text.ndim != 2 or len(text) != len(ids) or not np.isfinite(text).all():
        raise ValueError("Invalid common text embedding matrix")
    groups = _clusters(ids)
    mm_groups = _clusters(ids[mm_prompt_indices(len(ids))])
    blas_threads = 4
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        gt, points, samples, retrieval_count, lengths = _point_rows(paths, ids, text, deadline)
        robustness = _robustness(paths, ids, lengths, deadline)
        contrasts = _paired_intervals(points, samples, gt, groups, mm_groups, deadline)
    _check_deadline(deadline)
    return {
        "sample_count": len(ids), "retrieval_count": retrieval_count,
        "seeds": list(SEEDS),
        "rows": [{"config_id": name, "seed": seed, **point} for (name, seed), point in points.items()],
        "aggregate_rows": _aggregate_rows(points), "contrasts": contrasts,
        "decisions": _decisions(contrasts), "robustness": robustness,
        "bootstrap": {
            "base_action_clusters": len(groups), "mm_base_action_clusters": len(mm_groups),
            "mm_prompt_count": MM_PROMPTS, "mm_repeats_per_prompt": MM_REPEATS,
            "replicates": X1_BOOTSTRAP_REPLICATES, "seed": PRIMARY_SEED,
            "percentile_interval": [2.5, 97.5], "shared_draws_across_seeds": True,
            "aggregation": "mean seed-specific paired estimate in each replicate",
            "fid": "exact float64 sample-covariance FID with integer replicate weights",
            "blas_threads": blas_threads,
        },
        "stats_elapsed_sec": time.monotonic() - started,
    }
