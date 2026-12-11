"""Paired H3 test statistics with the frozen X1 base-action bootstrap."""

import time

import numpy as np
from scipy import linalg
from scipy.linalg.blas import dsyrk, dtrmm
from threadpoolctl import threadpool_limits

from g0a_stats import GROUP_SIZE, PRIMARY_SEED, _nonnegative_eigenvalues, _retrieval_values
from x1_metrics import (
    X1_BOOTSTRAP_REPLICATES, _cache_fields, _difference, _estimate, _fid_reference, _row_cache,
)
from x1_robustness import FOOT_HEIGHTS, HORIZONTAL_DISPLACEMENTS, _measure_cache


SEEDS = (1234, 4321, 2026)
ANCHOR = "S4"
SETTINGS = (ANCHOR, "S2", "S1", "P-B1")


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("K1b exhausted the combined one-hour evaluation budget during test.")


# The following helpers are the exact weighting and cluster algorithms from
# MotionLCM e7c05475, x1_confirm_stats.py. Covariance weights preserve row multiplicity.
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


def _read_row(path, ids, lengths, text):
    with np.load(path, allow_pickle=False) as cache:
        if not np.array_equal(cache["lengths"], lengths):
            raise ValueError(f"Cache lengths differ from the frozen test records: {path}.")
    raw = _cache_fields(path)
    # H3 has no multimodality arm. The reused S4 cache also has X1's MM embeddings.
    raw.pop("mm_embedding", None)
    raw.pop("mm_ids", None)
    row = _row_cache(raw, ids=ids, text=text, expected_mm=False)
    if "hf_ratio" not in row:
        raise ValueError(f"Cache lacks the registered high-frequency metric: {path}.")
    return row


def _point_rows(ref_paths, sample_paths, ids, lengths, text, deadline):
    truth = _read_row(ref_paths["GT", SEEDS[0]], ids, lengths, text)
    gt_median = np.median(truth["jerk"])
    gt_p90 = np.quantile(truth["jerk"], 0.90)
    if gt_median <= 0 or gt_p90 <= 0:
        raise ValueError("The frozen test ground truth has an undefined jerk denominator.")
    for seed in SEEDS[1:]:
        duplicate = _read_row(ref_paths["GT", seed], ids, lengths, text)
        if any(not np.array_equal(truth[field], duplicate[field]) for field in (
            "motion_embedding", "jerk", "skate_ratio", "contact_cover", "mean_speed", "hf_ratio",
        )):
            raise ValueError("Deterministic ground truth differs between the X1 seed caches.")

    order = np.random.RandomState(PRIMARY_SEED).permutation(len(ids))
    count = len(ids) // GROUP_SIZE * GROUP_SIZE
    groups = order[:count].reshape(-1, GROUP_SIZE)
    reference = _fid_reference(truth["motion_embedding"])
    points, main = {}, {}
    full_indices = np.arange(len(ids))
    baseline_paths = {(None, ANCHOR, seed): ref_paths[ANCHOR, seed] for seed in SEEDS}
    for key, path in {**baseline_paths, **sample_paths}.items():
        _check_deadline(deadline)
        row = _read_row(path, ids, lengths, text)
        retrieval = _retrieval_values(text, row["motion_embedding"], groups)
        points[key] = _estimate(row, retrieval, full_indices, (), gt_median, gt_p90, reference)
        if key[1] == ANCHOR:
            main[key] = (row, retrieval[:, 2])
    return truth, points, main, count


def _bootstrap_point(data, r3, indices, gt_median, selection, reference):
    available = r3[indices]
    included = available[np.isfinite(available)]
    median_jerk = np.median(data["jerk"][indices])
    if not len(included) or median_jerk <= 0 or gt_median <= 0:
        raise ArithmeticError("Undefined jerk gap or retrieval score inside a paired bootstrap draw.")
    return {
        "fid": _weighted_fid(data["motion_embedding"], *selection, reference),
        "r3": float(included.mean()),
        "jerk_gap": float(abs(np.log(median_jerk / gt_median))),
        "skate_ratio": float(data["skate_ratio"][indices].mean()),
        "mean_speed": float(data["mean_speed"][indices].mean()),
        "contact_cover": float(data["contact_cover"][indices].mean()),
        "hf_ratio": float(np.median(data["hf_ratio"][indices])),
        "mmodality_lite": None,
    }


def _mean_rows(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _h3_checks(point, interval):
    return {
        "jerk_gap": point["jerk_gap"] <= -0.10 and interval["jerk_gap"][1] < 0,
        "skate_ratio": interval["skate_ratio"][1] < 0,
        "mean_speed_and_contact_cover": abs(point["mean_speed_relative_change"]) <= 0.10
        and abs(point["contact_cover_relative_change"]) <= 0.10,
        "r3": interval["r3"][0] >= -0.010,
        "fid": point["fid"] <= 0.03,
    }


def _paired_intervals(points, main, truth, groups, deadline):
    rng = np.random.RandomState(PRIMARY_SEED)
    repeats = X1_BOOTSTRAP_REPLICATES
    draw_groups = rng.randint(len(groups), size=(repeats, len(groups)))
    observed = {
        seed: [_difference(points[seed, ANCHOR, gen], points[None, ANCHOR, gen]) for gen in SEEDS]
        for seed in SEEDS
    }
    draws = {
        seed: {name: np.empty((repeats, len(SEEDS))) for name in observed[seed][0]} for seed in SEEDS
    }
    for index, picked in enumerate(draw_groups):
        _check_deadline(deadline)
        ids = _expand_clusters(groups, picked)
        weights = np.bincount(ids, minlength=len(truth["jerk"]))
        selected = np.flatnonzero(weights)
        selection = selected, weights[selected].astype(np.float64), len(ids) - 1
        reference = _weighted_fid_reference(truth["motion_embedding"], *selection)
        gt_median = np.median(truth["jerk"][ids])
        estimated = {
            key: _bootstrap_point(row, r3, ids, gt_median, selection, reference)
            for key, (row, r3) in main.items()
        }
        for seed in SEEDS:
            for column, gen in enumerate(SEEDS):
                differences = _difference(estimated[seed, ANCHOR, gen], estimated[None, ANCHOR, gen])
                for name, values in draws[seed].items():
                    values[index, column] = differences[name]
        if (index + 1) % 100 == 0:
            print(f"K1b test paired bootstrap: {index + 1}/{repeats}", flush=True)

    results = []
    quantiles = [0.025, 0.975]
    for seed in SEEDS:
        point = _mean_rows(observed[seed])
        interval = {name: np.quantile(values.mean(axis=1), quantiles).tolist()
                    for name, values in draws[seed].items()}
        checks = _h3_checks(point, interval)
        results.append({
            "training_seed": seed, "setting": ANCHOR, "is_primary": seed == PRIMARY_SEED,
            "delta": point, "ci95": interval, "conditions": checks, "passed": all(checks.values()),
            "per_generation_seed": [
                {"generation_seed": gen, "delta": observed[seed][index],
                 "ci95": {name: np.quantile(values[:, index], quantiles).tolist()
                          for name, values in draws[seed].items()}}
                for index, gen in enumerate(SEEDS)
            ],
        })
    return results


def _skate_robustness(ref_paths, sample_paths, ids, lengths, deadline):
    labels = [f"skate_grid/{height:.2f}/{distance:.3f}"
              for height in FOOT_HEIGHTS for distance in HORIZONTAL_DISPLACEMENTS]
    labels.append("ground_q05/skate_ratio")

    def scores(path):
        _check_deadline(deadline)
        data, missing = _measure_cache(path)
        if missing or not np.array_equal(data["ids"], ids) or not np.array_equal(data["lengths"], lengths):
            raise ValueError(f"Missing or misaligned joint diagnostics: {path}.")
        variations = [*data["skate_grid"].mean(axis=0).ravel(), data["skate_q05"].mean()]
        return {"default": float(data["skate_ratio"].mean()),
                **{label: float(value) for label, value in zip(labels, variations)}}

    baseline = {gen: scores(ref_paths[ANCHOR, gen]) for gen in SEEDS}
    output = []
    for seed in SEEDS:
        rows = []
        for gen in SEEDS:
            current = scores(sample_paths[seed, ANCHOR, gen])
            rows.append({key: current[key] - baseline[gen][key] for key in current})
        averaged = _mean_rows(rows)
        output.append({
            "training_seed": seed,
            "delta": averaged,
            "same_direction_as_default": {
                key: bool(np.sign(averaged[key]) == np.sign(averaged["default"])) for key in labels
            },
            "per_generation_seed": [{"generation_seed": gen, "delta": row}
                                    for gen, row in zip(SEEDS, rows)],
        })
    return output


def analyze(ref_paths, sample_paths, ids, lengths, deadline):
    """Analyze each training seed separately, pairing by generation seed throughout."""
    expected = {(train, setting, gen) for train in SEEDS for setting in SETTINGS for gen in SEEDS}
    if set(sample_paths) != expected:
        raise ValueError("The generated test cache matrix differs from the fixed F0 schedule list.")
    with np.load(ref_paths["GT", PRIMARY_SEED], allow_pickle=False) as cache:
        cached_ids = cache["ids"]
        text = np.asarray(cache["text_embedding"], dtype=np.float64)
    if (not np.array_equal(cached_ids, ids) or ids.tolist() != sorted(set(ids))
            or text.ndim != 2 or len(text) != len(ids) or not np.isfinite(text).all()):
        raise ValueError("Frozen test IDs or text embeddings do not match the X1 reference.")

    groups = _clusters(ids)
    with threadpool_limits(limits=4, user_api="blas"):
        truth, points, main, retrieval_count = _point_rows(ref_paths, sample_paths, ids, lengths, text, deadline)
        paired = _paired_intervals(points, main, truth, groups, deadline)
    robustness = _skate_robustness(ref_paths, sample_paths, ids, lengths, deadline)
    _check_deadline(deadline)
    return {
        "sample_count": len(ids), "retrieval_count": retrieval_count,
        "rows": [{"training_seed": seed, "setting": setting, "generation_seed": gen, **row}
                 for (seed, setting, gen), row in points.items()],
        "four_step_paired_comparisons": paired,
        "h3_established": paired[0]["passed"],
        "all_training_seeds_agree": all(row["passed"] == paired[0]["passed"] for row in paired),
        "robustness_no_gate_checks": robustness,
        "bootstrap": {
            "base_action_clusters": len(groups), "replicates": X1_BOOTSTRAP_REPLICATES,
            "seed": PRIMARY_SEED, "percentile_interval": [2.5, 97.5],
            "shared_draws_across_all_seeds": True,
            "aggregation": "Average the 3 same-generation-seed pairs within each training seed, in each draw.",
            "fid": "Float64 sample-covariance FID with replicate multiplicities as integer weights.",
            "blas_threads": 4,
        },
    }

