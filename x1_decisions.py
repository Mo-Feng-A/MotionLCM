"""Apply the X1 shortlist and the separate I4 G0 criteria to cached results."""

import numpy as np
from threadpoolctl import threadpool_limits

from g0a_stats import (
    BOOTSTRAP_REPLICATES,
    GROUP_SIZE,
    PRIMARY_SEED,
    _confidence_intervals,
    _estimates,
    _fid_reference,
    _retrieval_values,
)
from x1_metrics import _cache_fields, _row_cache


S4_KEY = ("S4", PRIMARY_SEED)
I4_VARIANTS = ("L", "G", "GL")
MAX_MOTION_CHANGE = 0.10
FID_X1_MARGIN = 0.03
FID_I4_MARGIN = 0.010
R3_MARGIN = 0.010


def _bounds(comparison, metric):
    bounds = comparison["ci90"].get(metric)
    if bounds is None or len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        raise ValueError(f"Missing or invalid 90% interval for {comparison['lhs']} {metric}")
    return bounds


def _motion_flags(comparison):
    delta = comparison["delta"]
    return {
        "jerk_gap": bool(_bounds(comparison, "jerk_gap")[1] < 0),
        "skate_ratio": bool(_bounds(comparison, "skate_ratio")[1] < 0),
        "mean_speed": bool(abs(delta["mean_speed_relative_change"]) <= MAX_MOTION_CHANGE),
        "contact_cover": bool(abs(delta["contact_cover_relative_change"]) <= MAX_MOTION_CHANGE),
    }


def _row_key(row):
    return row["config_id"], row["seed"]


def _rank_key(row):
    return row["jerk_gap"], row["model_calls_per_sample"]


def _config_ref(row):
    return {"config_id": row["config_id"], "seed": row["seed"]}


def shortlist_x1(stats, eligible_keys):
    """Apply X1's four rules and rank only the supplied primary-seed candidates."""
    rows = {_row_key(row): row for row in stats["rows"]}
    pairs = {
        (pair["lhs"], pair["lhs_seed"]): pair for pair in stats["comparisons"]
        if (pair["rhs"], pair["rhs_seed"]) == S4_KEY
    }
    evaluated = []
    for key in dict.fromkeys(eligible_keys):
        if key[1] != PRIMARY_SEED or key == S4_KEY:
            raise ValueError(f"X1 eligibility requires a primary-seed candidate: {key}")
        row = rows[key]
        pair = pairs[key]
        criteria = {
            **_motion_flags(pair),
            "r3": bool(pair["delta"]["r3"] >= -R3_MARGIN),
            "fid": bool(pair["delta"]["fid"] <= FID_X1_MARGIN),
        }
        jerk_gap, calls = _rank_key(row)
        if jerk_gap is None or calls is None or not np.isfinite([jerk_gap, calls]).all():
            raise ValueError(f"Missing X1 rank metrics for {key}")
        evaluated.append({
            **_config_ref(row),
            "jerk_gap": float(jerk_gap),
            "model_calls_per_sample": int(calls),
            "criteria": criteria,
            "meets_criteria": all(criteria.values()),
        })

    qualified = sorted((row for row in evaluated if row["meets_criteria"]), key=_rank_key)
    if len(qualified) > 3 and _rank_key(qualified[2]) == _rank_key(qualified[3]):
        raise ValueError("X1 GATE does not break an exact tie at the shortlist boundary")
    shortlist = qualified[:3]
    primary_pool = [row for row in shortlist if row["model_calls_per_sample"] <= 4] or shortlist
    if len(primary_pool) > 1 and _rank_key(primary_pool[0]) == _rank_key(primary_pool[1]):
        raise ValueError("X1 GATE does not break an exact tie for the primary candidate")
    return {
        "rows": evaluated,
        "shortlist": [_config_ref(row) for row in shortlist],
        "primary": _config_ref(primary_pool[0]) if primary_pool else None,
    }


def evaluate_i4(ids, gt_cache, s4_cache, outputs, *, deadline_monotonic=None):
    """Compare the three S4 post-processors using I4's original-ID bootstrap."""
    if set(outputs) != set(I4_VARIANTS):
        raise ValueError("I4 requires the L, G and GL S4 caches")
    ids = np.asarray(ids, dtype=str)
    if ids.ndim != 1 or len(ids) < GROUP_SIZE or ids.tolist() != sorted(set(ids.tolist())):
        raise ValueError("I4 requires sorted, unique original validation IDs")

    gt_raw = _cache_fields(gt_cache)
    text = np.asarray(gt_raw["text_embedding"], dtype=np.float64)
    if text.ndim != 2 or len(text) != len(ids) or not np.isfinite(text).all():
        raise ValueError("I4 requires finite text embeddings aligned with validation IDs")
    gt = _row_cache(gt_raw, ids=ids, text=text, expected_mm=False)
    configs = {S4_KEY: s4_cache, **{(name, PRIMARY_SEED): outputs[name] for name in I4_VARIANTS}}
    samples = {}
    for key, source in configs.items():
        raw = _cache_fields(source)
        samples[key] = _row_cache(raw, ids=ids, text=text, expected_mm="mm_embedding" in raw)

    permutation = np.random.RandomState(PRIMARY_SEED).permutation(len(ids))
    count = (len(ids) // GROUP_SIZE) * GROUP_SIZE
    groups = permutation[:count].reshape(-1, GROUP_SIZE)
    gt_median = np.median(gt["jerk"])
    gt_p90 = np.quantile(gt["jerk"], 0.90)
    indices = np.arange(len(ids))
    plan = [((name, PRIMARY_SEED), S4_KEY) for name in I4_VARIANTS]

    with threadpool_limits(limits=2, user_api="blas"):
        reference = _fid_reference(gt["motion_embedding"])
        retrieval = {key: _retrieval_values(text, data["motion_embedding"], groups)
                     for key, data in samples.items()}
        points = {key: _estimates(data, retrieval[key], indices, gt_median, gt_p90, reference)
                  for key, data in samples.items()}
        comparisons = _confidence_intervals(
            plan, points, samples, retrieval, gt, PRIMARY_SEED, deadline_monotonic,
        )

    for pair in comparisons:
        criteria = {
            **_motion_flags(pair),
            "fid": bool(_bounds(pair, "fid")[1] <= FID_I4_MARGIN),
            "r3": bool(_bounds(pair, "r3")[0] >= -R3_MARGIN),
        }
        pair.update(lhs_seed=PRIMARY_SEED, rhs_seed=PRIMARY_SEED,
                    criteria=criteria, sufficient=all(criteria.values()))

    return {
        "bootstrap_seed": PRIMARY_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_ci": "paired original-ID percentile 5% to 95%",
        "comparisons": comparisons,
        "decision": "stop" if any(pair["sufficient"] for pair in comparisons) else "continue",
    }
