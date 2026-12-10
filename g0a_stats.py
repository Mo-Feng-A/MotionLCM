"""G0a motion measurements and fixed-protocol statistics for MotionLCM."""

from collections.abc import Mapping
from pathlib import Path
import time

import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from mld.models.metrics.utils import calculate_diversity_np


FPS = 20
GROUND_CONTACT_HEIGHT = 0.05
SLIP_DISTANCE = 0.025
FEET = (7, 8, 10, 11)
GROUP_SIZE = 32
MM_PROMPTS = 32
MM_REPEATS = 8
PRIMARY_SEED = 1234
SECONDARY_SEED = 4321
BOOTSTRAP_REPLICATES = 200
DIVERSITY_TIMES = 300
PROBES = ("P-A1", "P-A0", "P-B1", "P-B0")
PRIMARY_CONFIGS = frozenset((*PROBES, "S1", "S2", "S4", "A1s", "T50"))
SECONDARY_CONFIGS = frozenset(("P-B0", "P-B1", "S2"))
MOTION_KEYS = ("jerk", "skate_ratio", "contact_cover", "mean_speed")
TIMING_KEYS = ("model_calls_per_sample", "effective_updates", "sec_per_batch", "peak_mem_mb")
ESTIMATE_KEYS = (
    "fid", "r1", "r2", "r3", "mm_dist", "mmodality_lite",
    "jerk_med", "jerk_p90", "jerk_gap", "jerk_p90_ratio",
    "skate_ratio", "contact_cover", "mean_speed", "latent_norm",
)


def motion_metrics(joints, lengths):
    """Compute each kinematic statistic on valid 20 Hz world-coordinate frames."""
    joints = np.asarray(joints, dtype=np.float64)
    lengths = np.asarray(lengths)
    if joints.ndim != 4 or joints.shape[-2:] != (22, 3):
        raise ValueError("joints must have shape (batch, frames, 22, 3)")
    if lengths.shape != (joints.shape[0],) or not np.issubdtype(lengths.dtype, np.integer):
        raise ValueError("lengths must be one integer per sample")
    if np.any((lengths < 4) | (lengths > joints.shape[1])):
        raise ValueError("each sequence needs at least four available frames")

    result = {name: np.empty(len(lengths)) for name in MOTION_KEYS}
    for i, length in enumerate(lengths):
        motion = joints[i, :length]
        if not np.isfinite(motion).all():
            raise ValueError(f"non-finite motion in valid frames of sample {i}")
        velocity = np.diff(motion, axis=0)
        third_difference = np.diff(motion, n=3, axis=0)
        result["jerk"][i] = np.linalg.norm(third_difference, axis=-1).mean() * FPS**3
        result["mean_speed"][i] = np.linalg.norm(velocity, axis=-1).mean() * FPS

        foot_height = motion[:, FEET, 1]
        contact = foot_height - foot_height.min() < GROUND_CONTACT_HEIGHT
        horizontal = velocity[:, FEET, :][:, :, (0, 2)]
        moved = np.linalg.norm(horizontal, axis=-1) > SLIP_DISTANCE
        slipped = contact[:-1] & contact[1:] & moved
        result["skate_ratio"][i] = slipped.any(axis=1).mean()
        result["contact_cover"][i] = contact.any(axis=1).mean()
    return result


def synthetic_motion_self_check():
    """Verify the five deterministic motion fixtures from GATE §3."""
    still = np.zeros((20, 22, 3))
    fast = still.copy()
    fast[:, :, 0] = 0.04 * np.arange(20)[:, None]
    slow = still.copy()
    slow[:, :, 0] = 0.01 * np.arange(20)[:, None]
    raised = fast.copy()
    raised[:, :, 1] += 0.10
    airborne = still.copy()
    airborne[10:, :, 1] += 0.10
    airborne[10:, :, 0] = 0.04 * np.arange(10)[:, None]

    names = ("still", "slide_4cm", "slide_1cm", "raised_slide", "half_airborne")
    metrics = motion_metrics(np.stack((still, fast, slow, raised, airborne)), np.full(5, 20))
    np.testing.assert_array_equal(metrics["skate_ratio"], [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(metrics["contact_cover"][[1, 3, 4]], [1, 1, 0.5])
    np.testing.assert_equal(metrics["jerk"][0], 0)
    return {
        name: {key: float(values[i]) for key, values in metrics.items()}
        for i, name in enumerate(names)
    }


def noise_motion_self_check(joints, lengths, standard_normal):
    """Check the prescribed noise scales on the supplied GT samples and draws."""
    joints = np.asarray(joints, dtype=np.float64)
    standard_normal = np.asarray(standard_normal, dtype=np.float64)
    if joints.shape != standard_normal.shape:
        raise ValueError("standard_normal must match the GT joint tensor")
    medians = {
        mm: float(np.median(motion_metrics(joints + standard_normal * (mm / 1000), lengths)["jerk"]))
        for mm in (2, 5, 10)
    }
    if not medians[2] < medians[5] < medians[10]:
        raise AssertionError(f"GT jerk did not increase with Gaussian noise: {medians}")
    return medians


def mm_prompt_indices(n):
    """Return the 32 GATE prompt indices in sorted original-ID order."""
    if n < MM_PROMPTS:
        raise ValueError("at least 32 IDs are needed for MModality Lite")
    return np.arange(MM_PROMPTS) * n // MM_PROMPTS


def _moments(rows):
    mean = rows.mean(axis=0)
    centered = rows - mean
    return mean, (centered.T @ centered) / (rows.shape[0] - 1)


def _nonnegative_eigenvalues(values):
    # Tolerate roundoff without regularizing the sample covariance.
    limit = 64 * np.finfo(values.dtype).eps * len(values) * np.max(np.abs(values))
    if np.any(values < -limit):
        raise ArithmeticError("covariance product has materially negative eigenvalues")
    return np.maximum(values, 0)


def _fid_reference(rows):
    mean, covariance = _moments(rows)
    try:
        factor = linalg.cholesky(covariance, lower=True, check_finite=False)
    except linalg.LinAlgError:
        values, vectors = linalg.eigh(covariance, check_finite=False)
        factor = vectors * np.sqrt(_nonnegative_eigenvalues(values))
    return mean, np.trace(covariance), factor


def _fid_against(rows, reference):
    mean, covariance = _moments(rows)
    ref_mean, ref_trace, factor = reference
    product = factor.T @ covariance @ factor
    # The symmetric product has the same nonzero eigenvalues as Cgt @ Cgen.
    values = linalg.eigvalsh(product, check_finite=False, driver="evd")
    cross_trace = np.sqrt(_nonnegative_eigenvalues(values)).sum()
    difference = mean - ref_mean
    fid = difference @ difference + np.trace(covariance) + ref_trace - 2 * cross_trace
    return float(max(0, fid))


def fid(rows, reference):
    """Compute the upstream sample-covariance FID without a general matrix square root."""
    rows = np.asarray(rows, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if (rows.ndim != 2 or reference.ndim != 2 or rows.shape[1] != reference.shape[1]
            or min(len(rows), len(reference)) < 2 or not rows.shape[1]):
        raise ValueError("FID inputs must be matrices of equal width with at least two rows")
    if not np.isfinite(rows).all() or not np.isfinite(reference).all():
        raise ValueError("FID inputs must be finite")
    return _fid_against(rows, _fid_reference(reference))


def _retrieval_values(text, motion, groups):
    n = len(text)
    values = np.full((n, 4), np.nan)
    diagonal = np.arange(GROUP_SIZE)
    for group in groups:
        distances = cdist(text[group], motion[group], metric="euclidean")
        ranked = np.argsort(distances, axis=1, kind="stable")[:, :3]
        hits = np.maximum.accumulate(ranked == diagonal[:, None], axis=1)
        values[group, :3] = hits
        values[group, 3] = distances[diagonal, diagonal]
    return values


def _mm_per_prompt(motion):
    left, right = np.triu_indices(MM_REPEATS, 1)
    return np.linalg.norm(motion[:, left] - motion[:, right], axis=-1).mean(axis=1)


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _estimates(sample, retrieval, indices, gt_median, gt_p90, reference):
    jerk_median = float(np.median(sample["jerk"][indices]))
    jerk_p90 = float(np.quantile(sample["jerk"][indices], 0.90))
    median_ratio = _safe_ratio(jerk_median, gt_median)
    included = retrieval[indices]
    included = included[np.isfinite(included[:, 0])]
    recall = map(float, included.mean(axis=0)) if len(included) else [None] * 4
    r1, r2, r3, mm_dist = recall
    return {
        "fid": _fid_against(sample["motion_embedding"][indices], reference),
        "r1": r1, "r2": r2, "r3": r3, "mm_dist": mm_dist,
        "jerk_med": jerk_median,
        "jerk_p90": jerk_p90,
        "jerk_gap": float(abs(np.log(median_ratio))) if median_ratio else None,
        "jerk_p90_ratio": _safe_ratio(jerk_p90, gt_p90),
        **{name: float(sample[name][indices].mean()) for name in MOTION_KEYS[1:]},
        "latent_norm": float(sample["latent_norm"][indices].mean()),
    }


def _entrypoint_data(source, *, ids, width, expects_mm):
    if not isinstance(source, Mapping):
        with np.load(Path(source), allow_pickle=False) as cache:
            fields = ("motion_embedding", *MOTION_KEYS, "latent_norm", *TIMING_KEYS,
                      "ids", "mm_ids", "mm_embedding", "text_embedding")
            source = {name: cache[name] for name in fields if name in cache.files}
    if "ids" in source and not np.array_equal(ids, source["ids"]):
        raise ValueError("cache IDs do not match the sorted original-ID list")

    data = {}
    for name in ("motion_embedding", *MOTION_KEYS, "latent_norm"):
        array = np.asarray(source[name], dtype=np.float64)
        shape = (len(ids), width) if name == "motion_embedding" else (len(ids),)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"invalid {name}; expected finite values of shape {shape}")
        data[name] = array

    if expects_mm:
        mm = np.asarray(source["mm_embedding"], dtype=np.float64)
        if mm.shape != (MM_PROMPTS, MM_REPEATS, width) or not np.isfinite(mm).all():
            raise ValueError("invalid MModality Lite cache")
        if "mm_ids" in source and not np.array_equal(ids[mm_prompt_indices(len(ids))], source["mm_ids"]):
            raise ValueError("multimodality IDs do not match the fixed prompt subset")
        data["mm_per_prompt"] = _mm_per_prompt(mm)
    elif "mm_embedding" in source:
        raise ValueError("MModality Lite is not planned for this configuration")

    for name in TIMING_KEYS:
        value = source.get(name)
        data[name] = None if value is None else float(value)
        if data[name] is not None and not np.isfinite(data[name]):
            raise ValueError(f"invalid timing/accounting value for {name}")
    return data


def _comparison_plan(points):
    primary = PRIMARY_SEED
    secondary = SECONDARY_SEED
    fixed = [
        (("P-B0", primary), ("P-B1", primary)),
        (("P-B0", secondary), ("P-B1", secondary)),
        (("P-A0", primary), ("P-A1", primary)),
        (("P-B1", primary), ("P-A1", primary)),
        (("T50", primary), ("S1", primary)),
        (("T50", primary), ("S4", primary)),
    ]
    best_probe = None
    if all((name, primary) in points for name in PROBES):
        best_fid = min(points[name, primary]["fid"] for name in PROBES)
        best = [name for name in PROBES if points[name, primary]["fid"] == best_fid]
        if len(best) != 1:
            raise ValueError(f"exact primary FID tie; GATE does not define a tie-breaker: {best}")
        best_probe = best[0]
        fixed.insert(4, ((best_probe, primary), ("S2", primary)))

    available = [(lhs, rhs) for lhs, rhs in fixed if lhs in points and rhs in points]
    missing = [(lhs, rhs) for lhs, rhs in fixed if lhs not in points or rhs not in points]
    if best_probe is None:
        missing.append((("best P", primary), ("S2", primary)))
    return best_probe, available, missing


def _delta(left, right):
    return {
        name: float(left[name] - right[name])
        for name in ESTIMATE_KEYS
        if left.get(name) is not None and right.get(name) is not None
    }


def _comparison_values(left, right):
    values = _delta(left, right)
    for metric in ("contact_cover", "mean_speed"):
        ratio = _safe_ratio(values[metric], right[metric])
        if ratio is not None:
            values[f"{metric}_relative_change"] = ratio
    return values


def _confidence_intervals(plan, points, samples, retrieval, gt, boot_seed,
                          deadline_monotonic):
    if not plan:
        return []
    rng = np.random.RandomState(boot_seed)
    n = len(gt["motion_embedding"])
    draws = rng.randint(n, size=(BOOTSTRAP_REPLICATES, n))
    mm_draws = rng.randint(MM_PROMPTS, size=(BOOTSTRAP_REPLICATES, MM_PROMPTS))
    needed = dict.fromkeys(key for pair in plan for key in pair)
    observed = {pair: _comparison_values(points[pair[0]], points[pair[1]]) for pair in plan}
    replicates = {pair: {name: [] for name in observed[pair]} for pair in plan}
    for indices, mm_indices in zip(draws, mm_draws):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise TimeoutError("G0a cached statistics exceeded the deadline")
        gt_jerk = gt["jerk"][indices]
        gt_med = np.median(gt_jerk)
        gt_p90 = np.quantile(gt_jerk, 0.90)
        ref = _fid_reference(gt["motion_embedding"][indices])
        estimates = {}
        for key in needed:
            sample = samples[key]
            estimate = _estimates(sample, retrieval[key], indices, gt_med, gt_p90, ref)
            if "mm_per_prompt" in sample:
                estimate["mmodality_lite"] = sample["mm_per_prompt"][mm_indices].mean()
            estimates[key] = estimate
        for pair in plan:
            delta = _comparison_values(estimates[pair[0]], estimates[pair[1]])
            for name, output in replicates[pair].items():
                if name in delta:
                    output.append(delta[name])

    rows = []
    for lhs, rhs in plan:
        differences = replicates[lhs, rhs]
        rows.append({
            "lhs": lhs[0], "rhs": rhs[0], "seed": lhs[1],
            "delta": observed[lhs, rhs],
            "ci90": {
                name: np.quantile(values, [0.05, 0.95]).tolist()
                if len(values) == BOOTSTRAP_REPLICATES else None
                for name, values in differences.items()
            },
            "valid_bootstrap_replicates": {name: len(values) for name, values in differences.items()},
        })
    return rows


def summarize_g0a(ids, text_embedding, ground_truth, configs, *, include_a0,
                  bootstrap_seed, deadline_monotonic=None, blas_threads=2):
    """Return observations and uncertainty, leaving the GATE decision to Claude.

    All arrays use the sorted original-ID order. Each config key is (name, seed).
    ground_truth and config values may be mappings or NPZ paths.
    """
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) < DIVERSITY_TIMES:
        raise ValueError("IDs must be a one-dimensional list with at least 300 entries")
    if ids.dtype.kind not in ("U", "S") or ids.tolist() != sorted(set(ids.tolist())):
        raise ValueError("IDs must be unique strings sorted in lexicographic order")
    n = len(ids)
    text = np.asarray(text_embedding, dtype=np.float64)
    if text.ndim != 2 or len(text) != n or not text.shape[1] or not np.isfinite(text).all():
        raise ValueError("invalid shared text embedding matrix")
    width = text.shape[1]
    gt = _entrypoint_data(ground_truth, ids=ids, width=width, expects_mm=False)
    samples = {}
    for (name, seed), source in configs.items():
        if name == "A0":
            raise ValueError("A0 is generated from GT; use include_a0")
        valid = (
            (name == "A1" and seed in (None, PRIMARY_SEED))
            or (seed == PRIMARY_SEED and name in PRIMARY_CONFIGS)
            or (seed == SECONDARY_SEED and name in SECONDARY_CONFIGS)
        )
        if not valid:
            raise ValueError(f"unknown G0a configuration/seed: {name}, {seed}")
        if (name == "A1" and ("A1", None) in samples):
            raise ValueError("duplicate A1 cache")
        normalized_key = name, None if name == "A1" else seed
        entry = _entrypoint_data(
            source, ids=ids, width=width, expects_mm=(name in ("S2", "S4") or name in PROBES),
        )
        samples[normalized_key] = entry

    permutation = np.random.RandomState(PRIMARY_SEED).permutation(n)
    retrieval_count = (n // GROUP_SIZE) * GROUP_SIZE
    groups = permutation[:retrieval_count].reshape(-1, GROUP_SIZE)
    indices = np.arange(n)
    gt_med = np.median(gt["jerk"])
    gt_p90 = np.quantile(gt["jerk"], 0.90)

    with threadpool_limits(limits=blas_threads, user_api="blas"):
        reference = _fid_reference(gt["motion_embedding"])
        retrieval = {key: _retrieval_values(text, data["motion_embedding"], groups) for key, data in samples.items()}
        points = {}
        for key, data in samples.items():
            point = _estimates(data, retrieval[key], indices, gt_med, gt_p90, reference)
            point["diversity"] = float(calculate_diversity_np(
                data["motion_embedding"], DIVERSITY_TIMES, rng=np.random.RandomState(PRIMARY_SEED),
            ))
            point["mmodality_lite"] = (
                float(data["mm_per_prompt"].mean()) if "mm_per_prompt" in data else None
            )
            point.update({field: data[field] for field in TIMING_KEYS})
            points[key] = point

        gt_point = _estimates(gt, _retrieval_values(text, gt["motion_embedding"], groups),
                              indices, gt_med, gt_p90, reference)
        gx = gt["motion_embedding"]
        gt_point["diversity"] = float(calculate_diversity_np(
            gx, DIVERSITY_TIMES, rng=np.random.RandomState(PRIMARY_SEED),
        ))

        if include_a0:
            half = n // 2
            a0 = {name: None for name in (*ESTIMATE_KEYS, *TIMING_KEYS, "diversity")}
            a0["fid"] = _fid_against(
                gx[permutation[:half]], _fid_reference(gx[permutation[half:]])
            )
            a0["half_sample_counts"] = [half, n - half]
            points["A0", PRIMARY_SEED] = a0

        best_probe, plan, missing = _comparison_plan(points)
        comparisons = _confidence_intervals(
            plan, points, samples, retrieval, gt, bootstrap_seed, deadline_monotonic,
        )

    return {
        "sample_count": n,
        "retrieval_count": retrieval_count,
        "mm_prompt_count": MM_PROMPTS,
        "mm_repeats_per_prompt": MM_REPEATS,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_ci": "paired original-ID percentile 5% to 95%",
        "blas_threads": blas_threads,
        "ground_truth": gt_point,
        "best_primary_fid_probe": best_probe,
        "rows": [{"config_id": name, "seed": seed, **row} for (name, seed), row in points.items()],
        "comparisons": comparisons,
        "unavailable_comparisons": [
            {"lhs": lhs[0], "rhs": rhs[0], "seed": lhs[1]} for lhs, rhs in missing
        ],
    }
