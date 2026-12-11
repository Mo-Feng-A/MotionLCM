"""X1 high-frequency diagnostics and paired base-action intervals."""

from collections.abc import Mapping
from pathlib import Path
import time

import numpy as np
from scipy.signal import detrend
from threadpoolctl import threadpool_limits

from g0a_stats import (
    DIVERSITY_TIMES,
    FPS,
    GROUP_SIZE,
    MM_PROMPTS,
    MM_REPEATS,
    MOTION_KEYS,
    PRIMARY_SEED,
    TIMING_KEYS,
    _entrypoint_data,
    _estimates,
    _fid_reference,
    _retrieval_values,
    _safe_ratio,
    mm_prompt_indices,
)
from mld.models.metrics.utils import calculate_diversity_np


X1_BOOTSTRAP_REPLICATES = 1000
FIRST_CONFIG = "B-4-w7.5"
COMPARISON_KEYS = ("fid", "r3", "jerk_gap", "skate_ratio", "mean_speed", "contact_cover",
                   "mmodality_lite", "hf_ratio")


def hf_ratio(joints, lengths):
    """Mean coordinate-wise fraction of detrended velocity power at 5 Hz or above."""
    joints = np.asarray(joints, dtype=np.float64)
    lengths = np.asarray(lengths)
    if joints.ndim != 4 or joints.shape[-2:] != (22, 3):
        raise ValueError("joints must have shape (batch, frames, 22, 3)")
    if lengths.shape != (len(joints),) or not np.issubdtype(lengths.dtype, np.integer):
        raise ValueError("lengths must be one integer per sample")
    if np.any((lengths < 4) | (lengths > joints.shape[1])):
        raise ValueError("each sequence needs at least four available frames")

    output = np.empty(len(joints))
    for row, length in enumerate(lengths):
        velocity = FPS * np.diff(joints[row, :length], axis=0)
        if not np.isfinite(velocity).all():
            raise ValueError(f"non-finite joint velocity in sample {row}")
        count = len(velocity)
        centered = detrend(velocity, axis=0, type="linear")
        # Eliminate a floating-point residual of a truly constant/linear velocity.
        tolerance = 32 * np.finfo(np.float64).eps * np.abs(velocity).max(axis=0)
        stationary = np.abs(centered).max(axis=0) <= tolerance
        tapered = centered * np.hanning(count)[:, None, None]
        power = np.abs(np.fft.rfft(tapered, axis=0)) ** 2
        # Reflect the two-sided power in the one-sided FFT, leaving DC/Nyquist alone.
        power[1:(len(power) - (count % 2 == 0))] *= 2
        frequencies = np.fft.rfftfreq(count, 1 / FPS)
        total = power.sum(axis=0)
        share = np.zeros_like(total)
        np.divide(power[frequencies >= 5].sum(axis=0), total, out=share,
                  where=(total > 0) & ~stationary)
        output[row] = share.mean()
    return output


def hf_self_check(joints, lengths, noise):
    """Apply the registered 2, 5 and 10 mm noise scales to the same GT rows."""
    joints = np.asarray(joints, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if joints.shape != noise.shape or not np.isfinite(noise).all():
        raise ValueError("standard normal noise must match the GT joints")
    medians = {str(mm): float(np.median(hf_ratio(joints + noise * (mm / 1000), lengths)))
               for mm in (2, 5, 10)}
    if not medians["2"] < medians["5"] < medians["10"]:
        raise AssertionError(f"Ground-truth hf_ratio is not monotonic under added noise: {medians}")
    return {"passed": True, "sample_count": len(joints), "median_hf_ratio": medians}


def _cache_fields(source):
    if isinstance(source, Mapping):
        return source
    with np.load(Path(source), allow_pickle=False) as cache:
        names = ("ids", "text_embedding", "motion_embedding", *MOTION_KEYS, "latent_norm",
                 *TIMING_KEYS, "mm_ids", "mm_embedding", "hf_ratio")
        return {key: cache[key] for key in names if key in cache.files}


def _clusters(ids):
    groups = {}
    for i, action_id in enumerate(ids):
        base = action_id.removeprefix("M")
        groups.setdefault(base, []).append(i)
    if any({ids[i] for i in indices} != {base, "M" + base}
           for base, indices in groups.items()):
        raise ValueError("X1 expects one original and one M-prefixed ID per base-action cluster")
    return np.asarray(list(groups.values()), dtype=np.int64)


def _row_cache(source, *, ids, text, expected_mm):
    raw = _cache_fields(source)
    if not np.array_equal(ids, raw["ids"]):
        raise ValueError("cache IDs do not match sorted original IDs")
    if not np.allclose(text, raw["text_embedding"], atol=1e-6):
        raise ValueError("cache text embeddings do not match the frozen captions")
    if expected_mm and not np.array_equal(ids[mm_prompt_indices(len(ids))], raw["mm_ids"]):
        raise ValueError("cache prompt IDs do not match frozen X1 prompt IDs")
    data = _entrypoint_data(raw, ids=ids, width=text.shape[1], expects_mm=expected_mm)
    if "hf_ratio" in raw:
        values = np.asarray(raw["hf_ratio"], dtype=np.float64)
        if values.shape != (len(ids),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("hf_ratio must be one finite power fraction per ID")
        data["hf_ratio"] = values
    return data


def _estimate(data, retrieval, ids, prompts, gt_med, gt_p90, reference):
    result = _estimates(data, retrieval, ids, gt_med, gt_p90, reference)
    result["mmodality_lite"] = (float(data["mm_per_prompt"][prompts].mean())
                                  if "mm_per_prompt" in data else None)
    result["hf_ratio"] = (float(np.median(data["hf_ratio"][ids])) if "hf_ratio" in data else None)
    return result


def _difference(left, right):
    delta = {name: left[name] - right[name] for name in COMPARISON_KEYS
             if left[name] is not None and right[name] is not None}
    for name in ("mean_speed", "contact_cover"):
        if name in delta:
            relative = _safe_ratio(delta[name], right[name])
            if relative is not None:
                delta[f"{name}_relative_change"] = relative
    return delta


def _bootstrap(samples, retrieval, comparisons, points, gt, clusters, mm_clusters, deadline):
    rng = np.random.RandomState(PRIMARY_SEED)
    runs = X1_BOOTSTRAP_REPLICATES
    ids = clusters[rng.randint(len(clusters), size=(runs, len(clusters)))].reshape(runs, -1)
    mm = mm_clusters[rng.randint(len(mm_clusters), size=(runs, len(mm_clusters)))].reshape(runs, -1)
    active = dict.fromkeys(key for pair in comparisons for key in pair)
    deltas = {pair: _difference(points[pair[0]], points[pair[1]]) for pair in comparisons}
    draws = {pair: {name: [] for name in values} for pair, values in deltas.items()}
    for indices, prompts in zip(ids, mm):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("X1 cached statistics reached the deadline")
        reference = _fid_reference(gt["motion_embedding"][indices])
        gt_med = np.median(gt["jerk"][indices])
        gt_p90 = np.quantile(gt["jerk"][indices], 0.90)
        estimates = {key: _estimate(samples[key], retrieval[key], indices, prompts,
                                    gt_med, gt_p90, reference) for key in active}
        for pair, values in draws.items():
            diff = _difference(estimates[pair[0]], estimates[pair[1]])
            for name, values_for_metric in values.items():
                if name in diff:
                    values_for_metric.append(diff[name])
    return [{"lhs": lhs[0], "lhs_seed": lhs[1], "rhs": rhs[0], "rhs_seed": rhs[1],
             "seed": lhs[1], "delta": deltas[lhs, rhs],
             "ci90": {key: (np.quantile(values, [0.05, 0.95]).tolist() if len(values) == runs else None)
                      for key, values in draws[lhs, rhs].items()},
             "valid_bootstrap_replicates": {key: len(values) for key, values in draws[lhs, rhs].items()}}
            for lhs, rhs in comparisons]


def summarize_x1(ids, gt_npz, configs, comparisons, *, deadline_monotonic=None, blas_threads=2):
    """Summarize fixed X1 caches and requested pair contrasts without changing GATE criteria.

    `configs` maps `(name, seed)` to a cache path or mapping. `comparisons` contains
    ordered pairs of those keys. A cache includes MM data only for a planned run.
    """
    ids = np.asarray(ids, dtype=str)
    if ids.ndim != 1 or len(ids) <= DIVERSITY_TIMES or ids.tolist() != sorted(set(ids)):
        raise ValueError("X1 requires sorted, unique validation IDs")
    clusters = _clusters(ids)
    mm_clusters = _clusters(ids[mm_prompt_indices(len(ids))])

    gt_raw = _cache_fields(gt_npz)
    text = np.asarray(gt_raw["text_embedding"], dtype=np.float64)
    if text.ndim != 2 or len(text) != len(ids) or not np.isfinite(text).all():
        raise ValueError("invalid shared text embedding matrix")
    gt_key = ("GT", None)
    samples = {gt_key: _row_cache(gt_raw, ids=ids, text=text, expected_mm=False)}
    for key, source in configs.items():
        raw = _cache_fields(source)
        samples[key] = _row_cache(raw, ids=ids, text=text, expected_mm="mm_embedding" in raw)
    gt = samples[gt_key]

    n = len(ids)
    permutation = np.random.RandomState(PRIMARY_SEED).permutation(n)
    count = (n // GROUP_SIZE) * GROUP_SIZE
    groups = permutation[:count].reshape(-1, GROUP_SIZE)
    gt_med = np.median(gt["jerk"])
    gt_p90 = np.quantile(gt["jerk"], 0.90)
    all_ids = np.arange(n)
    all_mm = np.arange(MM_PROMPTS)

    with threadpool_limits(limits=blas_threads, user_api="blas"):
        reference = _fid_reference(gt["motion_embedding"])
        retrieval = {key: _retrieval_values(text, data["motion_embedding"], groups)
                     for key, data in samples.items()}
        points = {}
        for key, data in samples.items():
            point = _estimate(data, retrieval[key], all_ids, all_mm, gt_med, gt_p90, reference)
            point["diversity"] = float(calculate_diversity_np(
                data["motion_embedding"], DIVERSITY_TIMES, rng=np.random.RandomState(PRIMARY_SEED),
            ))
            point.update({name: data[name] for name in TIMING_KEYS})
            points[key] = point
        intervals = _bootstrap(samples, retrieval, comparisons, points, gt, clusters, mm_clusters,
                               deadline_monotonic)
    return {
        "sample_count": n, "retrieval_count": count, "cluster_count": len(clusters),
        "mm_cluster_count": len(mm_clusters), "mm_prompt_count": MM_PROMPTS,
        "mm_repeats_per_prompt": MM_REPEATS, "bootstrap_seed": PRIMARY_SEED,
        "bootstrap_replicates": X1_BOOTSTRAP_REPLICATES,
        "bootstrap_ci": "paired base-action cluster percentile 5% to 95%",
        "hf_ratio_definition": "one-sided power of Hann-windowed, linearly detrended 20Hz velocity; >=5Hz; average coordinate fractions (zero for detrended constant channels)",
        "rows": [{"config_id": name, "seed": seed, **row} for (name, seed), row in points.items()],
        "comparisons": intervals,
        "unavailable_hf_ratio": [{"config_id": name, "seed": seed, "reason": "cache lacks per-ID hf_ratio"}
                                 for (name, seed), point in points.items() if point["hf_ratio"] is None],
    }


def summarize_first(ids, gt_npz, candidate_npz, s4_npz, t50_npz, *,
                    deadline_monotonic=None, blas_threads=2):
    """Compare the first X1 run with S4 and T50, and apply the K1 timing trigger."""
    candidate_key, s4_key, t50_key = [(name, PRIMARY_SEED) for name in (FIRST_CONFIG, "S4", "T50")]
    data = summarize_x1(
        ids, gt_npz, {candidate_key: candidate_npz, s4_key: s4_npz, t50_key: t50_npz},
        ((candidate_key, s4_key), (candidate_key, t50_key)),
        deadline_monotonic=deadline_monotonic, blas_threads=blas_threads,
    )
    row = next(row for row in data["rows"] if row["config_id"] == FIRST_CONFIG)
    if row["hf_ratio"] is None or row["mmodality_lite"] is None:
        raise ValueError("X1 first-run cache must contain HF and MM Lite observations")
    observed = {name: row[name] for name in ("jerk_gap", "skate_ratio", "r3")}
    conditions = {"jerk_gap": observed["jerk_gap"] <= 0.30,
                  "skate_ratio": observed["skate_ratio"] <= 0.110,
                  "r3": observed["r3"] >= 0.821}
    data["k1"] = {"observed": observed, "thresholds": {"jerk_gap_max": 0.30,
                  "skate_ratio_max": 0.110, "r3_min": 0.821}, "met": conditions,
                  "timing_authorized": not all(conditions.values())}
    return data
