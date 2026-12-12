"""Compute the frozen X3 post-hoc frequency diagnostic from published test caches."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npy
from scipy.signal import detrend
from threadpoolctl import threadpool_limits


GATE = "cfaf37b3509d67dfaea89cf9aee6d813d28b4eaf"
SOURCES = {
    "V2/MLD++": ("424f394ebffab68cfdc6c7e5525ed5c0f8967e08",
                 "experiments/x1-confirm-20261211/generation.json"),
    "v1/MLD": ("e0eea03f75d926b44b099027d92498e93d0d3b83",
               "experiments/x2-v1-20261212/confirm/generation.json"),
}
SEEDS = (1234, 4321, 2026)
CASES = ("GT", "A1", "S4", "E-99", "Es-99", "T50")
SAMPLE_COUNT = 4198
FPS = 20
CHUNK_ROWS = 32
BOOTSTRAP_SEED = 1234
REPLICATES = 1000
BANDS = ("power_0_2_hz", "power_2_5_hz", "power_5_10_hz")
METRICS = ("hf_ratio", "hf_ratio_over_gt", "jerk_log_ratio", *BANDS)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_runs(repo, pair):
    commit, relative = SOURCES[pair]
    source = repo / relative
    manifest = json.loads(source.read_text(encoding="utf-8"))
    published = subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{relative}"])
    if manifest != json.loads(published):
        raise ValueError(f"{pair} manifest differs from published commit {commit}.")
    if (manifest["status"] != "complete" or manifest["split"] != "test"
            or manifest["sample_count"] != SAMPLE_COUNT or manifest["seeds"] != list(SEEDS)
            or manifest["base_action_clusters"] != SAMPLE_COUNT // 2):
        raise ValueError(f"{pair} lacks the complete frozen three-seed test manifest.")
    selected = [row for row in manifest["runs"] if row["id"] in CASES]
    rows = {(row["id"], row["seed"]): row for row in selected}
    expected = {(case, seed) for case in CASES for seed in SEEDS}
    if len(selected) != len(expected) or set(rows) != expected:
        raise ValueError(f"{pair} has an incomplete or duplicate B cache matrix.")
    return rows, {"delivery_commit": commit, "manifest": str(source), "manifest_sha256": sha256_file(source),
                  "generation_code_commit": manifest.get("implementation_commit", manifest.get("code_commit"))}


def joint_chunks(path, lengths):
    """Stream the C-order joints.npy member without expanding the whole cache."""
    with ZipFile(path) as archive, archive.open("joints.npy") as stream:
        version = npy.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = npy.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = npy.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unexpected NPY version in {path}: {version}.")
        if (len(shape) != 4 or shape[0] != len(lengths) or shape[2:] != (22, 3)
                or fortran or not np.issubdtype(dtype, np.floating)
                or np.any((lengths < 4) | (lengths > shape[1]))):
            raise ValueError(f"Unexpected joints shape, dtype, or lengths in {path}.")

        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        for first in range(0, len(lengths), CHUNK_ROWS):
            last = min(first + CHUNK_ROWS, len(lengths))
            raw = stream.read((last - first) * row_bytes)
            if len(raw) != (last - first) * row_bytes:
                raise ValueError(f"Truncated joints data in {path}.")
            chunk = np.frombuffer(raw, dtype=dtype).reshape((last - first, *shape[1:]))
            yield first, last, chunk
        if stream.read(1):
            raise ValueError(f"Unexpected extra bytes after the joint data in {path}.")


def spectral_fractions(joints, lengths):
    """Extend the exact X1 HF transform with two additional frequency masks."""
    joints = np.asarray(joints, dtype=np.float64)
    output = np.empty((len(joints), len(BANDS)))
    for row, length in enumerate(lengths):
        velocity = FPS * np.diff(joints[row, :length], axis=0)
        if not np.isfinite(velocity).all():
            raise ValueError("Non-finite velocity on valid joint frames.")
        count = len(velocity)
        centered = detrend(velocity, axis=0, type="linear")
        tolerance = 32 * np.finfo(np.float64).eps * np.abs(velocity).max(axis=0)
        stationary = np.abs(centered).max(axis=0) <= tolerance
        tapered = centered * np.hanning(count)[:, None, None]
        power = np.abs(np.fft.rfft(tapered, axis=0)) ** 2
        power[1:(len(power) - (count % 2 == 0))] *= 2
        frequencies = np.fft.rfftfreq(count, 1 / FPS)
        total = power.sum(axis=0)
        masks = (frequencies < 2, (frequencies >= 2) & (frequencies < 5), frequencies >= 5)
        for column, mask in enumerate(masks):
            share = np.zeros_like(total)
            np.divide(power[mask].sum(axis=0), total, out=share, where=(total > 0) & ~stationary)
            output[row, column] = share.mean()
    return output


def analyze_cache(run, alignment):
    entry = run["cache"]
    path = Path(entry["path"])
    if (run["samples"] != SAMPLE_COUNT or path.stat().st_size != entry["bytes"]
            or sha256_file(path) != entry["sha256"]):
        raise ValueError(f"Mismatch in frozen cache count, size, or SHA-256: {path}.")
    with np.load(path, allow_pickle=False) as source:
        ids = source["ids"]
        lengths = source["lengths"]
        saved_hf = source["hf_ratio"]
        jerk = source["jerk"]
    if (ids.shape != (SAMPLE_COUNT,) or ids.dtype.kind != "U"
            or lengths.shape != ids.shape or not np.issubdtype(lengths.dtype, np.integer)
            or ids.tolist() != sorted(set(ids))):
        raise ValueError(f"Invalid fixed record IDs or lengths in {path}.")
    if alignment is not None and (not np.array_equal(ids, alignment[0])
                                  or not np.array_equal(lengths, alignment[1])):
        raise ValueError(f"Fixed record IDs or lengths differ between the caches: {path}.")
    if (saved_hf.shape != ids.shape or jerk.shape != ids.shape or not np.isfinite(saved_hf).all()
            or not np.isfinite(jerk).all() or np.any(jerk < 0)):
        raise ValueError(f"Invalid motion metrics in {path}.")
    bands = np.empty((SAMPLE_COUNT, len(BANDS)))
    for first, last, joints in joint_chunks(path, lengths):
        bands[first:last] = spectral_fractions(joints, lengths[first:last])
    parity = float(np.abs(saved_hf - bands[:, -1]).max())
    if parity > 1e-12:
        raise ValueError(f"Recomputed HF diverges from the X1 cache metric in {path}: {parity:.6g}.")
    return np.column_stack((bands, jerk)), (ids, lengths), {**entry, "hf_max_abs_error": parity}


def bootstrap_indices(ids):
    groups = {}
    for index, motion in enumerate(ids):
        groups.setdefault(motion.removeprefix("M"), []).append(index)
    if any(sorted(ids[indices].tolist()) != [base, "M" + base] for base, indices in groups.items()):
        raise ValueError("Expected the fixed original and mirror in each base-action cluster.")
    groups = np.asarray(list(groups.values()), dtype=np.int64)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.randint(len(groups), size=(REPLICATES, len(groups)))
    return groups[draws].reshape(REPLICATES, -1), len(groups)


def medians(values, draws):
    point = np.median(values, axis=0)
    intervals = np.empty((len(draws), values.shape[1]))
    for begin in range(0, len(draws), CHUNK_ROWS):
        end = min(begin + CHUNK_ROWS, len(draws))
        intervals[begin:end] = np.median(values[draws[begin:end]], axis=1)
    return point, intervals


def derived(arm, gt):
    if np.any(gt[..., 2:] <= 0) or np.any(arm[..., 3] <= 0):
        raise ValueError("Frozen HF or jerk ratios require positive reference medians.")
    a0, a1, a2, jerk = np.moveaxis(arm, -1, 0)
    return np.stack((a2, a2 / gt[..., 2], np.log(jerk / gt[..., 3]), a0, a1, a2), axis=-1)


def summarize(point, draws):
    bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    return {name: {"point": float(value), "ci95": bounds[:, col].tolist()}
            for col, (name, value) in enumerate(zip(METRICS, point))}


def compute(repo):
    provenance, results, alignment = {}, [], None
    for pair in SOURCES:
        runs, source = source_runs(repo, pair)
        provenance[pair] = {**source, "validated_caches": []}
        seed_statistics = {}
        for seed in SEEDS:
            gt_point = gt_draw = None
            for case in CASES:
                values, alignment, entry = analyze_cache(runs[case, seed], alignment)
                if not results and seed == SEEDS[0] and case == "GT":
                    draws, cluster_count = bootstrap_indices(alignment[0])
                provenance[pair]["validated_caches"].append({"id": case, "seed": seed, **entry})
                case_point, case_draw = medians(values, draws)
                if case == "GT":
                    gt_point, gt_draw = case_point, case_draw
                seed_statistics[case, seed] = derived(case_point, gt_point), derived(case_draw, gt_draw)
                print(f"{pair} {case}-{seed}: validated", flush=True)
        for case in CASES:
            points = [seed_statistics[case, seed][0] for seed in SEEDS]
            draw_values = [seed_statistics[case, seed][1] for seed in SEEDS]
            results.append({
                "pair": pair,
                "id": case,
                "per_seed": [{"seed": seed, **summarize(point, bootstrap)}
                             for seed, point, bootstrap in zip(SEEDS, points, draw_values)],
                **summarize(np.mean(points, axis=0), np.mean(draw_values, axis=0)),
            })
    return {
        "sample_count": SAMPLE_COUNT,
        "base_action_clusters": cluster_count,
        "generation_seeds": SEEDS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": REPLICATES,
        "confidence_interval": [0.025, 0.975],
        "power_definition": {
            "frame_rate_hz": FPS,
            "velocity": "20 Hz first difference on valid frames",
            "detrend": "linear per joint coordinate",
            "window": "Hann",
            "power": "One-sided rFFT squared magnitude, doubling interior bins only.",
            "bands_hz": ["[0, 2)", "[2, 5)", "[5, 10]"],
            "normalization": "Each coordinate's band power divided by its total power. Detrended stationary coordinates contribute zero. Fractions averaged across 22×3 coordinates, then median over motions.",
            "hf_ratio": "The [5, 10] Hz fraction, verified against each saved per-motion X1/X2 hf_ratio.",
        },
        "aggregation": "Within each shared cluster draw, per-seed medians are used to compute hf_ratio/GT and log(median jerk/median GT jerk). Seed-level estimates are then averaged; the original/mirror rows are resampled together. All arms and model pairs, including GT, use the same draws.",
        "scope": "Post-hoc description using existing test caches. No new inference or selection.",
        "provenance": provenance,
        "rows": results,
    }


def format_interval(estimate):
    lower, upper = estimate["ci95"]
    return f"{estimate['point']:.5f} [{lower:.5f}, {upper:.5f}]"


def report(result):
    lines = [
        "# X3 B 高频诊断",
        "",
        "本节是已有 test 缓存上的事后描述，使用 CPU 计算。覆盖 4,198 条原始及镜像记录、2,099 个基础动作簇和生成种子 1234、4321、2026。每个区间来自 1,000 次共享动作簇重采样。各配置先计算种子内估计，再平均三个种子。",
        "",
        "速度在有效帧上取一阶差分，按关节坐标线性去趋势，乘 Hann 窗并取单边 rFFT 功率。0–2 Hz 含 0，2–5 Hz 含 2，5–10 Hz 含 5 和 10。先求逐坐标频带占比，再平均坐标并对动作取中位数。去趋势后为常量的坐标贡献零，各频带中位数可不加总为 1。HF/GT 与带符号 jerk 对数均使用同种子的真值。表中括号给出 95% 区间。",
        "",
    ]
    for pair in SOURCES:
        lines.extend([
            f"## {pair}", "",
            "| 配置 | HF 占比 | HF/GT | 带符号的 log jerk 比 | 0–2 Hz | 2–5 Hz | 5–10 Hz |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in result["rows"]:
            if row["pair"] == pair:
                lines.append("| " + " | ".join([row["id"], *(format_interval(row[key]) for key in METRICS)]) + " |")
        lines.append("")
    lines.extend(["这些差异描述两对模型在既有样本中的频谱表现，因果机制尚未检验。", "",
                  "[逐种子统计、区间和缓存校验清单](result.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose a fresh diagnostics directory.")
    started = time.monotonic()
    common = {
        "gate_commit": GATE,
        "backend": "CPU",
        "command_argv": [sys.executable, "-u", "-m", "x3_diagnostics", *sys.argv[1:]],
        "working_directory": str(Path.cwd()),
        "implementation_file_sha256": sha256_file(Path(__file__).resolve()),
        "hf_reference_file_sha256": sha256_file(Path(__file__).with_name("x1_metrics.py").resolve()),
        "blas_threads": 1,
    }
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            result = {**common, "status": "complete", **compute(args.experiment_repo.resolve())}
        result["elapsed_seconds"] = time.monotonic() - started
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
        (output / "summary.md").write_text(report(result), encoding="utf-8")
    except Exception as error:
        failure = {**common, "status": "blocked", "error": str(error), "traceback": traceback.format_exc(),
                   "elapsed_seconds": time.monotonic() - started}
        (output / "failure.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
