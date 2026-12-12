"""X5 D. CPU-only, paired descriptive analysis of frozen S4 and E-99 caches."""
import os
import time

START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

RUNTIME = Path(__file__).resolve().parents[1]
REPO = RUNTIME.parent / "mofeng-latent"
BOOT = 1000
SEED = 1234
GROUPS = {"matched": "速度变化在 ±2% 内", "slow": "S4 慢速层", "medium": "S4 中速层", "fast": "S4 快速层"}
PIN = {
    "val": ("x4-20261213/val/B", (1234,), 1400,
            "6e70c5de837908b508df7a0dbdda2cc3dae3d7cc022eb54eb0bfc17778a0ae01",
            "f235bf5a807d6fd720cfbfec93abd6a43e31ad776d73633f344807476127b3d0"),
    "test": ("x1-confirm-20261211", (1234, 4321, 2026), 4198,
             "49a853013349560b58073e58e8555935ddd7b6c510ee24716fc7fa85264080dd",
             "b3e185374480e7c8604c4f41f98addcd5a50955ef00a79d8a83ce52ccdd197ca"),
}
GATE_HASH = "1c7a7b44c3270a9ffe0af775fb1dc55befe51efb1989e6fba76aedb5f5429457"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_clock():
    if time.perf_counter() - START >= 2700:
        raise TimeoutError("X5 D internal 45-minute allocation exceeded")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def verify(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(digest(data) == expected, f"Wrong document {path}")
    return data


def motion_metrics(x):
    """Batch of equally long valid motions. Feet and ground follow D1/X4."""
    foot = x[:, :, [7, 8, 10, 11], :]
    height = foot[:, :, :, 1]
    on_ground = (height - height.min(axis=(1, 2), keepdims=True)) < .05
    both = on_ground[:, :-1] & on_ground[:, 1:]
    horizontal = np.linalg.norm(np.diff(foot[:, :, :, [0, 2]], axis=1), axis=-1)
    return {
        "count": both.sum((1, 2)),
        "pooled": np.where(both, horizontal * 20, 0.).sum((1, 2)),
        "skate_ratio": ((horizontal > .025) & both).any(axis=2).mean(axis=1),
        "jerk": np.linalg.norm(np.diff(x, n=3, axis=1), axis=-1).mean(axis=(1, 2)) * 20**3,
        "mean_speed": np.linalg.norm(np.diff(x, axis=1) * 20, axis=-1).mean(axis=(1, 2)),
    }


def read_arm(cache, path, n, reference, published):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(data)
    require(path.stat().st_size == cache["bytes"] and h.hexdigest() == cache["sha256"],
            f"Modified input {path}")
    with np.load(path, allow_pickle=False) as z:
        ids, lengths, text = z["ids"], z["lengths"], z["text_embedding"]
        require(len(ids) == n and ids.tolist() == sorted(set(ids.tolist())), "Unexpected IDs")
        require(lengths.shape == (n,) and (lengths % 4 == 0).all() and
                ((lengths >= 40) & (lengths < 200)).all(), "Invalid valid-frame counts")
        require(text.shape[0] == n and np.isfinite(text).all(), "Invalid caption embeddings")
        if reference is None:
            reference = ids, lengths, text
        for item, original in zip((ids, lengths, text), reference):
            np.testing.assert_array_equal(item, original, err_msg="Pair mismatch")
        joints = z["joints"]
        require(joints.shape == (n, lengths.max(), 22, 3), "Invalid joint array")
        row = {key: z[key] for key in ("mean_speed", "jerk", "skate_ratio")}
        for name, values in row.items():
            require(values.shape == (n,) and np.isfinite(values).all(), f"Invalid cache {name}")
            agg = np.median(values) if name == "jerk" else values.mean()
            np.testing.assert_allclose(agg, published["jerk_med" if name == "jerk" else name],
                                       atol=1e-12, rtol=0)
    require((row["mean_speed"] > 0).all(), "Cannot divide by a zero speed")
    counts = np.zeros(n, dtype=np.int64)
    pooled = np.zeros(n, dtype=np.float64)
    errors = {key: 0. for key in row}
    for length in np.unique(lengths):
        all_ids = np.flatnonzero(lengths == length)
        for start in range(0, len(all_ids), 32):
            check_clock()
            ix = all_ids[start:start + 32]
            x = joints[ix, :length].astype(np.float64)
            require(np.isfinite(x).all(), "Invalid positions")
            metrics = motion_metrics(x)
            for key, data in row.items():
                diff = np.abs(metrics[key] - data[ix])
                errors[key] = max(errors[key], float(diff.max()))
                require(diff.max() < 1e-10, f"Cache check failed for {key} at {path}")
            counts[ix], pooled[ix] = metrics["count"], metrics["pooled"]
    row["count"], row["pooled"] = counts, pooled
    return row, reference, errors


def read_split(split):
    source, seeds, n, gen_hash, stat_hash = PIN[split]
    folder = REPO / "experiments" / source
    source_docs = {"generation.json": gen_hash, "result.json": stat_hash}
    gen, stats = (json.loads(verify(folder / name, sha)) for name, sha in source_docs.items())
    require(gen["status"] == "complete" and gen["sample_count"] == n and gen["split"] == split,
            f"Wrong input manifest {source}")
    rows, files, reference = {}, [], None
    for seed in seeds:
        rows[seed] = {}
        for arm in ("S4", "E-99"):
            name = "S4-E-99" if split == "val" and arm == "E-99" else arm
            [run] = [r for r in gen["runs"] if r["id"] == name and r["seed"] == seed]
            require(run["samples"] == n, "Wrong sample count")
            if split == "val":
                values = {k: v["point"] for k, v in stats["rows"][name].items()}
                filename = f"{name}.npz"
            else:
                [values] = [v for v in stats["statistics"]["rows"]
                            if v["config_id"] == name and v["seed"] == seed]
                filename = f"{name}-{seed}.npz"
            cache = run["cache"]
            path = RUNTIME / source / filename
            require(cache["path"].replace("\\", "/").endswith(f"/{source}/{filename}"), "Cache name")
            rows[seed][arm], reference, errors = read_arm(cache, path, n, reference, values)
            files.append(dict(arm=arm, seed=seed, path=path.relative_to(RUNTIME).as_posix(),
                              bytes=cache["bytes"], sha256=cache["sha256"],
                              max_abs_error_recomputed_from_joints=errors))
            print(split, seed, arm, "hash, records and per-ID checks passed", flush=True)
    return reference[0], rows, dict(directory=source, documents_sha256_lf=source_docs, caches=files)


def cluster_draws(ids):
    groups = {}
    for i, raw in enumerate(ids):
        groups.setdefault(raw.removeprefix("M"), []).append(i)
    require(all(ids[ix].tolist() == [base, "M" + base] for base, ix in groups.items()),
            "Expected one original and one mirror per cluster")
    members = np.array(list(groups.values()), dtype=np.int32)
    draws = np.random.RandomState(SEED).randint(len(members), size=(BOOT, len(members)))
    return members[draws].reshape(BOOT, len(ids))


def stratify(s4_speed, corrected_speed):
    low, high = np.quantile(s4_speed, [1/3, 2/3])
    return dict(matched=np.abs(corrected_speed - s4_speed) <= .02 * s4_speed,
                slow=s4_speed <= low, medium=(s4_speed > low) & (s4_speed <= high),
                fast=s4_speed > high), (float(low), float(high))


def metrics(a, b, index):
    def arm(x):
        hits = int(x["count"][index].sum())
        require(hits > 0, "No qualifying contact transitions")
        return dict(jerk_median=float(np.median(x["jerk"][index])),
                    skate_ratio=float(x["skate_ratio"][index].mean()),
                    contact_speed=float(x["pooled"][index].sum() / hits),
                    contact_transitions=hits)
    left, right = arm(a), arm(b)
    require(left["jerk_median"] > 0, "Undefined jerk ratio")
    return {"S4": left, "E-99": right}, {
        "fraction": len(index) / len(a["jerk"]),
        "jerk_median_ratio": right["jerk_median"] / left["jerk_median"],
        "delta_skate_ratio": right["skate_ratio"] - left["skate_ratio"],
        "delta_contact_speed_m_s": right["contact_speed"] - left["contact_speed"]}


def self_check():
    x = np.zeros((2, 20, 22, 3))
    x[1, :, :, 0] = .04 * np.arange(20)[:, None]
    x[1, 10:, :, 1] = .1
    y = motion_metrics(x)
    np.testing.assert_array_equal(y["count"], [76, 36])
    np.testing.assert_allclose(y["pooled"], [0., 36 * .8])
    np.testing.assert_allclose(y["skate_ratio"], [0., 9/19])
    baseline = np.array([100., 100., 101., 102., 103.])
    masks, _ = stratify(baseline, np.array([98., 102., 99., 104.1, 100.]))
    require(masks["matched"].tolist() == [True, True, True, False, False], "Boundary inclusion")
    z = dict(jerk=np.array([1., 3., 5.]), skate_ratio=np.array([0., .25, .5]),
             count=np.array([0, 1, 3]), pooled=np.array([0., .1, .9]))
    w = dict(z, jerk=np.array([2., 4., 4.]), skate_ratio=np.array([0., .1, .2]),
             count=np.array([2, 0, 3]), pooled=np.array([.3, 0., .2]))
    _, diff = metrics(z, w, np.arange(3))
    np.testing.assert_allclose(list(diff.values()), [1., 4/3, -.15, -.15])



def evaluate(split):
    ids, rows, manifest = read_split(split)
    draws = cluster_draws(ids)
    n = len(ids)
    ci_name, percentiles = ("ci90", [.05, .95]) if split == "val" else ("ci95", [.025, .975])

    def estimates(values):
        require(values.shape == (BOOT+1,) and np.isfinite(values).all(), "Invalid draws")
        return {"point": float(values[0]), ci_name: np.quantile(values[1:], percentiles).tolist()}

    per_seed, contrasts = [], {group: {} for group in GROUPS}
    for seed, arms in rows.items():
        a, b = arms["S4"], arms["E-99"]
        groups, per_draw = {}, {group: {} for group in GROUPS}
        for iteration in range(BOOT+1):
            if iteration % 50 == 0:
                check_clock()
            indices = np.arange(n) if iteration == 0 else draws[iteration-1]
            masks, bounds = stratify(a["mean_speed"][indices], b["mean_speed"][indices])
            if iteration == 0:
                cuts = bounds
            for group, mask in masks.items():
                selected = indices[mask]
                measured, delta = metrics(a, b, selected)
                if iteration == 0:
                    groups[group] = dict(n=len(selected), represented_clusters=len(
                        {name.removeprefix("M") for name in ids[selected]}),
                        selected_ids_sha256=digest("\n".join(ids[selected]).encode()),
                        observed=measured)
                for name, value in delta.items():
                    per_draw[group].setdefault(name, []).append(value)
        for group in GROUPS:
            groups[group]["paired"] = {}
            for name, values in per_draw[group].items():
                v = np.array(values)
                groups[group]["paired"][name] = estimates(v)
                contrasts[group].setdefault(name, []).append(v)
        require(sum(groups[g]["n"] for g in ("slow", "medium", "fast")) == n, "Bad strata")
        per_seed.append(dict(generation_seed=seed, speed_cutoffs_m_s=cuts, groups=groups))
    paired = {g: {name: estimates(np.mean(data, axis=0)) for name, data in rows.items()}
              for g, rows in contrasts.items()}
    print(split, "completed", json.dumps(paired["matched"]), flush=True)
    return dict(split=split, records=n, base_action_clusters=n//2, seeds=list(rows),
                input_manifest=manifest, bootstrap_index_sha256_int32_le=digest(draws.astype("<i4").tobytes()),
                per_generation_seed=per_seed, paired_seed_mean=paired)


def report(results):
    lines = ["# X5 D　平均速度几乎不变的动作对", "",
             "同一条记录、同一生成种子，比较四步学生 S4 与教师收尾 E-99。"
             "仅用 [X4 B 验证集](../../x4-20261213/val/B/summary.md) 和 "
             "[X1 测试集](../../x1-confirm-20261211/summary.md) 的已存缓存。没有新生成或新后处理。", "",
             "按速度变化筛选的子集与下面三个速度层互有重叠。各速度层均从该种子的完整样本独立划分。"
             "中位数比为 E-99 / S4，差值为 E-99 − S4。括号为成簇配对重采样区间。", ""]
    for split in ("val", "test"):
        r = results[split]
        conf, label = (90, "验证集") if split == "val" else (95, "测试集")

        def fmt(metric, scale=1, digits=4, signed=False):
            point = metric["point"]
            low, high = metric[f"ci{conf}"]
            spec = ("+" if signed else "") + f".{digits}f"
            return f"{point*scale:{spec}} [{low*scale:{spec}}, {high*scale:{spec}}]"

        lines.extend([f"## {label}　{r['records']:,} 条记录，{r['base_action_clusters']:,} 个簇，{conf}% 区间", "",
                      "| 条件 | 各种子入选数 | 占比 (%) | jerk 中位数比 | 滑脚率差 (百分点) | 接触水平速度差 (m/s) |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for g, title in GROUPS.items():
            m = r["paired_seed_mean"][g]
            counts = " / ".join(str(z["groups"][g]["n"]) for z in r["per_generation_seed"])
            lines.append(f"| {title} | {counts} | {fmt(m['fraction'], 100, 2)} | "
                         f"{fmt(m['jerk_median_ratio'])} | {fmt(m['delta_skate_ratio'], 100, 3, True)} | "
                         f"{fmt(m['delta_contact_speed_m_s'], signed=True)} |")
        lines.extend(["", "| 生成种子（同上顺序） | S4 速度下分界 (m/s) | S4 速度上分界 (m/s) | "
                      "匹配子集 jerk 中位数 (m/s³)，S4 → E-99 | 匹配子集接触转移数，S4 → E-99 |",
                      "| ---: | ---: | ---: | ---: | ---: |"])
        for z in r["per_generation_seed"]:
            obs = z["groups"]["matched"]["observed"]
            a, b = obs["S4"], obs["E-99"]
            low, high = z["speed_cutoffs_m_s"]
            lines.append(f"| {z['generation_seed']} | {low:.5f} | {high:.5f} | "
                         f"{a['jerk_median']:.3f} → {b['jerk_median']:.3f} | "
                         f"{a['contact_transitions']:,} → {b['contact_transitions']:,} |")
        lines.append("")
    lines.extend(["## 解释边界与复算", "",
                  "- **只作描述。** ±2% 子集用收尾后的速度筛选，有选择偏差。"
                  "结果不能证明变化独立于减速。速度按全体关节和有效帧平均，局部足部或其他部位速度仍可改变。"
                  "jerk 下降也不保证更接近真值或更自然。",
                  "- 每个生成种子先按逐样本平均速度保留 |速度变化| ≤ 0.02 × S4 速度的配对。"
                  "另按 S4 生成动作自身速度的 1/3、2/3 线性分位数划层，分界值归入较慢层。",
                  "- jerk 是逐样本 22 关节三阶差分模在关节和帧的均值，帧率 20 Hz。"
                  "比值用两组中位数相除。滑脚率沿用 D1 的逐样本定义后等权平均。"
                  "接触速度沿用 X4 E，地面取每个序列脚关节 7、8、10、11 的最低点。"
                  "同一脚关节在相邻两帧均低于地面上方 0.05 m 时，水平位移乘以 20 计入。"
                  "每个配置在选中的动作内汇总所有这类转移，包括零位移，再计算均值。"
                  "两配置各自判断接触，接触转移数可以不同。",
                  "- 按原动作及镜像成簇，有放回抽样 1,000 次，每次两配置和所有生成种子共用一组抽样索引。"
                  "每次抽样重新筛选、求分位界和统计量。先在每个种子内算比值和差值，再对种子等权平均。"
                  "区间用平均后的百分位数，未计入训练变异。",
                  "- [配置及命令](config.json) · [完整分种子点值、区间、缓存哈希和逐样本自检](result.json)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNTIME / "x5-20261213" / "D")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "Use an empty output directory")
    gate = "pilots/x5-controls/GATE.md"
    verify(REPO / gate, GATE_HASH)
    config = dict(block="D", gate=gate, gate_commit="1c57cfdcbea6f5c462c4f1193f7c43d6f2aee637",
                  gate_sha256_lf=GATE_HASH, split=["val", "test"], accelerator="none",
                  command=[sys.executable, *sys.orig_argv[1:]], cwd=os.getcwd(),
                  started=datetime.now().astimezone().isoformat(), python=platform.python_version(),
                  numpy=np.__version__, source_sha256_lf=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                  new_generation=False, new_postprocessing=False, training=False,
                  matched="abs(mean_speed_E99 - mean_speed_S4) <= .02 * mean_speed_S4",
                  strata="Per generation seed, full sample S4 mean speed, linear thirds, ties lower.",
                  jerk="median(jerk_E99) / median(jerk_S4) within each group and generation seed.",
                  delta="E99 minus S4. skate_ratio is a fraction, contact speed in m/s.",
                  contact="X4 E. Pool same-foot adjacent contacts separately in each arm within seed and group.",
                  bootstrap=dict(seed=SEED, replicates=BOOT, generator="numpy.random.RandomState",
                                 unit="original action + M mirror", recompute_tertiles=True,
                                 same_draws_all_seeds=True, seed_aggregation="equal after ratio / difference",
                                 percentiles={"val": [5, 95], "test": [2.5, 97.5]}),
                  wall_limit_seconds=2700)
    put(args.out / "config.json", config)
    self_check()
    outputs = {split: evaluate(split) for split in PIN}
    (args.out / "summary.md").write_text(report(outputs), encoding="utf8", newline="\n")
    check_clock()
    result = dict(block="D", status="complete", scope="descriptive only, outcome-dependent selection",
                  checks=dict(synthetic=True, paired_ids_lengths_text=True, checksummed_npz=8,
                              agreement_with_published_summary=True, verified_per_id_against_joints=True),
                  **outputs, end=datetime.now().astimezone().isoformat(), seconds=time.perf_counter()-START)
    put(args.out / "result.json", result)
    print(f"D completed in {result['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
