"""Val-only X5 precondition for joint-space controls. CPU, no model generation."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import time
START = time.monotonic()

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from threadpoolctl import threadpool_limits
import torch

from g0a_stats import _fid_reference, _fid_against, _retrieval_values, motion_metrics
from mld.data.humanml.scripts.motion_process import recover_from_ric
from mld.models.architectures.t2m_motionenc import MovementConvEncoder, MotionEncoderBiGRUCo
from x1_metrics import _clusters
from x5_round_features import encode


X4 = Path("../x4-20261213/val/B")
OUTPUT = Path("../x5-20261213/roundtrip")
DATA = Path("datasets/humanml3d")
EVAL = Path("deps/t2m/t2m")
CHECKPOINT = EVAL / "text_mot_match/model/finest.tar"
META = EVAL / "Comp_v6_KLD01/meta"
GATE = "1c57cfdcbea6f5c462c4f1193f7c43d6f2aee637"
TOLERANCE = dict(fid=.01, r3=.005, jerk_gap=.005, skate_ratio=.005)
KEYS = tuple(TOLERANCE)
N = 1400
GROUP = 32
SEED = 1234
REPEATS = 1000
ENCODER_FILES = (CHECKPOINT, META/"mean.npy", META/"std.npy", DATA/"Mean.npy", DATA/"Std.npy")


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False, indent=2)
        f.write("\n")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def tick():
    elapsed = time.monotonic() - START
    if elapsed > 4200:
        raise TimeoutError("X5 roundtrip 70-minute sub-budget")
    return elapsed


def load(name, runs):
    path = X4 / f"{name}.npz"
    check(digest(path) == runs[name]["cache"]["sha256"], f"X4 cache mismatch {name}")
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in ("ids", "lengths", "joints", "motion_embedding", "text_embedding", "jerk",
                                 "skate_ratio")}
    check(out["ids"].tolist() == sorted(set(out["ids"])) and len(out["ids"]) == N,
          f"unexpected fixed records {name}")
    check((out["lengths"] % 4 == 0).all(), "unit length mismatch")
    for key in ("motion_embedding", "text_embedding"):
        out[key] = out[key].astype(np.float64)
    return out


class Evaluator:
    def __init__(self):
        weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.move = MovementConvEncoder(259, 512, 512).eval()
        self.motion = MotionEncoderBiGRUCo(512, 1024, 512).eval()
        self.move.load_state_dict(weights["movement_encoder"], strict=True)
        self.motion.load_state_dict(weights["motion_encoder"], strict=True)
        self.mean = np.load(DATA/"Mean.npy")
        self.std = np.load(DATA/"Std.npy")
        self.eval_mean = torch.from_numpy(np.load(META/"mean.npy")).float()
        self.eval_std = torch.from_numpy(np.load(META/"std.npy")).float()

    def batch(self, features, lengths):
        # Match g0a_data.iter_batches and evaluate_batch. Zero pad in the
        # normalized training space, then use the frozen evaluator's statistics.
        x = torch.zeros((len(features), int(max(lengths)), 263))
        for row, f in enumerate(features):
            x[row, :len(f)] = torch.from_numpy((f - self.mean)/self.std).float()
        raw = x * torch.from_numpy(self.std).float() + torch.from_numpy(self.mean).float()
        joints = recover_from_ric(raw, 22)
        norm = (raw - self.eval_mean)/self.eval_std
        order = np.argsort(lengths)[::-1].copy()
        movement = self.move(norm[order, :, :-4])
        embedding = self.motion(movement, torch.from_numpy(lengths[order]).long() // 4)
        return embedding[np.argsort(order)].numpy().astype(np.float64), joints.numpy()


def evaluate(ev, src, original=False):
    lengths = src["lengths"]
    names = src["ids"]
    joints = src["joints"]
    out = np.zeros_like(joints)
    embs, maximum, sq, count = [], 0., 0., 0
    hashes = hashlib.sha256()
    ferrors = np.zeros(5)
    fend = np.zeros(5)
    slices = (slice(0, 4), slice(4, 67), slice(67, 193), slice(193, 259), slice(259, 263))
    for i in range(0, len(lengths), GROUP):
        ticks = tick()
        if i % (GROUP * 10) == 0:
            print("evaluator", "source" if original else "reconstructed", i, f"{ticks:.1f}s", flush=True)
        lens = lengths[i:i+GROUP]
        features = []
        for j, length in enumerate(lens, i):
            # Original val GT is read only to check numerical parity and
            # diagnose feature residuals. The reconstructed arm takes XYZ only.
            if original:
                f = np.load(DATA / "new_joint_vecs" / (names[j] + ".npy"))[:length]
            else:
                f = encode(joints[j, :length])
                if src.get("name") == "GT":
                    ref = np.load(DATA / "new_joint_vecs" / (names[j] + ".npy"))[:length]
                    err = np.abs(f-ref)/ev.std
                    ferrors += [err[:-1, col].mean() for col in slices]
                    fend += [err[-1, col].mean() for col in slices]
            features.append(f)
            hashes.update(np.ascontiguousarray(f).tobytes())
        embed, xyz = ev.batch(features, lens)
        embs.append(embed)
        for j, length in enumerate(lens):
            out[i+j, :length] = xyz[j, :length]
            residual = (xyz[j, :length] - joints[i+j, :length]).astype(np.float64)
            maximum = max(maximum, float(np.max(np.abs(residual))))
            sq += np.square(residual).sum()
            count += residual.size
    embed = np.concatenate(embs)
    residual = embed - src["motion_embedding"]
    diagnostics = dict(feature_sha256=hashes.hexdigest(), embedding_sha256=hashlib.sha256(embed.tobytes()).hexdigest(),
                       embedding_max_abs=float(abs(residual).max()), embedding_rmse=float(np.mean(residual**2)**.5),
                       xyz_max_abs_m=maximum, xyz_rmse_m=float((sq/count)**.5))
    if not original and src.get("name") == "GT":
        diagnostics["normalized_mae_by_group"] = dict(groups=["root", "ric", "rotation6d", "velocity", "contact"],
                                                       reduction="per record mean then equal weight across records",
                                                       except_last=(ferrors/N).tolist(), last=(fend/N).tolist())
    return dict(motion_embedding=embed, **motion_metrics(out, lengths)), diagnostics


def analysis(records, workers):
    gt = records["GT"]
    n = len(gt["ids"])
    groups = np.random.RandomState(SEED).permutation(n)[:n//GROUP*GROUP].reshape(-1, GROUP)
    for row in records.values():
        row["r3"] = _retrieval_values(gt["text_embedding"], row["motion_embedding"], groups)[:, 2]

    def measure(idx):
        reference = _fid_reference(gt["motion_embedding"][idx])
        jerk = np.median(gt["jerk"][idx])
        return np.array([[_fid_against(row["motion_embedding"][idx], reference),
                          np.nanmean(row["r3"][idx]), abs(np.log(np.median(row["jerk"][idx]) / jerk)),
                          np.mean(row["skate_ratio"][idx])] for row in records.values()])

    def interval(array):
        return {k:dict(point=float(col[0]), ci90=np.quantile(col[1:], [.05, .95]).tolist())
                for k, col in zip(KEYS, array.T)}

    points = measure(np.arange(n))
    check(np.isfinite(points).all(), "nonfinite summary")
    print("point values", list(records), KEYS, points, flush=True)
    x4 = read(X4 / "result.json")["rows"]
    status = {}
    for i, name in enumerate(("GT", "S4")):
        np.testing.assert_allclose(points[i], [x4[name][k]["point"] for k in KEYS], atol=1.e-8, rtol=0)
        status[name] = {k:abs(float(d)) <= TOLERANCE[k] for k, d in zip(KEYS, points[2+i]-points[i])}
    print("gate", status, flush=True)
    cluster = _clusters(gt["ids"])
    check(cluster.shape == (700, 2), "unexpected action clusters")
    draws = np.random.RandomState(SEED).randint(len(cluster), size=(REPEATS, len(cluster)))
    matrix = [points]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(measure, cluster[draws].reshape(-1, n)), 1):
            matrix.append(row)
            if i % 100 == 0:
                print("bootstrap", i, f"{tick():.1f}s", flush=True)
    v = np.stack(matrix)
    check(np.isfinite(v).all(), "nonfinite bootstrap")
    result = {}
    for i, name in enumerate(("GT", "S4")):
        result[name] = dict(before=interval(v[:, i]), after=interval(v[:, 2+i]),
                            delta=interval(v[:, 2+i] - v[:, i]), passed=status[name])
    return result, all(all(x.values()) for x in status.values())


@torch.inference_mode()
def run(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    check(not any(out.iterdir()), "Output directory is not empty")
    torch.set_num_threads(args.workers)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    check(not torch.cuda.is_available(), "X5 roundtrip must run on CPU")
    meta = read(X4 / "generation.json")
    cfg = read(X4 / "config.json")
    x4 = read(X4 / "result.json")
    check(meta["status"] == "complete" and meta["split"] == cfg["split"] == x4["split"] == "val" and
          meta["seed"] == cfg["seed"] == x4["seed"] == SEED and meta["sample_count"] == N and
          digest(X4 / "generation.json") == x4["generation_sha256"] and
          digest(X4 / "config.json") == meta["config"]["sha256"], "X4 B manifests")
    check(digest(CHECKPOINT) == cfg["assets"]["tm2t_evaluator"]["sha256"], "Wrong evaluator weights")
    runs = {r["id"]:r for r in meta["runs"]}
    gt, s4 = load("GT", runs), load("S4", runs)
    gt["name"] = "GT"
    for key in ("ids", "lengths", "text_embedding"):
        np.testing.assert_array_equal(gt[key], s4[key])
    val_ids = set((DATA / "val.txt").read_text().splitlines())
    check(set(gt["ids"]).issubset(val_ids), "non-val record")
    start = dt.datetime.now().astimezone() - dt.timedelta(seconds=tick())
    settings = dict(gate_commit=GATE, split="val", seed=SEED, records=N, base_action_clusters=700,
                    retrieval_count=1376, batch=GROUP, dataloader_workers=0, cpu_threads=args.workers,
                    device="cpu", started=start.isoformat(), new_generation=False,
                    input_manifest={k:runs[k]["cache"] for k in ("GT","S4")},
                    input_sha256={str(p):digest(p) for p in (*ENCODER_FILES, DATA/"val.txt", X4/"config.json",
                                  X4/"generation.json", X4/"result.json", Path(__file__),
                                  Path("x5_round_features.py"), Path("g0a_stats.py"), Path("x1_metrics.py"))},
                    records_sha256=cfg["records_sha256"], torch=str(torch.__version__), numpy=np.__version__,
                    scipy=scipy.__version__, command=[sys.executable, "-X", "utf8", "-u", *sys.argv],
                    feature_policy="HumanML3D extract_features on canonical XYZ. Repeat final observed pose once "
                                   "before encoding for L transitions. No retargeting. No use of original features "
                                   "in the reconstruction. All 263 values recomputed, including contacts. "
                                   "The stock TM2T movement encoder consumes only the first 259.",
                    statistics="1000 paired base-action bootstrap draws, seed 1234. Retrieval groups frozen. "
                               "Original GT is the common reference before and after. Intervals are descriptive. "
                               "Decision uses absolute unrounded point differences only.",
                    thresholds=TOLERANCE)
    write(out / "config.json", settings)
    ev = Evaluator()
    parity, check_gt = evaluate(ev, gt, original=True)
    print("original GT parity", check_gt, flush=True)
    # Check the original GT parity in the registered metrics. CPU and CUDA
    # kernels need not produce bitwise-identical embedding coordinates.
    groups = np.random.RandomState(SEED).permutation(N)[:N//GROUP*GROUP].reshape(-1,GROUP)
    def recall(row):
        return np.nanmean(_retrieval_values(gt["text_embedding"], row["motion_embedding"], groups)[:,2])
    with threadpool_limits(limits=1):
        parity_delta = dict(fid=_fid_against(parity["motion_embedding"], _fid_reference(gt["motion_embedding"])),
                            r3=float(recall(parity)-recall(gt)),
                            jerk_gap=float(abs(np.log(np.median(parity["jerk"])/np.median(gt["jerk"])))),
                            skate_ratio=float(parity["skate_ratio"].mean()-gt["skate_ratio"].mean()))
    check_gt["delta_original_cpu_vs_x4"] = parity_delta
    print("original evaluator differences", parity_delta, flush=True)
    check(check_gt["xyz_max_abs_m"] < 1.e-4 and
          all(abs(parity_delta[k]) <= TOLERANCE[k] for k in KEYS),
          "Original GT evaluator difference violates the metric limits")
    records = {"GT":gt, "S4":s4}
    details = {}
    for name in ("GT", "S4"):
        records[name+"_round"], details[name] = evaluate(ev, records[name])
        print(name, details[name], flush=True)
    with threadpool_limits(limits=1):
        summary, passed = analysis(records, args.workers)
    result = dict(status="PASS" if passed else "BLOCKERS", eligible_B_C=passed, split="val", records=N,
                  thresholds=TOLERANCE, diagnostics=details, evaluator_parity=check_gt, comparisons=summary,
                  config_sha256=digest(out/"config.json"), seconds=tick(),
                  finished=dt.datetime.now().astimezone().isoformat())
    write(out / "result.json", result)
    print(result["status"], result["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1,9), default=3)
    run(parser.parse_args())

