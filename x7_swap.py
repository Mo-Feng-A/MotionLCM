"""X7. Paired root/pose swaps on the existing validation caches, CPU only."""
import os
import time
START = time.time()
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy

from g0a_stats import FEET, FPS, GROUND_CONTACT_HEIGHT, SLIP_DISTANCE, synthetic_motion_self_check
from x5_speed import cluster_draws
from x6_joint import aggregate, check, description, git, metrics, render_arrays, sha

BASE = Path(__file__).resolve().parents[1]
REPO = BASE.parent / "mofeng-latent"
OUT = BASE / "x7-20261213"
SOURCE = "x4-20261213/val/B"
GATE = "fc035f3c02b1643bd893ebf2349e7be9f248daf1"
PROTOCOL = "pilots/x7-root-pose-swap/GATE.md"
DEADLINE = datetime.fromisoformat("2026-12-13T00:52:00+08:00").timestamp()
ARMS = ("S4", "E-99", "R_E + P_S", "R_S + P_E", "R_Exz + P_S", "R_Ey + P_S")
FIELDS = ("skate_ratio", "contact_speed")


def budget():
    if time.time() >= min(START + 1800, DEADLINE):
        raise TimeoutError("X7 wall limit")


def write(name, data):
    budget()
    with (OUT / name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def pinned(name):
    return git("-C", str(REPO), "show", GATE + ":" + name)


def inputs():
    protocol = pinned(PROTOCOL)
    check((REPO / PROTOCOL).read_bytes().replace(b"\r\n", b"\n") == protocol, "GATE mismatch")
    doc = pinned("experiments/" + SOURCE + "/generation.json")
    manifest = json.loads(doc)
    check(manifest["split"] == "val" and manifest["seed"] == 1234 and
          manifest["sample_count"] == 1400 and manifest["status"] == "complete", "source protocol")
    sources, xyz, cached = {}, {}, {}
    for name in ("GT", "S4", "E-99", "T50"):
        budget()
        label = "S4-E-99" if name == "E-99" else name
        [run] = [r for r in manifest["runs"] if r["id"] == label]
        path = BASE / SOURCE / (label + ".npz")
        digest = sha(path)
        check(run["seed"] == 1234 and run["samples"] == 1400 and
              run["cache"]["bytes"] == path.stat().st_size and digest == run["cache"]["sha256"],
              "input mismatch " + name)
        sources[name] = dict(path=path.relative_to(BASE).as_posix(), sha256=digest)
        with np.load(path, allow_pickle=False) as z:
            if name == "GT":
                ids, lengths = z["ids"], z["lengths"]
                check(len(ids) == 1400 and ids.tolist() == sorted(set(ids.tolist())), "IDs")
                check(lengths.shape == (1400,) and lengths.min() >= 40 and lengths.max() < 200
                      and np.all(lengths % 4 == 0), "lengths")
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["lengths"], lengths)
            xyz[name] = z["joints"].astype(np.float64)
            check(xyz[name].shape == (1400, lengths.max(), 22, 3), "shape")
            cached[name] = {k: z[k] for k in
                            ("jerk", "mean_speed", "skate_ratio", "contact_cover", "hf_ratio")}

    files = ("x7_swap.py", "x6_joint.py", "x5_speed.py", "x1_metrics.py", "g0a_stats.py")
    for name in files:
        check(Path(name).read_bytes().replace(b"\r\n", b"\n") == git("show", "HEAD:" + name),
              "uncommitted source " + name)
    config = dict(
        gate=GATE, gate_sha256=hashlib.sha256(protocol).hexdigest(),
        manifest_sha256=hashlib.sha256(doc).hexdigest(), inputs=sources,
        code_commit=git("rev-parse", "HEAD").decode().strip(),
        code_sha256={k: sha(Path(k)) for k in files},
        code_sha256_lf={k: hashlib.sha256(git("show", "HEAD:" + k)).hexdigest() for k in files},
        command=sys.orig_argv, started=datetime.fromtimestamp(START).astimezone().isoformat(),
        deadline=datetime.fromtimestamp(DEADLINE).astimezone().isoformat(), budget_s=1800,
        device="CPU", workers=0, python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, split="val", seed=1234, records=len(ids), base_clusters=700,
        valid_frames=int(lengths.sum()), fps=FPS, dtype="float64", new_generation=False,
        training=False, reconstruction=False,
        swaps="Joint 0 is the root. Subtract translation only. Retain global orientation. y up, xz horizontal.",
        masks={"a": "Contact from each construction.", "b": "Contact from S4 fixed per foot and frame."},
        contact="Foot points 7/8/10/11 within <0.05 m of sequence-wide minimum foot height. "
                "Coverage averages any-foot frame indicators. Continuous contact requires the same "
                "point on both frames. Skate if any such point moves >0.025 m horizontally. "
                "Skate ratio averages per-record fractions over all valid transitions. "
                "Contact speed pools all same-foot contact transitions, including zeros.",
        bootstrap="Shared paired 1000 RandomState(1234) resamples of 700 original/mirror clusters. "
                  "GT and mask-specific S4 minus E-99 denominators recomputed per draw. Percentiles 5/95. "
                  "No clipping. Zero denominator leaves the affected ratio or interval undefined.")
    return config, xyz, cached, lengths, np.vstack([np.arange(len(ids)), cluster_draws(ids)])


def swap(root, pose):
    return (pose - pose[:, :, :1]) + root


def fixed_mask(x, s4, lengths):
    """Recompute only the horizontal displacements under the per-point S4 contact mask."""
    scores = {k: np.empty(len(lengths)) for k in ("skate_ratio", "speed_sum", "contact_cover")}
    scores["count"] = np.empty(len(lengths), dtype=np.int64)
    for n in np.unique(lengths):
        ix = np.flatnonzero(lengths == n)
        height = s4[ix, :n][:, :, FEET, 1]
        on = height - height.min(axis=(1, 2), keepdims=True) < GROUND_CONTACT_HEIGHT
        active = on[:, :-1] & on[:, 1:]
        foot = x[ix, :n][:, :, FEET, :][..., [0, 2]]
        dist = np.linalg.norm(np.diff(foot, axis=1), axis=-1)
        scores["skate_ratio"][ix] = (active & (dist > SLIP_DISTANCE)).any(axis=2).mean(axis=1)
        scores["contact_cover"][ix] = on.any(axis=2).mean(axis=1)
        scores["count"][ix] = active.sum(axis=(1, 2))
        scores["speed_sum"][ix] = np.where(active, FPS * dist, 0.).sum(axis=(1, 2))
    return scores


def statement(root, pose):
    if root is not None and pose is not None:
        if root >= .8 and pose < .5:
            return "滑脚的改善主要随根轨迹的修正出现"
        if pose >= .8 and root < .5:
            return "滑脚的改善主要随相对姿态的修正出现"
    return "照实列出比例，不归因"


def fixtures():
    # The first transition slides in contact. The other two are excluded by S4.
    x = np.zeros((1, 4, 22, 3))
    x[0, :, 7, 0] = [.00, .04, .08, .12]
    reference = np.zeros_like(x)
    reference[0, 2:, :, 1] = .1
    f = fixed_mask(x, reference, np.array([4]))
    for key, expected in (("skate_ratio", 1/3), ("contact_cover", .5), ("count", 4), ("speed_sum", .8)):
        np.testing.assert_allclose(f[key], [expected], atol=1e-12, rtol=0)
    check("根轨迹" in statement(.8, .49) and "相对姿态" in statement(.49, .8)
          and "不归因" in statement(.8, .5) and "不归因" in statement(.8, .8), "rule boundary")
    return {k: float(v[0]) for k, v in f.items()}


def recover(rows, key):
    den = rows["S4"][key] - rows["E-99"][key]
    improvements, ratios = {}, {}
    for name in ARMS:
        change = rows["S4"][key] - rows[name][key]
        improvements[name] = description(change)
        ratios[name] = dict(
            point=float(change[0] / den[0]) if den[0] != 0 else None,
            ci90=np.quantile(change[1:] / den[1:], [.05, .95]).tolist() if np.all(den[1:] != 0) else None)
    return dict(denominator=description(den), min_abs_bootstrap_denominator=float(abs(den[1:]).min()),
                positive_bootstrap_denominators=int((den[1:] > 0).sum()),
                negative_bootstrap_denominators=int((den[1:] < 0).sum()),
                nonpositive_bootstrap_denominators=int((den[1:] <= 0).sum()),
                zero_bootstrap_denominators=int((den[1:] == 0).sum()),
                improvements=improvements, ratios=ratios)


def run():
    budget()
    OUT.mkdir(exist_ok=False)
    config, data, cached, lengths, ix = inputs()
    write("config.json", config)
    s4, teacher = data["S4"], data["E-99"]
    rs, re = s4[:, :, :1], teacher[:, :, :1]
    checks = dict(motion=synthetic_motion_self_check(), fixed_fixture=fixtures(),
                  max_identity_error_m={k: float(np.max(np.abs(swap(data[k][:, :, :1], data[k]) - data[k])))
                                        for k in ("S4", "E-99")})
    checks["identity_passed"] = max(checks["max_identity_error_m"].values()) <= 1e-6
    if not checks["identity_passed"]:
        write("self_check.json", checks)
        raise ValueError("root + pose identity failed")

    own, fixed, reference = {}, {}, {}
    checks["baseline_max_abs_error"] = {}
    for name, x in data.items():
        budget()
        raw = metrics(x, lengths)
        errors = {k: float(np.abs(raw[k] - v).max()) for k, v in cached[name].items()}
        checks["baseline_max_abs_error"][name] = errors
        check(max(errors.values()) <= 1e-10, "baseline mismatch " + name)
        out = aggregate(raw, ix, reference.get("GT"))
        if name in ("GT", "T50"):
            reference[name] = out
        else:
            own[name] = out
            masked = fixed_mask(x, s4, lengths)
            if name == "S4":
                for k, v in masked.items():
                    np.testing.assert_allclose(v, raw[k], rtol=1e-12, atol=1e-12)
            fixed[name] = aggregate({**raw, **masked}, ix, reference["GT"])
    print("Identity, masks and four baselines passed", time.time() - START, flush=True)
    for name, root, pose in zip(ARMS[2:], (re, rs, np.where([1, 0, 1], re, rs),
                                          np.where([0, 1, 0], re, rs)), (s4, teacher, s4, s4)):
        budget()
        x = swap(root, pose)
        raw = metrics(x, lengths)
        own[name] = aggregate(raw, ix, reference["GT"])
        fixed[name] = aggregate({**raw, **fixed_mask(x, s4, lengths)}, ix, reference["GT"])
        print(name, time.time() - START, flush=True)

    for name in ARMS:
        for k in ("contact_transitions", "contact_cover"):
            np.testing.assert_array_equal(fixed[name][k], own["S4"][k])
    for k in FIELDS:
        np.testing.assert_allclose(fixed[ARMS[2]][k], fixed[ARMS[4]][k], rtol=0, atol=1e-12)
        np.testing.assert_allclose(fixed[ARMS[5]][k], own["S4"][k], rtol=0, atol=1e-12)
        np.testing.assert_allclose(fixed[ARMS[4]][k], own[ARMS[4]][k], rtol=0, atol=1e-12)
    checks.update(mask_invariants_passed=True, passed=True)
    write("self_check.json", checks)
    masks = {label: dict(rows={k: render_arrays(v) for k, v in rows.items()},
                         recovery={k: recover(rows, k) for k in FIELDS})
             for label, rows in (("a", own), ("b", fixed))}
    ratios = masks["a"]["recovery"]["skate_ratio"]["ratios"]
    verdict = statement(ratios[ARMS[2]]["point"], ratios[ARMS[3]]["point"])
    direction = {}
    for k in FIELDS:
        direction[k] = {}
        for name in ARMS[1:]:
            delta = [masks[m]["recovery"][k]["improvements"][name]["point"] for m in ("a", "b")]
            direction[k][name] = dict(sign_a=int(np.sign(delta[0])), sign_b=int(np.sign(delta[1])),
                                      opposite_sign=bool(delta[0] * delta[1] < 0))
    write("result.json", dict(status="complete", split="val", records=1400, seed=1234,
                             config_sha256=sha(OUT / "config.json"), self_check_sha256=sha(OUT / "self_check.json"),
                             references={k: render_arrays(v) for k, v in reference.items()}, masks=masks,
                             rule="Mask a skate_ratio recovery point only", verdict=verdict,
                             improvement_direction=direction, seconds=time.time() - START,
                             finished=datetime.now().astimezone().isoformat()))
    print(verdict, time.time() - START)


if __name__ == "__main__":
    run()
