"""X4 test-cache audit (A, B, C, E). No model or accelerator dependencies."""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg
from threadpoolctl import threadpool_info, threadpool_limits

FPS = 20
SEEDS = (1234, 4321, 2026)
N = 4198
B = 1000
STUDENT, TEACHER = "B-4-w7.5", "A-n4"
ARMS = ("GT", "A1", "S4", "E-99", "Es-99", "T50")
FIELDS = ("jerk", "skate_ratio", "contact_cover", "mean_speed", "hf_ratio")
# Pin committed generation/result JSON normalized to LF. All NPZ checks are byte exact.
SOURCES = {
    "V2": ("x1-confirm-20261211",
           "49a853013349560b58073e58e8555935ddd7b6c510ee24716fc7fa85264080dd",
           "b3e185374480e7c8604c4f41f98addcd5a50955ef00a79d8a83ce52ccdd197ca"),
    "v1": ("x2-v1-20261212/confirm",
           "f4cab7aeee3fca0e1c18798d4191d0071955066266f029692025ebe6e0d8f722",
           "2dfaa57abcf07867e54c34063e36829884aea57ae4ea9d6b2e2542dc8df8747a"),
    "F0": ("k1b-20261212/test",
           "5c6c3ef3b3b5136ebc4030fd452e253aa7ffa7e437f8a7dc62d5cfcb89d93c33",
           "d9a9c81af738ba76753dc08c5e051ad0f53322119c289d17f93130e1c24ef280"),
}


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def verify_inputs(repo, runtime):
    """Resolve only the requested 51 test rows. Keep caches where they were generated."""
    paths, published, documents, caches, stats = {}, {}, [], [], {}
    for source, (directory, gen_sha, result_sha) in SOURCES.items():
        documents_by_name = {}
        for name, expected in (("generation", gen_sha), ("result", result_sha)):
            path = repo / "experiments" / directory / f"{name}.json"
            raw = path.read_bytes()
            require(digest(raw.replace(b"\r\n", b"\n")) == expected, f"Modified input {path}")
            documents.append(dict(path=str(path), bytes=len(raw), sha256=digest(raw), sha256_lf=expected))
            documents_by_name[name] = json.loads(raw)
        manifest = documents_by_name["generation"]
        require(manifest["split"] == "test" and manifest["sample_count"] == N, directory)
        stats[source] = documents_by_name["result"]["statistics"]
        use = (*ARMS, STUDENT, TEACHER) if source == "V2" else (ARMS if source == "v1" else SEEDS)
        for run in manifest["runs"]:
            if source == "F0":
                if run["setting"] != "S4":
                    continue
                arm, seed = run["training_seed"], run["generation_seed"]
                require(run["schedule"] == [699, 399, 299, 299] and run["guidance"] == 13.5,
                        "F0 cache was not generated with the official four steps")
                require(manifest["training_weights"] == "online_state_dict", "F0 weight type")
                filename = f"F0-{arm}-S4-{seed}.npz"
            else:
                arm, seed = run["id"], run["seed"]
                if arm not in use:
                    continue
                require(run["samples"] == N, "Cache sample count mismatch")
                filename = f"{arm}-{seed}.npz"
            key = source, arm, seed
            require(key not in paths, f"Duplicate cache {key}")
            cache = run["cache"]
            base = "k1b-20261212/evaluation/test" if source == "F0" else directory
            path = runtime / base / filename
            require(cache["path"].replace("\\", "/").endswith(f"/{base}/{filename}"), str(key))
            require(path.stat().st_size == cache["bytes"], f"Cache size mismatch {path}")
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024**2), b""):
                    checksum.update(block)
            require(checksum.hexdigest() == cache["sha256"], f"Cache SHA-256 mismatch {path}")
            paths[key] = path
            caches.append(dict(source=source, arm=arm, generation_seed=seed,
                               path=str(path), bytes=cache["bytes"], sha256=checksum.hexdigest()))
        for row in stats[source]["rows"]:
            if source == "F0":
                if row["setting"] != "S4":
                    continue
                arm, seed = row["training_seed"], row["generation_seed"]
            else:
                arm, seed = row["config_id"], row["seed"]
            if arm in use:
                published[source, arm, seed] = row
        expected = {(source, arm, seed) for arm in use for seed in SEEDS}
        require({k for k in paths if k[0] == source} == expected, f"Missing cache, {source}")
        require({k for k in published if k[0] == source} == expected, f"Missing result, {source}")
        print("verified", source, len(expected), "NPZ files and two published documents", flush=True)
    return paths, published, stats, dict(documents=documents, caches=caches, all_hashes_verified=True)


def read_records(paths, published):
    """Keep scalar per-ID arrays only. Compare all frozen fields and original published rows."""
    with np.load(paths["V2", "GT", 1234], allow_pickle=False) as z:
        ids, lengths, text = z["ids"], z["lengths"], z["text_embedding"]
        gt_emb = z["motion_embedding"]
    require(ids.tolist() == sorted(set(ids.tolist())) and ids.shape == (N,), "Invalid ID set")
    require(lengths.shape == (N,) and (lengths % 4 == 0).all()
            and ((40 <= lengths) & (lengths < 200)).all(), "Invalid lengths")
    require(np.isfinite(text).all() and np.isfinite(gt_emb).all(), "Invalid embeddings")
    rows = {}
    for key, path in paths.items():
        with np.load(path, allow_pickle=False) as z:
            for field, value in (("ids", ids), ("lengths", lengths), ("text_embedding", text)):
                require(np.array_equal(z[field], value), f"{field} mismatch {path}")
            if key[1] == "GT":
                require(np.array_equal(z["motion_embedding"], gt_emb), "GT embeddings changed")
            row = rows[key] = {k: z[k] for k in FIELDS}
        require(all(v.shape == (N,) and np.isfinite(v).all() for v in row.values()), str(key))
        require(np.all((0 <= row["hf_ratio"]) & (row["hf_ratio"] <= 1)), "HF out of range")
        checks = dict(jerk_med=np.median(row["jerk"]), jerk_p90=np.quantile(row["jerk"], .9),
                      hf_ratio=np.median(row["hf_ratio"]), skate_ratio=row["skate_ratio"].mean(),
                      mean_speed=row["mean_speed"].mean(), contact_cover=row["contact_cover"].mean())
        for metric, value in checks.items():
            np.testing.assert_allclose(value, published[key][metric], rtol=0, atol=1e-12,
                                       err_msg=f"{key} {metric}")
    truth = rows["V2", "GT", 1234]
    for (source, arm, seed), row in rows.items():
        if arm == "GT":
            for k in FIELDS:
                np.testing.assert_array_equal(row[k], truth[k])
    return ids, lengths, rows


def draws_for(ids):
    groups = {}
    for i, name in enumerate(ids):
        groups.setdefault(name.removeprefix("M"), []).append(i)
    require(all(len(ix) == 2 and ids[ix].tolist() == [base, "M" + base]
                for base, ix in groups.items()), "Expected paired originals and mirror IDs")
    members = np.array(list(groups.values()), dtype=np.int32)
    rng = np.random.RandomState(1234)
    draws = rng.randint(len(members), size=(B, len(members)))
    # Row zero is the observed sample in its original order.
    return np.vstack([np.arange(N, dtype=np.int32), members[draws].reshape(B, N)])


def estimates(values):
    require(values.shape == (B + 1,) and np.isfinite(values).all(), "Invalid bootstrap vector")
    return dict(point=float(values[0]), ci95=np.quantile(values[1:], [.025, .975]).tolist())


def paired_tests(rows, stats, indices):
    gt = rows["V2", "GT", 1234]
    gt_hf = np.median(gt["hf_ratio"][indices], axis=1)
    gt_jerk = np.median(gt["jerk"][indices], axis=1)
    require((gt_hf > 0).all() and (gt_jerk > 0).all(), "Invalid reference medians")
    a_rows, hf = [], {}
    for train in SEEDS:
        per_seed, ratios = [], []
        for seed in SEEDS:
            values = np.median(rows["F0", train, seed]["hf_ratio"][indices], axis=1)
            hf[train, seed] = values
            ratio = values / gt_hf
            ratios.append(ratio)
            per_seed.append(dict(seed=seed, hf_ratio=float(values[0]), hf_over_gt=estimates(ratio)))
        a_rows.append(dict(training_seed=train, per_generation_seed=per_seed,
                           hf_over_gt=estimates(np.mean(ratios, axis=0))))
    a = dict(gt_hf_ratio=float(gt_hf[0]), setting="S4 online at step 4511", rows=a_rows)

    kin = {}
    for arm in (STUDENT, TEACHER, "S4", "T50"):
        for seed in SEEDS:
            row = rows["V2", arm, seed]
            signed = np.log(np.median(row["jerk"][indices], axis=1) / gt_jerk)
            kin[arm, seed] = dict(jerk_gap=np.abs(signed), jerk_log_ratio=signed,
                                  hf_ratio=np.median(row["hf_ratio"][indices], axis=1),
                                  **{k: row[k][indices].mean(axis=1) for k in
                                     ("skate_ratio", "mean_speed", "contact_cover")})

    def difference(left, right, seed):
        x, y = kin[left, seed], kin[right, seed]
        delta = {k: x[k] - y[k] for k in x}
        for k in ("mean_speed", "contact_cover"):
            delta[k + "_relative_change"] = delta[k] / y[k]
        return delta

    def check_replay(prior, key, observed):
        summary = estimates(observed)
        np.testing.assert_allclose([summary["point"], *summary["ci95"]],
                                   [prior["delta"][key], *prior["ci95"][key]], rtol=0, atol=1e-12)

    # Validate cluster order, shared draws, and nonlinear aggregation on previous contrasts.
    for prior in stats["V2"]["contrasts"]:
        if prior["id"] in ("A1", "A3"):
            for key in ("jerk_gap", "skate_ratio", "hf_ratio"):
                values = [difference(prior["lhs"], prior["rhs"], s)[key] for s in SEEDS]
                check_replay(prior, key, np.mean(values, axis=0))
    for prior in stats["F0"]["four_step_paired_comparisons"]:
        diffs = [hf[prior["training_seed"], s] - kin["S4", s]["hf_ratio"] for s in SEEDS]
        check_replay(prior, "hf_ratio", np.mean(diffs, axis=0))
    deltas = [difference(STUDENT, TEACHER, seed) for seed in SEEDS]
    pooled = {k: estimates(np.mean([d[k] for d in deltas], axis=0)) for k in deltas[0]}
    passed = {k: pooled[k]["ci95"][0] > 0 for k in ("jerk_gap", "skate_ratio")}
    c = dict(lhs=STUDENT, rhs=TEACHER, scope="V2 only, four steps, nominal guidance 7.5",
             per_generation_seed=[dict(seed=s, delta={k: estimates(v) for k, v in d.items()})
                                  for s, d in zip(SEEDS, deltas)],
             delta=pooled, lower_bounds_positive=passed, A4=all(passed.values()))
    return a, c


def fid_parts(paths, published):
    """Sample covariance FID via eigenvalues of L_gt.T @ C_generated @ L_gt."""
    def moments(arm, seed):
        with np.load(paths["V2", arm, seed], allow_pickle=False) as z:
            x = z["motion_embedding"].astype(np.float64)
        require(x.shape == (N, 512) and np.isfinite(x).all(), "Invalid motion embeddings")
        return x.mean(axis=0), np.cov(x, rowvar=False, ddof=1)

    mu0, cov0 = moments("GT", 1234)
    chol = linalg.cholesky(cov0, lower=True)
    details, aggregate = [], {}
    max_error = 0.
    for arm in ARMS[2:]:
        parts = []
        for seed in SEEDS:
            mu, cov = moments(arm, seed)
            eig = linalg.eigvalsh(chol.T @ cov @ chol, driver="evd")
            require(eig.min() >= -64 * np.finfo(float).eps * len(eig) * np.abs(eig).max(),
                    "Numerically indefinite covariance product")
            mean_term = float((mu - mu0) @ (mu - mu0))
            cov_term = float(np.trace(cov0) + np.trace(cov) - 2 * np.sqrt(np.maximum(eig, 0)).sum())
            total = mean_term + cov_term
            error = abs(total - published["V2", arm, seed]["fid"])
            require(error < 1e-9, f"Published FID mismatch {arm}/{seed}: {error}")
            max_error = max(max_error, error)
            parts.append(dict(mean_term=mean_term, covariance_term=cov_term, fid=total))
            details.append(dict(arm=arm, seed=seed, **parts[-1]))
        aggregate[arm] = mean_rows(parts)
    delta = {arm: {k: row[k] - aggregate["S4"][k] for k in row}
             for arm, row in aggregate.items() if arm != "S4"}
    return dict(rows=details, seed_means=aggregate, delta_vs_S4=delta,
                max_abs_error_vs_published_fid=max_error)


def mean_rows(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def spectrum(velocity):
    """One row per sequence. Axis 1 is time. Detrend using the orthogonal basis 1, t-mean(t)."""
    n = velocity.shape[1]
    t = (np.arange(n) - (n - 1) / 2)[None, :, None, None]
    residual = velocity - velocity.mean(axis=1, keepdims=True)
    residual -= t * ((residual * t).sum(axis=1, keepdims=True) / (t * t).sum())
    stationary = (np.abs(residual).max(axis=1)
                  <= 32 * np.finfo(float).eps * np.abs(velocity).max(axis=1))
    w = np.hanning(n)
    power = np.abs(np.fft.rfft(residual * w[None, :, None, None], axis=1)) ** 2
    power[:, 1:power.shape[1] - int(n % 2 == 0)] *= 2
    power *= (~stationary)[:, None, :, :]
    high = power[:, np.fft.rfftfreq(n, 1 / FPS) >= 5].sum(axis=1)
    total = power.sum(axis=1)
    fractions = np.divide(high, total, out=np.zeros_like(total), where=total > 0)
    mass = high.sum(axis=(1, 2))
    full = total.sum(axis=(1, 2))
    return dict(hf_ratio=fractions.mean(axis=(1, 2)),
                hf_power_m2_s2=mass / (n * (w @ w)),
                hf_fft_mass=mass,
                pooled_hf_ratio=np.divide(mass, full, out=np.zeros_like(mass), where=full > 0))


def contact_data(motion):
    height = motion[:, :, (7, 8, 10, 11), 1]
    contact = height - height.min(axis=(1, 2), keepdims=True) < .05
    adjacent = contact[:, :-1] & contact[:, 1:]
    feet = motion[:, :, (7, 8, 10, 11), :][:, :, :, (0, 2)]
    distance = np.linalg.norm(np.diff(feet, axis=1), axis=-1)
    return (contact, distance[adjacent] * FPS,
            ((distance > .025) & adjacent).any(axis=2).mean(axis=1))


def self_check():
    for n in (99, 100):
        x = np.zeros((1, n, 22, 3))
        # Symmetric integer-bin cosines have no DC or linear trend, even for odd n.
        t = (np.arange(n) - (n - 1) / 2) / n
        x[0, :, 1, 0] = np.cos(2 * np.pi * 40 * t)
        x[0, :, 2, 1] = 2 * np.cos(2 * np.pi * 10 * t)
        mixed = spectrum(x)
        np.testing.assert_allclose(mixed["hf_power_m2_s2"], .5, atol=1e-5)
        np.testing.assert_allclose(mixed["pooled_hf_ratio"], .2, atol=1e-5)
        np.testing.assert_allclose(mixed["hf_ratio"], 1 / 66, atol=1e-5)
        x[:, :, :, :] = x[:, :, 1:2, :].copy()
        np.testing.assert_allclose(spectrum(x - x[:, :, :1])["hf_power_m2_s2"], 0)
    motion = np.zeros((1, 20, 22, 3))
    motion[0, :, :, 0] = .04 * np.arange(20)[:, None]
    motion[0, 10:, :, 1] = .1
    contact, speeds, skate = contact_data(motion)
    require(contact.sum() == 40 and len(speeds) == 36, "Incorrect contact counts")
    np.testing.assert_allclose(speeds, .8)
    np.testing.assert_allclose(skate, 9 / 19)


def supplements(joints, lengths, data, masks, errors):
    require(joints.shape == (N, int(lengths.max()), 22, 3), "Unexpected joints shape")
    feet_count = frame_count = 0
    speeds, spectra = [], {}
    recalculated = {k: np.empty(N) for k in FIELDS}
    for length in np.unique(lengths):
        positions = np.flatnonzero(lengths == length)
        for i in range(0, len(positions), 32):
            ix = positions[i:i + 32]
            x = joints[ix, :length].astype(np.float64)
            require(np.isfinite(x).all(), "Non-finite valid motion")
            contact, horizontal, ratio = contact_data(x)
            speeds.append(horizontal)
            frame_count += int(contact.any(axis=2).sum())
            feet_count += int(contact.sum())
            v = np.diff(x, axis=1) * FPS
            recalculated["jerk"][ix] = np.linalg.norm(np.diff(x, n=3, axis=1), axis=-1).mean((1, 2)) * FPS**3
            recalculated["mean_speed"][ix] = np.linalg.norm(v, axis=-1).mean((1, 2))
            recalculated["contact_cover"][ix] = contact.any(axis=2).mean(axis=1)
            recalculated["skate_ratio"][ix] = ratio
            for frame, velocity in (("global", v), ("root_relative", v - v[:, :, :1])):
                for metric, values in spectrum(velocity).items():
                    if metric == "hf_ratio":
                        if frame == "global":
                            recalculated[metric][ix] = values
                        continue
                    name = frame + "_" + metric
                    if name not in spectra:
                        spectra[name] = np.empty(N)
                    spectra[name][ix] = values
    for k in FIELDS:
        err = float(np.max(np.abs(data[k] - recalculated[k])))
        errors[k] = max(errors.get(k, 0.), err)
        np.testing.assert_allclose(recalculated[k], data[k], atol=1e-10, rtol=1e-11, err_msg=k)
    pooled = np.concatenate(speeds)
    require(len(pooled) > 0, "No adjacent contact transitions")
    jerk = recalculated["jerk"]
    return dict(contact_speed_mean_m_s=float(pooled.mean()), contact_speed_median_m_s=float(np.median(pooled)),
                foot_contact_transitions=len(pooled), foot_contact_frames=feet_count,
                any_foot_contact_frames=frame_count, jerk_med=float(np.median(jerk)),
                jerk_p90=float(np.quantile(jerk, .9)),
                **{f"jerk_med_{group}": float(np.median(jerk[mask])) for group, mask in masks.items()},
                **{name: float(np.median(values)) for name, values in spectra.items()})


def extra_metrics(paths, lengths, rows):
    speed = rows["V2", "GT", 1234]["mean_speed"]
    lo, hi = np.quantile(speed, [1/3, 2/3])
    masks = dict(slow=speed <= lo, medium=(speed > lo) & (speed <= hi), fast=speed > hi)
    errors, per_seed, aggregate, memo = {}, [], {}, {}
    for source in ("V2", "v1"):
        aggregate[source] = {}
        for arm in ARMS:
            results = []
            for seed in SEEDS:
                key = (source, arm, seed)
                with np.load(paths[key], allow_pickle=False) as z:
                    joints = z["joints"]
                # Reuse deterministic GT/A1 statistics only when both joints and metrics match.
                checksum = digest(memoryview(joints)) if arm in ("GT", "A1") else None
                if checksum is not None and checksum in memo:
                    old_key, values = memo[checksum]
                    for name in FIELDS:
                        np.testing.assert_array_equal(rows[old_key][name], rows[key][name])
                else:
                    values = supplements(joints, lengths, rows[key], masks, errors)
                    if checksum is not None:
                        memo[checksum] = (key, values)
                del joints
                per_seed.append(dict(source=source, arm=arm, generation_seed=seed, **values))
                results.append(values)
            aggregate[source][arm] = mean_rows(results)
            print("E", source, arm, "complete", flush=True)
    return dict(gt_mean_speed_cutoffs_m_s=[float(lo), float(hi)],
                gt_stratum_n={group: int(mask.sum()) for group, mask in masks.items()},
                rows=per_seed, seed_means=aggregate, max_abs_per_id_error_vs_cache=errors)


DEFINITIONS = {
    "sampling": "4,198 test IDs in sorted order. Pair original and M mirror, sample 2,099 base actions "
                "with replacement using RandomState(1234). Share the 1,000 draws across all arms, "
                "GT and seeds. Average the three generation-seed estimates within each draw before "
                "taking 2.5% and 97.5% linear quantiles. No training-seed pooling.",
    "A": "For each F0 online S4 and matched GT, ratio of median registered HF fractions across IDs. "
         "Recalculate both medians in each draw. Only the three training seeds are reported separately.",
    "B": "Per generation seed, ||mu-mu_GT||^2 plus the covariance term calculated independently with "
         "sample covariances (N-1 denominator), in float64. Average terms across the three seeds.",
    "C": "For each seed use student minus teacher, 4 steps, nominal 7.5. Recompute abs(log(median "
         "jerk / median GT jerk)) on each side and draw. A4 requires both jerk_gap and skate_ratio "
         "95% lower bounds strictly above zero. Other deltas are descriptive.",
    "E": "Descriptive only. Use valid frames at 20 Hz. Each metric is computed within each generation "
         "seed, then averaged equally across seeds. Counts in rows are integers, seed_means give mean counts.",
    "contact": "Feet 7,8,10,11 below 0.05 m relative to minimum of those feet over the sequence. Pool "
               "all foot transitions with both endpoints in contact, including zero displacements. "
               "Speed is horizontal xz displacement times 20 in m/s. Also count individual foot-frame "
               "contacts and distinct frames with at least one foot in contact.",
    "power": "Per ID use linearly detrended velocity, Hann window, one-sided rFFT power (double all "
             "but DC and Nyquist). Sum 5-10 Hz inclusive across 22 joints and xyz. hf_fft_mass is "
             "this raw sum. hf_power_m2_s2 divides by n*sum(window^2) for integrated physical power, "
             "without dividing by total spectral power. pooled_hf_ratio divides raw mass by total "
             "power across the same 66 channels (zero for zero total). Report ID medians. Evaluate "
             "globally and after subtracting joint 0 xyz translation at every frame, without rotation.",
    "jerk": "Per ID mean third-difference norm over joints and frames times 20^3 in m/s^3. Report "
            "median and P90. Stratify all arms by GT per-ID mean joint speed using X1's linear 1/3 "
            "and 2/3 quantiles with ties in the lower stratum.",
}


def main():
    runtime = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=runtime.parent / "mofeng-latent")
    parser.add_argument("--output", type=Path, default=runtime / "x4-20261213" / "cpu")
    args = parser.parse_args()
    out = args.output.resolve()
    repo = args.repo.resolve()
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    config = dict(started=datetime.now().astimezone().isoformat(), split="test", accelerator="none",
                  new_generation=False, training=False, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, argv=[sys.executable, *sys.argv],
                  working_directory=os.getcwd(), source_sha256=digest(Path(__file__).read_bytes()),
                  gate_sha256=digest((repo / "pilots/x4-audit/GATE.md").read_bytes()),
                  definitions=DEFINITIONS, blas=threadpool_info())
    write(out / "config.json", config)
    self_check()
    print("synthetic contact and spectral checks passed", flush=True)
    paths, published, stats, manifest = verify_inputs(repo, runtime)
    write(out / "inputs.json", manifest)
    ids, lengths, rows = read_records(paths, published)
    draws = draws_for(ids)
    a, c = paired_tests(rows, stats, draws)
    b = fid_parts(paths, published)
    print("A, C, historical bootstrap checks and B FID closure passed", flush=True)
    e = extra_metrics(paths, lengths, rows)
    summary = dict(status="complete", split="test", sample_count=N, base_action_clusters=N//2,
                   generation_seeds=SEEDS, bootstrap_replicates=B, bootstrap_seed=1234,
                   bootstrap_indices_sha256=digest(memoryview(draws[1:])),
                   checks=dict(verified_caches=len(paths), verified_documents=len(manifest["documents"]),
                               synthetic_contact_and_spectrum=True, fixed_records_identical=True,
                               published_per_seed_metrics_match=True,
                               replayed_X1_A1_A3_and_K1b_HF_intervals=True),
                   A=a, B=b, C=c, E=e, elapsed_wall_seconds=time.perf_counter() - start)
    write(out / "result.json", summary)
    print("X4 test-cache audit completed in %.2f s" % summary["elapsed_wall_seconds"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
