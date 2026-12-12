"""Trace X5 round-trip residuals, without changing the representation or evaluating alternatives."""
import time
START = time.perf_counter()
import argparse
import sys

from x5_round import (X4, OUTPUT, DATA, load, read, write, check, digest, recover_from_ric,
                      motion_metrics, np, torch, Path, hashlib)
from x5_round_features import encode, gaussian_filter1d, between, qinv, multiply


def yaw_sign(xyz, original):
    # Inspect the existing branch of asin, without any quaternion sign changes.
    # The standard continuous-6D branch uses the principal arcsine for yaw deltas.
    xyz = np.concatenate((xyz, xyz[-1:]), 0)
    sides = (xyz[:, 1] - xyz[:, 2]) + (xyz[:, 17] - xyz[:, 16])
    sides /= np.linalg.norm(sides, axis=-1, keepdims=True)
    front = gaussian_filter1d(np.cross([0., 1., 0.], sides), 20, axis=0, mode="nearest")
    front = torch.from_numpy(front / np.linalg.norm(front, axis=-1, keepdims=True)).float()
    root = between(front, torch.tensor([0., 0., 1.]).expand_as(front))
    root[0] = torch.tensor([1., 0., 0., 0.])
    relative = multiply(root[1:], qinv(root[:-1]))
    np.testing.assert_array_equal(relative[:, 2].asin().numpy(), original[:, 0])
    # All but the final transition contribute to recover_from_ric's L poses.
    return relative[:-1, 0].numpy() < 0


def arm(name, data, result):
    mean, std = (np.load(DATA/f"{part}.npy") for part in ("Mean", "Std"))
    mean32, std32 = torch.tensor(mean).float(), torch.tensor(std).float()
    rec = np.zeros_like(data["joints"])
    errors, crosses, counts = [], [], []
    h = hashlib.sha256()
    for i, length in enumerate(data["lengths"]):
        original = data["joints"][i, :length]
        f = encode(original)
        h.update(f.tobytes())
        signs = yaw_sign(original, f)
        raw = torch.from_numpy((f-mean)/std).float() * std32 + mean32
        decoded = recover_from_ric(raw.unsqueeze(0), 22).squeeze(0).numpy()
        rec[i, :length] = decoded
        errors.append(float(np.abs(decoded-original).max()))
        crosses.append(bool(signs.any()))
        counts.append(int(signs.sum()))
    check(h.hexdigest() == result["diagnostics"][name]["feature_sha256"], "feature replay differs")
    rec_metrics = motion_metrics(rec, data["lengths"])
    err = np.array(errors)
    check(abs(err.max()-result["diagnostics"][name]["xyz_max_abs_m"]) < 1e-5,
          "different reconstruction")
    delta = rec_metrics["jerk"] - data["jerk"]
    groups = {}
    for key, group in (("negative_scalar", np.asarray(crosses)), ("other", ~np.asarray(crosses))):
        groups[key] = dict(n=int(group.sum()),
                           records_max_abs_gt_1cm=int((err[group] > .01).sum()),
                           median_record_max_abs_m=float(np.median(err[group])),
                           max_abs_m=float(err[group].max()),
                           median_abs_delta_jerk=float(np.median(abs(delta[group]))),
                           max_abs_delta_jerk=float(abs(delta[group]).max()))
    return dict(feature_digest_matches=True, negative_scalar_transitions=sum(counts),
                groups=groups, median_jerk_before=float(np.median(data["jerk"])),
                median_jerk_after=float(np.median(rec_metrics["jerk"])))


@torch.inference_mode()
def run(out):
    torch.set_num_threads(1)
    result = read(out/"result.json")
    check(result["status"] == "BLOCKERS" and result["split"] == "val", "diagnostic limited to blocked controls")
    manifest = {r["id"]:r for r in read(X4/"generation.json")["runs"]}
    rows = {name:arm(name, load(name, manifest), result) for name in ("GT", "S4")}
    data = dict(scope="Descriptive replay of the identical XYZ -> features -> XYZ transformation only. "
                      "Group by any negative scalar of a relative yaw quaternion used in pose recovery. "
                      "No signs changed. No replacement features, model calls, filters or alternative scores.",
                source_result_sha256=digest(out/"result.json"), code_sha256=digest(Path(__file__)),
                command=[sys.executable, "-X", "utf8", "-u", *sys.argv], seed=1234, split="val",
                rows=rows, seconds=time.perf_counter()-START)
    write(out/"diagnostics.json", data)
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    run(parser.parse_args().out)

