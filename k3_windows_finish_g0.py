"""Recover only an unstarted Windows step-0 validation after a Job admission failure."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import k3_g0 as g0
import k3_windows as win
from k3_g0 import require, sha256, write_json


def finish(out, archive):
    def read(name):
        return json.loads((out / (name + ".json")).read_bytes())

    original = read("admission")
    error = out.with_suffix(".err")
    first = min(original["at"] - 2, error.stat().st_ctime, out.with_suffix(".log").stat().st_ctime)
    started = time.monotonic() - (time.time() - first)
    remaining = 3600 - (time.monotonic() - started)
    require(sys.platform == "win32" and 0 < remaining < 3600, "Expired or inconsistent original G0 clock")
    watchdog = threading.Timer(remaining, os._exit, (124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        with win.lease() as admission:
            require(original["uuid"] == admission["uuid"], "Changed GPU")
            require(all(not (out / name).exists() for name in
                        ("eval", "resume_admission.json", "result.json", "step0_val4.json")), "Not a missing stage")
            err = error.read_bytes()
            require(b"AssignProcessToJobObject" in err and b"_evaluate failed" in err
                    and b"[WinError 5]" in err, "Not the initial Job admission failure")
            pre, result = read("preflight"), read("timing")
            require(pre["harness_sha256"] == sha256(g0.__file__) and pre["windows_harness_sha256"] == sha256(win.__file__)
                    and pre["archive_sha256"] == sha256(archive) and pre["gate_commit"] == result["gate_commit"] == win.GATE
                    and result["step0_sha256"] == sha256(out / "step0.ckpt"), "Changed inputs")
            require(result["train_steps"] == 192000 and result["seed"] == 1234 and result["gpu"] == win.DEVICE
                    and result["probe_steps"] == 300 and result["finite_loss"]
                    and len((out / "steps.jsonl").read_bytes().splitlines()) == 300, "Incomplete timing")
            for prefix in ("config", "effective"):
                require(read(prefix + "_comparison")["differences"] == win.DIFFERENCES, "Loader amendment mismatch")
            write_json(out / "resume_admission.json", dict(admission, original_start_bound=first,
                       deadline=first + 3600, initial_error="WinError 5 on _evaluate Job admission",
                       error_sha256=sha256(error), stage="_evaluate", timing_sha256=sha256(out / "timing.json"),
                       launcher_sha256=sha256(__file__)))
            subprocess.run([sys.executable, "-X", "utf8", "-u", str(Path(g0.__file__).resolve()), "_evaluate",
                            "--archive", str(archive), "--out", str(out), "--windows-4070s"], check=True)
            val = read("step0_val4")
            require(val["workers"] == 0 and val["seed"] == 1234 and val["steps"] == 4 and val["split"] == "val"
                    and val["checkpoint_sha256"] == result["step0_sha256"], "Wrong validation")
            elapsed = max(time.monotonic() - started, time.time() - first)
            result.update(step0_val4=val, wall_seconds=elapsed, upstream=g0.UPSTREAM, max_train_hours=g0.MAX_TRAIN_HOURS,
                          config_differences=win.DIFFERENCES)
            result["verdict"] = "PASS" if (elapsed <= 3600 and result["estimated_total_h"] <= g0.MAX_TRAIN_HOURS
                                           and result["finite_loss"]) else "BLOCKERS"
            write_json(out / "result.json", result)
            print(json.dumps(result), flush=True)
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    finish(args.out.resolve(), args.archive.resolve())

