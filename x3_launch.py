"""Apply the frozen 25-minute wall deadline separately to A1 and A2."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from k1_g1_train import _stop_worker


def run(phase, runtime, repo):
    limit = 1500
    receipt = runtime / f"{phase}-supervisor.json"
    output = runtime / phase
    if phase == "a1":
        arguments = ["x3_val", "--repo", str(repo)]
    else:
        arguments = ["x3_confirm", "--val-result", str(runtime / "a1" / "result.json"),
                     "--x1-reference", str(repo / "experiments" / "x1-confirm-20261211")]
    argv = [sys.executable, "-u", "-m", *arguments, "--output", str(output)]
    start = time.monotonic()
    result = {"phase": phase, "budget_seconds": limit, "argv": argv,
              "working_directory": str(Path.cwd()), "status": "running"}
    with receipt.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    process = None
    try:
        process = subprocess.Popen(argv, env={**os.environ, "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"})
        code = process.wait(timeout=max(0, limit - (time.monotonic() - start)))
        result.update(status="complete" if code == 0 else "blocked", exit_code=code)
        if time.monotonic() - start >= limit:
            raise TimeoutError(f"X3 {phase} reached its frozen 1,500-second budget.")
    except (subprocess.TimeoutExpired, TimeoutError, KeyboardInterrupt, OSError) as error:
        if process is not None:
            _stop_worker(process)
        result.update(status="blocked", reason=f"{type(error).__name__}: {error}")
    result["elapsed_seconds"] = time.monotonic() - start
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("a1", "a2"))
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    return run(args.phase, args.runtime.resolve(), args.repo.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
