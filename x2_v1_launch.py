"""Enforce separately registered X2 v1 deadlines, including process startup."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from k1_g1_train import _stop_worker


PHASES = {"wiring": ("x2_v1_wiring", 1800), "confirm": ("x2_v1_confirm", 3600)}


def run(phase, runtime):
    module, limit = PHASES[phase]
    output = runtime / phase
    receipt = runtime / f"{phase}-supervisor.json"
    command = [sys.executable, "-u", "-m", module, "--assets", str(runtime / "assets"),
               "--output", str(output)]
    if phase == "confirm":
        command += ["--wiring-result", str(runtime / "wiring" / "result.json")]
    started = time.monotonic()
    result = {"phase": phase, "budget_seconds": limit, "argv": command,
              "working_directory": str(Path.cwd()), "status": "running"}
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    process = None
    try:
        process = subprocess.Popen(command, env={**os.environ, "PYTHONUTF8": "1",
                                                  "TOKENIZERS_PARALLELISM": "false"})
        exit_code = process.wait(timeout=max(0, limit - (time.monotonic() - started)))
        result.update(exit_code=exit_code, status="complete" if exit_code == 0 else "blocked")
        if time.monotonic() - started >= limit:
            raise TimeoutError(f"X2 {phase} reached its frozen {limit}-second budget.")
    except (subprocess.TimeoutExpired, TimeoutError, KeyboardInterrupt, OSError) as error:
        if process is not None:
            _stop_worker(process)
        result.update(status="blocked", reason=f"{type(error).__name__}: {error}")
    result["elapsed_seconds"] = time.monotonic() - started
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    return run(args.phase, args.runtime.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
