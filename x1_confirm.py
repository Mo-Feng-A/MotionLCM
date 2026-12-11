"""Run the frozen X1 test confirmation with one shared hour for both phases."""

import argparse
import json
from pathlib import Path
import subprocess
import time
import traceback


GATE_COMMIT = "b210198"
BUDGET_SECONDS = 3600


def write_record(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest / name).exists() for name in ("generation.json", "result.json", "failure.json")):
        parser.error("Use a fresh directory to preserve the existing test run.")
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    phase = "generation"
    try:
        from x1_confirm_generate import generate

        generation = generate(dest, deadline)
        print("Frozen test generation complete. Starting the registered cached statistics.", flush=True)
        phase = "statistics"
        from x1_confirm_stats import analyze

        stats = analyze(dest, deadline)
        elapsed = time.monotonic() - started
        if elapsed >= BUDGET_SECONDS:
            raise TimeoutError("The complete X1 confirmation took at least one hour.")
        write_record(dest / "result.json", {
            "gate_commit": GATE_COMMIT, "implementation_commit": commit,
            "budget_seconds": BUDGET_SECONDS, "elapsed_wall_seconds": elapsed,
            "generation": generation, "statistics": stats,
        })
    except Exception as error:
        write_record(dest / "failure.json", {
            "gate_commit": GATE_COMMIT, "implementation_commit": commit,
            "budget_seconds": BUDGET_SECONDS, "elapsed_wall_seconds": time.monotonic() - started,
            "phase": phase, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()
