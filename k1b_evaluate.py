"""Run K1b validation, then the authorized test stage, with one hard deadline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from k1_g1_train import F0_CONFIRM_GATE_COMMIT, _save_result, _stop_worker


EVALUATION_SECONDS = 3600


def run_phase(phase, arguments, output, deadline, history):
    command = [sys.executable, "-u", "-m", phase, *map(str, arguments)]
    started = time.monotonic()
    stage = {"phase": phase, "command_argv": command}
    history["stages"].append(stage)
    _save_result(output, history)
    if started >= deadline:
        raise TimeoutError("K1b reached the shared one-hour evaluation limit.")
    process = subprocess.Popen(command)
    try:
        exit_code = process.wait(timeout=max(0.0, deadline - time.monotonic()))
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        _stop_worker(process)
        stage["wall_seconds"] = time.monotonic() - started
        raise
    stage.update(exit_code=exit_code, wall_seconds=time.monotonic() - started)
    if time.monotonic() >= deadline:
        raise TimeoutError("K1b reached the shared one-hour evaluation limit.")
    if exit_code != 0:
        raise RuntimeError(f"{phase} exited with code {exit_code}. See stage failure.json and the evaluation log.")
    return stage


def evaluate(training_root, output, g1_training, x1_experiment):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose a fresh output directory for the combined evaluation.")
    started = time.monotonic()
    deadline = started + EVALUATION_SECONDS
    history = {"status": "running", "gate_commit": F0_CONFIRM_GATE_COMMIT,
               "evaluation_budget_seconds": EVALUATION_SECONDS, "working_directory": str(Path.cwd()),
               "command_argv": [sys.executable, "-u", "-m", "k1b_evaluate", *sys.argv[1:]],
               "stages": []}
    _save_result(output, history)
    try:
        training = json.loads((training_root / "result.json").read_text(encoding="utf-8"))
        if training["status"] != "complete" or training["gate_commit"] != F0_CONFIRM_GATE_COMMIT:
            raise ValueError("Evaluation requires a completed training supervisor receipt for the frozen gate.")
        val_directory = output / "val"
        stage = run_phase("k1b_val", ["--training-root", training_root, "--output", val_directory],
                          output, deadline, history)
        val_result = val_directory / "result.json"
        validation = json.loads(val_result.read_text(encoding="utf-8"))
        if validation["status"] == "pass" and validation["test_authorized"] is True:
            val_wall = time.monotonic() - started
            run_phase("k1b_test", ["--training-root", training_root, "--val-result", val_result,
                                   "--validation-wall-seconds", val_wall,
                                   "--g1-training", g1_training, "--x1-experiment", x1_experiment,
                                   "--output", output / "test"], output, deadline, history)
            history["status"] = "complete"
        elif validation["status"] == "stop" and validation["test_authorized"] is False:
            history["status"] = "val_stop"
        else:
            raise ValueError("The validation gate receipt is internally inconsistent.")
        stage["gate_status"] = validation["status"]
    except (Exception, KeyboardInterrupt) as error:
        history.update(status="blocked", stopped_reason=str(error), failure_type=type(error).__name__)
    history["elapsed_seconds"] = time.monotonic() - started
    _save_result(output, history)
    return 1 if history["status"] == "blocked" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--g1-training", required=True, type=Path)
    parser.add_argument("--x1-experiment", required=True, type=Path)
    args = parser.parse_args()
    return evaluate(args.training_root.resolve(), args.output.resolve(),
                    args.g1_training.resolve(), args.x1_experiment.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
