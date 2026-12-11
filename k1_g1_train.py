"""Run the frozen four-arm K1 G1 experiment on the Windows MotionLCM runtime."""

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from k1_timing import (
    ARMS, CALIBRATION_BATCHES, GateStop, SEED, _configured_models, _device_batch,
    _epoch_stream, _host_memory, _load_models_and_data, _record,
)


GATE_COMMIT = "b210198"
F0_CONFIRM_GATE_COMMIT = "fc2aeed5cd6d5192ba27c63a3fc4a85ee45d60d0"
F0_CONFIRM_SEEDS = (4321, 2026)
F0_CONFIRM_SECONDS = 90 * 60
TRAIN_STEPS = 4511
ARM_SECONDS = 3600
TOTAL_SECONDS = len(ARMS) * ARM_SECONDS
DIAGNOSTIC_PERIOD = 500
CHECKPOINT_STEPS = tuple((TRAIN_STEPS * part + 4) // 5 for part in range(1, 6))
# The upstream validation(ema=False) is called without an override, and its
# final checkpoint saves the online denoiser. Retain EMA for audit as well.
EVALUATION_WEIGHTS = "online_state_dict"


def _save_result(output, result):
    path = output / "result.json"
    temporary = output / "result.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    # The supervisor reads this path to enforce the live per-arm deadline.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05)


def _check_deadline(result):
    now = time.monotonic()
    if now >= result["global_deadline_monotonic"]:
        if result["gate_commit"] == F0_CONFIRM_GATE_COMMIT:
            raise GateStop("F0 confirmation reached the shared 90-minute training limit.")
        raise GateStop("K1 G1 reached the registered four-hour wall limit.")
    arm_deadline = result.get("arm_deadline_monotonic")
    if arm_deadline is not None and now >= arm_deadline:
        raise GateStop(f"{result['active_arm']} reached its registered 60-minute wall limit.")


def _calibrate(objective, cfg, device, stream, state, result, journal):
    import torch
    from k1_objective import calibration_scale

    sums = defaultdict(float)
    started = time.monotonic()
    arm = state["arm"]
    with torch.no_grad():
        for index in range(CALIBRATION_BATCHES):
            _check_deadline(result)
            batch, _, _ = _device_batch(stream, cfg, device)
            forward = objective.forward(batch, arm)
            losses = {name: value.item() for name, value in forward.losses.items()}
            if not all(math.isfinite(value) for value in losses.values()):
                raise GateStop(f"{arm} has non-finite calibration loss in batch {index + 1}.")
            for name, value in losses.items():
                sums[name] += value
            state["calibration_batches_completed"] = index + 1
            _record(journal, arm, "calibration", index, batch_size=len(batch["text"]), losses=losses)
    means = {name: value / CALIBRATION_BATCHES for name, value in sums.items()}
    scale = calibration_scale(arm, means)
    state.update(kinematic_scale=scale, calibration_mean_losses=means,
                 calibration_updates=0, calibration_wall_seconds=time.monotonic() - started)
    return scale


def _validate_step(arm, index, measured):
    losses = measured["losses"]
    if not all(math.isfinite(value) for value in losses.values()):
        raise GateStop(f"{arm} update {index + 1} produced non-finite loss.")
    grad = measured["gradient_norm_before_clip"]
    if not math.isfinite(grad):
        raise GateStop(f"{arm} update {index + 1} produced a non-finite gradient norm.")
    norms = measured["gradient_norms"]
    if norms is not None and not all(math.isfinite(value) for value in norms.values()):
        raise GateStop(f"{arm} step {index} produced non-finite component gradient norms.")
    if index == 0 and (grad <= 0 or norms["latent"] <= 0 or (arm != "F0" and norms["kinematic"] <= 0)):
        raise GateStop(f"{arm} failed the step-zero gradient self-check: total={grad}, components={norms}.")


def _checkpoint(arm_dir, online, ema, state, result):
    import torch
    from g0a_run import sha256_file

    step = state["updates_completed"]
    path = arm_dir / f"checkpoint-{step:06d}.pt"
    temporary = path.with_suffix(".tmp")
    metadata = {
        "arm": state["arm"], "step": step, "updates_completed": step,
        "training_samples_seen": state["training_samples_seen"], "seed": result["data_protocol"]["seed"],
        "gate_commit": result["gate_commit"], "code_commit": result["code_commit"],
        "base_sha256": result["assets"]["student_and_ema"]["sha256"],
        "teacher_sha256": result["assets"]["frozen_teacher"]["sha256"],
        "kinematic_scale": state["kinematic_scale"], "evaluation_weights": EVALUATION_WEIGHTS,
    }
    with temporary.open("xb") as stream:
        torch.save({**metadata,
                    "online_state_dict": {key: value.detach().cpu() for key, value in online.state_dict().items()},
                    "ema_state_dict": {key: value.detach().cpu() for key, value in ema.state_dict().items()}}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    entry = {**metadata, "path": str(path.resolve()), "bytes": path.stat().st_size,
             "sha256": sha256_file(path)}
    state["checkpoints"].append(entry)
    return entry


def _train_arm(cfg, teacher, origin, loader, device, arm, result, output, journal):
    import torch
    from diffusers.optimization import get_scheduler
    from k1_objective import K1Objective
    from mld.config import instantiate_from_config
    from mld.utils.utils import set_seed

    started = time.monotonic()
    state = {"arm": arm, "status": "setup", "updates_completed": 0,
             "training_samples_seen": 0, "calibration_batches_completed": 0,
             "checkpoints": [], "final_checkpoint": None, "started_monotonic": started}
    result["arms"][arm] = state
    arm_budget = result["arm_budget_seconds"]
    result.update(phase=f"{arm}:setup", active_arm=arm,
                  arm_deadline_monotonic=started + arm_budget if arm_budget is not None else None)
    _save_result(output, result)
    arm_dir = output / arm
    arm_dir.mkdir()
    torch.cuda.reset_peak_memory_stats(device)

    online = instantiate_from_config(cfg.model.denoiser)
    ema = instantiate_from_config(cfg.model.denoiser)
    online.load_state_dict(origin, strict=True)
    ema.load_state_dict(origin, strict=True)
    online, ema = online.to(device), ema.to(device)
    if any(p.dtype != torch.float32 for model in (online, ema, teacher) for p in model.parameters()):
        raise GateStop("The registered training path requires float32 weights.")
    objective = K1Objective(cfg, teacher, online, ema, device)
    optimizer = torch.optim.AdamW(online.parameters(), lr=cfg.TRAIN.learning_rate,
                                 betas=(cfg.TRAIN.adam_beta1, cfg.TRAIN.adam_beta2),
                                 weight_decay=cfg.TRAIN.adam_weight_decay, eps=cfg.TRAIN.adam_epsilon)
    schedule = get_scheduler(cfg.TRAIN.lr_scheduler, optimizer=optimizer,
                             num_warmup_steps=cfg.TRAIN.lr_warmup_steps, num_training_steps=TRAIN_STEPS)
    objective.prepare_unconditional(cfg.TRAIN.BATCH_SIZE)

    set_seed(result["data_protocol"]["seed"])
    stream = _epoch_stream(loader)
    state["status"] = "calibrating"
    result["phase"] = f"{arm}:calibration"
    _save_result(output, result)
    scale = _calibrate(objective, cfg, device, stream, state, result, journal)

    state["status"] = "training"
    result["phase"] = f"{arm}:train"
    _save_result(output, result)
    for index in range(TRAIN_STEPS):
        _check_deadline(result)
        started_step = time.perf_counter()
        batch, load_s, transfer_s = _device_batch(stream, cfg, device)
        learning_rate = optimizer.param_groups[0]["lr"]
        diagnostics = index % DIAGNOSTIC_PERIOD == 0
        measured = objective.step(batch, arm, scale, optimizer, schedule, measure=False, diagnostics=diagnostics)
        _validate_step(arm, index, measured)
        step = index + 1
        batch_size = len(batch["text"])
        state["updates_completed"] = step
        state["training_samples_seen"] += batch_size
        state["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        state["elapsed_seconds"] = time.monotonic() - started
        # Step zero and every 500 subsequent pre-update steps have component
        # gradients and timestep buckets. Ordinary rows retain the total norm.
        _record(journal, arm, "update", index, batch_size=batch_size, updates_completed=step,
                training_samples_seen=state["training_samples_seen"], learning_rate=learning_rate,
                step_seconds=time.perf_counter() - started_step, data_loading_s=load_s,
                data_transfer_s=transfer_s, peak_memory_allocated_bytes=state["peak_memory_allocated_bytes"],
                losses=measured["losses"], gradient_norm_before_clip=measured["gradient_norm_before_clip"],
                gradient_norms=measured["gradient_norms"], by_timestep=measured["by_timestep"])
        _check_deadline(result)
        if step in CHECKPOINT_STEPS:
            result["phase"] = f"{arm}:checkpoint-{step}"
            _save_result(output, result)
            entry = _checkpoint(arm_dir, online, ema, state, result)
            _check_deadline(result)
            if step == TRAIN_STEPS:
                state["final_checkpoint"] = entry
            result["phase"] = f"{arm}:train"
        if step == 1 or step % 100 == 0 or step in CHECKPOINT_STEPS:
            _save_result(output, result)
            print(f"{arm}: {step}/{TRAIN_STEPS}, {state['training_samples_seen']} samples, "
                  f"{state['elapsed_seconds']:.1f}s", flush=True)

    _check_deadline(result)
    state.update(status="complete", elapsed_seconds=time.monotonic() - started)
    result.update(active_arm=None, arm_deadline_monotonic=None, phase=f"{arm}:complete")
    _save_result(output, result)


def _worker(output):
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    try:
        import torch
        from omegaconf import OmegaConf
        from mld.utils.utils import set_seed

        result.update(phase="host_preflight", host_memory_before_load=_host_memory())
        _save_result(output, result)
        if not sys.flags.utf8_mode or not torch.cuda.is_available():
            raise GateStop("The registered UTF-8 and CUDA runtime is unavailable.")
        device = torch.device("cuda")
        free, total = torch.cuda.mem_get_info(device)
        result["gpu"] = {"name": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                         "cuda": torch.version.cuda, "free_bytes_before_load": free, "total_bytes": total,
                         "float32_matmul_precision": torch.get_float32_matmul_precision()}
        training, teacher_cfg, paths, result["assets"] = _configured_models(output)
        seed = result["training_seed"]
        training.SEED_VALUE = seed
        training.TRAIN.max_train_steps = TRAIN_STEPS
        result["phase"] = "loader_and_teacher_setup"
        protocol = {"split": "train", "validation_split": "val", "workers": 0, "persistent_workers": False,
                    "batch_size": 128, "shuffle": True, "seed": seed, "caption_encoding": "UTF-8",
                    "precision": "float32", "stream": "Reset at each arm. The first 50 batches calibrate without updates."}
        result["data_protocol"] = protocol
        _save_result(output, result)
        set_seed(seed)
        loader, teacher, origin = _load_models_and_data(training, teacher_cfg, paths, device, protocol)
        OmegaConf.save(training, output / "training-config.yaml")
        OmegaConf.save(teacher_cfg, output / "teacher-config.yaml")
        result["host_memory_after_load"] = _host_memory()
        _check_deadline(result)
        _save_result(output, result)
        with (output / "observations.jsonl").open("x", encoding="utf-8") as journal:
            for arm in result["registered_arms"]:
                _check_deadline(result)
                _train_arm(training, teacher, origin, loader, device, arm, result, output, journal)
                gc.collect()
                torch.cuda.empty_cache()
        _check_deadline(result)
        result.update(status="complete", phase="finished", elapsed_seconds=time.monotonic() - result["started_monotonic"])
        _save_result(output, result)
        return 0
    except Exception as error:
        result.update(status="blocked", stopped_reason=str(error), failure_type=type(error).__name__,
                      failure_traceback=traceback.format_exc(),
                      elapsed_seconds=time.monotonic() - result["started_monotonic"])
        _save_result(output, result)
        traceback.print_exc()
        return 1


def _stop_worker(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        # The Windows venv launcher can have its own Python child; terminate
        # only this benchmark's process tree so the deadline releases its GPU.
        subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, check=False, timeout=10)
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


def _recover_partial_counts(output, result):
    state = result["arms"].get(result.get("active_arm"))
    journal = output / "observations.jsonl"
    if state is None or not journal.is_file():
        return
    with journal.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                result["journal_has_partial_line"] = True
                break
            if row["arm"] != state["arm"]:
                continue
            if row["phase"] == "calibration":
                state["calibration_batches_completed"] = row["index"] + 1
            if row["phase"] == "update":
                state.update(updates_completed=row["updates_completed"],
                             training_samples_seen=row["training_samples_seen"],
                             peak_memory_allocated_bytes=row["peak_memory_allocated_bytes"])


def _run_supervisor(output, seed=SEED, *, confirmation_deadline=None):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh output directory to preserve earlier training evidence.")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    confirmation = confirmation_deadline is not None
    deadline = confirmation_deadline if confirmation else started + TOTAL_SECONDS
    result = {"status": "running", "phase": "startup", "arms": {},
              "gate_commit": F0_CONFIRM_GATE_COMMIT if confirmation else GATE_COMMIT,
              "training_seed": seed, "registered_arms": ("F0",) if confirmation else ARMS,
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "started_monotonic": started, "global_deadline_monotonic": deadline,
              "arm_deadline_monotonic": None, "active_arm": None,
              "global_budget_seconds": F0_CONFIRM_SECONDS if confirmation else TOTAL_SECONDS,
              "remaining_budget_at_start_seconds": deadline - started,
              "arm_budget_seconds": None if confirmation else ARM_SECONDS,
              "budget_scope": "Wall time. Per arm includes setup, calibration, updates and checkpoint writes.",
              "steps_per_arm": TRAIN_STEPS, "calibration_batches_per_arm": CALIBRATION_BATCHES,
              "checkpoint_steps": CHECKPOINT_STEPS, "evaluation_weights": EVALUATION_WEIGHTS}
    _save_result(output, result)
    process = None
    try:
        _check_deadline(result)
        process = subprocess.Popen([sys.executable, "-u", "-m", "k1_g1_train", "--output", str(output), "--worker"],
                                   env={**os.environ, "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"})
        while process.poll() is None:
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            _check_deadline(result)
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if result["status"] in {"complete", "blocked"}:
            return 0 if result["status"] == "complete" and process.returncode == 0 else 1
        raise RuntimeError(f"Worker exited {process.returncode} during {result['phase']}.")
    except (Exception, KeyboardInterrupt) as error:
        if process is not None:
            _stop_worker(process)
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        _recover_partial_counts(output, result)
        result.update(status="blocked", stopped_reason=str(error) or type(error).__name__,
                      failure_type=type(error).__name__, elapsed_seconds=time.monotonic() - started)
        _save_result(output, result)
        print(f"K1 G1 blocked: {result['stopped_reason']}", file=sys.stderr, flush=True)
        return 1


def _run_f0_confirmation(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose a fresh output directory for F0 confirmation.")
    started = time.monotonic()
    deadline = started + F0_CONFIRM_SECONDS
    result = {"status": "running", "gate_commit": F0_CONFIRM_GATE_COMMIT, "budget_seconds": F0_CONFIRM_SECONDS,
              "training_seeds": F0_CONFIRM_SEEDS, "runs": {}}
    _save_result(output, result)
    for seed in F0_CONFIRM_SEEDS:
        run_dir = output / f"train-{seed}"
        print(f"F0 training seed {seed}", flush=True)
        exit_code = _run_supervisor(run_dir, seed, confirmation_deadline=deadline)
        manifest = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        result["runs"][str(seed)] = {"exit_code": exit_code, "status": manifest["status"],
                                    "manifest": str(run_dir / "result.json")}
        result["elapsed_seconds"] = time.monotonic() - started
        if exit_code != 0 or result["elapsed_seconds"] >= F0_CONFIRM_SECONDS:
            result["status"] = "blocked"
            result["stopped_reason"] = manifest.get("stopped_reason", "F0 confirmation reached the shared 90-minute training limit.")
            _save_result(output, result)
            return 1
        _save_result(output, result)
    result["status"] = "complete"
    _save_result(output, result)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--f0-confirm", action="store_true", help="Run only the two registered F0 confirmation seeds.")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        return _worker(output)
    if args.f0_confirm:
        return _run_f0_confirmation(output)
    return _run_supervisor(output)


if __name__ == "__main__":
    raise SystemExit(main())
