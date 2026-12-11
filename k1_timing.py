"""Run the disposable, budgeted K1 G0 timing benchmark on Windows."""

import argparse
from collections import defaultdict
import ctypes
from ctypes import wintypes
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


GATE_COMMIT = "f6e35be"
X1_TRIGGER_COMMIT = "97a89f0a11c332d92c411c55b23ba398450366f7"
ARMS = ("F0", "F1", "F2", "F3")
SEED = 1234
CALIBRATION_BATCHES = 50
TIMED_STEPS = 200
BUDGET_SECONDS = 1800
PEAK_LIMIT_BYTES = 11_000_000_000
# Pre-run file-header scan recorded in experiments/k1-g0-20261211/BLOCKERS.md.
TRAIN_ARRAY_MIN_BYTES = 6_819_815_128
TRAIN_ORIGINAL_COUNT = 22_324


class GateStop(RuntimeError):
    """A frozen G0 resource or measurement condition stopped timing."""


def _save(output, result):
    temp = output / "result.tmp"
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output / "result.json")


def _record(journal, arm, phase, index, **values):
    row = {"arm": arm, "phase": phase, "index": index, **values}
    journal.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    journal.flush()


def _check_budget(deadline):
    if time.monotonic() >= deadline:
        raise GateStop("K1 G0 reached the 30-minute wall limit including setup and calibration.")


def _host_memory():
    """Read Windows' actual commit accounting before the eager train dataset loads."""
    if sys.platform != "win32":
        raise RuntimeError("This timing protocol is registered for the Windows RTX 4070 SUPER runtime.")

    class PerformanceInfo(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD)] + [
            (field, ctypes.c_size_t) for field in (
                "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
            )
        ] + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]

    query = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    query.argtypes = [ctypes.POINTER(PerformanceInfo), wintypes.DWORD]
    query.restype = wintypes.BOOL
    info = PerformanceInfo()
    info.cb = ctypes.sizeof(info)
    if not query(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "commit_current_bytes": info.CommitTotal * info.PageSize,
        "commit_limit_bytes": info.CommitLimit * info.PageSize,
        "commit_headroom_bytes": (info.CommitLimit - info.CommitTotal) * info.PageSize,
        "physical_available_bytes": info.PhysicalAvailable * info.PageSize,
    }


def _configured_models(output):
    from g0a_run import STUDENT, TEACHER, config_for, sha256_file

    training = config_for(STUDENT, output)
    training.TRAIN.NUM_WORKERS = 0
    training.TRAIN.PERSISTENT_WORKERS = False
    training.TRAIN.learning_rate = 5e-5
    training.TRAIN.lr_scheduler = "constant_with_warmup"
    training.TRAIN.lr_warmup_steps = 200
    training.VAL.SPLIT = "val"
    training.model.is_controlnet = False
    teacher = config_for(TEACHER, output)
    teacher.VAL.SPLIT = "val"
    teacher.model.is_controlnet = False

    if (training.SEED_VALUE != SEED or training.TRAIN.BATCH_SIZE != 128 or training.TRAIN.SPLIT != "train"
            or training.TRAIN.num_ddim_timesteps != 10 or (training.TRAIN.w_min, training.TRAIN.w_max) != (5.0, 15.0)):
        raise GateStop("The installed training configuration differs from the registered upstream settings.")
    paths = {"student_and_ema": Path(training.TEST.CHECKPOINTS), "frozen_teacher": Path(teacher.TEST.CHECKPOINTS)}
    assets = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in paths.items()}
    return training, teacher, paths, assets


def _load_models_and_data(training, teacher_cfg, paths, device, training_state):
    import torch
    from mld.data.get_data import get_dataset
    from mld.models.modeltype.mld import MLD

    dataset = get_dataset(training)
    loader = dataset.train_dataloader()
    train = loader.dataset
    full_count = len(set(train.id_list).intersection(train.data_dict))
    training_state.update({"train_loader_rows": len(train), "full_source_records": full_count,
                           "batches_per_epoch": len(loader), "drop_last": loader.drop_last})
    if full_count != TRAIN_ORIGINAL_COUNT:
        raise GateStop(f"The upstream loader retained {full_count} original motions; expected {TRAIN_ORIGINAL_COUNT} from the asset scan.")

    teacher_cfg.DATASET.NJOINTS = dataset.njoints
    teacher_cfg.DATASET.NFEATS = dataset.nfeats
    teacher = MLD(teacher_cfg, dataset)
    state = torch.load(paths["frozen_teacher"], map_location="cpu", weights_only=True)["state_dict"]
    teacher.load_state_dict(state, strict=True)
    teacher = teacher.eval().requires_grad_(False).to(device)

    state = torch.load(paths["student_and_ema"], map_location="cpu", weights_only=True)["state_dict"]
    student = {key.removeprefix("denoiser."): value for key, value in state.items() if key.startswith("denoiser.")}
    projection = student["time_embedding.cond_proj.weight"].shape[1]
    if projection != training.TRAIN.unet_time_cond_proj_dim:
        raise GateStop(f"The published V2 guidance projection width was {projection}, expected {training.TRAIN.unet_time_cond_proj_dim}.")
    training.model.denoiser.params.time_cond_proj_dim = projection
    return loader, teacher, student


def _device_batch(stream, cfg, device):
    import torch
    from mld.utils.utils import move_batch_to_device

    started = time.perf_counter()
    batch = next(stream)
    loaded = time.perf_counter()
    if len(batch["text"]) > cfg.TRAIN.BATCH_SIZE or batch["motion"].dtype != torch.float32:
        raise GateStop("A stock training batch changed the registered batch bound or float32 dtype.")
    move_batch_to_device(batch, device)
    torch.cuda.synchronize(device)
    return batch, loaded - started, time.perf_counter() - loaded


def _epoch_stream(loader):
    # Keep the stock final short batch and report actual samples seen.
    while True:
        yield from loader


def _check_peak(device, state):
    import torch

    peak = torch.cuda.max_memory_allocated(device)
    state["peak_memory_allocated_bytes"] = peak
    state["peak_memory_allocated_mib"] = peak / 2**20
    if peak >= PEAK_LIMIT_BYTES:
        raise GateStop(f"{state['arm']} peak allocated CUDA memory {peak} bytes reached the frozen 11 GB limit.")
    return peak


def _calibrate(objective, cfg, stream, device, arm, state, journal, deadline):
    import torch
    from k1_objective import calibration_scale

    sums = defaultdict(float)
    started = time.monotonic()
    with torch.no_grad():
        for index in range(CALIBRATION_BATCHES):
            _check_budget(deadline)
            batch, load_s, copy_s = _device_batch(stream, cfg, device)
            forward = objective.forward(batch, arm, measure=True)
            losses = {name: value.item() for name, value in forward.losses.items()}
            if not all(math.isfinite(value) for value in losses.values()):
                raise GateStop(f"{arm} calibration yielded a non-finite loss at batch {index + 1}.")
            for name, value in losses.items():
                sums[name] += value
            peak = _check_peak(device, state)
            state["calibration_batches_completed"] = index + 1
            _record(journal, arm, "calibration", index, batch_size=len(batch["text"]), losses=losses,
                    timings={"data_loading_s": load_s, "data_transfer_s": copy_s, **forward.timings},
                    peak_memory_allocated_bytes=peak)

    means = {name: value / CALIBRATION_BATCHES for name, value in sums.items()}
    scale = calibration_scale(arm, means)
    state.update({"calibration_mean_losses": means, "calibration_wall_seconds": time.monotonic() - started,
                  "kinematic_scale": scale, "calibration_updates": 0})
    return scale


def _check_gradients(arm, measured, index):
    norm = measured["gradient_norm_before_clip"]
    if not math.isfinite(norm) or norm <= 0:
        raise GateStop(f"{arm} step {index} total student gradient norm was {norm!r}.")
    for metric, value in measured["losses"].items():
        if not math.isfinite(value):
            raise GateStop(f"{arm} step {index} {metric} loss was {value!r}.")
    if index == 0:
        gradients = measured["gradient_norms"]
        required = ("latent",) if arm == "F0" else ("latent", "kinematic")
        if any(not math.isfinite(gradients[name]) or gradients[name] <= 0 for name in required):
            raise GateStop(f"{arm} step-zero component gradients were not finite and nonzero: {gradients!r}.")


def _run_arm(cfg, teacher, student, loader, device, arm, result, output, journal, deadline):
    import torch
    from diffusers.optimization import get_scheduler
    from k1_objective import K1Objective
    from mld.config import instantiate_from_config
    from mld.utils.utils import set_seed

    state = {"arm": arm, "status": "setup", "updates_completed": 0, "training_samples_seen": 0,
             "calibration_batches_completed": 0}
    result["arms"][arm] = state
    result["phase"] = f"{arm}:setup"
    _save(output, result)
    torch.cuda.reset_peak_memory_stats(device)
    online = instantiate_from_config(cfg.model.denoiser)
    ema = instantiate_from_config(cfg.model.denoiser)
    online.load_state_dict(student, strict=True)
    ema.load_state_dict(student, strict=True)
    online, ema = online.to(device), ema.to(device)
    if any(parameter.dtype != torch.float32 for net in (online, ema, teacher) for parameter in net.parameters()):
        raise GateStop("The pinned training models did not all load as float32.")
    objective = K1Objective(cfg, teacher, online, ema, device)
    optimizer = torch.optim.AdamW(online.parameters(), lr=cfg.TRAIN.learning_rate,
                                  betas=(cfg.TRAIN.adam_beta1, cfg.TRAIN.adam_beta2),
                                  weight_decay=cfg.TRAIN.adam_weight_decay, eps=cfg.TRAIN.adam_epsilon)
    schedule = get_scheduler(cfg.TRAIN.lr_scheduler, optimizer=optimizer, num_warmup_steps=cfg.TRAIN.lr_warmup_steps)
    objective.prepare_unconditional(cfg.TRAIN.BATCH_SIZE)
    _check_peak(device, state)

    # Loader construction is shared, but its shuffle and caption/crop RNGs reset
    # at each arm. Its first 50 batches calibrate and subsequent batches train.
    set_seed(SEED)
    stream = _epoch_stream(loader)
    state["status"] = "calibrating"
    result["phase"] = f"{arm}:calibration"
    _save(output, result)
    scale = _calibrate(objective, cfg, stream, device, arm, state, journal, deadline)

    totals = defaultdict(float)
    state["status"] = "timing"
    result["phase"] = f"{arm}:steps"
    _save(output, result)
    for index in range(TIMED_STEPS):
        _check_budget(deadline)
        started = time.perf_counter()
        batch, load_s, copy_s = _device_batch(stream, cfg, device)
        lr = optimizer.param_groups[0]["lr"]
        measured = objective.step(batch, arm, scale, optimizer, schedule, diagnostics=index == 0)
        torch.cuda.synchronize(device)
        step_s = time.perf_counter() - started
        timing = {"data_loading_s": load_s, "data_transfer_s": copy_s, "step_s": step_s, **measured["timings"]}
        peak = _check_peak(device, state)
        _check_gradients(arm, measured, index)
        state["updates_completed"] += 1
        state["training_samples_seen"] += len(batch["text"])
        if index == 0:
            state["step_zero"] = {**measured, "learning_rate": lr, "timings": timing,
                                  "decode_gradient_finite_nonzero": arm != "F0"}
        for name, duration in timing.items():
            totals[name] += duration
        _record(journal, arm, "update", index, batch_size=len(batch["text"]), learning_rate=lr,
                **{**measured, "timings": timing}, peak_memory_allocated_bytes=peak)
        count = index + 1
        if count in {1, 10, 25, 50, 100, 150, TIMED_STEPS}:
            state["measured_step_seconds"] = totals["step_s"]
            _save(output, result)
            print(f"{arm}: {count}/{TIMED_STEPS} timed steps, mean {totals['step_s']/count:.3f} s", flush=True)

    stage_means = {name: duration / TIMED_STEPS for name, duration in totals.items()}
    state.update({"status": "complete", "mean_step_seconds": stage_means["step_s"],
                  "steps_per_hour": 3600 / stage_means["step_s"], "mean_stage_seconds": stage_means,
                  "data_loading_fraction": stage_means["data_loading_s"] / stage_means["step_s"]})
    if arm in {"F1", "F2"}:
        state["time_ratio_to_f0"] = state["mean_step_seconds"] / result["arms"]["F0"]["mean_step_seconds"]
    _save(output, result)
    if arm in {"F1", "F2"} and state["time_ratio_to_f0"] > 3:
        raise GateStop(f"{arm} step time was {state['time_ratio_to_f0']:.3f} times F0, above the frozen 3x limit.")


def _run_worker(output, deadline):
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    started = deadline - BUDGET_SECONDS
    try:
        import torch
        from omegaconf import OmegaConf
        from mld.utils.utils import set_seed

        result["phase"] = "host_preflight"
        memory = _host_memory()
        # Windows can grow its system-managed page file during dataset loading.
        # Keep the observed capacity and verify the full dataset after loading.
        memory["below_eager_dataset_floor"] = memory["commit_headroom_bytes"] < TRAIN_ARRAY_MIN_BYTES
        result["host_memory_before_load"] = memory
        _save(output, result)

        result["phase"] = "cuda_preflight"
        if not torch.cuda.is_available():
            raise GateStop("The registered CUDA environment is unavailable.")
        device = torch.device("cuda")
        free, total = torch.cuda.mem_get_info(device)
        result["gpu"] = {"name": torch.cuda.get_device_name(device), "free_bytes_before_load": free,
                         "total_bytes": total, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                         "float32_matmul_precision": torch.get_float32_matmul_precision()}
        training, teacher_cfg, paths, assets = _configured_models(output)
        result["assets"] = assets
        result["phase"] = "loader_and_teacher_setup"
        result["data_protocol"] = {"split": "train", "validation_split": "val", "workers": 0,
                                   "persistent_workers": False, "batch_size": 128, "shuffle": True,
                                   "precision": "float32", "seed": SEED,
                                   "caption_encoding": "UTF-8 (Python UTF-8 mode)",
                                   "stream": "reset before calibration in every arm, then continue into updates"}
        _save(output, result)
        _check_budget(deadline)
        set_seed(SEED)
        loader, teacher, student = _load_models_and_data(training, teacher_cfg, paths, device, result["data_protocol"])
        OmegaConf.save(training, output / "training-config.yaml")
        OmegaConf.save(teacher_cfg, output / "teacher-config.yaml")
        result["host_memory_after_load"] = _host_memory()
        _save(output, result)
        with (output / "observations.jsonl").open("x", encoding="utf-8") as journal:
            for arm in ARMS:
                _check_budget(deadline)
                _run_arm(training, teacher, student, loader, device, arm, result, output, journal, deadline)
                gc.collect()
                torch.cuda.empty_cache()

        _check_budget(deadline)
        slowest = max(result["arms"].values(), key=lambda arm: arm["mean_step_seconds"])
        result.update(status="complete", phase="finished", stopped_reason=None,
                      slowest_arm=slowest["arm"], steps_in_60_minutes_at_slowest_rate=math.floor(slowest["steps_per_hour"]),
                      elapsed_wall_seconds=time.monotonic() - started)
        _save(output, result)
        return 0
    except BaseException as error:
        result.update(status="blocked", stopped_reason=str(error), failure_type=type(error).__name__,
                      failure_traceback=traceback.format_exc(), elapsed_wall_seconds=time.monotonic() - started)
        _save(output, result)
        traceback.print_exc()
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior-startup", type=Path,
                        help="Charge a preserved failed loader startup to the same G0 budget")
    parser.add_argument("--worker-deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker_deadline is not None:
        return _run_worker(output, args.worker_deadline)

    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("result.json", "observations.jsonl", "training-config.yaml")):
        parser.error("Use a fresh output directory to preserve previous timing evidence.")
    started = time.monotonic()
    previous_seconds = 0.0
    if args.prior_startup is not None:
        previous = json.loads(args.prior_startup.read_text(encoding="utf-8"))
        if (previous["status"] != "blocked" or previous["gate_commit"] != GATE_COMMIT or previous["arms"]):
            parser.error("The prior startup must be a blocked attempt before calibration or timed updates.")
        previous_seconds = float(previous["elapsed_wall_seconds"])
        if not 0 <= previous_seconds < BUDGET_SECONDS:
            parser.error("The prior startup exhausted the G0 budget.")
    deadline = started + BUDGET_SECONDS - previous_seconds
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = {"status": "running", "phase": "start", "gate_commit": GATE_COMMIT, "code_commit": commit,
              "x1_trigger_commit": X1_TRIGGER_COMMIT, "arms": {}, "budget_seconds": BUDGET_SECONDS,
              "calibration_batches_per_arm": CALIBRATION_BATCHES, "timed_steps_per_arm": TIMED_STEPS,
              "peak_limit_bytes": PEAK_LIMIT_BYTES, "train_array_min_bytes": TRAIN_ARRAY_MIN_BYTES,
              "outputs": "disposable benchmark; no model, optimizer, or EMA checkpoint is written"}
    if args.prior_startup is not None:
        result["prior_startup"] = {"result": str(args.prior_startup.resolve()), "charged_seconds": previous_seconds}
    _save(output, result)
    command = [sys.executable, "-u", "-m", "k1_timing", "--output", str(output),
               "--worker-deadline", str(deadline)]
    try:
        completed = subprocess.run(command, timeout=max(0.0, deadline - time.monotonic()),
                                   env={**os.environ, "TOKENIZERS_PARALLELISM": "false", "PYTHONUTF8": "1"})
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if result["status"] in {"blocked", "complete"}:
            return completed.returncode
        raise RuntimeError(f"K1 worker exited {completed.returncode} before finalizing its result.")
    except BaseException as error:
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        result.update(status="blocked", failure_type=type(error).__name__, failure_traceback=traceback.format_exc(),
                      elapsed_wall_seconds=previous_seconds + time.monotonic() - started,
                      stopped_reason=("The supervisor enforced the 30-minute wall limit including setup and calibration."
                                      if isinstance(error, subprocess.TimeoutExpired) else str(error)))
        _save(output, result)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
