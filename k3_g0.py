"""K3 G0. Run from a directory containing the D1 deps, datasets and experiments_t2m.

python -X utf8 -u k3_g0.py preflight --out ../k3-g0-20261213
python -X utf8 -u k3_g0.py run --archive upstream.zip --out ../k3-g0-linux
Use git archive --format=zip 81c06368 -- mld configs test.py train_motionlcm.py
when the pinned commit isn't accessible on the compute node.
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from omegaconf import OmegaConf


MAX_TRAIN_HOURS = 36  # research gate 6ecfee6, tightened before GPU admission
UPSTREAM = "81c06368c17b056713deef2e9f6483f3172eea42"
TREE_HASH = "752f567f30479d20a0c0f9115ebb73537802e66807f1b74c6dd91a177c95689e"
PROBE_STEPS = 300
STUDENT_KEY = "denoiser.time_embedding.cond_proj.weight"
ASSETS = {
    "experiments_t2m/mld_humanml/mld_humanml.ckpt": "4d2d10f8d06a15cb1e02f6b8e00a37fe47942e43d0f89e752079ad63d4b6b486",
    "deps/t2m/t2m/Comp_v6_KLD01/meta/mean.npy": "0bdb5ba69a3a9e34d71990db15bc535ebc024c8d95ddb5574196f96058faa7d3",
    "deps/t2m/t2m/Comp_v6_KLD01/meta/std.npy": "6a5f7d60301c9465972fc225f8ad0ee8f957e7720431189123eb6d15873a9557",
    "deps/t2m/t2m/text_mot_match/model/finest.tar": "881e45bea6fb84b15eca6e7cdd75d602b58a72f2038c223ee96ab75d4f684ada",
    "deps/sentence-t5-large/pytorch_model.bin": "2def386bbfbe9b21b9b542730cf75d7136664252ed053fe77f6592a40b33df21",
    "deps/sentence-t5-large/2_Dense/pytorch_model.bin": "9d91f7029bfa97800fd84989a2c555a72d767c19634fbd1e34f4896f6c0a87f4",
    "deps/glove/our_vab_data.npy": "73ed9b73ee5bc5ab683661c132b9f98fe305672dffdf70ceeac1bc447543d668",
    "deps/glove/our_vab_idx.pkl": "d85dce83d2c27a92bb94bb51dc1f55a04fcaa328c359d23eccf648e296c16493",
    "deps/glove/our_vab_words.pkl": "fac88da1be6f00d36b72b88c9745c8ac35a94a7bd6ccf1fa3bab380faf8c2e0d",
    "datasets/humanml3d/Mean.npy": "26e136555dab04c94a129d446c26e6b9939cbf045fbf77bcf5462c1fb5a2001c",
    "datasets/humanml3d/Std.npy": "6565a65ed9b31e23c328829a309e1c482be8b85fd23b43d65451a9b19a917f40",
    "datasets/humanml3d/train.txt": "e3e6975099b19964ee085db3e1d1160365a27e275f4f2b3d37c8ef24cccf4ce9",
    "datasets/humanml3d/val.txt": "effa9e866f7c2bd3e5bb518600f95a5fd780a2dcf72c3cdb1e0caf5c93051e17",
    "datasets/humanml3d/test.txt": "b89bc7df558df6246840702d0976a5d37ecbc4f055642b5c99e509a2d85ac12e",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def stage(root, archive):
    """Resolve pinned imports before any import of mld, independent of local fork changes."""
    data = archive.read_bytes() if archive else subprocess.check_output(
        ["git", "archive", "--format=zip", UPSTREAM, "mld", "configs", "test.py", "train_motionlcm.py"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = sorted(k for k in z.namelist() if not k.endswith("/"))
        require(z.comment.decode("ascii") == UPSTREAM, "Not the pinned git archive")
        digest = hashlib.sha256()
        for k in names:
            content = z.read(k).replace(b"\r\n", b"\n")
            digest.update(k.encode() + b"\0" + hashlib.sha256(content).digest())
        require(digest.hexdigest() == TREE_HASH, "Changed MotionLCM code or configuration")
        root.mkdir(exist_ok=False)
        z.extractall(root, members=names)
    sys.path.insert(0, str(root))
    return hashlib.sha256(data).hexdigest()


def read_config(root):
    from mld.config import parse_args
    argv = sys.argv
    try:
        sys.argv = [argv[0], "--cfg", str(root / "configs/motionlcm_t2m.yaml")]
        return parse_args()
    finally:
        sys.argv = argv


def flatten(d, prefix=""):
    result = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict) and v:
            result.update(flatten(v, key + "."))
        else:
            result[key] = v
    return result


def check_config(root, out, cfg, epoch_steps=None, *, windows=False):
    baseline = read_config(root)
    effective = epoch_steps is not None
    if effective:
        # Expand exactly the fields derived by the upstream entrypoint.
        baseline.output_dir = cfg.output_dir  # run-specific timestamp
        baseline.DATASET.NFEATS, baseline.DATASET.NJOINTS = 263, 22
        baseline.model.denoiser.params.time_cond_proj_dim = baseline.TRAIN.unet_time_cond_proj_dim
        for name in ("max_train", "checkpointing", "validation"):
            baseline.TRAIN[name + "_steps"] = epoch_steps * baseline.TRAIN[name + "_epochs"]
    ref = flatten(OmegaConf.to_container(baseline, resolve=effective))
    active = flatten(OmegaConf.to_container(cfg, resolve=effective))
    require(set(ref) == set(active), "Added or removed configuration keys")
    table = {k: {"upstream": ref[k], "configured": active[k]} for k in sorted(ref)}
    changed = [k for k in table if ref[k] != active[k]]
    prefix = "effective" if effective else "config"
    write_json(out / f"{prefix}_comparison.json", {"differences": changed, "fields": table})
    if windows:
        import k3_windows as win
        win.check_overrides(active, changed)
    else:
        require(changed == ["FOLDER", "VAL.SPLIT"] and cfg.VAL.SPLIT == "val", "Non-gate override")
    OmegaConf.save(cfg, out / ("effective_config.yaml" if effective else "training_config.yaml"),
                   resolve=effective)
    return changed


def motion_bytes(split):
    """Lower bound from whole-caption entries only. No ndarray payloads are loaded."""
    import numpy as np
    root = Path("datasets/humanml3d")
    ids = (root / (split + ".txt")).read_text(encoding="utf8").splitlines()
    full, segments, size = 0, 0, 0
    for k in ids:
        with (root / "new_joint_vecs" / (k + ".npy")).open("rb") as f:
            require(np.lib.format.read_magic(f) == (1, 0), "Unexpected NPY version " + k)
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        n = shape[0]
        if not 40 <= n < 200:
            continue
        whole = False
        with (root / "texts" / (k + ".txt")).open(encoding="utf8") as f:
            for line in f:
                start, end = map(float, line.strip().split("#")[2:4])
                a = 0 if math.isnan(start) else start
                b = 0 if math.isnan(end) else end
                if a == b == 0:
                    whole = True
                elif 40 <= len(range(n)[int(20*a):int(20*b)]) < 200:
                    segments += 1
        if whole:
            full += 1
            size += math.prod(shape) * dtype.itemsize
    return {"ids": len(ids), "whole": full, "segments": segments, "records": full + segments,
            "whole_motion_bytes": size}


def host_capacity():
    if os.name == "nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("used_pct", ctypes.c_uint32)] + [
                (k, ctypes.c_uint64) for k in ("total_phys", "free_phys", "total_commit",
                                             "free_commit", "total_va", "free_va", "ext")]
        state = Memory()
        state.length = ctypes.sizeof(state)
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)), "Memory query failed")
        return {k: getattr(state, k) for k in ("total_phys", "free_phys", "total_commit", "free_commit")}
    info = {line.split(':')[0]: int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()}
    return {"total_phys": info["MemTotal"], "free_phys": info["MemAvailable"]}


def preflight(root, out, archive_hash, cfg, *, windows=False):
    changed = check_config(root, out, cfg, windows=windows)
    hashes = {k: sha256(k) for k in ASSETS}
    require(hashes == ASSETS, f"Asset SHA256 mismatch: {[k for k in ASSETS if hashes[k] != ASSETS[k]]}")
    data = {name: motion_bytes(name) for name in ("train", "val")}
    mem = host_capacity()
    spawn_lower = sum((stage.NUM_WORKERS + 1) * data[stage.SPLIT]["whole_motion_bytes"]
                      for stage in (cfg.TRAIN, cfg.VAL))
    blocked = os.name == "nt" and spawn_lower > mem["free_commit"]
    steps = math.ceil(data["train"]["records"] / cfg.TRAIN.BATCH_SIZE)
    versions = {}
    for name in ("numpy", "scipy", "torch", "torchvision", "transformers", "diffusers",
                 "sentence-transformers", "omegaconf", "huggingface-hub", "swanlab", "torchmetrics", "tensorboard"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    report = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(), "upstream": UPSTREAM,
        "source_tree_sha256": TREE_HASH, "archive_sha256": archive_hash,
        "harness_sha256": sha256(__file__), "host": platform.node(), "os": platform.system(),
        "python": platform.python_version(), "versions": versions, "assets_sha256": hashes,
        "config_differences": changed, "metadata_only": data,
        "expected_steps_per_epoch": steps, "expected_steps_total": steps * cfg.TRAIN.max_train_epochs,
        "max_s_per_step_excluding_overhead": MAX_TRAIN_HOURS * 3600 / (steps * cfg.TRAIN.max_train_epochs),
        "memory_bytes": mem, "windows_spawn_lower_bound_bytes": spawn_lower,
        "spawn_arithmetic": "train whole motions x (8 + 1) + val whole motions x (12 + 1). "
                            "Excludes segments, captions, Python, weights and transient serialization.",
        "windows_commit_insufficient": blocked, "training_started": False,
        "split_scope": "Only train/val headers and captions scanned here. test.txt SHA256 checked. "
                       "Upstream get_dataset later constructs a tiny sample set from TEST.SPLIT "
                       "as initialization, without model evaluation on test.",
    }
    if windows:
        import k3_windows as win
        report.update(windows_4070s=True, gate_commit=win.GATE, gate_sha256=win.GATE_SHA256,
                      windows_harness_sha256=sha256(win.__file__), worker_overrides=win.WORKERS,
                      spawn_arithmetic="One train and one val whole-motion copy. No spawned workers. "
                                       "Excludes segments, captions, Python, weights and transient allocations.")
    write_json(out / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report



def instrument(root):
    """Insert only observation points, a checkpoint readout and the bounded probe return."""
    src = (root / "train_motionlcm.py").read_text(encoding="utf8")
    anchors = {
        "    max_rp1, min_fid = validation()":
            ("    probe.before_validation(cfg, train_dataloader, val_dataloader, unet, "
             "target_unet, teacher_unet, optimizer, solver, dataset)\n"),
        "    progress_bar = tqdm(range(0, cfg.TRAIN.max_train_steps)":
            "    probe.after_validation(base_model, unet, max_rp1, min_fid)\n",
        "    while True:\n        for step, batch in enumerate(train_dataloader):":
            "    probe.start()\n",
        "            batch = move_batch_to_device(batch, device)": "            probe.loaded()\n",
        "            # Encode motions to latents": "            probe.mark('transfer')\n",
        "            prompt_embeds = text_encoder(text)": "            probe.mark('vae')\n",
        "            # Sample noise that we'll add": "            probe.mark('text')\n",
        "            # Get online LCM prediction": "            probe.mark('schedule')\n",
        "            # Use the ODE solver": "            probe.mark('student_online')\n",
        "            # Get target LCM prediction": "            probe.mark('teacher_with_ddim')\n",
        "            # Calculate loss": "            probe.mark('student_target')\n",
        "            optimizer.step()": "            probe.mark('loss_backward_clip')\n",
        "            progress_bar.update(1)": "            probe.mark('optimizer_ema')\n",
        "            if global_step >= cfg.TRAIN.max_train_steps:":
            ("            if probe.finished(global_step, logs, bsz):\n"
             "                writer.close()\n"
             "                return\n"),
    }
    for anchor, hook in anchors.items():
        require(src.count(anchor) == 1, f"Unexpected training anchor: {anchor}")
        src = src.replace(anchor, hook + anchor)
    return src


class Probe:
    def __init__(self, root, out, torch, report, started):
        self.root, self.out, self.torch, self.report, self.started = root, out, torch, report, started
        self.rows = []
        self.checkpoint = out / "step0.ckpt"

    def sync_time(self):
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def before_validation(self, cfg, train, val, online, target, teacher, optimizer, solver, dataset):
        """After official step-count expansion, before any training step."""
        self.cfg = cfg
        t = self.torch
        self.epoch_steps = len(train)
        require(cfg.TRAIN.max_train_steps == len(train)*1000, "Changed scheduler horizon")
        require(cfg.TRAIN.checkpointing_steps == cfg.TRAIN.validation_steps == 50*len(train),
                "Changed upstream validation/save cadence")
        require(cfg.model.scheduler.num_inference_steps == 1, "Changed in-training validation")
        windows = self.report.get("windows_4070s", False)
        expected_loaders = (0, 0, False, False) if windows else (8, 12, True, True)
        require((train.num_workers, val.num_workers, train.persistent_workers, val.persistent_workers)
                == expected_loaders and train.batch_size == 128 and val.batch_size == 32,
                "Wrong loader settings")
        for name, loader in (("train", train), ("val", val)):
            expected = self.report["metadata_only"][name]["records"]
            require(len(loader.dataset) == expected, f"{name} record count is {len(loader.dataset)} vs {expected}")
        require(isinstance(optimizer, t.optim.AdamW), "Optimizer mismatch")
        require(all(p.dtype == t.float32 for m in (teacher, online, target) for p in m.parameters()),
                "Unexpected denoiser precision")
        for student in (online, target):
            weights = student.state_dict()
            original = teacher.state_dict()
            require(set(weights) - set(original) == {STUDENT_KEY.removeprefix("denoiser.")},
                    "Unexpected non-teacher parameters")
            require(all(t.equal(v, weights[k]) for k, v in original.items()),
                    "Student did not copy all teacher weights")
        check_config(self.root, self.out, cfg, len(train), windows=windows)
        self.runtime = {
            "cuda": t.version.cuda, "gpu": t.cuda.get_device_name(0),
            "seed": cfg.SEED_VALUE, "teacher_initialized": True, "precision": "float32",
            "tf32_matmul": t.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": t.backends.cudnn.allow_tf32,
            "optimizer": type(optimizer).__name__, "optimizer_defaults": optimizer.defaults,
            "train_steps": cfg.TRAIN.max_train_steps, "batches_per_epoch": self.epoch_steps,
            "val_every_steps": cfg.TRAIN.validation_steps,
            "checkpoint_every_steps": cfg.TRAIN.checkpointing_steps,
            "ddim_timesteps": solver.ddim_timesteps.tolist(), "training_validation_steps": 1,
            "latent_cache": False, "text_cache": False,
            "tiny_init_only": {"split": cfg.TEST.SPLIT, "records": len(dataset._sample_set),
                               "inference_on_test": False},
            "train_records": len(train.dataset), "val_records": len(val.dataset),
            "training_validation_split": cfg.VAL.SPLIT,
        }
        if windows:
            self.runtime.update(windows_4070s=True, workers=self.report["worker_overrides"],
                                gate_commit=self.report["gate_commit"], gate_sha256=self.report["gate_sha256"],
                                host_memory_after_load=host_capacity())
        write_json(self.out / "effective_runtime.json", self.runtime)
        self.val_start = self.sync_time()

    def after_validation(self, model, online, rp1, fid):
        # Upstream has reattached the online model, which still has its step-zero weights.
        before = self.sync_time()
        self.val_seconds = before - self.val_start
        require(model.denoiser is online, "Wrong student selected")
        checkpoint = dict(state_dict=model.state_dict())
        model.on_save_checkpoint(checkpoint)
        require(STUDENT_KEY in checkpoint["state_dict"], "No guidance conditioning")
        self.torch.save(checkpoint, self.checkpoint)
        self.save_seconds = self.sync_time() - before
        self.runtime.update({"val0_one_step": {"rp1": float(rp1), "fid": float(fid)},
                             "step0_sha256": sha256(self.checkpoint),
                             "peak_before_train_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                             "peak_before_train_reserved_bytes": self.torch.cuda.max_memory_reserved()})
        write_json(self.out / "effective_runtime.json", self.runtime)
        self.torch.cuda.reset_peak_memory_stats()

    def start(self):
        self.trace = (self.out / "steps.jsonl").open("x", encoding="utf8")
        self.last = self.wait_start = self.sync_time()

    def mark(self, phase):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((phase, event))

    def loaded(self):
        self.wait = time.perf_counter() - self.wait_start
        self.events = []
        self.mark("begin")

    def finished(self, step, logs, n):
        end = self.sync_time()
        seconds = end - self.last
        phases = {name: a.elapsed_time(b)/1000 for (_, a), (name, b) in zip(self.events, self.events[1:])}
        phases.update(data_wait=self.wait, other=seconds - self.wait - sum(phases.values()))
        require(math.isfinite(logs["loss"]), f"Nonfinite loss on step {step}")
        row = {"step": step, "batch": n, **logs, "seconds": seconds, "phase_seconds": phases}
        self.rows.append(row)
        self.trace.write(json.dumps(row, allow_nan=False) + "\n")
        self.trace.flush()
        if step < PROBE_STEPS:
            self.last = end
            self.wait_start = time.perf_counter()
            return False
        self.trace.close()
        require(len(self.rows) == PROBE_STEPS, "Unexpected probe length")
        wall = sum(r["seconds"] for r in self.rows)
        loss = [r["loss"] for r in self.rows]
        by_phase = {k: sum(r["phase_seconds"][k] for r in self.rows) for k in phases}
        total = self.cfg.TRAIN.max_train_steps
        checks = total // self.cfg.TRAIN.validation_steps
        # Only the first batch starts persistent workers. Count this startup once.
        steady = (wall - self.rows[0]["seconds"]) / (PROBE_STEPS-1)
        train_s = self.rows[0]["seconds"] + (total-1)*steady
        setup_s = self.val_start - self.started
        # Include all 20 periodic validations + step 0, 20 regular saves, both
        # optional best saves on every check, and the final upstream checkpoint.
        estimate = setup_s + train_s + (checks+1)*self.val_seconds + (checks*3+1)*self.save_seconds
        summary = {
            **self.runtime, "probe_steps": PROBE_STEPS, "finite_loss": all(map(math.isfinite, loss)),
            "loss_min": min(loss), "loss_max": max(loss), "loss_first": loss[0], "loss_last": loss[-1],
            "timed_seconds": wall, "mean_s_per_step": wall/PROBE_STEPS, "mean_s_steps_2_to_300": steady,
            "phase_seconds": by_phase, "phase_share": {k: v/wall for k, v in by_phase.items()},
            "timing_method": "Host batch wait, CUDA stream event deltas, residual logging and host overhead.",
            "peak_train_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "peak_train_reserved_bytes": self.torch.cuda.max_memory_reserved(),
            "setup_s": setup_s, "step0_one_step_validation_s": self.val_seconds,
            "checkpoint_s": self.save_seconds, "estimated_train_only_h": train_s/3600,
            "estimated_total_h": estimate/3600,
            "estimate_equation": "setup + step1 + (total-1)*mean(2..300) + 21*val0 + 61*save",
            "all_steps_mean_times_total_h": wall/PROBE_STEPS*total/3600,
        }
        write_json(self.out / "timing.json", summary)
        return True

def execute_probe(root, out, cfg, report):
    """Only launched by the one-hour supervisor in a separate process."""
    started = time.perf_counter()
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "A single allocated GPU must be visible")
    source = instrument(root)
    (out / "instrumented.py").write_text(source, encoding="utf8")
    namespace = {"__name__": "k3_training", "__file__": str(root / "train_motionlcm.py"),
                 "probe": Probe(root, out, torch, report, started)}
    exec(compile(source, namespace["__file__"], "exec"), namespace)
    namespace["parse_args"] = lambda: cfg
    namespace["main"]()


def evaluate_step0(root, out):
    """Fresh process so the 4-step probe never changes training RNG, loader state or mode."""
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "A single allocated GPU must be visible")
    timing = json.loads((out / "timing.json").read_text(encoding="utf8"))
    require(timing["step0_sha256"] == sha256(out / "step0.ckpt"), "Step-0 hash mismatch")
    cfg = read_config(root)
    cfg.TEST_FOLDER = str(out / "eval")
    cfg.TEST.CHECKPOINTS = str(out / "step0.ckpt")
    cfg.TEST.SPLIT = "val"
    cfg.TEST.REPLICATION_TIMES = 1
    cfg.TEST.DO_MM_TEST = False
    cfg.model.scheduler.num_inference_steps = 4
    if os.name == "nt":  # D1 amendment applies only to the independent evaluation
        cfg.TEST.NUM_WORKERS = 0
        cfg.TEST.PERSISTENT_WORKERS = False
    sched = cfg.model.scheduler
    timesteps = list(sched.params.timesteps_step_map[4])
    require(timesteps == [699, 399, 299, 299] and sched.cfg_step_map[4] == 13.5, "Wrong sampler")
    path = root / "test.py"
    namespace = {"__name__": "k3_eval", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf8"), str(path), "exec"), namespace)
    namespace["parse_args"] = lambda: cfg
    namespace["main"]()
    metrics = json.loads((Path(cfg.output_dir) / "metrics.json").read_text(encoding="utf8"))
    result = {"seed": cfg.SEED_VALUE, "steps": 4, "split": "val", "timesteps": timesteps,
              "guidance": sched.cfg_step_map[4], "workers": cfg.TEST.NUM_WORKERS,
              "checkpoint_sha256": timing["step0_sha256"],
              "fid": metrics["Metrics/FID/mean"], "r3": metrics["Metrics/R_precision_top_3/mean"],
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    write_json(out / "step0_val4.json", result)


def supervised(out, archive, started, *, windows=False):
    """One-hour cap includes preflight, timing, and the independent step-0 evaluation."""
    import signal
    for action in ("_train", "_evaluate"):
        cmd = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()), action,
               "--archive", str(archive), "--out", str(out)]
        if windows:
            cmd.append("--windows-4070s")
        # The exclusive gpu_wait launcher owns the process group. Its GNU
        # timeout covers imports, preflight and both children. Preserve the
        # scheduler lock descriptors and never detach the allocated workload.
        if os.name == "posix" and os.environ.get("K3_FENCED_G0") == "1":
            require(os.environ.get("MOFENG_LEASE_PROTOCOL") == "1" and
                    os.getpgrp() == os.getppid() and os.getsid(0) == os.getpgrp(),
                    "Expected a dedicated gpu_wait / timeout session")
            rc = subprocess.call(cmd, close_fds=False)
            require(rc == 0, f"{action} failed with code {rc}")
            continue
        child = subprocess.Popen(cmd, start_new_session=(os.name == "posix"))
        try:
            rc = child.wait(timeout=max(0, 3600 - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(child.pid, signal.SIGKILL)
            else:
                subprocess.run(["taskkill.exe", "/F", "/T", "/PID", str(child.pid)], check=False)
            child.wait()
            raise RuntimeError("K3 G0 exceeded 3600 s") from None
        require(rc == 0, f"{action} failed with code {rc}")
    result = json.loads((out / "timing.json").read_text(encoding="utf8"))
    result["step0_val4"] = json.loads((out / "step0_val4.json").read_text(encoding="utf8"))
    result["wall_seconds"] = time.monotonic() - started
    result["upstream"] = UPSTREAM
    result["max_train_hours"] = MAX_TRAIN_HOURS
    result["config_differences"] = ["FOLDER", "VAL.SPLIT"]
    if windows:
        import k3_windows as win
        for prefix in ("config", "effective"):
            changes = json.loads((out / f"{prefix}_comparison.json").read_text(encoding="utf8"))
            require(changes["differences"] == win.DIFFERENCES, "Missing loader amendment evidence")
        result["config_differences"] = win.DIFFERENCES
        require(result["train_steps"] == 192000 and result["seed"] == 1234
                and result["step0_val4"]["workers"] == 0 and result["gpu"] == win.DEVICE,
                "Incorrect 4070S runtime")
    result["verdict"] = "PASS" if (result["wall_seconds"] <= 3600 and result["estimated_total_h"] <= MAX_TRAIN_HOURS
                                    and result["finite_loss"]) else "BLOCKERS"
    write_json(out / "result.json", result)
    print(json.dumps(result), flush=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "_train", "_evaluate"))
    parser.add_argument("--archive", type=Path, help="Pinned git archive ZIP")
    parser.add_argument("--out", type=Path, required=True, help="A new output directory for each run")
    parser.add_argument("--windows-4070s", action="store_true", help="Gate 7019c0e, local seed 1234 only")
    args = parser.parse_args()
    if args.windows_4070s:
        import k3_windows as win
        require(sys.platform == "win32", "Windows amendment unavailable on this platform")
        if args.action == "run":
            # The Windows watchdog includes preflight, not only the two CUDA children.
            # Losing the supervisor also closes its kill-on-close Job object.
            import threading
            timer = threading.Timer(max(0, 3600 - (time.monotonic() - started)), os._exit, (124,))
            timer.daemon = True
            timer.start()
            try:
                with win.lease() as admission:
                    return run(args, started, admission)
            finally:
                timer.cancel()
        if args.action in ("_train", "_evaluate"):
            win.join()
    elif os.name == "nt":
        require(args.action == "preflight", "Windows GPU use requires the explicit --windows-4070s gate")
    return run(args, started)


def run(args, started, admission=None):
    import tempfile
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive = args.archive.resolve() if args.archive else None
    if args.action == "run":
        require(not any(out.iterdir()), "Choose an empty G0 output directory")
        if admission is not None:
            write_json(out / "admission.json", admission)
        if archive is None:
            archive = out / "upstream.zip"
            subprocess.run(["git", "archive", "--format=zip", f"--output={archive}", UPSTREAM,
                            "mld", "configs", "test.py", "train_motionlcm.py"], check=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp) / "upstream"
        archive_hash = stage(root, archive)
        cfg = read_config(root)
        cfg.FOLDER = str(out / "raw")
        cfg.VAL.SPLIT = "val"
        if args.windows_4070s:
            import k3_windows as win
            win.configure(cfg)
        compile(instrument(root), "instrumented.py", "exec")
        if args.action in ("_train", "_evaluate"):
            check = json.loads((out / "preflight.json").read_text(encoding="utf8"))
            require(check["archive_sha256"] == archive_hash and check["harness_sha256"] == sha256(__file__),
                    "Changed code since preflight")
            if args.windows_4070s:
                require(check["windows_harness_sha256"] == sha256(win.__file__)
                        and check["windows_4070s"] and check["gate_commit"] == win.GATE, "Windows harness drift")
            require(not check["windows_commit_insufficient"], "Windows commit below required capacity")
            if args.action == "_train":
                execute_probe(root, out, cfg, check)
            else:
                evaluate_step0(root, out)
            return
        report = preflight(root, out, archive_hash, cfg, windows=args.windows_4070s)
        if args.action == "run":
            require(not report["windows_commit_insufficient"], "Windows commit below required capacity")
            supervised(out, archive, started, windows=args.windows_4070s)


if __name__ == "__main__":
    main()
