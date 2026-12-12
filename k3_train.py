"""K3 official distillation, one GPU and seed per gpu_wait.py job, no test evaluation.

python -X utf8 -u k3_train.py --archive upstream.zip --g0 /path/to/k3-g0-20261213 \
    --out /path/to/k3-20261213/seed-1234 --seed 1234

Only the Windows amendment accepts --windows-4070s --seed 1234 and a
seed1234-4070s output folder. Add --resume only after verifying a continuation.
Reusing this exact command after interruption requires a verified continuation.
A weights-only restart, a fresh budget and another G1 evaluation are forbidden.
"""
import time
STARTED = time.time()
STARTED_MONO = time.monotonic()

import argparse
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from omegaconf import OmegaConf

import k3_g0 as g0
import k3_train_state as recovery
from k3_g0 import require, sha256, write_json


HOURS = g0.MAX_TRAIN_HOURS
SEEDS = (1234, 4321, 2026)
# SHA-256 over the Git blob, not a Windows CRLF checkout:
# git show 6ecfee6:pilots/k3-redistill/GATE.md | sha256sum
GATE_SHA256 = "36f38e319a7e7cb969197a1597851b54ce93001882fd420f9046ee25126ce736"
# EXPERIMENT_TRACKER.md, WIN-X4K3-1524 §3. Only a seed's own G1 can stop it.
G1_CLARIFICATION = "231885dc84c866cf652508143de5639c4fd8ae48"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def event(out, kind, **fields):
    row = {"at": time.time(), "event": kind, **fields}
    with (out / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    print("K3", json.dumps(row, allow_nan=False), flush=True)


def measure_occupancy():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    require(gpu and "," not in gpu, "Expected exactly one leased device")

    def query(flag, fields):
        command = ["nvidia-smi", "-i", gpu, f"--query-{flag}={fields}", "--format=csv,noheader,nounits"]
        rows = subprocess.check_output(command, text=True, timeout=15).strip().splitlines()
        return [[s.strip() for s in row.split(",")] for row in rows if row.strip()]

    (device,) = query("gpu", "index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu")
    other = []
    mine = 0
    for pid, mib in query("compute-apps", "pid,used_gpu_memory"):
        if int(pid) == os.getpid():
            mine = int(mib)
        else:
            other.append(int(mib))
    return {"at": time.time(), "gpu_index": int(device[0]), "uuid": device[1], "gpu_name": device[2],
            "used_mib": int(device[3]), "free_mib": int(device[4]), "total_mib": int(device[5]),
            "utilization_pct": int(device[6]), "self_mib": mine, "other_compute_mib": sorted(other),
            "other_compute_count": len(other), "shared_at_observation": bool(other),
            "slot_mib": int(os.environ.get("MOFENG_CUDA_SLOT_MIB", "0")) or None}


def exclusive_lease(observed=None):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(os.environ.get("MOFENG_LEASE_PROTOCOL") == "1"
            and gpu.startswith("GPU-") and "," not in gpu and len(gpu.split()) == 1
            and "MOFENG_CUDA_SLOT_MIB" not in os.environ,
            "K3 requires one exclusive gpu_wait.py lease, with no shared slot")
    if observed is not None:
        require(observed["uuid"] == gpu and observed["other_compute_count"] == 0
                and observed["slot_mib"] is None
                and str(observed["gpu_index"]) == os.getenv("MOFENG_GPU_INDEX", str(observed["gpu_index"])),
                "The allocated GPU is not exclusive at startup or does not match the lease")


def verified_g0(folder, *, windows=False):
    r, pre = read(folder / "result.json"), read(folder / "preflight.json")
    require(pre["harness_sha256"] == sha256(g0.__file__), "K3 G0 harness hash mismatch")
    differences = ["FOLDER", "VAL.SPLIT"]
    if windows:
        import k3_windows as win
        differences = win.DIFFERENCES
        require(sys.platform == "win32" and pre["os"] == "Windows" and pre["windows_4070s"]
                and pre["windows_harness_sha256"] == sha256(win.__file__)
                and pre["gate_commit"] == r["gate_commit"] == win.GATE
                and pre["gate_sha256"] == r["gate_sha256"] == win.GATE_SHA256
                and r["windows_4070s"] and r["gpu"] == win.DEVICE and r["seed"] == 1234
                and r["train_steps"] == 192000 and r["batches_per_epoch"] == 192
                and r["step0_val4"]["workers"] == 0 and r["step0_val4"]["seed"] == 1234
                and pre["worker_overrides"] == r["workers"] == win.WORKERS
                and pre["config_differences"] == differences, "Wrong 4070S G0")
        for phase in ("config", "effective"):
            record = read(folder / f"{phase}_comparison.json")
            active = {key: v["configured"] for key, v in record["fields"].items()}
            changed = [k for k, v in record["fields"].items() if v["configured"] != v["upstream"]]
            win.check_overrides(active, changed)
    require(r["upstream"] == g0.UPSTREAM and pre["source_tree_sha256"] == g0.TREE_HASH
            and r["verdict"] == "PASS" and r["probe_steps"] == 300 and r["finite_loss"] is True
            and r["max_train_hours"] == HOURS == 36 and r["wall_seconds"] <= 3600 and r["estimated_total_h"] <= HOURS
            and r["config_differences"] == differences
            and r["step0_val4"]["split"] == "val" and r["step0_val4"]["steps"] == 4
            and pre["assets_sha256"] == g0.ASSETS, "K3 G0 has not passed")
    return r, pre


def instrument(root):
    # Keep initialization, the full update, validation, online/EMA semantics,
    # 50-epoch checkpoints, optional bests and checkpoint-last intact.
    source = (root / "train_motionlcm.py").read_text(encoding="utf8")
    changes = [
        ("    max_rp1, min_fid = validation()",
         """    restored = k3.prepare(cfg, dataset, train_dataloader, val_dataloader, base_model,
                          unet, target_unet, teacher_unet, optimizer, lr_scheduler)
    if restored is None:
        max_rp1, min_fid = validation()
    else:
        global_step, max_rp1, min_fid = restored"""),
        ("    while True:\n        for step, batch in enumerate(train_dataloader):",
         """    if global_step:
        progress_bar.update(global_step)
    while True:
        for step, batch in enumerate(train_dataloader):
            k3.guard(global_step)"""),
        ("            if global_step % cfg.TRAIN.validation_steps == 0:",
         """            if global_step % cfg.TRAIN.validation_steps == 0:
                k3.snapshot(global_step, save_path)"""),
        ("            if global_step >= cfg.TRAIN.max_train_steps:",
         """            k3.observe(global_step, logs, max_rp1, min_fid)
            if global_step >= cfg.TRAIN.max_train_steps:"""),
        ("                exit(0)",
         """                k3.completed(global_step, save_path)
                writer.close()
                return"""),
    ]
    for old, new in changes:
        require(source.count(old) == 1, "Unexpected upstream source: " + old)
        source = source.replace(old, new)
    return source


def check_recipe(root, cfg, folder, epoch_size, seed, *, windows=False):
    ref = g0.read_config(root)
    ref.output_dir = cfg.output_dir
    ref.DATASET.NFEATS, ref.DATASET.NJOINTS = 263, 22
    ref.model.denoiser.params.time_cond_proj_dim = ref.TRAIN.unet_time_cond_proj_dim
    for name in ("max_train", "checkpointing", "validation"):
        ref.TRAIN[name + "_steps"] = epoch_size * ref.TRAIN[name + "_epochs"]
    before, after = [g0.flatten(OmegaConf.to_container(x, resolve=True)) for x in (ref, cfg)]
    require(before.keys() == after.keys(), "Unexpected configuration keys")
    diff = {k: [before[k], after[k]] for k in sorted(before) if before[k] != after[k]}
    if windows:
        import k3_windows as win
        require(seed == 1234, "Incorrect Windows seed")
        win.check_overrides(after, diff)
    else:
        require(set(diff) <= {"FOLDER", "SEED_VALUE", "VAL.SPLIT"} and cfg.SEED_VALUE == seed
                and cfg.VAL.SPLIT == "val", f"Unexpected overrides {diff}")
    write_json(folder / "recipe.json", {"differences": diff, "effective": after})


def evaluate_g1(root, folder, checkpoint, expected_count, windows=False):
    # Independent upstream evaluation in the same allocator and GPU lease. All
    # Python/NumPy/CPU/CUDA RNG states will be restored by the caller.
    cfg = g0.read_config(root)
    cfg.TEST_FOLDER = str(folder / "val4")
    cfg.TEST.CHECKPOINTS = str(checkpoint)
    cfg.TEST.SPLIT = "val"
    cfg.TEST.REPLICATION_TIMES = 1
    cfg.TEST.DO_MM_TEST = False
    if windows:
        cfg.TEST.NUM_WORKERS = 0
        cfg.TEST.PERSISTENT_WORKERS = False
    cfg.model.scheduler.num_inference_steps = 4
    sch = cfg.model.scheduler
    require(cfg.SEED_VALUE == 1234 and list(sch.params.timesteps_step_map[4]) == [699, 399, 299, 299]
            and sch.cfg_step_map[4] == 13.5, "Incorrect G1 sampling")
    path = root / "test.py"
    ns = {"__name__": "k3_g1_val", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf8"), str(path), "exec"), ns)
    original = ns["test_one_epoch"]

    def checked(model, loader, device):
        require(cfg.TEST.SPLIT == "val" and len(loader.dataset) == expected_count
                and loader.num_workers == (0 if windows else 12)
                and loader.persistent_workers == (not windows) and loader.batch_size == 32,
                "Unexpected G1 validation set")
        return original(model, loader, device)

    ns["parse_args"] = lambda: cfg
    ns["test_one_epoch"] = checked
    ns["main"]()
    file = Path(cfg.output_dir) / "metrics.json"
    values = read(file)
    return {"fid": values["Metrics/FID/mean"], "r3": values["Metrics/R_precision_top_3/mean"],
            "metrics": str(file.relative_to(folder)), "generation_seed": 1234, "split": "val",
            "records": expected_count, "timesteps": [699, 399, 299, 299], "guidance": 13.5}


def healthy(fid, r3):
    return math.isfinite(fid) and math.isfinite(r3) and fid < 1.0 and r3 > 0.70


class EarlyStop(Exception):
    pass


def valid_g1(record, entry):
    """Validate this seed's own completed G1 decision before launch or recovery."""
    if not isinstance(record, dict):
        return False
    expected = {"training_seed": entry["seed"], "g0_sha256": entry["g0_sha256"], "gate_sha256": entry["gate_sha256"],
                "generation_seed": 1234, "split": "val", "step": entry["g1_step"],
                "records": entry["val_records"], "timesteps": [699, 399, 299, 299], "guidance": 13.5}
    if any(record.get(k) != value for k, value in expected.items()):
        return False
    fid, r3 = record.get("fid"), record.get("r3")
    digest = record.get("checkpoint_sha256")
    return (type(fid) in (int, float) and type(r3) in (int, float)
            and math.isfinite(fid) and math.isfinite(r3) and 0 <= r3 <= 1
            and isinstance(digest, str) and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            and record.get("pass") is healthy(fid, r3))


class Run:
    def __init__(self, root, out, entry, attempt, result, pre):
        self.root, self.out, self.entry = root, out, entry
        self.windows = entry.get("windows_4070s", False)
        self.attempt, self.g0_result, self.pre = attempt, result, pre
        self.folder = out / f"attempt-{attempt:03d}"
        self.folder.mkdir()
        self.progress = 0
        self.restore_count = 0
        self.g1_passed = False

    def guard(self, step):
        if time.time() >= self.entry["deadline"]:
            raise TimeoutError("36-hour run budget elapsed")
        require(step < self.total // 10 or self.g1_passed, "G1 has not passed")

    def prepare(self, cfg, dataset, train, val, model, online, target, teacher, optimizer, scheduler):
        import torch
        self.cfg, self.train, self.val = cfg, train, val
        self.target, self.optimizer, self.scheduler = target, optimizer, scheduler
        self.total, self.period = cfg.TRAIN.max_train_steps, cfg.TRAIN.validation_steps
        require(self.total == self.g0_result["train_steps"] == len(train) * 1000
                and self.period == cfg.TRAIN.checkpointing_steps == len(train) * 50
                and len(train) == self.g0_result["batches_per_epoch"], "Incorrect schedule")
        for key, loader, nw, bs in (("train", train, 8, 128), ("val", val, 12, 32)):
            require(loader.num_workers == (0 if self.windows else nw) and loader.batch_size == bs
                    and loader.persistent_workers == (not self.windows)
                    and len(loader.dataset) == self.pre["metadata_only"][key]["records"], f"{key} drift")
        check_recipe(self.root, cfg, self.folder, len(train), self.entry["seed"], windows=self.windows)
        for student in (online, target):
            state = student.state_dict()
            require(all(torch.equal(state[k], p) for k, p in teacher.state_dict().items())
                    and int(torch.count_nonzero(state["time_embedding.cond_proj.weight"])) == 0,
                    "Teacher initialization mismatch")
        event(self.out, "initialized", attempt=self.attempt, total=self.total, period=self.period,
              output=cfg.output_dir, tiny_init_only={"split": cfg.TEST.SPLIT, "count": len(dataset._sample_set)},
              evaluation_split=cfg.VAL.SPLIT, torch=torch.__version__, cuda=torch.version.cuda)

        saved = None
        if self.attempt > 1:
            manifest = read(self.out / "continuation.json")
            saved, official = recovery.read_continuation(self.out, manifest)
            self.progress = saved["step"]
            require(saved["identity"] == self.entry and 0 < self.progress < self.total
                    and saved["validation_index"] * self.period == self.progress, "Wrong continuation")
            require(self.latest() <= self.progress, "An already recorded snapshot would be repeated")
            recovery.restore_models(official, saved, model, online, target, optimizer, scheduler)
        epoch = self.progress // len(train)
        if self.windows:
            # With zero workers each epoch iterator draws from the main RNG.
            # Do not replace the iterator's seed generator on continuation.
            require(all(not loader.drop_last and loader.generator is None
                        and getattr(loader.sampler, "generator", None) is None for loader in (train, val))
                    and (saved is None or saved["train_workers"] == saved["val_workers"] == []),
                    "Unexpected zero-worker continuation")
        else:
            recovery.observe(train, self.folder / "train-workers", 50, epoch, saved and saved["train_workers"])
            # Validation runs once before training, then every 50 epochs.
            recovery.observe(val, self.folder / "val-workers", 1, 1 + epoch//50 if saved else 0,
                             saved and saved["val_workers"])
        if saved is None:
            self.guard(0)
            return None

        recovery.restore_rng(saved["main_rng"], cuda=True)
        self.restore_count = read(self.out / "status.json")["restore_count"] + 1
        event(self.out, "restored", attempt=self.attempt, step=self.progress,
              restore_count=self.restore_count, source=str(official))
        if self.progress >= self.total // 10:
            self.health_check(allow_run=self.progress == self.total // 10)
        self.guard(self.progress)
        return self.progress, saved["best_rp1"], saved["best_fid"]

    def latest(self):
        return max((read(p)["step"] for p in self.out.glob("snapshot-*.json")), default=0)

    def snapshot(self, step, path):
        # The official checkpoint was just closed; capture its provenance before validation.
        import torch
        self.official = Path(path).resolve()
        require(self.official.name == f"checkpoint-{step}.ckpt"
                and self.official.is_relative_to(self.out), "Unexpected snapshot path")
        self.official_sha = sha256(self.official)
        if step % (self.total // 10):
            return
        pct = step * 100 // self.total
        record = {"step": step, "percentage": pct, "training_seed": self.entry["seed"],
                  "checkpoint": str(self.official.relative_to(self.out)), "sha256": self.official_sha,
                  "observation": local_observation() if self.windows else measure_occupancy(),
                  "attempt": self.attempt,
                  "elapsed_seconds": time.time() - self.entry["started"], "restore_count": self.restore_count,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        file = self.out / f"snapshot-{pct:03d}.json"
        require(not file.exists(), "Refusing to replace an existing 10% snapshot")
        write_json(file, record)
        event(self.out, "snapshot", **record)

    def health_check(self, allow_run):
        import torch
        snap = read(self.out / "snapshot-010.json")
        checkpoint = self.out / snap["checkpoint"]
        require(snap["step"] == self.total // 10 and sha256(checkpoint) == snap["sha256"],
                "10% checkpoint does not match")
        identity = {"training_seed": self.entry["seed"], "g0_sha256": self.entry["g0_sha256"],
                    "gate_sha256": self.entry["gate_sha256"],
                    "checkpoint_sha256": snap["sha256"], "step": snap["step"]}
        receipt, started = self.out / "g1.json", self.out / "g1_started.json"
        if not receipt.exists():
            require(allow_run and not started.exists(), "Missing or interrupted G1 evaluation")
            evaluation_started = time.monotonic()
            write_json(started, {**identity, "started": time.time()})
            event(self.out, "g1_start", **identity)
            state = recovery.capture_rng(cuda=True)
            try:
                torch.cuda.empty_cache()
                scores = evaluate_g1(self.root, self.out, checkpoint, len(self.val.dataset), self.windows)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
                recovery.restore_rng(state, cuda=True)
            require(math.isfinite(scores["fid"]) and math.isfinite(scores["r3"]), "Nonfinite G1 score")
            ok = healthy(scores["fid"], scores["r3"])
            verdict = {**identity, **scores, "pass": ok, "at": time.time(),
                       "evaluation_seconds": time.monotonic() - evaluation_started,
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            write_json(receipt, verdict)
            event(self.out, "g1", **verdict)
        result = read(receipt)
        require(valid_g1(result, self.entry) and result["checkpoint_sha256"] == snap["sha256"],
                "G1 receipt mismatch")
        if not result["pass"]:
            raise EarlyStop(f"G1 failed at 10%: FID={result['fid']}, R@3={result['r3']}")
        self.g1_passed = True

    def observe(self, step, logs, best_rp1, best_fid):
        self.progress = step
        require(math.isfinite(logs["loss"]), f"Nonfinite loss at {step}")
        if step == 1 or step % 100 == 0 or step % len(self.train) == 0:
            progress = {"step": step, "total": self.total, "loss": logs["loss"], "lr": logs["lr"],
                        "at": time.time(), "attempt": self.attempt, "restore_count": self.restore_count,
                        "elapsed": time.time() - self.entry["started"]}
            write_json(self.out / "progress.json", progress)
        if step % self.period:
            return
        require(self.scheduler.last_epoch == step and step % len(self.train) == 0,
                "Unexpected recovery boundary")
        if step < self.total:
            index = step // self.period
            checkpoint = {"identity": self.entry, "target": self.target.state_dict(),
                          "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                          "best_rp1": best_rp1, "best_fid": best_fid,
                          "validation_index": index, "restore_count": self.restore_count,
                          "train_workers": recovery.collect(self.train, step // len(self.train)),
                          "val_workers": recovery.collect(self.val, index + 1),
                          "main_rng": recovery.capture_rng(cuda=True)}
            recovery.save_continuation(self.out, step, self.official, self.official_sha, checkpoint)
            event(self.out, "continuation", step=step, attempt=self.attempt)
        if step == self.total // 10:
            self.health_check(allow_run=True)

    def completed(self, step, last_path):
        require(step == self.total and self.g1_passed and len(list(self.out.glob("snapshot-*.json"))) == 10,
                "Missing K3 completion evidence")
        require(time.time() < self.entry["deadline"], "36-hour budget elapsed")
        record = {"steps": step, "at": time.time(), "last": str(Path(last_path).relative_to(self.out)),
                  "checksum": sha256(last_path), "restore_count": self.restore_count}
        write_json(self.out / "completed.json", record)
        event(self.out, "completed", **record)


def local_observation():
    import k3_windows as win
    return win.observe()


def execute(args, entry, attempt):
    """Called only under the parent watchdog. No scheduler or slot negotiation here."""
    out = args.out
    if args.windows_4070s:
        import k3_windows as win
        observation = win.recheck()
    else:
        observation = measure_occupancy()
        exclusive_lease(observation)
    event(out, "occupancy", attempt=attempt, **observation)
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one visible CUDA device")
    result, pre = verified_g0(args.g0, windows=args.windows_4070s)
    require(sha256(args.g0 / "result.json") == entry["g0_sha256"], "G0 receipt changed")
    require(all(sha256(k) == v for k, v in g0.ASSETS.items()), "Input asset hash mismatch")
    for package, version in pre["versions"].items():
        if version is not None:
            require(importlib.metadata.version(package) == version, f"G0 version drift: {package}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp) / "upstream"
        require(g0.stage(root, args.archive) == pre["archive_sha256"], "G0 archive mismatch")
        run = Run(root, out, entry, attempt, result, pre)
        cfg = g0.read_config(root)
        cfg.FOLDER = str(run.folder / "raw")
        cfg.VAL.SPLIT, cfg.SEED_VALUE = "val", args.seed
        if args.windows_4070s:
            win.configure(cfg)
        source = instrument(root)
        (run.folder / "instrumented.py").write_text(source, encoding="utf8")
        namespace = {"__name__": "k3_training", "__file__": str(root / "train_motionlcm.py"), "k3": run}
        exec(compile(source, namespace["__file__"], "exec"), namespace)
        namespace["parse_args"] = lambda: cfg
        try:
            namespace["main"]()
            require((out / "completed.json").exists(), "Unexpected upstream return")
        except EarlyStop as exc:
            write_json(out / "early_stop.json", {"at": time.time(), "step": run.progress, "reason": str(exc)})
            event(out, "early_stop", reason=str(exc), step=run.progress)
        except Exception as exc:
            event(out, "error", step=run.progress, reason=f"{type(exc).__name__}: {exc}")
            raise


def identity(args, result, pre):
    ident = {
        "seed": args.seed, "g0_sha256": sha256(args.g0 / "result.json"),
        "g1_clarification": G1_CLARIFICATION,
        "gate_sha256": GATE_SHA256, "g1_step": result["train_steps"] // 10,
        "val_records": pre["metadata_only"]["val"]["records"],
        "g0_preflight_sha256": sha256(args.g0 / "preflight.json"),
        "archive_sha256": sha256(args.archive), "upstream": g0.UPSTREAM,
        "sources": {Path(p).name: sha256(p) for p in (__file__, recovery.__file__, g0.__file__)},
    }
    if getattr(args, "windows_4070s", False):
        import k3_windows as win
        ident.update(windows_4070s=True, gate_sha256=win.GATE_SHA256, gate_commit=win.GATE,
                     worker_overrides=win.WORKERS)
        ident["sources"]["k3_windows.py"] = sha256(win.__file__)
    return ident


def boot_id():
    if os.name == "nt":
        import psutil
        return f"windows-{int(psutil.boot_time())}"
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def remaining(entry):
    wall = entry["deadline"] - time.time()
    if entry["boot"] == boot_id():
        wall = min(wall, entry["monotonic_deadline"] - time.monotonic())
    return max(0.0, wall)


def summary(out, entry, attempt, status, **extra):
    latest = max((read(p) for p in out.glob("snapshot-*.json")), key=lambda s: s["step"], default=None)
    events = (out / "events.jsonl").read_text(encoding="utf8").splitlines()
    restores = sum('"event": "restored"' in row for row in events)
    row = {"status": status, "seed": entry["seed"], "attempt": attempt,
           "started": entry["started"], "deadline": entry["deadline"], "at": time.time(),
           "restore_count": restores, "last_snapshot": latest, **extra}
    write_json(out / "status.json", row)
    event(out, "status", **row)


def already_failed_g1(out, ident):
    # A preemption may have occurred just after publishing this G1 receipt.
    # Do not launch a worker to repeat an already failed run.
    receipt = out / "g1.json"
    if not receipt.exists():
        return False
    result = read(receipt)
    require(valid_g1(result, ident), "Invalid local G1 receipt")
    if result["pass"]:
        return False
    reason = f"G1 failed at 10%: FID={result['fid']}, R@3={result['r3']}"
    previous = read(out / "status.json") if (out / "status.json").exists() else {}
    if previous.get("status") not in ("completed", "stopped", "incomplete", "blocked"):
        # Keep any original run.json, recovery state, deadline and attempt counter.
        record = {"reason": reason, "at": time.time(), "seed": ident["seed"], "before_launch": True,
                  "gate_sha256": ident["gate_sha256"], "g0_sha256": ident["g0_sha256"]}
        write_json(out / "early_stop.json", record)
        write_json(out / "status.json", {**previous, **record, "status": "stopped"})
        event(out, "early_stop", **record)
    return True


def supervise(args, lock_fd):
    out = args.out
    windows = getattr(args, "windows_4070s", False)
    if windows:
        require(sys.platform == "win32" and args.seed == 1234 and out.name == "seed1234-4070s"
                and os.getenv("K3_WINDOWS_JOB"), "Missing Windows gate or lock")
    else:
        exclusive_lease()
        require(out.name == f"seed-{args.seed}", "Use seed-<n> for this K3 run")
    ident = identity(args, *verified_g0(args.g0, windows=windows))
    path = out / "run.json"
    if path.exists():
        if windows:
            require(args.resume, "Use --resume after checking the Windows continuation")
        entry = read(path)
        require(all(entry[k] == v for k, v in ident.items()) and
                entry["deadline"] == entry["started"] + HOURS*3600, "Run identity or deadline changed")
    if already_failed_g1(out, ident):
        return 0
    if not path.exists():
        require(not args.resume and not any(p.name != ".lock" for p in out.iterdir()),
                "Fresh job requires an empty directory")
        entry = dict(ident, started=STARTED, deadline=STARTED + HOURS*3600,
                     monotonic_deadline=STARTED_MONO + HOURS*3600,
                     boot=boot_id())
        write_json(path, entry)
        attempt = 1
    else:
        previous = read(out / "status.json")
        require(previous["status"] in ("running", "interrupted") and
                not (out / "completed.json").exists() and not (out / "early_stop.json").exists(),
                "Terminal runs cannot be restarted")
        attempt = previous["attempt"] + 1
        event(out, "prior_interruption", previous_attempt=attempt-1, prior_status=previous["status"])
        if remaining(entry) > 0:
            require((out / "continuation.json").exists(), "No full continuation; refusing a fresh optimizer")
            require(not (out / "g1_started.json").exists() or (out / "g1.json").exists(),
                    "An incomplete G1 evaluation cannot be repeated")
    if remaining(entry) <= 0:
        summary(out, entry, attempt, "incomplete", reason="36-hour deadline")
        return 0
    event(out, "attempt", number=attempt, pid=os.getpid(), seconds_remaining=remaining(entry))
    summary(out, entry, attempt, "running")
    # The parent controls wall time even during a stalled CUDA or loader call.
    # Linux additionally arms a native alarm. Windows workers join a kill-on-close job.
    command = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()), *sys.argv[1:]]
    env = dict(os.environ, K3_PARENT=str(os.getpid()), K3_ATTEMPT=str(attempt), K3_LOCK_FD=str(lock_fd))
    # Keep the scheduler's inherited lease descriptors and session, including
    # when the supervisor is interrupted before the training process exits.
    if not windows:
        os.set_inheritable(lock_fd, True)
    child = subprocess.Popen(command, env=env, close_fds=windows)
    def terminate(signum, frame):
        raise InterruptedError(f"Signal {signum}")

    signal.signal(signal.SIGTERM, terminate)
    try:
        rc = child.wait(timeout=remaining(entry))
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        summary(out, entry, attempt, "incomplete", reason="36-hour deadline")
        return 0
    except BaseException as exc:
        child.kill()
        child.wait()
        summary(out, entry, attempt, "interrupted", reason=str(exc))
        raise
    if remaining(entry) <= 0 or (not windows and rc == -signal.SIGALRM):
        summary(out, entry, attempt, "incomplete", reason="36-hour deadline")
        return 0
    if rc == 0 and (out / "early_stop.json").exists():
        summary(out, entry, attempt, "stopped", reason=read(out / "early_stop.json")["reason"])
        return 0
    if rc == 0 and (out / "completed.json").exists():
        summary(out, entry, attempt, "completed")
        return 0
    can_recover = windows and (out / "continuation.json").is_file()
    summary(out, entry, attempt, "interrupted" if rc < 0 or can_recover else "blocked", exit_code=rc)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--g0", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--resume", action="store_true", help="Require an existing recovery point")
    parser.add_argument("--windows-4070s", action="store_true", help="Gate 7019c0e, local seed 1234 only")
    args = parser.parse_args()
    if args.windows_4070s:
        import k3_windows as win
        args.out = args.out.resolve()
        require(sys.platform == "win32" and args.seed == 1234 and args.out.name == "seed1234-4070s",
                "Expected local seed 1234 on the 4070S")
        if "K3_PARENT" in os.environ:
            win.join()
            entry = read(args.out / "run.json")
            ident = identity(args, *verified_g0(args.g0, windows=True))
            require(all(entry[k] == v for k, v in ident.items()) and remaining(entry) > 0,
                    "Windows seed identity changed or budget exhausted")
            execute(args, entry, int(os.environ["K3_ATTEMPT"]))
            return 0
        with win.lease():
            args.out.mkdir(parents=True, exist_ok=True)
            return supervise(args, None)
    require(sys.platform == "linux", "K3 full training requires Linux or explicit --windows-4070s")
    exclusive_lease()
    import fcntl
    args.out = args.out.resolve()
    if "K3_PARENT" in os.environ:
        require(os.getppid() == int(os.environ["K3_PARENT"])
                and os.path.samestat(os.fstat(int(os.environ["K3_LOCK_FD"])), (args.out / ".lock").stat()),
                "Missing supervisor lock")
        entry = read(args.out / "run.json")
        wait = remaining(entry)
        require(wait > 0, "No remaining budget")
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, wait)
        execute(args, entry, int(os.environ["K3_ATTEMPT"]))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return supervise(args, lock.fileno())


if __name__ == "__main__":
    sys.exit(main())
