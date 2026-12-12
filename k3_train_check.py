"""CPU-only K3 harness regression tests with synthetic data. No MotionLCM run."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import copy
from itertools import combinations
from pathlib import Path
import random
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

import k3_train as train
import k3_train_state as state
from k3_g0 import require, sha256, write_json


class Synthetic:
    def __len__(self):
        return 13

    def __getitem__(self, index):
        return torch.tensor([index, random.randint(0, 100000), np.random.randint(100000),
                             torch.randint(100000, (1,)).item()])


def sequences(folder, observed, resume=None, shuffle=True):
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    loader = DataLoader(Synthetic(), batch_size=3, shuffle=shuffle, num_workers=2, persistent_workers=True)
    if observed:
        state.observe(loader, folder, 2, 2 if resume else 0, resume and resume["workers"])
    if resume:
        state.restore_rng(resume["main"])
    batches, checkpoint = [], None
    for epoch in range(3 if resume is None else 1):
        for batch in loader:
            batches.append((batch.tolist(), random.random(), np.random.rand(), torch.rand(2).tolist()))
            if observed and not resume and epoch == 1 and len(batches) == 10:
                checkpoint = {"workers": state.collect(loader, 2), "main": state.capture_rng()}
    return batches, checkpoint


def init_models():
    model = torch.nn.Module()
    model.denoiser = torch.nn.Linear(2, 1)
    target = copy.deepcopy(model.denoiser)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: n/1000)
    return model, target, optimizer, scheduler


def update(model, target, optimizer, scheduler):
    model.denoiser(torch.ones(3, 2)).square().mean().backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        for x, y in zip(target.parameters(), model.parameters()):
            x.mul_(0.95).add_(y, alpha=0.05)


def optimizer_resume(folder):
    a = init_models()
    for _ in range(3):
        update(*a)
    model, target, optimizer, scheduler = a
    official = folder / "checkpoint-3.ckpt"
    torch.save({"state_dict": model.state_dict()}, official)
    payload = {"target": target.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "validation_index": 1}
    state.save_continuation(folder, 3, official, sha256(official), payload)
    manifest = train.read(folder / "continuation.json")
    restored, ref = state.read_continuation(folder, manifest)
    b = init_models()
    state.restore_models(ref, restored, b[0], b[0].denoiser, *b[1:])
    update(*a)
    update(*b)
    for obj1, obj2 in zip(a, b):
        torch.testing.assert_close(obj1.state_dict(), obj2.state_dict(), rtol=0, atol=0)
    with official.open("ab") as f:
        f.write(b"changed")
    try:
        state.read_continuation(folder, manifest)
    except RuntimeError as error:
        require("Incomplete or changed" in str(error), str(error))
    else:
        raise AssertionError("Modified snapshot accepted")


def synthetic_g1(folder):
    # Test gate decisions, prevention of an extra step or a duplicate generation,
    # and restoration of all host RNGs without touching CUDA or real data.
    entry = dict(seed=1234, deadline=train.time.time()+60, g0_sha256="synthetic",
                 gate_sha256=train.GATE_SHA256, g1_step=10, val_records=2)
    for i, (fid, r3) in enumerate(((.9, .71), (1., .9), (.2, .7))):
        out = folder / f"synthetic-{i}"
        out.mkdir()
        run = train.Run(folder, out, entry, 1, {}, {})
        run.total, run.val = 100, DataLoader(range(2))
        snapshot = out / "mock.ckpt"
        snapshot.write_bytes(b"synthetic")
        write_json(out / "snapshot-010.json", {"step": 10, "sha256": sha256(snapshot),
                                              "checkpoint": snapshot.name})
        def fake(*_args):
            torch.rand(2)
            random.random()
            np.random.rand()
            return {"fid": fid, "r3": r3, "generation_seed": 1234, "split": "val", "records": 2,
                    "timesteps": [699, 399, 299, 299], "guidance": 13.5}

        start = state.capture_rng()
        try:
            run.guard(10)
        except RuntimeError:
            pass
        else:
            raise AssertionError("A training step bypassed G1")
        with patch.object(train, "evaluate_g1", side_effect=fake) as evaluator, \
             patch.object(torch.cuda, "get_rng_state", return_value=None), \
             patch.object(torch.cuda, "set_rng_state"), patch.object(torch.cuda, "empty_cache"), \
             patch.object(torch.cuda, "max_memory_reserved", return_value=0), \
             patch.object(torch.cuda, "max_memory_allocated", return_value=0), patch.object(train, "event"):
            for _ in range(2):
                try:
                    run.health_check(True)
                except train.EarlyStop:
                    require(i > 0, "Healthy G1 stopped")
                else:
                    require(i == 0, "Unhealthy G1 continued")
                    run.guard(10)
            require(evaluator.call_count == 1, "G1 repeated")
        after = state.capture_rng()
        require(torch.equal(after.pop("torch"), start.pop("torch")) and after == start,
                "Synthetic G1 consumed a host RNG")


def must_reject(fn, *args):
    try:
        fn(*args)
    except RuntimeError:
        return
    raise AssertionError(f"Invalid input accepted by {fn.__name__}")


def lease_checks():
    observed = {"uuid": "GPU-synthetic", "gpu_index": 2, "other_compute_count": 0, "slot_mib": None}
    with patch.dict(os.environ, {}, clear=True):
        must_reject(train.exclusive_lease)
        os.environ["MOFENG_LEASE_PROTOCOL"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-a,GPU-b"
        must_reject(train.exclusive_lease)
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-synthetic"
        train.exclusive_lease(observed)
        must_reject(train.exclusive_lease, dict(observed, other_compute_count=1))
        must_reject(train.exclusive_lease, dict(observed, uuid="GPU-other"))
        os.environ["MOFENG_CUDA_SLOT_MIB"] = "0"
        must_reject(train.exclusive_lease)


def gate_checks(folder, archive):
    # Synthetic receipts exist only in this temporary tree. No GPU or child
    # process can launch here, even if a regression removes a prelaunch check.
    g0 = folder / "synthetic-g0"
    g0.mkdir()
    result = {"verdict": "PASS", "upstream": train.g0.UPSTREAM, "probe_steps": 300, "finite_loss": True,
              "wall_seconds": 100, "estimated_total_h": 36, "max_train_hours": 36, "config_differences": ["FOLDER", "VAL.SPLIT"],
              "step0_val4": {"steps": 4, "split": "val"}, "train_steps": 192000}
    pre = {"source_tree_sha256": train.g0.TREE_HASH, "assets_sha256": train.g0.ASSETS,
           "metadata_only": {"val": {"records": 1530}}, "harness_sha256": sha256(train.g0.__file__)}
    write_json(g0 / "result.json", result)
    write_json(g0 / "preflight.json", dict(pre, harness_sha256="altered"))
    must_reject(train.verified_g0, g0)
    write_json(g0 / "preflight.json", pre)
    train.verified_g0(g0)
    require(train.HOURS == train.g0.MAX_TRAIN_HOURS == 36, "36-hour cap mismatch")
    for change in (dict(estimated_total_h=36.000001), dict(max_train_hours=48)):
        write_json(g0 / "result.json", dict(result, **change))
        must_reject(train.verified_g0, g0)
    write_json(g0 / "result.json", result)
    for first, second in combinations(train.SEEDS, 2):
        root = folder / f"cohort-{first}-{second}"
        out = {seed: root / f"seed-{seed}" for seed in train.SEEDS}
        for path in out.values():
            path.mkdir(parents=True)
        third, = set(train.SEEDS) - {first, second}
        args = argparse.Namespace(out=out[third], g0=g0, archive=archive, seed=third, resume=False)
        ident = train.identity(args, result, pre)
        common = dict(g0_sha256=ident["g0_sha256"], gate_sha256=ident["gate_sha256"],
                      generation_seed=1234, split="val", step=19200, records=1530,
                      timesteps=[699, 399, 299, 299], guidance=13.5, checkpoint_sha256="a"*64)
        failure = {**common, "training_seed": first, "fid": 1., "r3": .9, "pass": False}
        write_json(out[first] / "g1.json", failure)
        another = dict(failure, training_seed=second, fid=.2, r3=.70)
        write_json(out[second] / "g1.json", another)
        require(train.valid_g1(failure, dict(ident, seed=first)) and
                train.valid_g1(another, dict(ident, seed=second)), "Invalid failure fixture")

        class LaunchBoundary(Exception):
            pass

        # Intercept the exact Popen boundary for queued jobs and for resumes.
        # No subprocess or training runs in this test.
        with patch.dict(os.environ, {"MOFENG_LEASE_PROTOCOL": "1", "CUDA_VISIBLE_DEVICES": "GPU-synthetic"},
                        clear=True), patch.object(train, "boot_id", return_value="synthetic"), \
             patch.object(train.os, "set_inheritable"), patch.object(train.subprocess, "Popen",
                        side_effect=LaunchBoundary) as launch, patch("builtins.print"):
            def allowed_to_launch():
                try:
                    train.supervise(args, -1)
                except LaunchBoundary:
                    return
                raise AssertionError("Other seeds' G1 failures skipped this job")

            allowed_to_launch()
            entry = train.read(args.out / "run.json")
            require(train.read(args.out / "status.json")["status"] == "running", "Queued job was stopped")
            running = train.Run(root, args.out, entry, 1, result, pre)
            running.total = result["train_steps"]
            running.guard(1000)
            checkpoint = args.out / "test-fixture.ckpt"
            checkpoint.write_bytes(b"synthetic")
            write_json(args.out / "snapshot-010.json", {"step": 19200, "sha256": sha256(checkpoint),
                                                         "checkpoint": checkpoint.name})
            healthy = {**common, "training_seed": third, "checkpoint_sha256": sha256(checkpoint),
                       "fid": .9, "r3": .8, "pass": True}
            write_json(args.out / "g1.json", healthy)
            running.health_check(allow_run=False)
            running.guard(19200)
            running.guard(191999)
            require(not (args.out / "early_stop.json").exists(), "Healthy run was stopped")
            # The continuation file is only checked for presence at the launch
            # boundary. Its integrity is separately tested in optimizer_resume().
            write_json(args.out / "continuation.json", {"fixture": True})
            args.resume = True
            allowed_to_launch()
            require(train.read(args.out / "run.json") == entry and launch.call_count == 2,
                    "Healthy resume reset the run or was skipped")

            for failed in (first, second):
                args.out, args.seed = out[failed], failed
                previous = dict(ident, seed=failed, started=1000, deadline=1000 + 36*3600)
                write_json(args.out / "run.json", previous)
                write_json(args.out / "status.json", {"status": "interrupted", "attempt": 3})
                for args.resume in (True, False):
                    require(train.supervise(args, -1) == 0, "Failed seed was not marked stopped")
                    status = train.read(args.out / "status.json")
                    require(status["status"] == "stopped" and status["attempt"] == 3
                            and train.read(args.out / "run.json") == previous and launch.call_count == 2,
                            "Failed seed restarted or its deadline changed")
            require(train.read(out[third] / "status.json")["status"] == "running",
                    "Another seed changed this seed's status")

        for invalid in (dict(training_seed=first), dict(training_seed=9999), dict(g0_sha256="old"),
                        dict(gate_sha256="other"), dict(fid=1.), dict(split="test"),
                        dict(generation_seed=4321), dict(step=19201), dict(timesteps=[799]),
                        dict(checkpoint_sha256=""), {"pass": False}, dict(fid=None)):
            require(not train.valid_g1({**healthy, **invalid}, ident), f"Invalid receipt accepted {invalid}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        folder = Path(tmp).resolve()
        src = folder / "src"
        archive_hash = train.g0.stage(src, args.archive)
        source = train.instrument(src)
        compile(source, "k3_instrumented", "exec")
        original = (src / "train_motionlcm.py").read_text(encoding="utf8")
        anchors = ("            batch = move_batch_to_device(batch, device)",
                   "            if global_step % cfg.TRAIN.validation_steps == 0:")
        require(source.split(anchors[0])[1].split(anchors[1])[0] ==
                original.split(anchors[0])[1].split(anchors[1])[0], "Changed update or checkpoint")
        require(source.count("torch.save(ckpt, save_path)") == 4, "Missing official save")
        for seed in train.SEEDS:
            cfg = train.g0.read_config(src)
            cfg.VAL.SPLIT, cfg.SEED_VALUE, cfg.FOLDER = "val", seed, "mock"
            cfg.DATASET.NFEATS, cfg.DATASET.NJOINTS, cfg.output_dir = 263, 22, "mock"
            cfg.model.denoiser.params.time_cond_proj_dim = cfg.TRAIN.unet_time_cond_proj_dim
            for key in ("max_train", "checkpointing", "validation"):
                cfg.TRAIN[key + "_steps"] = cfg.TRAIN[key + "_epochs"] * 192
            train.check_recipe(src, cfg, folder, 192, seed)
        require(train.healthy(.9999, .7001) and not train.healthy(1., .8)
                and not train.healthy(.9, .7) and not train.healthy(float("nan"), .9), "G1 strict boundary")
        optimizer_resume(folder)
        synthetic_g1(folder)
        lease_checks()
        gate_checks(folder, args.archive)
        print("source, gates, schedule, optimizer and checksum checks passed", flush=True)
        for shuffle in (True, False):
            expected, _ = sequences(None, False, shuffle=shuffle)
            actual, saved = sequences(folder / f"observed-{shuffle}", True, shuffle=shuffle)
            resumed, _ = sequences(folder / f"restored-{shuffle}", True, saved, shuffle=shuffle)
            require(actual == expected, "Observer changed an uninterrupted synthetic stream")
            require(resumed == expected[10:], "Synthetic loader diverged after resume")
            print("persistent worker stream check passed, shuffle =", shuffle, flush=True)
        result = {"scope": "CPU synthetic only; no GPU continuity or bitwise equivalence claim",
                  "torch": torch.__version__, "upstream": train.g0.UPSTREAM, "archive_sha256": archive_hash,
                  "sources": {Path(p).name: sha256(p) for p in
                              (__file__, train.__file__, state.__file__, train.g0.__file__)},
                  "recipe_seeds": list(train.SEEDS), "upstream_update_body_unchanged": True,
                  "strict_g1_boundaries": True, "synthetic_g1_single_eval_and_rng_isolation": True,
                  "all_failure_pairs": list(combinations(train.SEEDS, 2)),
                  "g1_clarification": train.G1_CLARIFICATION,
                  "other_two_failures_allow_queued_running_and_resumed_seed": True,
                  "failed_seed_blocks_fresh_and_resume": True, "invalid_local_receipts_rejected": True,
                  "exclusive_lease_checked": True, "reject_changed_g0_harness": True,
                  "gate_sha256": train.GATE_SHA256, "max_train_hours": 36, "reject_over_36_hours": True,
                  "synthetic_adamw_ema_lr_next_step_equal": True,
                  "reject_altered_checkpoint": True, "persistent_workers": 2, "synthetic_batch_sizes": [3,3,3,3,1],
                  "synthetic_ordered_and_shuffled_continuation_equal": True}
        write_json(args.out / "k3_training_checks.json", result)
        print(result)


if __name__ == "__main__":
    main()
