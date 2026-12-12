"""Windows-only CPU regressions with synthetic receipts. No GPU or real training.

Run from MotionLCM:
  ../.venv/Scripts/python.exe -X utf8 -B k3_windows_check.py --archive ../k3-g0-20261213/upstream.zip
Add --torch for optimizer, zero-worker continuation, and simulated G1 tests.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from pathlib import Path
import tempfile
from unittest.mock import patch

import k3_g0 as g0
import k3_train as train
import k3_windows as win
from k3_g0 import require, sha256, write_json


def rejected(action):
    try:
        action()
    except RuntimeError:
        return
    raise AssertionError("Expected a rejection")


def source_and_config(folder, archive):
    src = folder / "upstream"
    g0.stage(src, archive)
    original = (src / "train_motionlcm.py").read_text(encoding="utf8")
    source = train.instrument(src)
    compile(source, "instrumented.py", "exec")
    def core(text):
        return text.split("            batch = move_batch_to_device(batch, device)")[1].split(
            "            if global_step % cfg.TRAIN.validation_steps == 0:")[0]
    require(core(source) == core(original), "Changed training update")
    require(source.count("torch.save(ckpt, save_path)") == 4, "Changed upstream saves")
    cfg = g0.read_config(src)
    cfg.VAL.SPLIT, cfg.FOLDER = "val", "synthetic"
    win.configure(cfg)
    g0.check_config(src, folder, cfg, windows=True)
    cfg.DATASET.NFEATS, cfg.DATASET.NJOINTS, cfg.output_dir = 263, 22, "synthetic"
    cfg.model.denoiser.params.time_cond_proj_dim = cfg.TRAIN.unet_time_cond_proj_dim
    for key in ("max_train", "checkpointing", "validation"):
        cfg.TRAIN[key + "_steps"] = cfg.TRAIN[key + "_epochs"] * 192
    g0.check_config(src, folder, cfg, 192, windows=True)
    train.check_recipe(src, cfg, folder, 192, 1234, windows=True)
    for obj, name, value in ((cfg.TRAIN, "NUM_WORKERS", 8), (cfg.VAL, "PERSISTENT_WORKERS", True),
                             (cfg.TRAIN, "BATCH_SIZE", 64), (cfg.VAL, "SPLIT", "test"),
                             (cfg, "SEED_VALUE", 4321)):
        original = obj[name]
        obj[name] = value
        rejected(lambda: train.check_recipe(src, cfg, folder, 192, 1234, windows=True))
        obj[name] = original


def supervisor(folder, archive):
    common = dict(windows_4070s=True, gate_commit=win.GATE, gate_sha256=win.GATE_SHA256,
                  config_differences=win.DIFFERENCES)
    pre = dict(common, source_tree_sha256=g0.TREE_HASH, assets_sha256=g0.ASSETS,
               metadata_only={"val": {"records": 1530}}, harness_sha256=sha256(g0.__file__),
               os="Windows", windows_harness_sha256=sha256(win.__file__), worker_overrides=win.WORKERS)
    result = dict(common, verdict="PASS", upstream=g0.UPSTREAM, gpu=win.DEVICE, probe_steps=300, finite_loss=True,
                  seed=1234, train_steps=192000, batches_per_epoch=192, workers=win.WORKERS,
                  wall_seconds=3600, estimated_total_h=36, max_train_hours=36,
                  step0_val4=dict(steps=4, split="val", workers=0, seed=1234))
    write_json(folder / "preflight.json", pre)
    for drift in (dict(gate_sha256="wrong"), dict(seed=4321), dict(estimated_total_h=36.0001),
                  dict(wall_seconds=3601), dict(probe_steps=299), dict(finite_loss=False), dict(max_train_hours=48)):
        write_json(folder / "result.json", dict(result, **drift))
        rejected(lambda: train.verified_g0(folder, windows=True))
    write_json(folder / "result.json", result)
    train.verified_g0(folder, windows=True)
    rejected(lambda: train.verified_g0(folder))
    require(train.boot_id() == train.boot_id(), "Unstable Windows boot identifier")
    args = argparse.Namespace(out=folder / "seed1234-4070s", archive=archive, g0=folder,
                              seed=1234, windows_4070s=True, resume=False)
    args.out.mkdir()

    class LaunchBoundary(Exception):
        pass

    def launch():
        try:
            train.supervise(args, None)
        except LaunchBoundary:
            return
        raise AssertionError("Expected supervisor to reach Popen")

    with patch.dict(os.environ, {"K3_WINDOWS_JOB": "synthetic"}), patch.object(train, "event", wraps=train.event), \
         patch.object(train.subprocess, "Popen", side_effect=LaunchBoundary) as mock, patch("builtins.print"):
        args.seed = 4321
        rejected(launch)
        args.seed = 1234
        launch()
        entry = train.read(args.out / "run.json")
        require(entry["gate_sha256"] == win.GATE_SHA256 and entry["g1_step"] == 19200
                and entry["deadline"] == entry["started"] + 36*3600 and entry["windows_4070s"],
                "Incorrect Windows launch")
        rejected(launch)
        args.resume = True
        rejected(launch)
        write_json(args.out / "continuation.json", {"synthetic": True})
        launch()
        require(entry == train.read(args.out / "run.json"), "Budget or identity changed on resume")
        write_json(args.out / "g1_started.json", {"synthetic": True})
        rejected(launch)
        require(mock.call_count == 2, "Unexpected launch attempt")
    require(train.healthy(.9999, .7001) and not train.healthy(1., .8)
            and not train.healthy(.9, .7) and not train.healthy(float("nan"), .9), "G1 strict boundaries")


def cpu_continuation(folder, archive):
    import k3_train_check as tests
    import k3_train_state as state
    from torch.utils.data import DataLoader
    tests.optimizer_resume(folder)
    tests.synthetic_g1(folder)
    tests.lease_checks()
    tests.gate_checks(folder, archive)
    for shuffle in (False, True):
        def loader():
            return DataLoader(tests.Synthetic(), batch_size=3, shuffle=shuffle, num_workers=0)
        previous = loader()
        list(previous)
        saved = state.capture_rng()
        require(state.collect(previous, 1) == [], "Unexpected worker states")
        expected = [x.tolist() for x in previous]
        restored = loader()
        state.restore_rng(saved)
        require([x.tolist() for x in restored] == expected, "Changed zero-worker CPU stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        source_and_config(folder, args.archive)
        supervisor(folder, args.archive)
        print("CPU only: source, recipe, G0 bounds, G1 thresholds, mocked Windows launch and resume passed")
        if args.torch:
            cpu_continuation(folder, args.archive)
            print("CPU only: optimizer, G1 isolation, leases, Linux gates, zero-worker continuation passed")
