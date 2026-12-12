"""Run the frozen X2 v1 upstream wiring evaluation on HumanML3D test."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch
from omegaconf import OmegaConf

from mld.models.modeltype.vae import VAE
from mld.utils.utils import move_batch_to_device, set_seed
from x2_v1_models import load_pair
from x2_v1_sampling import self_checks


GATE_COMMIT = "d5d8b5818572b33521ad3d63a9083a65fcd3fa7f"
PAPER = "https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02504.pdf#page=10"
PAPER_ROWS = {
    "S1": {"paper_row": "MotionLCM (1-step)", "fid": 0.467, "r3": 0.803},
    "S2": {"paper_row": "MotionLCM (2-step)", "fid": 0.368, "r3": 0.805},
    "S4": {"paper_row": "MotionLCM (4-step)", "fid": 0.304, "r3": 0.798},
    "T50": {"paper_row": "MLD* (authors' reproduction)", "fid": 0.450, "r3": 0.796},
}
SEED = 1234
BATCH_SIZE = 32
GUIDANCE = 7.5
BUDGET_SECONDS = 1800
STUDENT_TIMESTEPS = {1: [999], 2: [999, 499], 4: [999, 759, 499, 259]}


def _publish(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _deadline_limit(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("The registered 1,800-second Stage 1 budget was reached.")


def _loader(model):
    cfg = model.cfg
    expected = {
        "SPLIT": "test",
        "BATCH_SIZE": BATCH_SIZE,
        "NUM_WORKERS": 0,
        "PERSISTENT_WORKERS": False,
        "REPLICATION_TIMES": 1,
    }
    if any(cfg.TEST[key] != value for key, value in expected.items()) or cfg.SEED_VALUE != SEED:
        raise ValueError("The v1 model config disagrees with the frozen wiring protocol.")
    loader = model.datamodule.test_dataloader()
    if (loader.num_workers, loader.batch_size, loader.persistent_workers, loader.drop_last) != (
            0, BATCH_SIZE, False, False):
        raise ValueError("The stock upstream test loader does not have the registered settings.")
    return loader


def _vae_test_step(model, batch):
    # VAE.t2m_eval uses the v1 VAE, evaluator and datamodule already verified on
    # this MLD instance. Use the exact TM2TMetrics update in VAE.allsplit_step.
    result = VAE.t2m_eval(model, batch)
    model.TM2TMetrics.update(result["lat_t"], result["lat_rm"], result["lat_m"], batch["length"])


def _reset_timing(model):
    for name in ("times", "text_encoder_times", "traj_encoder_times", "diffusion_times",
                 "vae_decode_times", "vae_encode_times", "frames"):
        getattr(model, name).clear()


@torch.no_grad()
def _measure(model, loader, case, steps, output, device, deadline):
    started = time.monotonic()
    _deadline_limit(deadline)
    set_seed(SEED)
    _reset_timing(model)
    schedule = None
    if steps is not None:
        if model.guidance_scale != GUIDANCE or model.cfg.model.guidance_scale != GUIDANCE:
            raise ValueError(f"{case} guidance differs from the frozen nominal guidance.")
        model.cfg.model.scheduler.num_inference_steps = steps
        model.scheduler.set_timesteps(steps)
        schedule = model.scheduler.timesteps.tolist()
        if len(schedule) != steps or (case.startswith("S") and schedule != STUDENT_TIMESTEPS[steps]):
            raise ValueError(f"{case} scheduler produced an unregistered default grid: {schedule}.")

    OmegaConf.save(model.cfg, output / f"{case}-config.yaml", resolve=True)
    samples_seen = 0
    batches = 0
    for batch in loader:
        _deadline_limit(deadline)
        batch = move_batch_to_device(batch, device)
        if steps is None:
            _vae_test_step(model, batch)
        else:
            # BaseModel.test_step delegates to this stock Model.test branch.
            model.allsplit_step("test", batch)
        samples_seen += len(batch["length"])
        batches += 1
        if batches == 1 or batches % 20 == 0:
            print(f"{case}: {batches}/{len(loader)} batches ({samples_seen} samples)", flush=True)

    metrics = model.allsplit_epoch_end()
    _deadline_limit(deadline)
    if batches != len(loader) or samples_seen != len(loader.dataset):
        raise ValueError(f"{case} did not consume the complete stock test loader.")
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError(f"{case} returned a non-finite upstream metric.")
    row = {
        "id": case,
        "seed": SEED,
        "elapsed_seconds": time.monotonic() - started,
        "sample_count": samples_seen,
        "batches": batches,
        "fid": metrics["Metrics/FID"],
        "r3": metrics["Metrics/R_precision_top_3"],
        "upstream_metrics": metrics,
        "config": f"{case}-config.yaml",
    }
    if steps is None:
        row.update(vae="strict-loaded v1 pair", posterior="upstream VAE.encode posterior sample")
    else:
        row.update(steps=steps, schedule=schedule, guidance=GUIDANCE,
                   scheduler=type(model.scheduler).__name__)
    if case in PAPER_ROWS:
        paper = PAPER_ROWS[case]
        row.update(paper=paper, paper_fid_times_two=2 * paper["fid"],
                   r3_absolute_difference=abs(row["r3"] - paper["r3"]),
                   conditions=_compare(row, paper))
    _publish(output / f"{case}-metrics.json", row)
    print(f"{case} complete: FID={row['fid']:.6f}, R@3={row['r3']:.6f}", flush=True)
    return row


def _compare(row, paper):
    return {
        "fid_le_twice_paper": row["fid"] <= 2 * paper["fid"],
        "r3_abs_diff_le_0_03": abs(row["r3"] - paper["r3"]) <= 0.03,
    }


def run(assets, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh Stage 1 output directory.")
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    result = {
        "status": "running",
        "phase": "preflight",
        "test_authorized": False,
        "gate_commit": GATE_COMMIT,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_directory": str(Path.cwd()),
        "command_argv": [sys.executable, "-u", "-m", "x2_v1_wiring", *sys.argv[1:]],
        "assets": str(assets),
        "budget_seconds": BUDGET_SECONDS,
        "split": "test",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "workers": 0,
        "persistent_workers": False,
        "replications": 1,
        "dataset_protocol": "upstream HumanML3D Text2MotionDataset and standard TM2TMetrics main pass",
        "paper_reference": {"url": PAPER, "page": 10, "table": 1, "rows": PAPER_ROWS},
        "rows": [],
    }
    result_file = output / "result.json"
    _publish(result_file, result)
    try:
        set_seed(SEED)
        device = torch.device("cuda")
        result["runtime"] = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                             "diffusers": version("diffusers"), "gpu": torch.cuda.get_device_name(device)}
        result["phase"] = "strict_load"
        _publish(result_file, result)
        student, teacher, loading = load_pair(assets, device, output)
        result["strict_load"] = loading
        _deadline_limit(deadline)

        result["phase"] = "self_checks"
        _publish(result_file, result)
        checks = self_checks(student, teacher, device)
        result["self_checks"] = checks
        _publish(output / "self-checks.json", checks)
        if checks["passed"] is not True:
            raise ValueError("The frozen Stage 1 sampler/pair/restart self-checks did not pass.")

        loaders = {}
        cases = (
            ("S1", student, 1),
            ("S2", student, 2),
            ("S4", student, 4),
            ("T50", teacher, 50),
            ("A1", student, None),
        )
        for case, model, steps in cases:
            _deadline_limit(deadline)
            result["phase"] = case
            _publish(result_file, result)
            if model not in loaders:
                set_seed(SEED)
                loaders[model] = _loader(model)
            row = _measure(model, loaders[model], case, steps, output, device, deadline)
            result["rows"].append(row)
            _publish(result_file, result)

        benchmarks = [row for row in result["rows"] if "conditions" in row]
        conditions = {
            "strict_checkpoint_load": True,
            "all_fid_le_twice_paper": all(row["conditions"]["fid_le_twice_paper"] for row in benchmarks),
            "all_r3_abs_diff_le_0_03": all(row["conditions"]["r3_abs_diff_le_0_03"] for row in benchmarks),
            "all_three_self_checks": True,
        }
        result["conditions"] = conditions
        _deadline_limit(deadline)
        if not all(conditions.values()):
            failed = [f"{row['id']}:{check}" for row in benchmarks
                      for check, passed in row["conditions"].items() if not passed]
            raise ValueError("Stage 1 thresholds failed: " + ", ".join(failed))
        result.update(status="passed", test_authorized=True, phase="finished")
        return_code = 0
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="blocked", failure_type=type(error).__name__,
                      stopped_reason=str(error), traceback=traceback.format_exc())
        print(f"Stage 1 blocked during {result['phase']}: {error}", file=sys.stderr, flush=True)
        return_code = 1
    result["elapsed_seconds"] = time.monotonic() - started
    _publish(result_file, result)
    return return_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    return run(args.assets.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
