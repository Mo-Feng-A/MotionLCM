"""Generate and analyze exactly the registered X2 v1 confirmation matrix."""

import argparse
from copy import copy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
import traceback

import diffusers
import numpy as np
import torch

from g0a_data import evaluate_batch, iter_batches, load_records
from g0a_run import posterior_mean, release_gpu, revision, sha256_file
from g0a_stats import MM_REPEATS, mm_prompt_indices
from mld.utils.utils import set_seed
from x1_first import evaluate_x1_batch
from x1_metrics import _clusters
from x1_sampling import sample_teacher_ddim
from x2_v1_models import V1_RELEASE, load_pair
from x2_v1_sampling import (
    DEFAULT_SCHEDULES, L199, SELF_CHECK_LIMIT, sample_student, student_restart, teacher_clean_tail,
)
from x2_v1_wiring import (
    BATCH_SIZE, BUDGET_SECONDS as WIRING_BUDGET, GATE_COMMIT, GUIDANCE, PAPER_ROWS, SEED, _publish,
)


SEEDS = (1234, 4321, 2026)
SAMPLE_COUNT = 4198
BUDGET_SECONDS = 3600
TIMED_ARMS = {"S4", "E-99", "T50"}
WARMUP_BATCHES = 1
TIMED_BATCHES = 20
LATENCY_KEYS = ("text_encode", "denoise", "decode", "batch_total")
S4 = DEFAULT_SCHEDULES[4]


@dataclass(frozen=True)
class Arm:
    id: str
    model: str
    calls: int
    updates: int
    schedule: tuple[int, ...] | None = None
    guidance: float | None = None
    restart: int | None = None

    @property
    def mm(self):
        return self.model != "vae"


ARMS = (
    Arm("GT", "vae", 0, 0),
    Arm("A1", "vae", 0, 0),
    Arm("T50", "teacher", 100, 50, guidance=GUIDANCE),
    Arm("S4", "student", 4, 4, S4, GUIDANCE),
    Arm("L-199", "student", 4, 4, L199, GUIDANCE),
    Arm("E-99", "student", 5, 5, S4, GUIDANCE, 99),
    Arm("Es-99", "student", 5, 5, S4, GUIDANCE, 99),
    Arm("A-n4", "teacher", 8, 4, guidance=GUIDANCE),
)


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("X2 v1 Stage 2 reached its registered one-hour budget.")


def _valid_error(value):
    return math.isfinite(value) and 0 <= value <= SELF_CHECK_LIMIT


def _authorize(path):
    proof = json.loads(path.read_text(encoding="utf-8"))
    if (proof["gate_commit"] != GATE_COMMIT or proof["status"] != "passed"
            or proof["test_authorized"] is not True or proof["split"] != "test"
            or proof["seed"] != SEED or proof["batch_size"] != BATCH_SIZE or proof["workers"] != 0
            or proof["persistent_workers"] is not False or proof["replications"] != 1
            or not 0 < proof["elapsed_seconds"] <= WIRING_BUDGET):
        raise ValueError("Stage 2 requires a passing Stage 1 receipt under the frozen protocol.")

    for role in ("student", "teacher"):
        row = proof["strict_load"][role]
        if (row["strict"] is not True or row["missing_keys_after_external_text_encoder"]
                or row["unexpected_keys"] or row["latent_dim"] != [1, 256]
                or row["guidance_scale"] != GUIDANCE):
            raise ValueError(f"{role} lacks an unambiguous strictly loaded v1 checkpoint.")

    checks = proof["self_checks"]
    equivalence = checks["student_lcm_equivalence"]
    rows = equivalence["checks"]
    if (checks["seed"] != SEED or checks["tolerance"] != SELF_CHECK_LIMIT
            or checks["passed"] is not True or equivalence["passed"] is not True
            or [item["steps"] for item in rows] != list(DEFAULT_SCHEDULES)
            or any(item["timesteps"] != list(DEFAULT_SCHEDULES[item["steps"]])
                   or not _valid_error(item["max_abs_error"]) or item["passed"] is not True for item in rows)):
        raise ValueError("Stage 1 lacks passing 1/2/4-step v1 LCM equivalence evidence.")

    parity = checks["common_latent_space"]
    if (parity["passed"] is not True or parity["alphas_cumprod_equal"] is not True
            or parity["alphas_cumprod_max_abs_error"] != 0 or not parity["vae_tensors_compared"]
            or parity["vae_unequal_keys"] or parity["vae_scale_student"] != parity["vae_scale_teacher"]):
        raise ValueError("Stage 1 lacks passing teacher and student latent compatibility evidence.")
    restart = checks["restart_clean_endpoint"]
    if (restart["passed"] is not True or restart["t"] != 99 or restart["alpha_prev"] != 1.0
            or not 0 < restart["alpha_t"] <= 1 or restart["teacher_condition_only"] is not True
            or restart["teacher_output_finite"] is not True
            or not _valid_error(restart["max_abs_error_with_true_noise"])):
        raise ValueError("Stage 1 lacks passing noise/recovery and clean-endpoint evidence.")

    rows = {row["id"]: row for row in proof["rows"]}
    if len(proof["rows"]) != 5 or set(rows) != {*PAPER_ROWS, "A1"}:
        raise ValueError("Stage 1 does not contain exactly the five registered results.")
    for case, paper in PAPER_ROWS.items():
        row = rows[case]
        steps = 50 if case == "T50" else int(case[-1])
        if (row["seed"] != SEED or row["steps"] != steps or row["guidance"] != GUIDANCE
                or not math.isfinite(row["fid"]) or not math.isfinite(row["r3"])
                or row["fid"] > 2 * paper["fid"] or abs(row["r3"] - paper["r3"]) > 0.03
                or (case.startswith("S") and row["schedule"] != list(DEFAULT_SCHEDULES[steps]))):
            raise ValueError(f"Stage 1 {case} did not meet its frozen setup or Table 1 thresholds.")
    if not math.isfinite(rows["A1"]["fid"]):
        raise ValueError("Stage 1 lacks the v1 VAE reconstruction FID.")
    gates = {
        "strict_checkpoint_load", "all_fid_le_twice_paper", "all_r3_abs_diff_le_0_03",
        "all_three_self_checks",
    }
    if set(proof["conditions"]) != gates or any(proof["conditions"][key] is not True for key in gates):
        raise ValueError("Stage 1 lacks four passing gate decisions.")
    return proof


def _save_cache(path, arrays):
    temporary = path.with_suffix(".part")
    with temporary.open("xb") as stream:
        np.savez(stream, **arrays)
    temporary.rename(path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


class BatchTimer:
    def __init__(self, active, device):
        self.active = active
        self.device = device
        self.phases = {}
        if active:
            torch.cuda.synchronize(device)
            self.started = time.perf_counter()

    def run(self, key, function):
        if not self.active:
            return function()
        started = time.perf_counter()
        result = function()
        torch.cuda.synchronize(self.device)
        self.phases[key] = time.perf_counter() - started
        return result

    def finish(self):
        if self.active:
            self.phases["batch_total"] = time.perf_counter() - self.started
        return self.phases


def _generate_batch(model, teacher, arm, batch, seed, repeat, device, *, measure=False):
    mask = batch["mask"].to(device)
    if arm.model == "vae":
        _, latent = posterior_mean(model, batch, device)
        motion = batch["motion"].to(device) if arm.id == "GT" else model.vae.decode(latent, mask)
        return latent, motion, {}, {}

    ids, captions = batch["ids"], batch["text"]
    timer = BatchTimer(measure, device)

    def encode_text():
        text = captions + [""] * len(ids) if arm.model == "teacher" else captions
        conditions = model.text_encoder(text)
        teacher_conditions = teacher.text_encoder(captions) if arm.id == "E-99" else None
        return conditions, teacher_conditions

    conditions, teacher_conditions = timer.run("text_encode", encode_text)
    replay = {}

    def denoise():
        if arm.model == "teacher":
            return sample_teacher_ddim(model, conditions, ids, seed, repeat,
                                       steps=arm.updates, guidance=arm.guidance)
        sample = sample_student(model, conditions, ids, seed, repeat, schedule=arm.schedule)
        if arm.id == "S4" or arm.restart is not None:
            replay["s4_latent"] = sample
        if arm.restart is None:
            return sample
        restart = student_restart(model, sample, ids, seed, repeat)
        replay.update(restart_latent=restart.latent, restart_noise=restart.noise)
        if arm.id == "E-99":
            return teacher_clean_tail(teacher, teacher_conditions, restart)
        return sample_student(model, conditions, ids, seed, repeat, schedule=(99,), initial=restart.latent)

    latent = timer.run("denoise", denoise)
    decoder_model = teacher if arm.id == "E-99" else model
    motion = timer.run("decode", lambda: decoder_model.vae.decode(latent / decoder_model.vae_scale_factor, mask))
    return latent, motion, timer.finish(), replay


def _record_replay(digests, replay):
    for key, tensor in replay.items():
        if key not in digests:
            digests[key] = sha256()
        digests[key].update(tensor.detach().contiguous().cpu().numpy().tobytes())


def _run_arm(model, teacher, arm, records, mm_records, seed, device, output, deadline):
    key = f"{arm.id}-{seed}"
    print(f"{key}: start", flush=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    max_length = max(row.length for row in records)
    count = len(records)
    ids = np.asarray([row.id for row in records])
    arrays = {"ids": ids}
    latencies = []
    digests = {}
    mm_digests = {}
    offset = 0
    timed = arm.id in TIMED_ARMS

    for index, batch in enumerate(iter_batches(records, BATCH_SIZE)):
        _deadline(deadline)
        measure = timed and WARMUP_BATCHES <= index < WARMUP_BATCHES + TIMED_BATCHES
        if timed and index < WARMUP_BATCHES + TIMED_BATCHES and len(batch["ids"]) != BATCH_SIZE:
            raise ValueError("X2 requires one full warmup batch and 20 full timed batches.")
        latent, motion, timings, replay = _generate_batch(
            model, teacher, arm, batch, seed, 0, device, measure=measure,
        )
        _record_replay(digests, replay)
        if latent.shape != (len(batch["ids"]), 1, 256):
            raise ValueError(f"Non-v1 latent shape in {key}.")
        evaluated = evaluate_x1_batch(model, batch, latent, motion, max_length)
        end = offset + len(evaluated["ids"])
        if not np.array_equal(ids[offset:end], evaluated.pop("ids")):
            raise ValueError(f"Evaluator ID order differs in {key}.")
        for field, value in evaluated.items():
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite {field} at batch {index + 1} in {key}.")
            if field not in arrays:
                arrays[field] = np.empty((count, *value.shape[1:]), dtype=value.dtype)
            arrays[field][offset:end] = value
        offset = end
        if measure:
            latencies.append(timings)
        if (index + 1) % 25 == 0:
            print(f"{key}: {index + 1} batches", flush=True)

    if offset != count or len(latencies) != (TIMED_BATCHES if timed else 0):
        raise ValueError(f"Incomplete samples or timing coverage in {key}.")
    if arm.mm:
        batch = next(iter_batches(mm_records, BATCH_SIZE))
        embeddings = []
        for repeat in range(MM_REPEATS):
            _deadline(deadline)
            _, motion, _, replay = _generate_batch(model, teacher, arm, batch, seed, repeat, device)
            _record_replay(mm_digests, replay)
            _, embedding, _ = evaluate_batch(model, batch, motion)
            if not np.isfinite(embedding).all():
                raise ValueError(f"Non-finite MM embeddings in {key} repeat {repeat}.")
            embeddings.append(embedding)
        arrays["mm_embedding"] = np.stack(embeddings, axis=1)
        arrays["mm_ids"] = np.asarray(batch["ids"])

    phases = {name: float(np.mean([times[name] for times in latencies]))
              for name in LATENCY_KEYS} if timed else None
    measurements = {"model_calls_per_sample": arm.calls, "effective_updates": arm.updates,
                    "peak_mem_mb": torch.cuda.max_memory_allocated(device) / 1024**2}
    if timed:
        measurements["sec_per_batch"] = phases["batch_total"]
    arrays.update({name: np.asarray(value) for name, value in measurements.items()})
    _deadline(deadline)
    cache = _save_cache(output / f"{key}.npz", arrays)
    row = {
        "id": arm.id,
        "seed": seed,
        "samples": count,
        "cache": cache,
        **measurements,
        "sec_per_batch": phases["batch_total"] if timed else None,
        "latency_sec": phases,
        "latency_per_batch_sec": latencies,
        "elapsed_sec": time.monotonic() - started,
        "main_replay_sha256": {name: digest.hexdigest() for name, digest in digests.items()},
        "mm_replay_sha256": {name: digest.hexdigest() for name, digest in mm_digests.items()},
    }
    _publish(output / f"{key}.json", row)
    print(f"{key}: done in {row['elapsed_sec']:.1f}s", flush=True)
    return row


def _check_replay(runs, seed):
    keys = ("main_replay_sha256", "mm_replay_sha256")
    by_id = {row["id"]: row for row in runs if row["seed"] == seed}
    for key in keys:
        left, right = by_id["E-99"][key], by_id["Es-99"][key]
        s4 = by_id["S4"][key]["s4_latent"]
        if (set(left) != {"s4_latent", "restart_latent", "restart_noise"}
                or left != right or left["s4_latent"] != s4):
            raise ValueError(f"E-99 and Es-99 do not share the frozen S4 chain for seed {seed} ({key}).")


def _configuration(wiring_path, proof, assets, student, teacher, weights, records, mm_records, device):
    root = Path(student.cfg.DATASET.HUMANML3D.ROOT).resolve()
    evaluator = Path(student.cfg.model.t2m_path).resolve() / "t2m/text_mot_match/model/finest.tar"
    sampler_schedules = {}
    for steps in (50, 4):
        scheduler = copy(teacher.scheduler)
        scheduler.set_timesteps(steps)
        sampler_schedules[str(steps)] = scheduler.timesteps.tolist()
    return {
        "gate_commit": GATE_COMMIT,
        "code_commit": revision(),
        "v1_upstream_release_commit": V1_RELEASE,
        "wiring_result": {"path": str(wiring_path), "sha256": sha256_file(wiring_path),
                          "code_commit": proof["code_commit"], "conditions": proof["conditions"]},
        "command_argv": [sys.executable, "-u", "-m", "x2_v1_confirm", *sys.argv[1:]],
        "working_directory": str(Path.cwd()),
        "assets_root": str(assets),
        "weights": weights,
        "dataset_root": str(root),
        "dataset_split_sha256": sha256_file(root / "test.txt"),
        "evaluator": {"path": str(evaluator), "sha256": sha256_file(evaluator)},
        "split": "test",
        "sample_count": len(records),
        "fixed_records": True,
        "base_action_clusters": len(_clusters(np.asarray([record.id for record in records]))),
        "seeds": list(SEEDS),
        "seeds_are_generation_seeds": True,
        "batch_size": BATCH_SIZE,
        "workers": 0,
        "persistent_workers": False,
        "dtype": "float32",
        "mm_prompt_count": len(mm_records),
        "mm_repeats": MM_REPEATS,
        "mm_deterministic_controls": "not applicable",
        "control_latent": "v1 VAE posterior mean",
        "vae_scale_factor": student.vae_scale_factor,
        "teacher_timesteps": sampler_schedules,
        "arms": [asdict(arm) for arm in ARMS],
        "warmup_batches": WARMUP_BATCHES,
        "timed_batches": TIMED_BATCHES,
        "timed_arms": sorted(TIMED_ARMS),
        "timing": "CUDA-synchronized text, denoise, and decode. Next 20 full batches after one warmup.",
        "budget_seconds": BUDGET_SECONDS,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "gpu": torch.cuda.get_device_name(device),
    }


@torch.inference_mode()
def run(wiring_path, assets, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh X2 v1 Stage 2 output directory.")
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    manifest_path = output / "generation.json"
    manifest = {"status": "running", "phase": "authorization", "gate_commit": GATE_COMMIT, "runs": []}
    _publish(manifest_path, manifest)
    try:
        # load_pair itself asks the upstream data module for a tiny test sample.
        # Only call it after independently verifying the recorded Stage 1 gate.
        proof = _authorize(wiring_path)
        device = torch.device("cuda")
        set_seed(SEED)
        _deadline(deadline)
        student, teacher, weights = load_pair(assets, device, output)
        for role in ("student", "teacher"):
            if weights[role] != proof["strict_load"][role]:
                raise ValueError(f"Stage 2 {role} checkpoint or configuration differs from Stage 1.")
        records = load_records(student.cfg, split="test")
        if len(records) != SAMPLE_COUNT:
            raise ValueError(f"Expected all {SAMPLE_COUNT} fixed test rows, got {len(records)}.")
        mm_records = [records[index] for index in mm_prompt_indices(len(records))]
        config = _configuration(wiring_path, proof, assets, student, teacher, weights, records, mm_records, device)
        _publish(output / "config.json", config)
        manifest.update(config)
        for seed in SEEDS:
            for arm in ARMS:
                manifest["phase"] = "generation"
                manifest["active"] = {"id": arm.id, "seed": seed}
                _publish(manifest_path, manifest)
                model = teacher if arm.model == "teacher" else student
                row = _run_arm(model, teacher, arm, records, mm_records, seed, device, output, deadline)
                manifest["runs"].append(row)
                manifest["elapsed_sec"] = time.monotonic() - started
                _publish(manifest_path, manifest)
            _check_replay(manifest["runs"], seed)
        del model, student, teacher, records, mm_records
        release_gpu()
        _deadline(deadline)

        manifest.pop("active", None)
        manifest.update(status="complete", phase="generation_complete", paired_replays_verified=True,
                        elapsed_sec=time.monotonic() - started)
        _publish(manifest_path, manifest)
        from x2_v1_stats import summarize

        stats = summarize(output, manifest, deadline=deadline)
        _deadline(deadline)
        _publish(output / "result.json", {**manifest, "statistics": stats, "status": "complete",
                                         "phase": "finished", "evaluation_elapsed_seconds": time.monotonic() - started})
        return 0
    except (Exception, KeyboardInterrupt) as error:
        failure = {"status": "blocked", "failure_type": type(error).__name__,
                   "stopped_reason": str(error), "traceback": traceback.format_exc(),
                   "evaluation_elapsed_seconds": time.monotonic() - started}
        _publish(output / "result.json", {**manifest, **failure})
        if manifest["status"] != "complete":
            _publish(manifest_path, {**manifest, **failure})
        print(f"Stage 2 blocked during {manifest['phase']}: {error}", file=sys.stderr, flush=True)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiring-result", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    return run(args.wiring_result.resolve(), args.assets.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
