"""Run the preregistered X3 test confirmation after a passing validation receipt."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
import torch

from g0a_data import evaluate_batch, iter_batches, load_records
from g0a_run import BATCH, STUDENT, TEACHER, config_for, load_model, release_gpu, revision, sha256_file
from g0a_stats import DIVERSITY_TIMES, GROUP_SIZE, MM_PROMPTS, MM_REPEATS, PRIMARY_SEED, _retrieval_values, mm_prompt_indices
from k1b_test_stats import _clusters, _expand_clusters, _weighted_fid_reference
from mld.models.metrics.utils import calculate_diversity_np
from mld.utils.utils import set_seed
from x1_first import evaluate_x1_batch
from x1_metrics import X1_BOOTSTRAP_REPLICATES, _estimate, _fid_reference, _row_cache
from x1_sampling import sample_teacher_ddim, validate_restart_models
from x2_v1_confirm import BatchTimer, _record_replay, _save_cache
from x2_v1_stats import _bootstrap_point, _mean_delta, _paired_difference


GATE = "cfaf37b3509d67dfaea89cf9aee6d813d28b4eaf"
X1_ARTIFACTS = "424f394ebffab68cfdc6c7e5525ed5c0f8967e08"
X1_IMPLEMENTATION = "e7c05475cf707f0f73866a4865168f508c787449"
SEEDS = (1234, 4321, 2026)
STUDENT_CONTROL = "student-continuation"
SAMPLE_COUNT = 4198
BUDGET_SECONDS = 1500
FULL_TIMED_BATCHES = 21


def _publish(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("X3 A2 reached its registered 25-minute deadline.")


def _authorize(path):
    from x3_sampling import ARMS
    from x3_val import select_candidates

    proof = _load(path)
    if (proof["gate_commit"] != GATE or proof["status"] != "complete" or proof["test_authorized"] is not True
            or proof["split"] != "val" or proof["seed"] != PRIMARY_SEED or proof["sample_count"] != 1400
            or not 0 < proof["elapsed_seconds"] <= BUDGET_SECONDS):
        raise ValueError("X3 A2 requires the completed, authorizing validation receipt.")
    s3, e99 = (proof["self_checks"][key] for key in ("s3", "e99"))
    error = abs(e99["reference_jerk_gap"] - e99["observed_jerk_gap"])
    if (s3["passed"] is not True or s3["max_abs_error"] != 0
            or e99["passed"] is not True or not math.isfinite(error) or error > 0.005
            or not math.isclose(e99["absolute_error"], error, rel_tol=0, abs_tol=1e-15)):
        raise ValueError("X3 A1 does not have the two passing frozen self-checks.")
    stats = proof["statistics"]
    actual = {(r["config_id"], r["seed"]) for r in stats["rows"]}
    expected = {("GT", None), *((arm, PRIMARY_SEED) for arm in ARMS)}
    if (actual != expected or len(actual) != len(stats["rows"]) or stats["sample_count"] != 1400
            or stats["bootstrap_replicates"] != 1000 or stats["bootstrap_seed"] != PRIMARY_SEED):
        raise ValueError("X3 A1 receipt does not contain the preregistered matrix and bootstrap.")
    candidates, selected = select_candidates(stats)
    if candidates != proof["candidates"] or selected != proof["selected_candidate"] or selected in (None, "E-99"):
        raise ValueError("The preregistered A1 selector does not authorize the proposed candidate.")
    arm = ARMS[selected]
    if arm.base is None or arm.timestep is None or arm.cfg or arm.calls > 5:
        raise ValueError("The selected row does not admit the registered same-call one-step student control.")
    return proof, arm


def _verify_x1(references, output, a1_assets, deadline):
    cfg_path = references / "config.json"
    manifest_path = references / "generation.json"
    cfg, manifest = _load(cfg_path), _load(manifest_path)
    if (cfg["implementation_commit"] != X1_IMPLEMENTATION or cfg["split"] != "test"
            or cfg["sample_count"] != SAMPLE_COUNT or cfg["seeds"] != list(SEEDS)
            or manifest["status"] != "complete"):
        raise ValueError("X1 GT reference is not the frozen three-seed HumanML3D test cache.")
    weight_info = {}
    for role, model in (("student", STUDENT), ("teacher", TEACHER)):
        path = Path(config_for(model, output, split="test").TEST.CHECKPOINTS)
        digest = sha256_file(path)
        if digest != cfg["weights"][model]["sha256"]:
            raise ValueError(f"X3 sampling checkpoint differs from X1: {model}")
        if digest != a1_assets[role]["sha256"]:
            raise ValueError(f"X3 A2 sampling checkpoint differs from A1: {model}")
        weight_info[role] = {"model": model, "path": str(path.resolve()), "sha256": digest,
                             "a1_checkpoint_path": a1_assets[role]["path"],
                             "source_config_path": str((Path("configs") / f"{model}.yaml").resolve()),
                             "resolved_config": f"{role}-config.yaml"}
    references_by_seed = {}
    digests = []
    for row in manifest["runs"]:
        if row["id"] != "GT":
            continue
        _deadline(deadline)
        seed, descriptor = row["seed"], row["cache"]
        path = Path(descriptor["path"])
        if (seed not in SEEDS or seed in references_by_seed or row["samples"] != SAMPLE_COUNT
                or path.stat().st_size != descriptor["bytes"] or sha256_file(path) != descriptor["sha256"]):
            raise ValueError(f"X1 GT cache provenance differs for seed {seed}.")
        references_by_seed[seed] = path
        digests.append({"seed": seed, **descriptor})
    if references_by_seed.keys() != set(SEEDS):
        raise ValueError("X1 is missing a frozen GT reference seed.")
    return references_by_seed, {
        "delivery_commit": X1_ARTIFACTS, "implementation_commit": X1_IMPLEMENTATION,
        "config_sha256": sha256_file(cfg_path), "manifest_sha256": sha256_file(manifest_path),
        "ground_truth": digests, "weights": weight_info,
    }


def _same_text_encoder(student, teacher):
    left = OmegaConf.to_container(student.cfg.model.text_encoder, resolve=True)
    right = OmegaConf.to_container(teacher.cfg.model.text_encoder, resolve=True)
    if left != right or type(student.text_encoder) is not type(teacher.text_encoder):
        return False
    left_state, right_state = student.text_encoder.state_dict(), teacher.text_encoder.state_dict()
    if not left_state or left_state.keys() != right_state.keys():
        return False
    return all(left_state[key].dtype == right_state[key].dtype
               and torch.equal(left_state[key], right_state[key]) for key in left_state)


def _sample(student, teacher, name, candidate, shared_encoder, batch, seed, repeat, device, measure):
    from x3_sampling import BASES, restart_latent, sample_base, student_finish, teacher_finish

    mask = batch["mask"].to(device)
    ids, captions = batch["ids"], batch["text"]
    timer = BatchTimer(measure, device)
    replay = {}
    if name == "T50":
        model = teacher
        conditions = timer.run("text_encode", lambda: teacher.text_encoder(captions + [""] * len(captions)))
        latent = timer.run("denoise", lambda: sample_teacher_ddim(
            teacher, conditions, ids, seed, repeat, steps=50, guidance=7.5,
        ))
    else:
        model = student

        def encode():
            conditions = student.text_encoder(captions)
            if name == candidate.id and not shared_encoder:
                return conditions, teacher.text_encoder(captions)
            return conditions, conditions

        conditions, teacher_conditions = timer.run("text_encode", encode)

        def denoise():
            base_name = "S4" if name == "S4" else candidate.base
            clean = sample_base(student, conditions, batch, base_name, seed, repeat)
            if name == "S4":
                return clean
            restart = restart_latent(student, clean, ids, seed, repeat, candidate.timestep)
            replay.update(base_clean=clean, restart_latent=restart.latent, restart_noise=restart.noise)
            if name == STUDENT_CONTROL:
                return student_finish(student, conditions, restart, BASES[base_name][1])
            return teacher_finish(teacher, teacher_conditions, restart)

        latent = timer.run("denoise", denoise)
    # Match X1 test: teacher finish and student continuation use the same student decoder.
    motion = timer.run("decode", lambda: model.vae.decode(latent / model.vae_scale_factor, mask))
    return latent, motion, timer.finish(), replay


def _measure_t50(student, teacher, candidate, shared_encoder, records, device, deadline):
    times = []
    subset = records[:FULL_TIMED_BATCHES * BATCH]
    for index, batch in enumerate(iter_batches(subset, BATCH)):
        _deadline(deadline)
        if len(batch["ids"]) != BATCH:
            raise ValueError("T50 timing requires one full warmup and 20 full measured batches.")
        _, _, time_row, _ = _sample(student, teacher, "T50", candidate, shared_encoder, batch, SEEDS[0],
                                    0, device, measure=index > 0)
        if index > 0:
            times.append(time_row)
    return _latency(times)


def _latency(times):
    if len(times) != FULL_TIMED_BATCHES - 1:
        raise ValueError("Timing requires exactly 20 post-warmup batches.")
    return {"sec_per_batch": {key: float(np.mean([row[key] for row in times])) for key in times[0]},
            "per_batch_sec": times, "seed": SEEDS[0], "batch_size": BATCH, "warmup_batches": 1}


def _generate_arm(student, teacher, name, candidate_name, candidate, shared_encoder, records, seed, device,
                  output, deadline):
    started = time.monotonic()
    ids = np.asarray([record.id for record in records])
    max_length = max(record.length for record in records)
    arrays = {"ids": ids}
    replay_main, replay_mm = {}, {}
    times, offset = [], 0
    timed = seed == SEEDS[0] and name in ("S4", candidate_name)
    torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(iter_batches(records, BATCH)):
        _deadline(deadline)
        measure = timed and 0 < index < FULL_TIMED_BATCHES
        if timed and index < FULL_TIMED_BATCHES and len(batch["ids"]) != BATCH:
            raise ValueError(f"{name} timing requires 21 full batches.")
        latent, motion, timings, replay = _sample(student, teacher, name, candidate, shared_encoder, batch,
                                                   seed, 0, device, measure)
        if latent.shape != (len(batch["ids"]), 16, 32):
            raise ValueError(f"Unexpected V2 latent shape for {name}-{seed}.")
        if measure:
            times.append(timings)
        _record_replay(replay_main, replay)
        fields = evaluate_x1_batch(student, batch, latent, motion, max_length)
        end = offset + len(fields["ids"])
        if not np.array_equal(ids[offset:end], fields.pop("ids")):
            raise ValueError(f"Evaluator output is not in the frozen row order: {name}-{seed}")
        for field, value in fields.items():
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite {field} in {name}-{seed}, batch {index + 1}")
            if field not in arrays:
                arrays[field] = np.empty((len(records), *value.shape[1:]), dtype=value.dtype)
            arrays[field][offset:end] = value
        offset = end
        if (index + 1) % 25 == 0:
            print(f"{name}-{seed}: {index + 1} batches", flush=True)
    if offset != len(records):
        raise ValueError(f"{name}-{seed} did not generate every fixed test row.")
    mm_records = [records[index] for index in mm_prompt_indices(len(records))]
    batch = next(iter_batches(mm_records, BATCH))
    mm_embeddings = []
    for repeat in range(MM_REPEATS):
        _deadline(deadline)
        _, motion, _, replay = _sample(student, teacher, name, candidate, shared_encoder, batch, seed,
                                        repeat, device, False)
        _record_replay(replay_mm, replay)
        _, embedding, _ = evaluate_batch(student, batch, motion)
        if not np.isfinite(embedding).all():
            raise ValueError(f"Non-finite MM embedding in {name}-{seed}, repeat {repeat}.")
        mm_embeddings.append(embedding)
    calls = 4 if name == "S4" else candidate.calls
    timing = _latency(times) if timed else None
    arrays.update(mm_embedding=np.stack(mm_embeddings, axis=1), mm_ids=np.asarray(batch["ids"]),
                  model_calls_per_sample=np.asarray(calls), effective_updates=np.asarray(calls),
                  peak_mem_mb=np.asarray(torch.cuda.max_memory_allocated(device) / 1024 ** 2))
    if timing:
        arrays["sec_per_batch"] = np.asarray(timing["sec_per_batch"]["batch_total"])
    cache = _save_cache(output / f"{name}-{seed}.npz", arrays)
    return {"id": name, "seed": seed, "samples": offset, "cache": cache, "calls": calls, "latency": timing,
            "elapsed_sec": time.monotonic() - started,
            "paired_sha256": {
                "main": {key: value.hexdigest() for key, value in replay_main.items()},
                "mm": {key: value.hexdigest() for key, value in replay_mm.items()},
            }}


def _read_cache(path, ids, lengths, text, mm):
    with np.load(path, allow_pickle=False) as raw:
        if not np.array_equal(raw["lengths"], lengths):
            raise ValueError(f"Cache sequence lengths do not match fixed test records: {path}.")
    return _row_cache(path, ids=ids, text=text, expected_mm=mm)


def _contrast_rows(points, samples, gt, ids, plan, deadline):
    clusters = _clusters(ids)
    mm_clusters = _clusters(ids[mm_prompt_indices(len(ids))])
    rng = np.random.RandomState(PRIMARY_SEED)
    count = X1_BOOTSTRAP_REPLICATES
    draws = rng.randint(len(clusters), size=(count, len(clusters)))
    mm_draws = rng.randint(len(mm_clusters), size=(count, len(mm_clusters)))
    observed = {name: [_paired_difference(points[left, seed], points[right, seed]) for seed in SEEDS]
                for name, left, right in plan}
    results = {name: {metric: np.empty((count, len(SEEDS))) for metric in seed_deltas[0]}
               for name, seed_deltas in observed.items()}
    for index, (selected_clusters, selected_mm) in enumerate(zip(draws, mm_draws)):
        _deadline(deadline)
        selected = _expand_clusters(clusters, selected_clusters)
        prompts = _expand_clusters(mm_clusters, selected_mm)
        weights = np.bincount(selected, minlength=len(ids))
        used = np.flatnonzero(weights)
        allocation = (used, weights[used].astype(np.float64), len(selected) - 1)
        reference = _weighted_fid_reference(gt["motion_embedding"], *allocation)
        median = np.median(gt["jerk"][selected])
        estimated = {key: _bootstrap_point(data, retrieval[:, 2], selected, prompts, median, allocation, reference)
                     for key, (data, retrieval) in samples.items()}
        for name, left, right in plan:
            for column, seed in enumerate(SEEDS):
                diff = _paired_difference(estimated[left, seed], estimated[right, seed])
                for metric, value in diff.items():
                    results[name][metric][index, column] = value
        if (index + 1) % 100 == 0:
            print(f"X3 A2 paired bootstrap: {index + 1}/{count}", flush=True)

    def ci95(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    return [
        {"id": name, "lhs": left, "rhs": right, "delta": _mean_delta(observed[name]),
         "ci95": {metric: ci95(values.mean(axis=1)) for metric, values in results[name].items()},
         "per_seed": [{"seed": seed, "delta": delta,
                       "ci95": {metric: ci95(values[:, index]) for metric, values in results[name].items()}}
                      for index, (seed, delta) in enumerate(zip(SEEDS, observed[name]))],
         "valid_bootstrap_replicates": {metric: count for metric in results[name]}}
        for name, left, right in plan
    ]


def _h4(contrasts):
    base, control = contrasts
    delta, ci = base["delta"], base["ci95"]
    conditions = {
        "jerk_gap": delta["jerk_gap"] <= -0.25 and ci["jerk_gap"][1] < 0,
        "skate_ratio": ci["skate_ratio"][1] < 0,
        "teacher_specific": all(control["ci95"][metric][1] < 0 for metric in ("jerk_gap", "skate_ratio")),
        "mean_speed_and_contact_cover": all(abs(delta[f"{metric}_relative_change"]) <= 0.10
                                            for metric in ("mean_speed", "contact_cover")),
        "r3": ci["r3"][0] >= -0.010,
        "fid": delta["fid"] <= 0.03,
    }
    evidence = {
        "jerk_gap": {"delta": delta["jerk_gap"], "ci95": ci["jerk_gap"],
                     "max_delta": -0.25, "exclusive_ci95_upper_limit": 0},
        "skate_ratio": {"delta": delta["skate_ratio"], "ci95": ci["skate_ratio"], "exclusive_ci95_upper_limit": 0},
        "teacher_specific": {
            metric: {"delta": control["delta"][metric], "ci95": control["ci95"][metric]}
            for metric in ("jerk_gap", "skate_ratio")
        },
        "mean_speed_and_contact_cover": {
            metric: {"relative_change": delta[f"{metric}_relative_change"], "absolute_limit": 0.10}
            for metric in ("mean_speed", "contact_cover")
        },
        "r3": {"delta": delta["r3"], "ci95": ci["r3"], "min_ci95_lower": -0.010},
        "fid": {"delta": delta["fid"], "ci95": ci["fid"], "max_delta": 0.03},
    }
    return {"established": all(conditions.values()), "conditions": conditions, "evidence": evidence}


def _statistics(runs, gt_paths, ids, lengths, candidate_name, deadline):
    _deadline(deadline)
    expected = {(name, seed) for name in ("S4", candidate_name, STUDENT_CONTROL) for seed in SEEDS}
    if (len(runs) != len(expected) or {(row["id"], row["seed"]) for row in runs} != expected
            or any(row["samples"] != SAMPLE_COUNT for row in runs)):
        raise ValueError("A2 has an incomplete or unregistered generated matrix.")
    with np.load(gt_paths[SEEDS[0]], allow_pickle=False) as truth:
        text = np.asarray(truth["text_embedding"], dtype=np.float64)
    if text.ndim != 2 or len(text) != SAMPLE_COUNT or not np.isfinite(text).all():
        raise ValueError("X1 reference has invalid common test text features.")
    gt = _read_cache(gt_paths[SEEDS[0]], ids, lengths, text, mm=False)
    for seed in SEEDS[1:]:
        current = _read_cache(gt_paths[seed], ids, lengths, text, mm=False)
        if any(not np.array_equal(gt[field], current[field]) for field in (
            "motion_embedding", "jerk", "skate_ratio", "mean_speed", "contact_cover", "hf_ratio",
        )):
            raise ValueError("Deterministic X1 ground truth differs across generation seeds.")
    gt_med, gt_p90 = np.median(gt["jerk"]), np.quantile(gt["jerk"], 0.90)
    if gt_med <= 0 or gt_p90 <= 0:
        raise ValueError("Unusable ground truth jerk reference.")
    row_order = np.random.RandomState(PRIMARY_SEED).permutation(len(ids))
    retrieval_count = len(ids) // GROUP_SIZE * GROUP_SIZE
    groups = row_order[:retrieval_count].reshape(-1, GROUP_SIZE)
    plan = (("H4-S4", candidate_name, "S4"), ("H4-student", candidate_name, STUDENT_CONTROL))
    points, samples = {}, {}
    with threadpool_limits(limits=4, user_api="blas"):
        reference = _fid_reference(gt["motion_embedding"])
        for run in runs:
            _deadline(deadline)
            key, path = (run["id"], run["seed"]), Path(run["cache"]["path"])
            if path.stat().st_size != run["cache"]["bytes"] or sha256_file(path) != run["cache"]["sha256"]:
                raise ValueError(f"Cache integrity differs from the generation receipt: {path}")
            data = _read_cache(path, ids, lengths, text, mm=True)
            retrieval = _retrieval_values(text, data["motion_embedding"], groups)
            point = _estimate(data, retrieval, np.arange(len(ids)), np.arange(MM_PROMPTS),
                              gt_med, gt_p90, reference)
            point["jerk_log_ratio"] = float(np.log(point["jerk_med"] / gt_med))
            point["diversity"] = float(calculate_diversity_np(
                data["motion_embedding"], DIVERSITY_TIMES, rng=np.random.RandomState(PRIMARY_SEED),
            ))
            points[key], samples[key] = point, (data, retrieval)
        contrasts = _contrast_rows(points, samples, gt, ids, plan, deadline)
    return {
        "sample_count": len(ids), "retrieval_count": retrieval_count, "seeds": list(SEEDS),
        "rows": [{"config_id": config, "seed": seed, **point} for (config, seed), point in points.items()],
        "contrasts": contrasts, "decision": _h4(contrasts),
        "bootstrap": {"replicates": X1_BOOTSTRAP_REPLICATES, "bootstrap_seed": PRIMARY_SEED,
                      "base_action_clusters": len(_clusters(ids)), "percentile_interval": [2.5, 97.5],
                      "shared_draws_across_generation_seeds": True,
                      "aggregation": "average the same-seed paired differences within each shared draw"},
    }


@torch.no_grad()
def run(val_result, x1_reference, output):
    from x3_sampling import BASES

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh output directory for A2.")
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    result = {"status": "running", "phase": "authorize", "gate_commit": GATE,
              "code_commit": revision(), "working_directory": str(Path.cwd()),
              "command_argv": [sys.executable, "-u", "-m", "x3_confirm", *sys.argv[1:]], "runs": []}
    output_path = output / "result.json"
    _publish(output_path, result)
    try:
        proof, candidate = _authorize(val_result)
        winner = proof["selected_candidate"]
        gt_paths, source = _verify_x1(x1_reference, output, proof["assets"], deadline)
        base_schedule, base_guidance = BASES[candidate.base]
        result.update(phase="setup", selected_candidate=winner, split="test", sample_count=SAMPLE_COUNT,
                      budget_seconds=BUDGET_SECONDS, seeds=list(SEEDS), batch_size=BATCH, workers=0,
                      ground_truth=source, a1_receipt_sha256=sha256_file(val_result),
                      a1_code_commit=proof["code_commit"], base=candidate.base, schedule=list(base_schedule),
                      student_guidance=base_guidance, restart_timestep=candidate.timestep,
                      denoiser_calls={"S4": 4, winner: candidate.calls, STUDENT_CONTROL: candidate.calls},
                      teacher_terminal_alpha_prev=1.0, t50_timing_only=True)
        _publish(output_path, result)
        _deadline(deadline)
        set_seed(SEEDS[0])
        device = torch.device("cuda")
        student = load_model(STUDENT, device, output, split="test")
        teacher = load_model(TEACHER, device, output, split="test")
        validate_restart_models(student, teacher)
        for role, model in (("student", student), ("teacher", teacher)):
            OmegaConf.save(model.cfg, output / source["weights"][role]["resolved_config"], resolve=True)
        shared = _same_text_encoder(student, teacher)
        records = load_records(student.cfg, split="test")
        ids = np.asarray([record.id for record in records])
        lengths = np.asarray([record.length for record in records])
        if len(records) != SAMPLE_COUNT or ids.tolist() != sorted(set(ids)):
            raise ValueError("X3 does not have the frozen 4,198 fixed test records.")
        with np.load(gt_paths[SEEDS[0]], allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], ids) or not np.array_equal(cache["lengths"], lengths):
                raise ValueError("X3 test IDs or sequence lengths differ from the published X1 GT.")
        result.update(phase="generation", shared_sentence_encoder=shared,
                      text_encode_policy="one shared conditional embedding" if shared else "separate encoders",
                      torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
        _publish(output / "config.json", result)
        timings = {}
        for seed in SEEDS:
            rows = {}
            for name in ("S4", winner, STUDENT_CONTROL):
                row = _generate_arm(student, teacher, name, winner, candidate, shared, records, seed, device,
                                    output, deadline)
                rows[name] = row
                result["runs"].append(row)
                if row["latency"] is not None:
                    timings[name] = row["latency"]
                _publish(output_path, result)
            hashes = rows[winner]["paired_sha256"]
            if (hashes != rows[STUDENT_CONTROL]["paired_sha256"]
                    or any(set(hashes[scope]) != {"base_clean", "restart_latent", "restart_noise"}
                           for scope in ("main", "mm"))):
                raise ValueError(f"Candidate and student control fail the matched restart check for seed {seed}.")
        timings["T50"] = _measure_t50(student, teacher, candidate, shared, records, device, deadline)
        del records, student, teacher
        release_gpu()
        result.update(phase="statistics", generation_elapsed_seconds=time.monotonic() - started, latency=timings,
                      paired_restarts_verified=True)
        _publish(output / "generation.json", {**result, "status": "complete"})
        _publish(output_path, result)
        result["statistics"] = _statistics(result["runs"], gt_paths, ids, lengths, winner, deadline)
        _deadline(deadline)
        result.update(status="complete", phase="finished")
        exit_code = 0
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="blocked", stopped_reason=str(error), error_type=type(error).__name__,
                      traceback=traceback.format_exc())
        print(f"X3 A2 blocked during {result['phase']}: {error}", file=sys.stderr, flush=True)
        exit_code = 1
    result["evaluation_elapsed_seconds"] = time.monotonic() - started
    _publish(output_path, result)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-result", required=True, type=Path)
    parser.add_argument("--x1-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    return run(args.val_result.resolve(), args.x1_reference.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
