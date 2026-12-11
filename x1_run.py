"""Generate or analyze the remaining frozen X1 runs after the first handoff."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch

from g0a_data import evaluate_batch, iter_batches, load_records
from g0a_run import (
    BATCH, ORIGINAL, PRIMARY, STUDENT, TEACHER, Run, config_for, generate_batch,
    load_model, merge_batches, release_gpu, revision, save_cache, sha256_file, write_json,
)
from g0a_sampler import sample_motion_latent
from g0a_stats import fid
from mld.utils.utils import set_seed
from x1_first import FIRST, GATE_COMMIT, measure_arm, verify_reference_caches
from x1_metrics import hf_ratio, summarize_x1
from x1_postprocess import modify_features, postprocess_self_check
from x1_sampling import (
    finish_student, finish_teacher, restart_s4, restart_self_check,
    sample_teacher_ddim, validate_restart_models,
)


FIRST_DELIVERY = "97a89f0a11c332d92c411c55b23ba398450366f7"
REFERENCE_GATE = "f6e35be"
SECONDARY = 4321
S4 = Run("S4", STUDENT, PRIMARY, ORIGINAL, 13.5, mm=True)
BUDGET_SECONDS = 2 * 60 * 60
REUSED = {
    ("A1", None): "A1.npz",
    ("T50", PRIMARY): "T50-1234.npz",
    ("S4", PRIMARY): "S4-1234.npz",
    ("S2", PRIMARY): "S2-1234.npz",
    ("S1", PRIMARY): "S1-1234.npz",
    ("P-A1", PRIMARY): "P-A1-1234.npz",
    ("P-B1", PRIMARY): "P-B1-1234.npz",
}


@dataclass(frozen=True)
class Arm:
    id: str
    group: str
    seed: int = PRIMARY
    schedule: tuple[int, ...] | None = None
    steps: int | None = None
    guidance: float | tuple[float, ...] | None = None
    gamma: float = 1.0
    mm: bool = True
    calls: int = 4
    restart: int | None = None

    @property
    def key(self):
        return self.id, self.seed

    @property
    def cache_key(self):
        return f"{self.id}-{self.seed}"


def teacher_arm(name, steps, guidance, seed=PRIMARY):
    return Arm(name, "A", seed, steps=steps, guidance=guidance, mm=False, calls=2 * steps)


def student_arm(name, group, schedule, guidance, seed=PRIMARY):
    return Arm(name, group, seed, schedule=schedule, steps=len(schedule),
               guidance=guidance, calls=len(schedule))


TEACHER_ARMS = (
    *(teacher_arm(f"A-w{w:g}", 50, w) for w in (2.5, 5.0, 10.0, 12.5)),
    *(teacher_arm(f"A-n{steps}", steps, 7.5) for steps in (10, 4)),
    teacher_arm("T50", 50, 7.5, SECONDARY),
)
STUDENT_ARMS = (
    *(student_arm(f"B-4-w{w:g}", "B", ORIGINAL, w) for w in (5.0, 10.0, 15.0)),
    student_arm(FIRST.id, "B", ORIGINAL, 7.5, SECONDARY),
    student_arm("S4", "B", ORIGINAL, 13.5, SECONDARY),
    *(student_arm(f"B-2-w{w:g}", "B", (699, 299), w) for w in (5.0, 7.5, 10.0)),
    *(student_arm(f"B-1-w{w:g}", "B", (799,), w) for w in (5.0, 12.5)),
    student_arm("C-last-99", "C", (699, 399, 299, 99), 12.5),
    *(student_arm("C-4-" + "-".join(map(str, schedule)), "C", schedule, 12.5) for schedule in (
        (699, 399, 199, 99), (699, 499, 299, 99), (799, 599, 399, 199),
    )),
    *(student_arm("C-5-" + "-".join(map(str, schedule)), "C", schedule, 12.5) for schedule in (
        (699, 399, 299, 299, 99), (699, 399, 299, 199, 99),
    )),
    student_arm("D-high-low", "D", ORIGINAL, (13.5, 13.5, 8.0, 8.0)),
    student_arm("D-linear", "D", ORIGINAL, (13.5, 11.7, 9.8, 8.0)),
    student_arm("D-low-high", "D", ORIGINAL, (8.0, 8.0, 13.5, 13.5)),
    student_arm("D-low-t-high-low", "D", (699, 399, 199, 99), (13.5, 13.5, 8.0, 8.0)),
    student_arm("D-c", "D", ORIGINAL, 10.75),
)
TAIL_ARMS = (
    Arm("E-199", "E", schedule=(199, 99), steps=2, calls=6, restart=199),
    Arm("E-99", "E", schedule=(99,), steps=1, calls=5, restart=99),
    Arm("E-199g", "E", schedule=(199, 99), steps=2, guidance=7.5, calls=8, restart=199),
    Arm("Es-199", "E", schedule=(199, 99), steps=2, guidance=13.5, calls=6, restart=199),
    Arm("Es-99", "E", schedule=(99,), steps=1, guidance=13.5, calls=5, restart=99),
)
POST_ARMS = tuple(Arm(name, "G", mm=False, schedule=ORIGINAL, steps=4, guidance=13.5)
                  for name in ("L", "G", "GL"))
ARMS = TEACHER_ARMS + STUDENT_ARMS + TAIL_ARMS + POST_ARMS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validated_file(path, manifest):
    if path.stat().st_size != manifest["bytes"] or sha256_file(path) != manifest["sha256"]:
        raise ValueError(f"Cache size or hash mismatch for {path}.")
    return path


def remaining_deadline(dest, *, for_statistics=False):
    first = read_json(dest / "first-result.json")
    measured = read_json(dest / "first-generation.json")["elapsed_sec"] + first["stats_elapsed_sec"]
    if for_statistics:
        measured += read_json(dest / "remaining-generation.json")["elapsed_sec"]
        if (dest / "reference-rebuild.json").is_file():
            measured += read_json(dest / "reference-rebuild.json")["elapsed_sec"]
    return time.monotonic() + BUDGET_SECONDS - measured


def timed(run, device, extra_sec=0.0):
    def execute(batch, repeat):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        latent, motion = run(batch, repeat)
        torch.cuda.synchronize(device)
        return latent, motion, time.perf_counter() - start + extra_sec
    return execute


def teacher_batch(model, arm, batch, repeat, device):
    conditions = model.text_encoder(batch["text"] + [""] * len(batch["ids"]))
    latent = sample_teacher_ddim(model, conditions, batch["ids"], arm.seed, repeat,
                                 steps=arm.steps, guidance=arm.guidance)
    return latent, model.vae.decode(latent / model.vae_scale_factor, batch["mask"].to(device))


def student_batch(model, arm, batch, repeat, device):
    run = Run(arm.id, STUDENT, arm.seed, arm.schedule, arm.guidance, arm.gamma, arm.mm)
    return generate_batch(model, run, batch, device, repeat)


def tail_batch(student, teacher, arm, batch, repeat, device):
    texts = batch["text"]
    text = student.text_encoder(texts)
    start = sample_motion_latent(student, text, batch["length"], batch["ids"], arm.seed,
                                repeat, schedule=ORIGINAL, guidance=13.5)
    restart = restart_s4(student.scheduler, start, batch["ids"], arm.seed, repeat,
                         timestep=arm.restart)
    if arm.id.startswith("Es-"):
        latent = finish_student(student, text, restart, batch["ids"], arm.seed, repeat)
    else:
        teacher_text = texts if arm.guidance is None else texts + [""] * len(texts)
        conditions = teacher.text_encoder(teacher_text)
        latent = finish_teacher(teacher, conditions, restart, guidance=arm.guidance)
    return latent, student.vae.decode(latent / student.vae_scale_factor, batch["mask"].to(device))


def pad_frames(array, max_length):
    return np.pad(array, ((0, 0), (0, max_length - array.shape[1]), *((0, 0),) * (array.ndim - 2)))


def save_truth_joints(student, records, dest, device):
    max_length = max(record.length for record in records)
    chunks = []
    for batch in iter_batches(records, BATCH):
        joints = student.feats2joints(batch["motion"].to(device)).cpu().numpy()
        chunks.append({"ids": np.asarray(batch["ids"]), "lengths": np.asarray(batch["length"]),
                       "joints": pad_frames(joints, max_length), "hf_ratio": hf_ratio(joints, batch["length"])})
    return save_cache(dest / "GT-joints.npz", merge_batches(chunks))


def postprocess_runs(student, records, base_dir, dest, device, deadline):
    max_length = max(record.length for record in records)
    raw_features = []
    raw_latents = []
    norms = student.datamodule.hparams
    mean = torch.as_tensor(norms["mean"], dtype=torch.float32)
    std = torch.as_tensor(norms["std"], dtype=torch.float32)

    def replay(batch, repeat):
        latent, motion = generate_batch(student, S4, batch, device, repeat)
        raw_features.append(pad_frames(motion.cpu().numpy(), max_length))
        raw_latents.append(latent.cpu().numpy())
        return latent, motion

    replay_info = measure_arm(student, records, timed(replay, device), dest, "S4-replay",
                              mm=False, calls=4, deadline=deadline)
    features = np.concatenate(raw_features)
    latents = np.concatenate(raw_latents)
    reference = read_json(base_dir / "result.json")["statistics"]["rows"]
    registered_fid = next(row["fid"] for row in reference if row["config_id"] == "S4" and row["seed"] == PRIMARY)
    with np.load(base_dir / "ground-truth.npz", allow_pickle=False) as gt, np.load(
        dest / "S4-replay.npz", allow_pickle=False,
    ) as cached:
        if not np.array_equal(gt["ids"], cached["ids"]):
            raise ValueError("S4 I4 replay ID order differs from ground truth.")
        gt_embedding = gt["motion_embedding"]
        replay_fid = fid(cached["motion_embedding"], gt_embedding)
    if abs(replay_fid - registered_fid) >= 1e-6:
        raise ValueError(f"S4 feature replay FID mismatch: {replay_fid} vs {registered_fid}.")

    first_batch = next(iter_batches(records, BATCH))
    first_features = torch.from_numpy(features[:BATCH, :max(first_batch["length"])])
    check = postprocess_self_check(first_features * std + mean, first_batch["length"])
    roundtrip = []
    for offset, batch in enumerate(iter_batches(records, BATCH)):
        start = BATCH * offset
        motion = torch.from_numpy(features[start:start + len(batch["ids"]), :max(batch["length"])])
        restored = (motion * std + mean - mean) / std
        _, embedding, _ = evaluate_batch(student, batch, restored)
        roundtrip.append(embedding)
    check["roundtrip_fid"] = fid(np.concatenate(roundtrip), gt_embedding)
    check["roundtrip_fid_error"] = abs(check["roundtrip_fid"] - replay_fid)
    check["g0a_fid"] = registered_fid
    check["replay_fid"] = replay_fid
    check["replay_fid_error"] = abs(registered_fid - replay_fid)
    if check["roundtrip_fid_error"] >= 1e-6:
        raise ValueError(f"S4 normalize/denormalize FID changed: {check}.")
    write_json(dest / "i4-self-check.json", check)

    results = []
    for arm in POST_ARMS:
        offset = 0

        def postprocess(batch, repeat):
            nonlocal offset
            end = offset + len(batch["ids"])
            motion = torch.from_numpy(features[offset:end, :max(batch["length"])])
            latent = torch.from_numpy(latents[offset:end])
            offset = end
            adjusted = modify_features(motion * std + mean, batch["length"], arm.id)
            return latent, (adjusted - mean) / std

        results.append(run_arm(student, arm, records, postprocess, dest, device, deadline,
                               extra_sec=replay_info["sec_per_batch"]))
    return results, replay_info["cache"], check


def run_arm(model, arm, records, generate, dest, device, deadline, *, extra_sec=0.0):
    print(f"{arm.cache_key}: start", flush=True)
    measurements = measure_arm(
        model, records, timed(generate, device, extra_sec), dest, arm.cache_key,
        mm=arm.mm, calls=arm.calls, deadline=deadline,
    )
    print(f"{arm.cache_key}: cache saved", flush=True)
    return {"id": arm.id, "seed": arm.seed, **measurements}


def run_remaining(base_dir, dest):
    started = time.monotonic()
    if (dest / "remaining-config.json").exists():
        raise RuntimeError("Remaining X1 generation has already been initialized.")
    first = read_json(dest / "first-result.json")
    if first["gate_commit"] != GATE_COMMIT:
        raise ValueError("The first-run result has a different GATE revision.")
    deadline = remaining_deadline(dest)
    set_seed(PRIMARY)
    device = torch.device("cuda")
    records = load_records(config_for(STUDENT, dest))
    refs = verify_reference_caches(base_dir, records)
    base = read_json(base_dir / "generation.json")
    indexed = {(row["id"], row["seed"]): row["cache"] for row in base["runs"]}
    reused = {}
    for key, filename in REUSED.items():
        path = validated_file(base_dir / filename, indexed[key])
        reused[f"{key[0]}:{key[1]}"] = {**indexed[key], "path": str(path)}
    weights = read_json(base_dir / "config.json")["weights"]
    for name in (STUDENT, TEACHER):
        if sha256_file(Path(weights[name]["path"])) != weights[name]["sha256"]:
            raise ValueError(f"The {name} checkpoint checksum differs from G0a.")
    write_json(dest / "remaining-config.json", {
        "gate_commit": GATE_COMMIT, "implementation_commit": revision(),
        "first_delivery_commit": FIRST_DELIVERY, "first_implementation_commit": first["implementation_commit"],
        "split": "val", "batch_size": BATCH, "num_workers": 0, "persistent_workers": False,
        "repetitions": 1, "dtype": "float32", "weights": weights,
        "runs": [asdict(arm) for arm in ARMS], "primary_seed": PRIMARY,
        "second_seed": SECONDARY, "references": {"base": refs, "reused": reused},
    })

    results = []
    teacher = load_model(TEACHER, device, dest)
    for arm in TEACHER_ARMS:
        results.append(run_arm(teacher, arm, records,
                               lambda batch, repeat: teacher_batch(teacher, arm, batch, repeat, device),
                               dest, device, deadline))
    del teacher
    release_gpu()

    student = load_model(STUDENT, device, dest)
    truth_joints = save_truth_joints(student, records, dest, device)
    for arm in STUDENT_ARMS:
        results.append(run_arm(student, arm, records,
                               lambda batch, repeat: student_batch(student, arm, batch, repeat, device),
                               dest, device, deadline))

    teacher = load_model(TEACHER, device, dest)
    validate_restart_models(student, teacher)
    batch = next(iter_batches(records, BATCH))
    latent, _ = generate_batch(student, S4, batch, device)
    restart_check = restart_self_check(teacher.scheduler, latent, batch["ids"])
    write_json(dest / "e-self-check.json", restart_check)
    print("E explicit DDIM time steps:", json.dumps(restart_check), flush=True)
    for arm in TAIL_ARMS:
        results.append(run_arm(student, arm, records,
                               lambda batch, repeat: tail_batch(student, teacher, arm, batch, repeat, device),
                               dest, device, deadline))
    del teacher
    release_gpu()

    post, s4_replay, post_check = postprocess_runs(student, records, base_dir, dest, device, deadline)
    results.extend(post)
    if len(results) != len(ARMS) or time.monotonic() >= deadline:
        raise RuntimeError("Remaining X1 generation was incomplete within the budget.")
    write_json(dest / "remaining-generation.json", {
        "gate_commit": GATE_COMMIT, "implementation_commit": revision(),
        "elapsed_sec": time.monotonic() - started, "runs": results,
        "ground_truth_joints": truth_joints, "s4_replay": s4_replay,
        "self_checks": {"E": restart_check, "I4": post_check},
    })


def cache_with_hf(base, joints_path):
    with np.load(base, allow_pickle=False) as cache, np.load(joints_path, allow_pickle=False) as joints:
        if not np.array_equal(cache["ids"], joints["ids"]):
            raise ValueError(f"Reconstructed joint IDs differ from {base}.")
        raw = {name: cache[name] for name in cache.files}
        raw["hf_ratio"] = joints["hf_ratio"]
    return raw


def analyze_remaining(base_dir, dest):
    from x1_decisions import evaluate_i4, shortlist_x1
    from x1_robustness import robustness_report

    started = time.monotonic()
    analysis_commit = revision()
    deadline = remaining_deadline(dest, for_statistics=True)
    generated = read_json(dest / "remaining-generation.json")
    configured = read_json(dest / "remaining-config.json")
    rebuilt = read_json(dest / "reference-rebuild.json")
    if generated["implementation_commit"] != configured["implementation_commit"]:
        raise ValueError("Generation and its frozen configuration identify different commits.")
    if (not rebuilt["passed"] or rebuilt["authorization_commit"] != REFERENCE_GATE
            or rebuilt["generation_commit"] != generated["implementation_commit"]):
        raise ValueError("Certified reference caches are required by the updated GATE.")
    first_measurement = read_json(dest / "first-generation.json")
    first_cache = validated_file(dest / "first.npz", first_measurement["cache"])
    name_to_path = {(row["id"], row["seed"]): validated_file(Path(row["cache"]["path"]), row["cache"])
                    for row in generated["runs"]}
    s4_joints = validated_file(Path(generated["s4_replay"]["path"]), generated["s4_replay"])
    gt_joints = validated_file(Path(generated["ground_truth_joints"]["path"]), generated["ground_truth_joints"])
    gt_cache = base_dir / "ground-truth.npz"
    s4_cache = base_dir / "S4-1234.npz"
    truth = cache_with_hf(gt_cache, gt_joints)
    data = {key: base_dir / filename for key, filename in REUSED.items()}
    data["S4", PRIMARY] = cache_with_hf(s4_cache, s4_joints)
    diagnostic_caches = {}
    for name, seed in (("A1", None), ("T50", PRIMARY)):
        evidence = rebuilt["checks"][name]["cache"]
        diagnostic_caches[name] = validated_file(Path(evidence["path"]), evidence)
        data[name, seed] = cache_with_hf(data[name, seed], diagnostic_caches[name])
    data[FIRST.id, PRIMARY] = first_cache
    data.update(name_to_path)
    comparisons = [(key, ("S4", key[1])) for key in data if key[0] != "S4" and key[1] is not None]
    stats = summarize_x1(truth["ids"], truth, data, comparisons, deadline_monotonic=deadline)
    updates = {(FIRST.id, PRIMARY): len(ORIGINAL)}
    for arm in ARMS:
        updates[arm.key] = arm.steps + (len(ORIGINAL) if arm.group == "E" else 0)
    for row in stats["rows"]:
        key = row["config_id"], row["seed"]
        if key in updates:
            row["effective_updates"] = updates[key]
    eligible = [(FIRST.id, PRIMARY), ("P-A1", PRIMARY), ("P-B1", PRIMARY), *(
        arm.key for arm in ARMS if arm.group != "A" and arm.seed == PRIMARY
    )]
    shortlist = shortlist_x1(stats, eligible)
    i4 = evaluate_i4(truth["ids"], gt_cache, s4_cache,
                     {arm.id: name_to_path[arm.key] for arm in POST_ARMS}, deadline_monotonic=deadline)
    robustness = robustness_report({
        "GT": gt_joints, **diagnostic_caches, "S4": s4_joints, "B-4-w7.5": first_cache,
    })
    if time.monotonic() >= deadline:
        raise TimeoutError("X1 exhausted the 2-hour budget during statistics.")
    write_json(dest / "result.json", {
        "gate_commit": GATE_COMMIT, "implementation_commit": analysis_commit,
        "reference_gate_commit": REFERENCE_GATE,
        "generation_implementation_commit": generated["implementation_commit"],
        "first_delivery_commit": FIRST_DELIVERY, "stats_elapsed_sec": time.monotonic() - started,
        "statistics": stats, "shortlist": shortlist, "i4": i4, "robustness": robustness,
        "k1": read_json(dest / "first-result.json")["statistics"]["k1"],
    })


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "statistics"))
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base_dir, dest = args.reference.resolve(), args.output.resolve()
    if args.phase == "generate":
        run_remaining(base_dir, dest)
    else:
        analyze_remaining(base_dir, dest)


if __name__ == "__main__":
    main()
