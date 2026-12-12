"""Independent X4 A, B or D validation-only generation. No fitting or test access."""

import argparse
import hashlib
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from g0a_data import iter_batches, load_records
from g0a_run import (
    BATCH, ORIGINAL, PRIMARY, STUDENT, TEACHER, UPSTREAM_COMMIT, VAE_CONFIG,
    config_for, load_model, posterior_mean, release_gpu, revision, write_json,
)
from g0a_sampler import OFFICIAL_STUDENT, keyed_noise, sampler_self_check
from g0a_stats import noise_motion_self_check, synthetic_motion_self_check
from k1_g1_eval import STEPS
from mld.utils.utils import set_seed
from x1_first import measure_arm, verify_reference_caches
from x1_metrics import hf_self_check
from x1_run import timed
from x1_sampling import (
    Restart, finish_student, finish_teacher, restart_s4, sample_teacher_ddim, validate_restart_models,
)
from x3_sampling import sample_base, student_finish, teacher_finish
from x3_val import publish
from x4_generate_assets import (
    DEFAULT_REPO, GATE, RUNTIME, WEIGHT_KEYS, assets, info, inventory, load_snapshot, record_digest,
)


TIMES = (99, 199, 299)
PREDICTORS = ("student", "teacher", "cfg")
BUDGET = 2 * 60 * 60
SAMPLES = 1400
DEVICE = torch.device("cuda")


def restart(student, clean, ids, t):
    if t in (99, 199):
        return restart_s4(student.scheduler, clean, ids, PRIMARY, 0, timestep=t)
    if t != 299:
        raise ValueError(f"Unregistered restart {t}.")
    noise = keyed_noise(ids, PRIMARY, 0, f"x1_restart_{t}", clean.shape[1:],
                        device=clean.device, dtype=clean.dtype)
    alpha_bar = student.scheduler.alphas_cumprod[t].to(clean)
    alpha, sigma = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    return Restart(alpha * clean + sigma * noise, noise, t, alpha, sigma)


def predict(student, teacher, texts, noisy, predictor):
    """One clean readout at the supplied t. Never run X1's 199 -> 99 transition."""
    if predictor == "student":
        return student_finish(student, student.text_encoder(texts), noisy, 13.5)
    if predictor == "teacher":
        conditions = teacher.text_encoder(texts)
        if noisy.timestep == 99:
            return finish_teacher(teacher, conditions, noisy)
        return teacher_finish(teacher, conditions, noisy)
    if predictor != "cfg":
        raise ValueError(f"Unknown predictor {predictor}.")
    z = noisy.latent
    t = torch.tensor(noisy.timestep, device=z.device, dtype=torch.long)
    conditions = teacher.text_encoder(texts + [""] * len(texts))
    epsilon = teacher.denoiser(
        sample=teacher.scheduler.scale_model_input(torch.cat((z, z)), t),
        timestep=t, timestep_cond=None, encoder_hidden_states=conditions, controlnet_residuals=None,
    )[0]
    cond, uncond = epsilon.chunk(2)
    guided = uncond + 7.5 * (cond - uncond)
    return (z - noisy.sigma_t * guided) / noisy.alpha_t


def self_checks(student, teacher, batch, block):
    validate_restart_models(student, teacher)
    if OFFICIAL_STUDENT["S4"] != (ORIGINAL, 13.5) or tuple(student.scheduler.timesteps_step_map[4]) != ORIGINAL:
        raise ValueError("Published S4 schedule mismatch.")
    # Use one common encoder/decoder. Check both against the standalone A1 checkpoint.
    standalone = torch.load(config_for(VAE_CONFIG, Path.cwd()).TEST.CHECKPOINTS,
                            map_location="cpu", weights_only=True)["state_dict"]
    for model in (student, teacher):
        for key, tensor in model.vae.state_dict().items():
            if not torch.equal(standalone["vae." + key], tensor.cpu()):
                raise ValueError(f"VAE weights disagree at {key}.")
    ids, lengths, texts = batch["ids"], batch["length"], batch["text"]
    joints = student.feats2joints(batch["motion"].to(DEVICE)).cpu().numpy()

    def noise(stage):
        return keyed_noise(ids, PRIMARY, 0, stage, joints.shape[1:], device=DEVICE).cpu().numpy()

    conditions = student.text_encoder(texts)
    checks = {
        "ids": ids, "vae_equal": True, "vae_scale_factor": student.vae_scale_factor,
        "synthetic": synthetic_motion_self_check(),
        "jerk": noise_motion_self_check(joints, lengths, noise("metric_noise")),
        "hf": hf_self_check(joints, lengths, noise("x1_hf_self_check")),
        "sampler": sampler_self_check(student, conditions, lengths, ids),
    }
    if not checks["sampler"]["passed"]:
        raise ValueError(f"Official sampler parity failed: {checks['sampler']}")
    trace = []
    s4 = sample_base(student, conditions, batch, "S4", PRIMARY, 0, trace=trace)
    checks["restart"] = {}
    for t in TIMES if block == "D" else (99,):
        noisy = restart(student, s4, ids, t)
        recovered = (noisy.latent - noisy.sigma_t * noisy.noise) / noisy.alpha_t
        error = float((recovered - s4).abs().max())
        if not error < 1e-5:
            raise ValueError(f"Restart inversion failed for {t}: {error}")
        checks["restart"][t] = {"t": t, "t_prev": 0, "alpha_t": float(noisy.alpha_t),
                                "alpha_prev": 1.0, "terminal_clean": True, "max_abs_error": error}
    print("Direct clean predictions", checks["restart"], flush=True)
    if block == "D":
        s3 = sample_base(student, conditions, batch, "S3", PRIMARY, 0)
        if not torch.equal(trace[2]["denoised"], s3) or not torch.equal(trace[3]["denoised"], s4):
            raise ValueError("S3 or S4 differs from its official S4 trace readout.")
        checks["s3_equals_third_denoised"] = True
        noisy = restart(student, s4, ids, 99)
        refs = {"student": finish_student(student, conditions, noisy, ids, PRIMARY),
                "teacher": teacher_finish(teacher, teacher.text_encoder(texts), noisy),
                "cfg": teacher_finish(teacher, teacher.text_encoder(texts + [""] * len(ids)), noisy, cfg=True)}
        for key, ref in refs.items():
            if not torch.equal(predict(student, teacher, texts, noisy, key), ref):
                raise ValueError(f"Single-step prediction disagrees with X1/X3 at t=99: {key}")
        checks["t99_parity"] = list(refs)
    return checks


def update_digest(digest, tensor):
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())


def generate_block(student, teacher, records, output, config, result, deadline):
    """Keep only needed clean latents in memory, indexed by the fixed ordered batch IDs."""
    block = result["block"]
    origins, calls, noisy_inputs, noise_digests = {}, {}, {}, {}

    def measure(name, generate, n_calls, *, keep=False, **metadata):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"X4 {block} reached its deadline before {name}.")
        start = time.monotonic()
        result["phase"] = name
        publish(output / "generation.json", result)
        print(f"{block} {name} start", flush=True)
        digest = hashlib.sha256()
        calls[name] = n_calls
        if keep:
            origins[name] = {}

        def run(batch, repeat):
            if repeat != 0:
                raise ValueError("X4 has only one repeat.")
            latent = generate(batch)
            update_digest(digest, latent)
            if keep:
                origins[name][tuple(batch["ids"])] = latent
            if name == "GT":
                return latent, batch["motion"].to(DEVICE)
            return latent, student.vae.decode(latent / student.vae_scale_factor, batch["mask"].to(DEVICE))

        row = measure_arm(student, records, timed(run, DEVICE), output, name,
                          mm=False, calls=n_calls, deadline=deadline)
        result["runs"].append({"id": name, "seed": PRIMARY, "samples": len(records), **row,
                               "latent_sha256": digest.hexdigest(), **metadata,
                               "elapsed_seconds": time.monotonic() - start})
        publish(output / "generation.json", result)
        print(f"{block} {name} cache saved", flush=True)

    def finish(origin, name, t=99, predictor="teacher"):
        noisy_hash, noise_hash = hashlib.sha256(), hashlib.sha256()

        def readout(batch):
            clean = origins[origin][tuple(batch["ids"])]
            noisy = restart(student, clean, batch["ids"], t)
            update_digest(noisy_hash, noisy.latent)
            update_digest(noise_hash, noisy.noise)
            return predict(student, teacher, batch["text"], noisy, predictor)

        measure(name, readout, calls[origin] + 1 + int(predictor == "cfg"),
                origin=origin, timestep=t, predictor=predictor)
        same_input = noisy_inputs.setdefault((origin, t), noisy_hash.hexdigest())
        same_noise = noise_digests.setdefault(t, noise_hash.hexdigest())
        if same_input != noisy_hash.hexdigest() or same_noise != noise_hash.hexdigest():
            raise ValueError(f"Unpaired noisy inputs or noise draws: {name}")
        result["runs"][-1].update(input_sha256=same_input, noise_sha256=same_noise)

    def truth(batch):
        _, mean = posterior_mean(student, batch, DEVICE)
        return mean * student.vae_scale_factor

    def s4(batch):
        trace = [] if block == "D" else None
        z = sample_base(student, student.text_encoder(batch["text"]), batch, "S4", PRIMARY, 0, trace=trace)
        if trace is not None:
            origins["S3"][tuple(batch["ids"])] = trace[2]["denoised"]
        return z

    def t50(batch):
        conditions = teacher.text_encoder(batch["text"] + [""] * len(batch["ids"]))
        return sample_teacher_ddim(teacher, conditions, batch["ids"], PRIMARY, 0, steps=50, guidance=7.5)

    measure("GT", truth, 0, keep=block in ("B", "D"))
    if block == "D":
        origins["S3"] = {}
    measure("S4", s4, 4, keep=block != "A")
    if block != "D":
        measure("T50", t50, 100, keep=block == "B")
    if block == "A":
        for entry in config["checkpoints"]:
            if not entry["available_weights"]:
                continue
            saved = load_snapshot(entry)
            for family in entry["available_weights"]:
                student.denoiser.load_state_dict(saved[WEIGHT_KEYS[family]], strict=True)
                seed, step = entry["seed"], entry["step"]
                name = f"F0-{seed}-{step}-{family}"
                final = step == STEPS and family == "online"
                measure(name, s4, 4, keep=final, training_seed=seed, step=step, weights=family,
                        checkpoint_sha256=entry["sha256"])
                if final:
                    finish(name, name + "-E-99")
                    del origins[name]
            del saved
    else:
        origins["A1"], calls["A1"] = origins["GT"], 0
        if block == "B":
            measure("A1", lambda batch: origins["A1"][tuple(batch["ids"])], 0)
            for name in ("T50", "A1", "S4"):
                finish(name, name + "-E-99")
        else:
            measure("S3", lambda batch: origins["S3"][tuple(batch["ids"])], 3, readout="S4.trace[2].denoised")
            for name in ("A1", "S4"):
                for t in TIMES:
                    for predictor in PREDICTORS:
                        finish(name, f"{name}-t{t}-{predictor}", t, predictor)
    result["self_checks"]["shared_restart_noise_sha256"] = noise_digests


@torch.inference_mode()
def evaluate(repo, output, result, deadline):
    block = result["block"]
    config = {**assets(repo, output), **{key: result[key] for key in (
        "block", "gate_commit", "code_commit", "split", "sample_count", "seed", "budget_seconds",
        "deadline_epoch", "working_directory", "command_argv",
    )}}
    if block == "A":
        config.update(inventory(repo, config["assets"]))
        result["missing"] = config["missing"]
    if time.monotonic() >= deadline:
        raise TimeoutError("X4 deadline reached during asset verification.")
    set_seed(PRIMARY)
    records = load_records(config_for(STUDENT, output), split="val")
    if len(records) != SAMPLES:
        raise ValueError(f"Expected 1,400 fixed validation records, got {len(records)}.")
    refs = verify_reference_caches(RUNTIME / "g0a-20261211-dfcae2e", records)
    config.update(
        upstream_commit=UPSTREAM_COMMIT, num_workers=0, persistent_workers=False,
        batch_size=BATCH, dtype="float32", generation_seed=PRIMARY, repeat=0,
        student_schedule=ORIGINAL, student_nominal_guidance=13.5, student_guidance_embedding=12.5,
        gamma=1.0, teacher_ddim_steps=50, teacher_cfg=7.5, eta=0.0,
        restart_stage="x1_restart_{t}", restart_timesteps=TIMES if block == "D" else [99],
        predictors=PREDICTORS if block == "D" else ["teacher"], teacher_terminal_alpha_prev=1.0,
        posterior="mean", mm=False, torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(DEVICE), records_sha256=record_digest(records),
        references=refs, generator_files=[info(Path(__file__)), info("x4_generate_assets.py")],
        timing="sec_per_batch excludes reused clean origin computation, evaluation and disk writes. "
               "model_calls_per_sample counts the full logical path including origin calls and CFG branches.",
    )
    write_json(output / "config.json", config)
    result.update(config=info(output / "config.json"), phase="self_checks")
    publish(output / "generation.json", result)
    if time.monotonic() >= deadline:
        raise TimeoutError("X4 deadline reached before model loading.")
    student = load_model(STUDENT, DEVICE, output)
    teacher = load_model(TEACHER, DEVICE, output)
    try:
        result["self_checks"] = self_checks(student, teacher, next(iter_batches(records, BATCH)), block)
        generate_block(student, teacher, records, output, config, result, deadline)
    finally:
        del student, teacher
        release_gpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("A", "B", "D"))
    parser.add_argument("--output", type=Path, default=RUNTIME / "x4-20261213" / "val")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--budget-seconds", type=float, default=BUDGET)
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    if not 0 < args.budget_seconds <= BUDGET:
        parser.error("The X4 GPU budget cannot exceed 7200 seconds.")
    if args.deadline_epoch is not None and not math.isfinite(args.deadline_epoch):
        parser.error("Invalid supervisor deadline.")
    start = time.monotonic()
    budget = args.budget_seconds
    if args.deadline_epoch is not None:
        budget = min(budget, args.deadline_epoch - time.time())
    deadline = start + budget
    output = args.output.resolve() / args.block
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"Expected an empty block output directory: {output}")
    result = {
        "status": "running", "phase": "preflight", "block": args.block, "gate_commit": GATE,
        "code_commit": revision(), "split": "val", "seed": PRIMARY, "sample_count": SAMPLES,
        "budget_seconds": budget, "deadline_epoch": args.deadline_epoch, "working_directory": str(Path.cwd()),
        "command_argv": [sys.executable, "-u", "-m", "x4_generate", *sys.argv[1:]],
        "runs": [], "missing": [], "self_checks": {},
    }
    publish(output / "generation.json", result)
    try:
        if budget <= 0:
            raise TimeoutError("X4 budget already exhausted before this block.")
        evaluate(args.repo.resolve(), output, result, deadline)
        if time.monotonic() >= deadline:
            raise TimeoutError("X4 deadline reached during finalization.")
        result.update(status="complete", phase="finished")
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="timeout" if isinstance(exc, TimeoutError) else "blocked",
                      failure_type=type(exc).__name__, stopped_reason=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    result["elapsed_seconds"] = time.monotonic() - start
    publish(output / "generation.json", result)
    return {"complete": 0, "blocked": 1, "timeout": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
