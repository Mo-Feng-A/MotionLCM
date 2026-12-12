"""Keyed MotionLCM-v1 sampling and the frozen t=99 paired restart."""

from copy import copy

from diffusers import LCMScheduler
import torch

from g0a_sampler import INITIAL_STAGE, _generators, _step_stage, keyed_noise
from mld.utils.utils import get_guidance_scale_embedding
from x1_sampling import restart_s4


GUIDANCE = 7.5
DEFAULT_SCHEDULES = {1: (999,), 2: (999, 499), 4: (999, 759, 499, 259)}
L199 = (999, 759, 499, 199)
SELF_CHECK_LIMIT = 1e-5


def _student_epsilon(model, conditions, latent, timestep):
    guidance = torch.full((len(latent),), GUIDANCE - 1)
    guidance = get_guidance_scale_embedding(guidance, model.denoiser.time_cond_proj_dim).to(latent)
    return model.denoiser(
        sample=model.scheduler.scale_model_input(latent, timestep),
        timestep=timestep, timestep_cond=guidance, encoder_hidden_states=conditions,
    )[0]


def _lcm_denoised(scheduler, latent, epsilon, timestep):
    alpha_bar = scheduler.alphas_cumprod[timestep]
    predicted_clean = (latent - (1 - alpha_bar).sqrt() * epsilon) / alpha_bar.sqrt()
    c_skip, c_out = scheduler.get_scalings_for_boundary_condition_discrete(timestep)
    return c_out * predicted_clean + c_skip * latent


def _initial(model, conditions, ids, seed, repeat):
    return keyed_noise(ids, seed, repeat, INITIAL_STAGE, model.latent_dim, device=conditions.device)


def sample_student(model, conditions, ids, seed, repeat=0, *, schedule, initial=None):
    """Use the official LCM boundary readout and keyed re-noise on nonterminal steps."""
    schedule = tuple(schedule)
    registered = (*DEFAULT_SCHEDULES.values(), L199)
    if ((initial is None and schedule not in registered) or (initial is not None and schedule != (99,))
            or len(conditions) != len(ids)):
        raise ValueError("Expected a registered v1 student schedule and one embedding per ID.")
    scheduler = model.scheduler
    if (not isinstance(scheduler, LCMScheduler) or scheduler.config.prediction_type != "epsilon"
            or scheduler.config.thresholding or scheduler.config.clip_sample):
        raise ValueError("The frozen v1 student uses unclipped epsilon LCMScheduler.")
    latent = initial
    if latent is None:
        latent = _initial(model, conditions, ids, seed, repeat) * scheduler.init_noise_sigma
    for index, value in enumerate(schedule):
        timestep = torch.tensor(value, device=latent.device, dtype=torch.long)
        epsilon = _student_epsilon(model, conditions, latent, timestep)
        denoised = _lcm_denoised(scheduler, latent, epsilon, value)
        if index + 1 == len(schedule):
            return denoised
        alpha_next = scheduler.alphas_cumprod[schedule[index + 1]]
        noise = keyed_noise(ids, seed, repeat, _step_stage(index), model.latent_dim,
                            device=latent.device, dtype=latent.dtype)
        latent = alpha_next.sqrt() * denoised + (1 - alpha_next).sqrt() * noise


def _reference_student(model, conditions, ids, seed, steps):
    scheduler = copy(model.scheduler)
    scheduler.set_timesteps(steps, device=conditions.device)
    if tuple(scheduler.timesteps.tolist()) != DEFAULT_SCHEDULES[steps]:
        raise ValueError("Diffusers returned a different published v1 timestep grid.")
    latent = _initial(model, conditions, ids, seed, 0) * scheduler.init_noise_sigma
    for index, timestep in enumerate(scheduler.timesteps):
        epsilon = _student_epsilon(model, conditions, latent, timestep)
        generators = _generators(ids, seed, 0, _step_stage(index), latent.device)
        latent = scheduler.step(epsilon, timestep, latent, generator=generators).prev_sample
    return latent


def student_restart(model, s4, ids, seed, repeat=0):
    return restart_s4(model.scheduler, s4, ids, seed, repeat, timestep=99)


def _clean_endpoint(restart, epsilon):
    # DDIM with alpha_prev=1 has no residual noise term.
    return (restart.latent - restart.sigma_t * epsilon) / restart.alpha_t


def teacher_clean_tail(model, conditions, restart):
    if len(conditions) != len(restart.latent) or restart.timestep != 99:
        raise ValueError("E-99 requires one conditional teacher branch at t=99.")
    timestep = torch.tensor(99, device=restart.latent.device, dtype=torch.long)
    epsilon = model.denoiser(
        sample=model.scheduler.scale_model_input(restart.latent, timestep),
        timestep=timestep, timestep_cond=None, encoder_hidden_states=conditions,
    )[0]
    return _clean_endpoint(restart, epsilon)


@torch.inference_mode()
def self_checks(student, teacher, device):
    """Audit the actual loaded models with paired noise before the stock benchmark."""
    alpha_equal = torch.equal(student.scheduler.alphas_cumprod, teacher.scheduler.alphas_cumprod)
    alpha_error = float((student.scheduler.alphas_cumprod - teacher.scheduler.alphas_cumprod).abs().max())
    s_vae, t_vae = student.vae.state_dict(), teacher.vae.state_dict()
    unequal = sorted((s_vae.keys() ^ t_vae.keys()) | {
        key for key in s_vae.keys() & t_vae.keys() if not torch.equal(s_vae[key], t_vae[key])
    })
    scale_equal = student.vae_scale_factor == teacher.vae_scale_factor
    parity = {"alphas_cumprod_equal": alpha_equal, "alphas_cumprod_max_abs_error": alpha_error,
              "vae_tensors_compared": len(s_vae), "vae_unequal_keys": unequal,
              "vae_scale_student": student.vae_scale_factor, "vae_scale_teacher": teacher.vae_scale_factor,
              "passed": alpha_equal and not unequal and scale_equal}
    ids = [f"x2-v1-self-check-{i}" for i in range(32)]
    texts = ["a person walks forward"] * len(ids)
    conditions = student.text_encoder(texts)
    equivalence = []
    s4 = None
    for steps, schedule in DEFAULT_SCHEDULES.items():
        actual = sample_student(student, conditions, ids, 1234, schedule=schedule)
        expected = _reference_student(student, conditions, ids, 1234, steps)
        error = float((actual - expected).abs().max())
        equivalence.append({"steps": steps, "timesteps": schedule, "max_abs_error": error,
                            "passed": error <= SELF_CHECK_LIMIT})
        if steps == 4:
            s4 = actual
    restored = student_restart(student, s4, ids, 1234)
    error = float((_clean_endpoint(restored, restored.noise) - s4).abs().max())
    teacher_latent = teacher_clean_tail(teacher, teacher.text_encoder(texts), restored)
    restart = {"t": 99, "alpha_t": float(restored.alpha_t), "alpha_prev": 1.0,
               "max_abs_error_with_true_noise": error, "teacher_condition_only": True,
               "teacher_output_finite": bool(torch.isfinite(teacher_latent).all()),
               "passed": bool(error <= SELF_CHECK_LIMIT and torch.isfinite(teacher_latent).all())}
    scheduler = {"sample_count": len(ids), "checks": equivalence,
                 "passed": all(row["passed"] for row in equivalence)}
    return {"seed": 1234, "tolerance": SELF_CHECK_LIMIT, "student_lcm_equivalence": scheduler,
            "common_latent_space": parity, "restart_clean_endpoint": restart,
            "passed": parity["passed"] and scheduler["passed"] and restart["passed"]}
