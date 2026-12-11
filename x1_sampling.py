"""X1's stock teacher sweeps and paired low-noise restarts."""

from copy import copy, deepcopy
from dataclasses import dataclass

from diffusers import DDIMScheduler
import torch

from g0a_sampler import INITIAL_STAGE, _generators, keyed_noise
from mld.models.schedulers.scheduling_lcm import LCMScheduler
from mld.utils.utils import get_guidance_scale_embedding


RESTART_SCHEDULES = {199: (199, 99), 99: (99,)}
TEACHER_SWEEPS = {(50, w) for w in (2.5, 5.0, 7.5, 10.0, 12.5)} | {(10, 7.5), (4, 7.5)}


@dataclass(frozen=True)
class Restart:
    latent: torch.Tensor
    noise: torch.Tensor
    timestep: int
    alpha_t: torch.Tensor
    sigma_t: torch.Tensor


def _validate_teacher(model):
    scheduler = model.scheduler
    if not isinstance(scheduler, DDIMScheduler) or model.is_controlnet:
        raise ValueError("X1 requires the official non-ControlNet DDIM teacher.")
    if model.denoiser.time_cond_proj_dim is not None:
        raise ValueError("The teacher must use two explicit branches for CFG.")
    if (model.cfg.model.scheduler.eta != 0 or scheduler.config.prediction_type != "epsilon"
            or scheduler.config.clip_sample or scheduler.config.thresholding):
        raise ValueError("X1 requires unclipped epsilon prediction and eta=0.")


@torch.no_grad()
def sample_teacher_ddim(model, conditions, ids, seed, repeats=0, *, steps, guidance):
    """Run stock DDIM arithmetic and teacher CFG on the registered A settings."""
    _validate_teacher(model)
    if (steps, guidance) not in TEACHER_SWEEPS:
        raise ValueError("Teacher steps and guidance must match the X1 A-group list.")
    if not len(ids) or len(conditions) != 2 * len(ids):
        raise ValueError("Supply conditional embeddings followed by unconditional embeddings.")

    reference = copy(model)
    reference.scheduler = copy(model.scheduler)
    reference.cfg = deepcopy(model.cfg)
    reference.cfg.model.scheduler.num_inference_steps = steps
    reference.guidance_scale = guidance
    initial = keyed_noise(ids, seed, repeats, INITIAL_STAGE, model.latent_dim, device=conditions.device)
    return reference._diffusion_reverse(initial, conditions)


def validate_restart_models(student, teacher):
    """Check the two published samplers share the latent units and noise grid."""
    _validate_teacher(teacher)
    if not isinstance(student.scheduler, LCMScheduler) or student.is_controlnet:
        raise ValueError("X1 requires the official non-ControlNet LCM student.")
    if (student.vae_scale_factor != teacher.vae_scale_factor
            or tuple(student.latent_dim) != tuple(teacher.latent_dim)):
        raise ValueError("Student and teacher use different latent units or dimensions.")
    if not torch.equal(student.scheduler.alphas_cumprod, teacher.scheduler.alphas_cumprod):
        raise ValueError("Student and teacher have different noise grids.")


def _alpha_bar(scheduler, timestep, latent):
    if timestep is None:
        return latent.new_ones(())
    return scheduler.alphas_cumprod[timestep].to(latent)


def restart_s4(scheduler, s4_latent, ids, seed, repeats=0, *, timestep):
    """Form the same noisy S4 latent for either denoiser at a registered restart."""
    if timestep not in RESTART_SCHEDULES or not len(ids) or len(s4_latent) != len(ids):
        raise ValueError("Restart requires one S4 latent per ID at t=99 or t=199.")
    noise = keyed_noise(ids, seed, repeats, f"x1_restart_{timestep}", s4_latent.shape[1:],
                        device=s4_latent.device, dtype=s4_latent.dtype)
    alpha_bar = _alpha_bar(scheduler, timestep, s4_latent)
    alpha_t, sigma_t = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    return Restart(alpha_t * s4_latent + sigma_t * noise, noise, timestep, alpha_t, sigma_t)


def _step_record(timestep, next_timestep, alpha_bar_t, alpha_bar_prev):
    # Shared GATE alpha is the signal coefficient, while DDIM stores alpha_bar.
    return {"t": timestep, "t_prev": 0 if next_timestep is None else next_timestep,
            "alpha_t": float(alpha_bar_t.sqrt()), "alpha_prev": float(alpha_bar_prev.sqrt()),
            "alpha_cumprod_t": float(alpha_bar_t), "alpha_cumprod_prev": float(alpha_bar_prev),
            "terminal_clean": next_timestep is None}


def _teacher_tail_steps(scheduler, restart):
    schedule = RESTART_SCHEDULES[restart.timestep]
    for timestep, next_timestep in zip(schedule, (*schedule[1:], None)):
        yield (timestep, next_timestep,
               _alpha_bar(scheduler, timestep, restart.latent),
               _alpha_bar(scheduler, next_timestep, restart.latent))


@torch.no_grad()
def finish_teacher(model, conditions, restart, *, guidance=None, trace=None):
    """Apply deterministic epsilon-DDIM at explicitly named restart timesteps."""
    _validate_teacher(model)
    if guidance is not None and (guidance != 7.5 or restart.timestep != 199):
        raise ValueError("The guided teacher tail is only registered for E-199g.")
    latent = restart.latent
    cfg = guidance is not None
    if len(conditions) != len(latent) * (2 if cfg else 1):
        raise ValueError("Teacher tail embeddings do not match the registered CFG layout.")

    for timestep, next_timestep, alpha_bar_t, alpha_bar_prev in _teacher_tail_steps(model.scheduler, restart):
        timestep_tensor = torch.tensor(timestep, device=latent.device, dtype=torch.long)
        latent_input = torch.cat((latent, latent)) if cfg else latent
        epsilon = model.denoiser(
            sample=model.scheduler.scale_model_input(latent_input, timestep_tensor),
            timestep=timestep_tensor,
            timestep_cond=None,
            encoder_hidden_states=conditions,
            controlnet_residuals=None,
        )[0]
        if cfg:
            conditional, unconditional = epsilon.chunk(2)
            epsilon = unconditional + guidance * (conditional - unconditional)

        denoised = (latent - (1 - alpha_bar_t).sqrt() * epsilon) / alpha_bar_t.sqrt()
        # The endpoint is clean. It must not read scheduler.alphas_cumprod[0].
        latent = denoised if next_timestep is None else (
            alpha_bar_prev.sqrt() * denoised + (1 - alpha_bar_prev).sqrt() * epsilon
        )
        if trace is not None:
            trace.append(_step_record(timestep, next_timestep, alpha_bar_t, alpha_bar_prev))
    return latent


@torch.no_grad()
def finish_student(model, conditions, restart, ids, seed, repeats=0):
    """Continue the paired noisy S4 latent with the student's stock LCM updates."""
    if not isinstance(model.scheduler, LCMScheduler) or model.is_controlnet:
        raise ValueError("X1 student tails require the official LCM scheduler.")
    latent = restart.latent
    if len(conditions) != len(ids) or len(latent) != len(ids):
        raise ValueError("Supply one conditional embedding and noisy latent per ID.")
    schedule = RESTART_SCHEDULES[restart.timestep]
    scheduler = copy(model.scheduler)
    scheduler.num_inference_steps = len(schedule)
    scheduler.timesteps = torch.tensor(schedule, device=latent.device, dtype=torch.long)
    scheduler._step_index = None
    guidance = get_guidance_scale_embedding(torch.tensor(13.5 - 1).repeat(len(ids)),
                                             embedding_dim=model.denoiser.time_cond_proj_dim).to(latent)
    for index, timestep in enumerate(scheduler.timesteps):
        output = model.denoiser(
            sample=scheduler.scale_model_input(latent, timestep),
            timestep=timestep,
            timestep_cond=guidance,
            encoder_hidden_states=conditions,
            controlnet_residuals=None,
        )[0]
        terminal = index == len(schedule) - 1
        generators = None if terminal else _generators(ids, seed, repeats, f"x1_student_tail_step_{index}",
                                                       latent.device)
        step = scheduler.step(output, timestep, latent, generator=generators)
        latent = step.denoised if terminal else step.prev_sample
    return latent


@torch.no_grad()
def restart_self_check(scheduler, s4_latent, ids, seed=1234):
    """Verify noise inversion and expose every teacher-tail alpha pair."""
    results = {}
    for timestep in RESTART_SCHEDULES:
        restart = restart_s4(scheduler, s4_latent, ids, seed, timestep=timestep)
        recovered = (restart.latent - restart.sigma_t * restart.noise) / restart.alpha_t
        error = float((recovered - s4_latent).abs().max())
        if not error < 1e-5:
            raise ValueError(f"E restart t={timestep} no-op max error {error:.6g} exceeds tolerance.")
        rows = [_step_record(*step) for step in _teacher_tail_steps(scheduler, restart)]
        results[str(timestep)] = {"max_abs_noop_error": error, "teacher_steps": rows}
    return results
