"""Paired, keyed sampling on the locked MotionLCM-V2 and MLD++ checkpoints."""

from copy import copy, deepcopy
import hashlib
import json
import math
from numbers import Integral, Real

from diffusers import DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor
import torch

from mld.models.schedulers.scheduling_lcm import LCMScheduler
from mld.utils.utils import get_guidance_scale_embedding


OFFICIAL_STUDENT = {
    "S1": ((799,), 8.0),
    "S2": ((699, 299), 12.5),
    "S4": ((699, 399, 299, 299), 13.5),
}
INITIAL_STAGE = "initial"
SELF_CHECK_LIMIT = 1e-5


def _repeat_indices(ids, repeats):
    indices = (int(repeats),) * len(ids) if isinstance(repeats, Integral) else tuple(map(int, repeats))
    if len(indices) != len(ids):
        raise ValueError("There must be one repeat index per motion ID.")
    return indices


def _generators(ids, seed, repeats, stage, device):
    generators = []
    for motion_id, repeat in zip(ids, _repeat_indices(ids, repeats)):
        key = json.dumps([str(motion_id), int(seed), repeat, stage], ensure_ascii=False, separators=(",", ":"))
        key_seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
        generators.append(torch.Generator(device=device).manual_seed(key_seed))
    return generators


def keyed_noise(ids, seed, repeats, stage, sample_shape, *, device, dtype=torch.float32):
    """Draw one independent normal tensor per (motion ID, seed, repeat, stage)."""
    generators = _generators(ids, seed, repeats, stage, device)
    return randn_tensor((len(ids), *sample_shape), generator=generators, device=device, dtype=dtype)


def _step_stage(step_index):
    return f"lcm_step_{step_index}"


def _reference_copy(model, guidance):
    reference = copy(model)
    reference.scheduler = copy(model.scheduler)
    reference.guidance_scale = guidance
    return reference


def _append_trace(trace, index, timestep, input_latent, denoised, output_latent):
    if trace is not None:
        trace.append({
            "index": index,
            "timestep": timestep,
            "input": input_latent.detach(),
            "denoised": denoised.detach(),
            "output": output_latent.detach(),
        })


def _sample_teacher(model, conditions, initial_latent, guidance, trace):
    config = model.cfg.model.scheduler
    if config.num_inference_steps != 50 or config.eta != 0 or guidance != 7.5:
        raise ValueError("T50 requires the official 50-step DDIM, eta=0 and CFG w=7.5.")
    reference = _reference_copy(model, guidance)
    if trace is not None:
        official_step = reference.scheduler.step
        step_index = 0

        def trace_step(model_output, timestep, sample, *, eta):
            nonlocal step_index
            result = official_step(model_output, timestep, sample, eta=eta)
            _append_trace(trace, step_index, int(timestep), sample, result.pred_original_sample, result.prev_sample)
            step_index += 1
            return result

        reference.scheduler.step = trace_step
    return reference._diffusion_reverse(initial_latent, conditions)


def _student_schedule(model, schedule, guidance):
    if schedule is None:
        inference_steps = int(model.cfg.model.scheduler.num_inference_steps)
        schedule = tuple(model.scheduler.timesteps_step_map[inference_steps])
    else:
        schedule = tuple(int(timestep) for timestep in schedule)
    if not schedule:
        raise ValueError("The student requires a nonempty timestep schedule.")
    if any(timestep < 0 or timestep >= model.scheduler.config.num_train_timesteps for timestep in schedule):
        raise ValueError("Student timestep lies outside the trained schedule.")
    if any(later > earlier for earlier, later in zip(schedule, schedule[1:])):
        raise ValueError("Student timesteps must be in descending order, allowing duplicates.")
    weights = (float(guidance),) * len(schedule) if isinstance(guidance, Real) else tuple(map(float, guidance))
    if len(weights) != len(schedule):
        raise ValueError("The student requires one guidance value per timestep.")
    return schedule, weights


def _mixed_lcm_update(scheduler, current, following, input_latent, denoised, gamma, ids, seed, repeats, stage):
    if gamma == 0.0 and current == following:
        # The registered equal-timestep transition is exactly the identity.
        return input_latent

    alpha_now = scheduler.alphas_cumprod[current].sqrt()
    sigma_now = (1 - scheduler.alphas_cumprod[current]).sqrt()
    alpha_next = scheduler.alphas_cumprod[following].sqrt()
    sigma_next = (1 - scheduler.alphas_cumprod[following]).sqrt()
    previous_noise = (input_latent - alpha_now * denoised) / sigma_now
    mixed_noise = math.sqrt(1 - gamma * gamma) * previous_noise
    if gamma != 0.0:
        fresh_noise = keyed_noise(ids, seed, repeats, stage, input_latent.shape[1:],
                                 device=input_latent.device, dtype=input_latent.dtype)
        mixed_noise = mixed_noise + gamma * fresh_noise
    return alpha_next * denoised + sigma_next * mixed_noise


def _sample_student(model, conditions, initial_latent, ids, seed, repeats, schedule, guidance, gamma, trace):
    schedule, weights = _student_schedule(model, schedule, guidance)
    scheduler = copy(model.scheduler)
    scheduler.num_inference_steps = len(schedule)
    scheduler.timesteps = torch.tensor(schedule, device=conditions.device, dtype=torch.long)
    scheduler._step_index = None
    latent = initial_latent * scheduler.init_noise_sigma
    for step_index, (current, timestep, weight) in enumerate(zip(schedule, scheduler.timesteps, weights)):
        input_latent = latent
        scaled_latent = scheduler.scale_model_input(input_latent, timestep)
        # Match the embedding conversion and guidance convention of _diffusion_reverse.
        guidance_tensor = torch.tensor(weight - 1).repeat(len(ids))
        step_condition = get_guidance_scale_embedding(
            guidance_tensor, embedding_dim=model.denoiser.time_cond_proj_dim
        ).to(device=latent.device, dtype=latent.dtype)
        model_output = model.denoiser(
            sample=scaled_latent,
            timestep=timestep,
            timestep_cond=step_condition,
            encoder_hidden_states=conditions,
            controlnet_residuals=None,
        )[0]

        stage = _step_stage(step_index)
        # Use the upstream boundary-conditioned endpoint and its exact gamma=1 update.
        generators = _generators(ids, seed, repeats, stage, latent.device)
        step = scheduler.step(model_output, timestep, input_latent, generator=generators)
        if step_index == len(schedule) - 1:
            latent = step.denoised
        elif gamma == 1.0:
            latent = step.prev_sample
        else:
            latent = _mixed_lcm_update(scheduler, current, schedule[step_index + 1],
                                       input_latent, step.denoised, gamma, ids, seed, repeats, stage)
        _append_trace(trace, step_index, current, input_latent, step.denoised, latent)
    return latent


@torch.no_grad()
def sample_motion_latent(model, conditions, lengths, ids, seed, repeats, *,
                         schedule=None, guidance, gamma=1.0, trace=None):
    """Return a decoder-ready [batch, latent_tokens, latent_dim] tensor before VAE scaling.

    Conditions are the official text encoder outputs. T50 expects the conditional
    batch followed by the same number of unconditional embeddings.
    """
    if len(ids) != len(lengths) or not len(ids):
        raise ValueError("Motion IDs and lengths must describe the same nonempty batch.")
    if model.is_controlnet:
        raise ValueError("The registered G0a runs do not use ControlNet.")

    is_teacher = isinstance(model.scheduler, DDIMScheduler)
    is_student = isinstance(model.scheduler, LCMScheduler)
    if not (is_teacher or is_student) or not 0.0 <= gamma <= 1.0:
        raise ValueError("Expected a locked DDIM/LCM scheduler and gamma between zero and one.")
    if len(conditions) != len(ids) * (2 if is_teacher else 1):
        raise ValueError("Condition count does not match the required CFG layout.")
    initial_latent = keyed_noise(ids, seed, repeats, INITIAL_STAGE, model.latent_dim, device=conditions.device)
    if is_teacher:
        if schedule is not None or gamma != 1.0:
            raise ValueError("T50 only uses the official DDIM schedule.")
        return _sample_teacher(model, conditions, initial_latent, guidance, trace)
    return _sample_student(model, conditions, initial_latent, ids, seed, repeats, schedule, guidance, gamma, trace)


def _official_student_with_keyed_noise(model, conditions, ids, seed, steps, guidance):
    reference = _reference_copy(model, guidance)
    reference.cfg = deepcopy(model.cfg)
    reference.cfg.model.scheduler.num_inference_steps = steps
    official_step = reference.scheduler.step
    step_index = 0

    def inject_noise(model_output, timestep, sample):
        nonlocal step_index
        generators = _generators(ids, seed, 0, _step_stage(step_index), sample.device)
        step_index += 1
        return official_step(model_output, timestep, sample, generator=generators)

    reference.scheduler.step = inject_noise
    initial_latent = keyed_noise(ids, seed, 0, INITIAL_STAGE, model.latent_dim, device=conditions.device)
    return reference._diffusion_reverse(initial_latent, conditions)


def _max_absolute_difference(first, second):
    return (first - second).abs().max().item()


@torch.no_grad()
def sampler_self_check(model, conditions, lengths, ids, seed=1234):
    """Check the registered float32 parity and duplicate-step identities on 32 motions."""
    if len(ids) != 32 or len(lengths) != 32 or len(conditions) != 32:
        raise ValueError("The sampler self-check requires exactly 32 paired conditions.")
    if next(model.denoiser.parameters()).dtype != torch.float32:
        raise ValueError("The registered sampler self-check requires a float32 denoiser.")
    official_errors = {}
    for name, (schedule, guidance) in OFFICIAL_STUDENT.items():
        expected = _official_student_with_keyed_noise(model, conditions, ids, seed, len(schedule), guidance)
        actual = sample_motion_latent(model, conditions, lengths, ids, seed, 0,
                                      schedule=schedule, guidance=guidance, gamma=1.0)
        official_errors[name] = _max_absolute_difference(expected, actual)

    trace = []
    repeated_schedule = OFFICIAL_STUDENT["S4"][0]
    repeated_result = sample_motion_latent(model, conditions, lengths, ids, seed, 0,
                                           schedule=repeated_schedule, guidance=12.5, gamma=0.0, trace=trace)
    shortened_result = sample_motion_latent(model, conditions, lengths, ids, seed, 0,
                                            schedule=repeated_schedule[:-1], guidance=12.5, gamma=0.0)
    duplicate_errors = {
        "third_vs_fourth_forward_input": _max_absolute_difference(trace[2]["input"], trace[3]["input"]),
        "third_vs_fourth_denoised": _max_absolute_difference(trace[2]["denoised"], trace[3]["denoised"]),
        "four_step_vs_shortened_output": _max_absolute_difference(repeated_result, shortened_result),
    }
    passed = all(error < SELF_CHECK_LIMIT for error in (*official_errors.values(), *duplicate_errors.values()))
    return {
        "samples": len(ids),
        "seed": int(seed),
        "max_absolute_error_limit": SELF_CHECK_LIMIT,
        "gamma_1_upstream_max_absolute_error": official_errors,
        "gamma_0_duplicate_max_absolute_error": duplicate_errors,
        "passed": passed,
    }
