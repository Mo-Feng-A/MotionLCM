"""Frozen MotionLCM-V2 base schedules and the X3 one-step clean readout."""

from copy import copy
from dataclasses import dataclass

import torch

from g0a_sampler import OFFICIAL_STUDENT, keyed_noise, sample_motion_latent
from mld.utils.utils import get_guidance_scale_embedding
from x1_sampling import Restart


GATE = "cfaf37b3509d67dfaea89cf9aee6d813d28b4eaf"
BASES = {**OFFICIAL_STUDENT, "S3": ((699, 399, 299), 13.5)}


@dataclass(frozen=True)
class Arm:
    id: str
    base: str | None
    timestep: int | None = None
    cfg: bool = False

    @property
    def calls(self):
        if self.base is None:
            return 100
        return len(BASES[self.base][0]) + (1 + int(self.cfg) if self.timestep is not None else 0)


ARMS = {arm.id: arm for arm in (
    Arm("S4", "S4"), Arm("E-99", "S4", 99), Arm("E-49", "S4", 49),
    Arm("E-149", "S4", 149), Arm("E-99g", "S4", 99, True),
    Arm("E3-99", "S3", 99), Arm("E3-199", "S3", 199),
    Arm("E2-99", "S2", 99), Arm("E1-99", "S1", 99), Arm("T50", None),
)}


def sample_base(student, conditions, batch, base_name, seed, repeat, *, trace=None):
    schedule, guidance = BASES[base_name]
    return sample_motion_latent(
        student, conditions, batch["length"], batch["ids"], seed, repeat,
        schedule=schedule, guidance=guidance, trace=trace,
    )


def restart_latent(student, clean, ids, seed, repeat, timestep):
    if timestep not in {49, 99, 149, 199} or len(ids) != len(clean):
        raise ValueError("X3 requires one keyed restart per ID at a registered timestep.")
    noise = keyed_noise(ids, seed, repeat, f"x1_restart_{timestep}", clean.shape[1:],
                        device=clean.device, dtype=clean.dtype)
    alpha_bar = student.scheduler.alphas_cumprod[timestep].to(clean)
    alpha, sigma = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    return Restart(alpha * clean + sigma * noise, noise, timestep, alpha, sigma)


def teacher_finish(teacher, conditions, restart, *, cfg=False):
    latent = restart.latent
    if len(conditions) != len(latent) * (2 if cfg else 1) or (cfg and restart.timestep != 99):
        raise ValueError("Unexpected X3 teacher conditioning layout or CFG timestep.")
    timestep = torch.tensor(restart.timestep, device=latent.device, dtype=torch.long)
    model_input = torch.cat((latent, latent)) if cfg else latent
    epsilon = teacher.denoiser(
        sample=teacher.scheduler.scale_model_input(model_input, timestep),
        timestep=timestep, timestep_cond=None, encoder_hidden_states=conditions,
        controlnet_residuals=None,
    )[0]
    if cfg:
        cond, uncond = epsilon.chunk(2)
        epsilon = uncond + 7.5 * (cond - uncond)
    # The registered teacher finish projects directly to alpha_prev=1,
    # including t=199 where the older X1 finish took a second step.
    return (latent - restart.sigma_t * epsilon) / restart.alpha_t


def student_finish(student, conditions, restart, guidance):
    latent = restart.latent
    if len(conditions) != len(latent) or guidance not in {8.0, 12.5, 13.5}:
        raise ValueError("Unexpected X3 student continuation conditioning.")
    scheduler = copy(student.scheduler)
    scheduler.num_inference_steps = 1
    scheduler.timesteps = torch.tensor([restart.timestep], device=latent.device, dtype=torch.long)
    scheduler._step_index = None
    timestep = scheduler.timesteps[0]
    w = torch.tensor(guidance - 1).repeat(len(latent))
    embedded = get_guidance_scale_embedding(w, embedding_dim=student.denoiser.time_cond_proj_dim).to(latent)
    epsilon = student.denoiser(
        sample=scheduler.scale_model_input(latent, timestep),
        timestep=timestep, timestep_cond=embedded, encoder_hidden_states=conditions,
        controlnet_residuals=None,
    )[0]
    return scheduler.step(epsilon, timestep, latent).denoised
