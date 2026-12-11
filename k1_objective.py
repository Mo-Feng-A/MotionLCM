"""Registered K1 losses and one upstream-style MotionLCM optimizer step."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch
import torch.nn.functional as F

from mld.config import instantiate_from_config
from train_motionlcm import (
    DDIMSolver,
    append_dims,
    guidance_scale_embedding,
    predicted_origin,
    scalings_for_boundary_conditions,
    update_ema,
)


ARMS = ("F0", "F1", "F2", "F3")
FEET = (7, 8, 10, 11)
CONTACT_HEIGHT = 0.05
SMOOTH_L1_BETA = 0.01


@dataclass
class MaskedLoss:
    """Per-sample numerators and counts for masked means and timestep buckets."""

    numerator: torch.Tensor
    count: torch.Tensor

    def mean(self, subset=slice(None)):
        return self.numerator[subset].sum() / self.count[subset].sum().clamp_min(1)


@dataclass
class BatchObjective:
    losses: dict[str, torch.Tensor]
    timings: dict[str, float]
    by_timestep: dict | None

    def total(self, scale):
        loss = self.losses["latent"]
        if "kinematic" in self.losses:
            loss = loss + scale * self.losses["kinematic"]
        return loss


def _masked_motion_mean(values, mask):
    """Reduce each sample over the valid entries without weighting by pad width."""
    if values.shape != mask.shape:
        mask = mask.expand_as(values)
    return MaskedLoss((values * mask).flatten(start_dim=1).sum(dim=1),
                      mask.flatten(start_dim=1).sum(dim=1))


def difference_terms(joints, target_joints, mask):
    """Measure one- and two-frame differences on consecutive valid frames."""
    delta1 = (joints[:, 1:] - joints[:, :-1]) - (target_joints[:, 1:] - target_joints[:, :-1])
    delta2 = delta1[:, 1:] - delta1[:, :-1]
    valid1 = mask[:, :-1] & mask[:, 1:]
    valid2 = valid1[:, :-1] & mask[:, 2:]
    terms = {}
    for name, delta, valid in (("difference1", delta1, valid1), ("difference2", delta2, valid2)):
        errors = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=SMOOTH_L1_BETA)
        terms[name] = _masked_motion_mean(errors, valid[:, :, None, None])
    return terms


def contact_term(joints, truth, mask):
    """Measure the student's horizontal displacement during valid GT contact."""
    height = truth[:, :, FEET, 1]
    ground = height.masked_fill(~mask[:, :, None], torch.inf).amin(dim=(1, 2), keepdim=True)
    contacts = ((height - ground) < CONTACT_HEIGHT) & mask[:, :, None]
    valid = contacts[:, :-1] & contacts[:, 1:]
    feet = joints[:, :, FEET][:, :, :, (0, 2)]
    displacement = torch.linalg.vector_norm(feet[:, 1:] - feet[:, :-1], dim=-1)
    return _masked_motion_mean(displacement, valid)


def _named_losses(terms, subset=slice(None)):
    values = {name: term.mean(subset) for name, term in terms.items()}
    if "difference1" in values:
        differences = (values["difference1"] + values["difference2"]) / 2
        values["difference"] = differences
        values["kinematic"] = ((differences + values["contact"]) / 2
                               if "contact" in values else differences)
    return values


def _numbers(losses):
    return {name: value.detach().item() for name, value in losses.items()}


def calibration_scale(arm, mean_losses):
    """Scale the aggregate kinematic term from a 50-batch step-zero calibration."""
    if arm not in ARMS:
        raise ValueError(f"Unknown K1 arm: {arm}")
    if arm == "F0":
        return 0.0
    latent = float(mean_losses["latent"])
    kinematic = float(mean_losses["kinematic"])
    if not (isfinite(latent) and isfinite(kinematic) and latent > 0 and kinematic > 0):
        raise ValueError(f"{arm}: invalid calibration means ({latent=}, {kinematic=})")
    return latent / kinematic


@contextmanager
def _stage(timings, name, device):
    if timings is None:
        yield
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    try:
        yield
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings[name] = perf_counter() - started


def _component_norms(losses, parameters):
    metrics = {}
    for name, loss in losses.items():
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        norms = [torch.linalg.vector_norm(gradient.detach()) for gradient in gradients
                 if gradient is not None]
        metrics[name] = torch.linalg.vector_norm(torch.stack(norms)).item() if norms else 0.0
    return metrics


class K1Objective:
    """Hold the frozen teacher and shared tools for all four K1 treatment arms."""

    def __init__(self, cfg, teacher_model, online, ema, device):
        self.train = cfg.TRAIN
        self.device = torch.device(device)
        self.online = online.train()
        # The upstream EMA denoiser stays in training mode with frozen gradients.
        self.ema = ema.train().requires_grad_(False)
        self.teacher = teacher_model.denoiser.eval().requires_grad_(False)
        self.vae = teacher_model.vae.eval().requires_grad_(False)
        self.text = teacher_model.text_encoder.eval().requires_grad_(False)
        self.feats2joints = teacher_model.feats2joints
        self.scheduler = instantiate_from_config(cfg.model.scheduler)
        alphas_cumprod = self.scheduler.alphas_cumprod
        self.alphas = alphas_cumprod.sqrt().to(self.device)
        self.sigmas = (1 - alphas_cumprod).sqrt().to(self.device)
        self.solver = DDIMSolver(
            alphas_cumprod.numpy(), timesteps=self.scheduler.config.num_train_timesteps,
            ddim_timesteps=self.train.num_ddim_timesteps,
        ).to(self.device)
        self.parameters = tuple(parameter for parameter in online.parameters() if parameter.requires_grad)
        self.unconditional = None

    @torch.no_grad()
    def prepare_unconditional(self, batch_size):
        self.unconditional = self.text([""] * batch_size)

    def _predict_origin(self, noise, timesteps, sample):
        return predicted_origin(noise, timesteps, sample, self.scheduler.config.prediction_type,
                                self.alphas, self.sigmas)

    def _sampling_inputs(self, latents):
        noise = torch.randn_like(latents)
        count = len(latents)
        index = torch.randint(0, self.train.num_ddim_timesteps, (count,), device=self.device).long()
        start = self.solver.ddim_timesteps[index]
        stride = self.scheduler.config.num_train_timesteps // self.train.num_ddim_timesteps
        end = (start - stride).clamp_min(0)
        noisy = self.scheduler.add_noise(latents, noise, start)
        # Upstream draws the guidance tensor on CPU before converting it to the denoiser dtype.
        guidance = ((self.train.w_max - self.train.w_min) * torch.rand((count,))
                    + self.train.w_min)
        embedding = guidance_scale_embedding(guidance, embedding_dim=self.train.unet_time_cond_proj_dim)
        return noisy, index, start, end, append_dims(guidance, latents.ndim).to(latents), embedding.to(latents)

    def _endpoint(self, network, sample, timestep, embedding, prompt):
        noise = network(sample, timestep, timestep_cond=embedding, encoder_hidden_states=prompt)[0]
        origin = self._predict_origin(noise, timestep, sample)
        skip, out = scalings_for_boundary_conditions(timestep)
        return append_dims(skip, sample.ndim) * sample + append_dims(out, sample.ndim) * origin

    @torch.no_grad()
    def _teacher_step(self, sample, start, index, guidance, prompt):
        conditional = self.teacher(sample, start, encoder_hidden_states=prompt)[0]
        cond_origin = self._predict_origin(conditional, start, sample)
        unconditional = self.teacher(sample, start, encoder_hidden_states=self.unconditional[:len(sample)])[0]
        uncond_origin = self._predict_origin(unconditional, start, sample)
        origin = cond_origin + guidance * (cond_origin - uncond_origin)
        noise = conditional + guidance * (conditional - unconditional)
        return self.solver.ddim_step(origin, noise, index)

    def _latent_term(self, model_pred, target):
        error = (model_pred.float() - target.float()).square()
        if self.train.loss_type == "huber":
            error = (error + self.train.huber_c ** 2).sqrt() - self.train.huber_c
        elif self.train.loss_type != "l2":
            raise ValueError(f"Unknown upstream loss type {self.train.loss_type}")
        return MaskedLoss(error.flatten(start_dim=1).sum(dim=1),
                          torch.full_like(error[:, 0, 0], error[0].numel()))

    def forward(self, batch, arm, *, measure=False, diagnostics=False):
        if arm not in ARMS:
            raise ValueError(f"Unknown K1 arm: {arm}")
        if self.unconditional is None or len(self.unconditional) < len(batch["text"]):
            raise ValueError("Prepare sufficient unconditional text embeddings before K1 forward")
        timings = {} if measure else None
        features, mask = batch["motion"], batch["mask"]
        with _stage(timings, "vae_encode_s", self.device), torch.no_grad():
            latents, _ = self.vae.encode(features, mask)
        with _stage(timings, "text_encode_s", self.device), torch.no_grad():
            prompt = self.text(batch["text"])
        with _stage(timings, "sampling_prep_s", self.device):
            noisy, index, start, end, guidance, embedding = self._sampling_inputs(latents)
        with _stage(timings, "student_forward_s", self.device):
            model_pred = self._endpoint(self.online, noisy, start, embedding, prompt)
        with _stage(timings, "teacher_forward_s", self.device):
            previous = self._teacher_step(noisy, start, index, guidance, prompt)
        with _stage(timings, "ema_forward_s", self.device), torch.no_grad():
            target = self._endpoint(self.ema, previous.float(), end, embedding, prompt)

        with _stage(timings, "kinematic_forward_s", self.device):
            terms = {"latent": self._latent_term(model_pred, target)}
            if arm != "F0":
                joints = self.feats2joints(self.vae.decode(model_pred, mask))
                with torch.no_grad():
                    target_features = self.vae.decode(target, mask) if arm == "F1" else features
                    target_joints = self.feats2joints(target_features)
                terms.update(difference_terms(joints, target_joints, mask))
                if arm == "F3":
                    terms["contact"] = contact_term(joints, target_joints, mask)

        by_timestep = None
        if diagnostics:
            with torch.no_grad():
                by_timestep = {
                    str(int(timestep)): {
                        "samples": int((start == timestep).sum().item()),
                        **_numbers(_named_losses(terms, start == timestep)),
                    }
                    for timestep in torch.unique(start).tolist()
                }
        return BatchObjective(_named_losses(terms), timings or {}, by_timestep)

    def step(self, batch, arm, scale, optimizer, lr_scheduler, *, measure=True, diagnostics=False):
        batch_loss = self.forward(batch, arm, measure=measure, diagnostics=diagnostics)
        timings = batch_loss.timings if measure else None
        gradient_norms = None
        if diagnostics:
            with _stage(timings, "gradient_diagnostics_s", self.device):
                gradient_norms = _component_norms(batch_loss.losses, self.parameters)
        loss = batch_loss.total(scale)
        with _stage(timings, "backward_s", self.device):
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.parameters, self.train.max_grad_norm, error_if_nonfinite=True,
            )
        with _stage(timings, "optimizer_ema_s", self.device):
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update_ema(self.ema.parameters(), self.online.parameters(), self.train.ema_decay)
        return {
            "losses": {**_numbers(batch_loss.losses), "total": loss.detach().item()},
            "timings": batch_loss.timings,
            "gradient_norms": gradient_norms,
            "gradient_norm_before_clip": grad_norm.item(),
            "by_timestep": batch_loss.by_timestep,
        }
