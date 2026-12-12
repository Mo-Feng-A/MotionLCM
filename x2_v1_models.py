"""Load the archived MotionLCM-v1 and MLD-v1 pair using official v1 modules."""

from pathlib import Path

from diffusers import DDIMScheduler, LCMScheduler
from omegaconf import OmegaConf
import torch

from g0a_run import sha256_file
from mld.config import get_module_config
from mld.data.get_data import get_dataset
from mld.models.modeltype.mld import MLD


GATE = "d5d8b5818572b33521ad3d63a9083a65fcd3fa7f"
V1_RELEASE = "f534a7f3e382f066afb846bf724ea53b95f15318"
CHECKPOINTS = {
    "student": "experiments_t2m/motionlcm_humanml/motionlcm_humanml_v1.ckpt",
    "teacher": "experiments_t2m/mld_humanml/mld_humanml_v1.ckpt",
}
GUIDANCE_KEY = "denoiser.time_embedding.cond_proj.weight"


def config_for_v1(role, assets, output):
    cfg = OmegaConf.load("configs_v1/motionlcm_t2m.yaml")
    cfg.model = get_module_config(cfg.model, cfg.model.target, "configs_v1")
    if role == "teacher":
        # The scheduler file is identical to the v1.0 teacher's DDIM module
        # except for explicitly spelling out the default epsilon prediction.
        cfg.model.scheduler = OmegaConf.load("configs/modules/scheduler_ddim.yaml").scheduler
        cfg.model.target[-1] = "scheduler_ddim"
        cfg.NAME = "mld_humanml_v1"
    cfg.SEED_VALUE = 1234
    cfg.TEST.CHECKPOINTS = str((Path(assets) / CHECKPOINTS[role]).resolve())
    cfg.TEST.SPLIT = "test"
    cfg.TEST.BATCH_SIZE = 32
    cfg.TEST.NUM_WORKERS = 0
    cfg.TEST.PERSISTENT_WORKERS = False
    cfg.TEST.REPLICATION_TIMES = 1
    cfg.TEST.DO_MM_TEST = False
    cfg.model.is_controlnet = False
    cfg.optimize = False
    cfg.output_dir = str(Path(output).resolve())
    return cfg


def _load(role, state, cfg, device):
    projection = state.get(GUIDANCE_KEY)
    if role == "student":
        if projection is None or projection.shape[1] != cfg.TRAIN.unet_time_cond_proj_dim:
            raise ValueError("Student lacks the v1 embedded-guidance projection.")
        cfg.model.denoiser.params.time_cond_proj_dim = projection.shape[1]
    elif projection is not None:
        raise ValueError("The MLD-v1 teacher unexpectedly embeds guidance.")
    if any("text_encoder" in key for key in state):
        raise ValueError("A generator checkpoint unexpectedly includes external text encoder keys.")

    model = MLD(cfg, get_dataset(cfg))
    # BaseModel restores the separately published frozen Sentence-T5 weights
    # omitted on save, then calls the parent loader with strict=True.
    keys = model.load_state_dict(state, strict=True)
    if keys.missing_keys or keys.unexpected_keys:
        raise ValueError(f"{role}: {keys}")
    expected = LCMScheduler if role == "student" else DDIMScheduler
    if (not isinstance(model.scheduler, expected) or model.guidance_scale != 7.5
            or tuple(model.latent_dim) != (1, 256) or model.is_controlnet
            or model.do_classifier_free_guidance != (role == "teacher")):
        raise ValueError(f"{role} loaded with a protocol outside the frozen v1 gate.")
    model = model.eval().requires_grad_(False).to(device)
    info = {"strict": True, "checkpoint_tensor_count": len(state),
            "missing_keys_after_external_text_encoder": keys.missing_keys,
            "unexpected_keys": keys.unexpected_keys,
            "external_text_encoder": str(Path(cfg.model.t5_path).resolve()),
            "external_text_encoder_tensor_count": len(model.text_encoder.state_dict()),
            "latent_dim": list(model.latent_dim), "vae_scale_factor": model.vae_scale_factor,
            "scheduler": type(model.scheduler).__name__, "guidance_scale": model.guidance_scale}
    return model, info


def load_pair(assets, device, output):
    """Strict-check both official checkpoints and retain their own v1 VAEs."""
    models, receipt = {}, {}
    for role in ("student", "teacher"):
        cfg = config_for_v1(role, assets, output)
        path = Path(cfg.TEST.CHECKPOINTS)
        state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
        models[role], info = _load(role, state, cfg, device)
        receipt[role] = {"path": str(path), "bytes": path.stat().st_size,
                         "sha256": sha256_file(path), **info}
        OmegaConf.save(cfg, Path(output) / f"{role}-config.yaml")
    return models["student"], models["teacher"], receipt
