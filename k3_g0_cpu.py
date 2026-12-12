"""CPU-only structural check for K3. No data loader, evaluation, training or CUDA."""
import argparse
import os
from pathlib import Path
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import k3_g0 as probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        src = Path(tmp) / "upstream"
        arc_sha = probe.stage(src, args.archive)
        cfg = probe.read_config(src)
        cfg.FOLDER, cfg.VAL.SPLIT = str(out / "raw"), "val"
        cfg.DATASET.NFEATS, cfg.DATASET.NJOINTS = 263, 22
        namespace = {"__name__": "k3_cpu_import_check", "__file__": str(src / "train_motionlcm.py")}
        exec(compile(probe.instrument(src), namespace["__file__"], "exec"), namespace)
        torch = namespace["torch"]
        torch.manual_seed(cfg.SEED_VALUE)
        make = namespace["instantiate_from_config"]
        checkpoint = cfg.TRAIN.PRETRAINED
        probe.require(probe.sha256(checkpoint) == probe.ASSETS[checkpoint], "Wrong teacher")
        state = torch.load(checkpoint, map_location="cpu")["state_dict"]

        def substate(prefix):
            return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}

        teacher = make(cfg.model.denoiser)
        teacher.load_state_dict(substate("denoiser."), strict=True)
        vae = make(cfg.model.motion_vae)
        vae.load_state_dict(substate("vae."), strict=True)
        cfg.model.denoiser.params.time_cond_proj_dim = cfg.TRAIN.unet_time_cond_proj_dim
        student = make(cfg.model.denoiser)
        loaded = student.load_state_dict(teacher.state_dict(), strict=False)
        new_weight = probe.STUDENT_KEY.removeprefix("denoiser.")
        probe.require(loaded.missing_keys == [new_weight] and not loaded.unexpected_keys, str(loaded))
        probe.require(int(torch.count_nonzero(student.state_dict()[new_weight])) == 0, "Expected zero projection")
        with torch.no_grad():
            features = torch.zeros(2, 40, 263)
            mask = torch.ones(2, 40, dtype=torch.bool)
            decoded, latent, _ = vae.eval()(features, mask)
            probe.require(decoded.shape == features.shape and tuple(latent.shape) == (2, 16, 32),
                          "VAE shape mismatch")
            probe.require(bool(torch.isfinite(decoded).all() and torch.isfinite(latent).all()), "VAE nonfinite")
        report = {
            "scope": "CPU structural check using synthetic zero inputs, no training, evaluation or data loaders",
            "upstream": probe.UPSTREAM, "archive_sha256": arc_sha, "torch": torch.__version__,
            "harness_sha256": probe.sha256(probe.__file__), "cpu_check_sha256": probe.sha256(__file__),
            "teacher_sha256": probe.sha256(checkpoint), "teacher_strict_load": True, "vae_strict_load": True,
            "student_new_keys": loaded.missing_keys, "student_guidance_projection_zero": True,
            "vae_synthetic_input_shape": list(features.shape), "latent_shape": list(latent.shape),
            "decoded_shape": list(decoded.shape), "finite_latents_and_decoded": True,
        }
        probe.write_json(out / "cpu_check.json", report)
        print(report)


if __name__ == "__main__":
    main()
