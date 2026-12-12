"""Frozen X4 validation assets and CPU-only F0 checkpoint verification."""

import hashlib
import json
from pathlib import Path
import subprocess

from omegaconf import OmegaConf
import torch

from g0a_run import (
    BATCH, PRIMARY, STUDENT, TEACHER, UPSTREAM_COMMIT, VAE_CONFIG, config_for, sha256_file,
)
from k1_g1_eval import CHECKPOINTS, GATE_COMMIT as G1_GATE, load_json
from k1b_val import GATE as K1B_GATE, TRAIN_SEEDS, WEIGHTS


GATE = "00fe3022a6815aa8240a10eaf97db91ee579955c"
RUNTIME = Path(__file__).resolve().parents[1]
DEFAULT_REPO = RUNTIME.parent / "mofeng-latent"
WEIGHT_KEYS = {"online": WEIGHTS, "ema": "ema_state_dict"}
SEEDS = (PRIMARY, *TRAIN_SEEDS)


def info(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def frozen_file(repo, name):
    path = repo / name
    committed = subprocess.check_output(["git", "-C", str(repo), "show", f"{GATE}:{name}"])
    if path.read_bytes().replace(b"\r\n", b"\n") != committed.replace(b"\r\n", b"\n"):
        raise ValueError(f"Protocol or evidence changed since X4 was frozen: {name}")
    return info(path)


def assets(repo, output):
    sources = {name: frozen_file(repo, name) for name in (
        "pilots/x4-audit/GATE.md", "pilots/d1-g0-shared/GATE.md",
        "pilots/x1-kinematic-explore/GATE.md", "pilots/x1-kinematic-explore/GATE_CONFIRM.md",
        "experiments/g0a-20261211/config.json", "experiments/k1b-20261212/val/config.json",
    )}
    original = load_json(repo / "experiments/g0a-20261211/config.json")
    k1b = load_json(repo / "experiments/k1b-20261212/val/config.json")
    if original["upstream_commit"] != UPSTREAM_COMMIT or k1b["gate_commit"] != K1B_GATE:
        raise ValueError("Inconsistent G0a or K1b reference.")
    weights, configs = {}, {}
    for name in (STUDENT, TEACHER, VAE_CONFIG):
        cfg = config_for(name, output, split="val")
        configs[name] = OmegaConf.to_container(cfg, resolve=False)
        if (cfg.TEST.SPLIT, cfg.TEST.BATCH_SIZE, cfg.TEST.NUM_WORKERS,
                cfg.TEST.PERSISTENT_WORKERS, cfg.TEST.REPLICATION_TIMES) != ("val", BATCH, 0, False, 1):
            raise ValueError(f"Unexpected validation configuration for {name}.")
        weights[name] = info(cfg.TEST.CHECKPOINTS)
        if weights[name]["sha256"] != original["weights"][name]["sha256"]:
            raise ValueError(f"Changed {name} weights relative to G0a.")
    cfg = config_for(STUDENT, output)
    evaluator = Path(cfg.model.t2m_path) / "t2m" / "text_mot_match" / "model" / "finest.tar"
    weights["tm2t_evaluator"] = info(evaluator)
    if weights["tm2t_evaluator"]["sha256"] != k1b["assets"]["tm2t_evaluator"]["sha256"]:
        raise ValueError("TM2T evaluator differs from K1b.")
    t5_dir = Path(cfg.model.t5_path)
    t5 = load_json(t5_dir / "asset-provenance.json")
    for row in t5["files"]:
        if info(t5_dir / row["path"])["sha256"] != row["sha256"]:
            raise ValueError(f"T5 asset checksum differs: {row['path']}")
    return {"sources": sources, "assets": weights, "model_configs": configs, "sentence_t5": t5,
            "val_split": info(Path(cfg.DATASET.HUMANML3D.ROOT) / "val.txt")}


def record_digest(records):
    digest = hashlib.sha256()
    for row in records:
        key = [row.id, row.caption, row.length, row.text_len]
        digest.update(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        for tensor in (row.motion, row.word_embs, row.pos_ohot):
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_snapshot(entry):
    path = Path(entry["path"])
    actual = info(path)
    if any(actual[key] != entry[key] for key in ("bytes", "sha256")):
        raise ValueError(f"F0 checksum disagrees with the frozen inventory: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if any(saved.get(key) != value for key, value in entry.items()
           if key not in ("path", "bytes", "sha256", "available_weights")):
        raise ValueError(f"F0 snapshot metadata disagrees with the inventory: {path}")
    return saved


def inventory(repo, weights):
    """Expose missing snapshots/states, never silently substitute another step or family."""
    g1 = "experiments/k1-g1-20261211/checkpoints.json"
    k1b = "experiments/k1b-20261212/checkpoints.json"
    sources = {path: frozen_file(repo, path) for path in (g1, k1b)}
    first, repeats = load_json(repo / g1), load_json(repo / k1b)
    entries, missing = [], []
    for seed in SEEDS:
        if seed == PRIMARY:
            runs = first["arms"]["F0"]["checkpoints"]
            gate, code = G1_GATE, first["training_code_commit"]
        else:
            run = repeats["training_runs"][str(seed)]
            runs = run["milestones"]
            gate, code = K1B_GATE, run["code_commit"]
        if len(runs) != len({row["step"] for row in runs}):
            raise ValueError(f"Ambiguous F0 checkpoint entries for training seed {seed}.")
        by_step = {row["step"]: row for row in runs}
        for step in CHECKPOINTS:
            row = by_step.get(step)
            pair = {"seed": seed, "step": step}
            if row is None:
                missing.append({**pair, "reason": "missing inventory record"})
                continue
            required = {**pair, "arm": "F0", "updates_completed": step, "gate_commit": gate,
                        "code_commit": code, "base_sha256": weights[STUDENT]["sha256"],
                        "teacher_sha256": weights[TEACHER]["sha256"], "kinematic_scale": 0,
                        "evaluation_weights": WEIGHTS}
            if any(row.get(key) != value for key, value in required.items()):
                raise ValueError(f"F0 provenance disagreement for seed {seed}, step {step}.")
            entry = {**row, "available_weights": []}
            entries.append(entry)
            if not Path(row["path"]).is_file():
                missing.append({**pair, "path": row["path"], "reason": "missing checkpoint"})
                continue
            saved = load_snapshot(entry)
            for family, key in WEIGHT_KEYS.items():
                if not saved.get(key):
                    missing.append({**pair, "path": row["path"], "reason": f"missing {key}"})
                    continue
                entry["available_weights"].append(family)
            del saved
    return {"checkpoint_manifests": sources, "checkpoints": entries, "missing": missing}
