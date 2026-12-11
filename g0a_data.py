"""Fixed HumanML3D validation records and aligned TM2T evaluator outputs for G0a."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from mld.data.get_data import get_WordVectorizer, get_mean_std
from mld.data.utils import collate_tensors
from mld.utils.temos_utils import lengths_to_mask


@dataclass(frozen=True)
class Record:
    id: str
    caption: str
    length: int
    motion: torch.Tensor
    word_embs: torch.Tensor
    pos_ohot: torch.Tensor
    text_len: int


def _first_full_caption(path: Path) -> tuple[str, list[str]] | None:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        caption, tokens, start_tag, end_tag = line.strip().split("#")
        start, end = float(start_tag), float(end_tag)
        if (start == 0 or np.isnan(start)) and (end == 0 or np.isnan(end)):
            return caption, tokens.split(" ")
    return None


def load_records(cfg: DictConfig, *, split: str = "val") -> list[Record]:
    """Read the first full caption and frame-zero crop for each qualifying split ID."""
    if split not in ("val", "test"):
        raise ValueError(f"Fixed evaluation records do not support split {split!r}.")
    root = Path(cfg.DATASET.HUMANML3D.ROOT)
    split_file = root / f"{split}.txt"
    ids = sorted(line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip())
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate action IDs in the HumanML3D {split} split.")

    mean, std = get_mean_std("train", cfg, "humanml3d")
    vectorizer = get_WordVectorizer(cfg, "humanml3d")
    max_text_len = int(cfg.DATASET.SAMPLER.MAX_TEXT_LEN)

    records = []
    for motion_id in ids:
        motion = np.load(root / "new_joint_vecs" / f"{motion_id}.npy", mmap_mode="r")
        if not 40 <= len(motion) < 200:
            continue
        text = _first_full_caption(root / "texts" / f"{motion_id}.txt")
        if text is None:
            continue
        caption, tokens = text
        tokens = ["sos/OTHER", *tokens[:max_text_len], "eos/OTHER"]
        text_len = len(tokens)
        tokens.extend(["unk/OTHER"] * (max_text_len + 2 - text_len))
        word_embs, pos_ohot = zip(*(vectorizer[token] for token in tokens))

        length = (len(motion) // 4) * 4
        motion = (motion[:length] - mean) / std
        records.append(Record(
            id=motion_id,
            caption=caption,
            length=length,
            motion=torch.from_numpy(motion).float(),
            word_embs=torch.from_numpy(np.stack(word_embs)).float(),
            pos_ohot=torch.from_numpy(np.stack(pos_ohot)).float(),
            text_len=text_len,
        ))
    return records


def iter_batches(records: Sequence[Record], batch_size: int) -> Iterator[dict]:
    """Collate in record order, padding normalized motions as the upstream loader does."""
    for offset in range(0, len(records), batch_size):
        rows = records[offset:offset + batch_size]
        motion = collate_tensors([row.motion for row in rows])
        lengths = [row.length for row in rows]
        yield {
            "ids": [row.id for row in rows],
            "text": [row.caption for row in rows],
            "length": lengths,
            "motion": motion,
            "mask": lengths_to_mask(lengths, motion.device, motion.shape[1]),
            "word_embs": torch.stack([row.word_embs for row in rows]),
            "pos_ohot": torch.stack([row.pos_ohot for row in rows]),
            "text_len": torch.tensor([row.text_len for row in rows]),
        }


@torch.no_grad()
def evaluate_batch(
    model, batch: dict, generated_motion: torch.Tensor
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return text embeddings, motion embeddings, and joints in the incoming row order."""
    device = next(model.t2m_moveencoder.parameters()).device
    motion = generated_motion.to(device)
    joints = model.feats2joints(motion)
    motion = model.datamodule.renorm4t2m(motion)

    lengths = batch["length"]
    motion_order = torch.as_tensor(np.argsort(lengths)[::-1].copy(), device=device)
    motion_lengths = torch.tensor(lengths, device=device)[motion_order]
    unit = model.cfg.DATASET.HUMANML3D.UNIT_LEN
    motion_lengths = torch.div(motion_lengths, unit, rounding_mode="floor")
    movement = model.t2m_moveencoder(motion[motion_order, :, :-4])
    motion_emb = model.t2m_motionencoder(movement, motion_lengths)

    text_lengths = batch["text_len"].to(device)
    text_order = torch.argsort(text_lengths, descending=True, stable=True)
    words = batch["word_embs"].to(device)[text_order]
    pos = batch["pos_ohot"].to(device)[text_order]
    text_emb = model.t2m_textencoder(words, pos, text_lengths[text_order])

    return (
        text_emb[torch.argsort(text_order)].cpu().numpy(),
        motion_emb[torch.argsort(motion_order)].cpu().numpy(),
        joints.cpu().numpy(),
    )
