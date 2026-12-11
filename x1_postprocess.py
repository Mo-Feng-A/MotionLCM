"""I4 postprocessing on denormalized HumanML3D 263-dimensional features."""

from collections.abc import Sequence

from scipy.ndimage import gaussian_filter1d
import torch

from g0a_stats import FEET, GROUND_CONTACT_HEIGHT, motion_metrics
from mld.data.humanml.common.quaternion import qinv, qrot
from mld.data.humanml.scripts.motion_process import recover_from_ric, recover_root_rot_pos


JOINT_COUNT = 22
FEATURE_COUNT = 263
ROOT_XZ_VELOCITY = slice(1, 3)
RIC = slice(4, 4 + (JOINT_COUNT - 1) * 3)
JOINT_VELOCITY = slice(RIC.stop + (JOINT_COUNT - 1) * 6, FEATURE_COUNT - 4)
HORIZONTAL = (0, 2)
FOOT_RIC = tuple(index - 1 for index in FEET)


def _valid_lengths(features: torch.Tensor, lengths: Sequence[int]) -> tuple[int, ...]:
    if features.ndim != 3 or features.shape[-1] != FEATURE_COUNT or features.dtype != torch.float32:
        raise ValueError("Expected float32 HumanML3D features with shape (batch, frames, 263).")
    lengths = tuple(lengths)
    if not lengths or len(lengths) != len(features) or any(not 2 <= length <= features.shape[1] for length in lengths):
        raise ValueError("Supply one valid frame length of at least two per sample.")
    return lengths


def _contact_reference(foot_y: torch.Tensor):
    height = foot_y - foot_y.min()
    frame = torch.arange(len(height) - 1, device=height.device)
    foot = height[:-1].argmin(dim=1)
    contact = ((height[frame, foot] < GROUND_CONTACT_HEIGHT)
               & (height[frame + 1, foot] < GROUND_CONTACT_HEIGHT))
    return frame, foot, contact


def _foot_lock_sequence(features: torch.Tensor) -> None:
    rotation, _ = recover_root_rot_pos(features)
    foot_ric = features[:, RIC].reshape(len(features), JOINT_COUNT - 1, 3)[:, FOOT_RIC]
    foot = qrot(qinv(rotation[:, None]).expand(-1, len(FEET), -1), foot_ric)
    frame, reference, contact = _contact_reference(foot[..., 1])

    local_root_step = features.new_zeros((len(features) - 1, 3))
    local_root_step[:, HORIZONTAL] = features[:-1, ROOT_XZ_VELOCITY]
    world_root_step = qrot(qinv(rotation[1:]), local_root_step)
    world_foot_step = world_root_step + (foot[frame + 1, reference] - foot[frame, reference])
    correction = torch.zeros_like(world_foot_step)
    correction[:, HORIZONTAL] = -world_foot_step[:, HORIZONTAL] * contact[:, None]

    # RIC integrates root velocity in the destination frame. The HumanML3D
    # per-joint velocity block instead uses the source frame's heading.
    features[:-1, ROOT_XZ_VELOCITY] += qrot(rotation[1:], correction)[:, HORIZONTAL]
    velocity = features[:-1, JOINT_VELOCITY].view(-1, JOINT_COUNT, 3)
    velocity += qrot(rotation[:-1], correction)[:, None]


def _smooth(features: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
    source = features.detach().cpu().numpy()
    smoothed = source.copy()
    for row, length in enumerate(lengths):
        gaussian_filter1d(source[row, :length], sigma=1.0, axis=0, output=smoothed[row, :length], mode="nearest")
    return torch.from_numpy(smoothed).to(features.device)


@torch.no_grad()
def modify_features(denormalized: torch.Tensor, lengths: Sequence[int], mode: str) -> torch.Tensor:
    """Apply L, G, or GL to valid features and preserve the input and its padding."""
    if mode not in {"L", "G", "GL"}:
        raise ValueError("I4 names only L, G, and GL.")
    lengths = _valid_lengths(denormalized, lengths)
    result = _smooth(denormalized, lengths) if mode in {"G", "GL"} else denormalized.clone()
    if mode in {"L", "GL"}:
        for row, length in enumerate(lengths):
            _foot_lock_sequence(result[row, :length])
    return result


def _direct_joint_translation(joints: torch.Tensor) -> torch.Tensor:
    foot = joints[:, FEET]
    frame, reference, contact = _contact_reference(foot[..., 1])
    shift = torch.zeros_like(joints[:, 0])
    displacement = foot[frame + 1, reference] - foot[frame, reference]
    shift[1:, HORIZONTAL] = -displacement[:, HORIZONTAL] * contact[:, None]
    return joints + shift.cumsum(dim=0)[:, None]


@torch.no_grad()
def postprocess_self_check(denormalized: torch.Tensor, lengths: Sequence[int]) -> dict:
    """Check recovered L joints against direct world-space locking and a rigid slide."""
    lengths = _valid_lengths(denormalized, lengths)
    output = modify_features(denormalized, lengths, "L")
    max_error = 0.0
    for row, length in enumerate(lengths):
        original = recover_from_ric(denormalized[row, :length], JOINT_COUNT)
        actual = recover_from_ric(output[row, :length], JOINT_COUNT)
        expected = _direct_joint_translation(original)
        error = float((actual - expected).abs().max())
        if not error < 1e-4:
            raise ValueError(f"I4 L direct joint error {error:.6g} m exceeds tolerance in row {row}.")
        max_error = max(max_error, error)

    slide = denormalized.new_zeros((1, 20, FEATURE_COUNT))
    slide[..., 1] = 0.04
    slide[..., 3] = 0.9
    slide[..., JOINT_VELOCITY].view(1, 20, JOINT_COUNT, 3)[..., 0] = 0.04
    prediction = modify_features(slide, (20,), "L")
    joints = recover_from_ric(prediction, JOINT_COUNT).cpu().numpy()
    metrics = motion_metrics(joints, (20,))
    skate_ratio, mean_speed = float(metrics["skate_ratio"][0]), float(metrics["mean_speed"][0])
    if skate_ratio != 0 or mean_speed != 0:
        raise ValueError(f"I4 L rigid slide was not stationary: skate_ratio={skate_ratio}, mean_speed={mean_speed}.")
    return {"samples": len(lengths), "max_abs_direct_joint_error_m": max_error,
            "synthetic_skate_ratio": skate_ratio, "synthetic_mean_speed_m_per_s": mean_speed}
