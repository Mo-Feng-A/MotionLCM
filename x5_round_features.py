"""HumanML3D feature extraction for canonical metric joints (X5).

References:
https://github.com/EricGuo5513/HumanML3D/blob/main/motion_representation.ipynb
https://github.com/EricGuo5513/HumanML3D/blob/main/common/skeleton.py
https://github.com/EricGuo5513/HumanML3D/blob/main/paramUtil.py
https://github.com/GuyTevet/motion-diffusion-model/blob/main/data_loaders/humanml/scripts/motion_process.py

The inputs are already in HumanML3D space. This implements extract_features,
not the SMPL ingestion/retargeting that precedes it. Re-fitting bone lengths
or floor alignment here would move the joints being measured. No sampling.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from mld.data.humanml.common.quaternion import qinv, qrot


# Parent for joint 1..21, and signed axis of its rest direction.
PARENT = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
AXIS = np.array([1, -1, 2, -2, -2, 2, -2, -2, 2, 3, 3, 2, 1, -1, 3, -2, -2, -2, -2, -2, -2])
DIRECTION = torch.tensor(np.eye(3)[np.abs(AXIS) - 1] * np.sign(AXIS)[:, None], dtype=torch.float32)
# The original IK restarts each branch from the root rotation, including
# the two arm branches which both start at joint 9.
IK_PARENT = [0 if i in (13, 14) else j for i, j in enumerate(PARENT, 1)]


def multiply(a, b):
    x, u = a[..., :1], a[..., 1:]
    y, v = b[..., :1], b[..., 1:]
    return torch.cat([x*y - (u*v).sum(-1, keepdim=True), x*v + y*u + torch.cross(u, v, dim=-1)], -1)


def between(u, v):
    dot = (u*v).sum(-1, keepdim=True)
    norm_product = ((u*u).sum(-1, keepdim=True) * (v*v).sum(-1, keepdim=True)).sqrt()
    q = torch.cat([dot + norm_product, torch.cross(u, v, dim=-1)], -1)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def local_axes(q):
    # Return first two columns of the rotation matrix in HumanML3D order.
    unit = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    x, y = torch.eye(3, dtype=q.dtype)[:2]
    return torch.cat([qrot(unit, col.expand_as(unit[..., 1:])) for col in (x, y)], -1)


def encode(joints):
    """L observed poses -> L full features. Repeat last pose for last transition only."""
    xyz = np.asarray(joints, np.float32)
    if xyz.ndim != 3 or xyz.shape[1:] != (22, 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected one finite sequence of 22 world-space joints")
    xyz = np.concatenate([xyz, xyz[-1:]], 0)
    # Match HumanML3D Skeleton.inverse_kinematics_np with [2,1,17,16].
    # Its variable names reverse the first two indices. Preserve that convention.
    side = (xyz[:, 1] - xyz[:, 2]) + (xyz[:, 17] - xyz[:, 16])
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    forward = np.cross(np.array([0., 1., 0.]), side)
    forward = gaussian_filter1d(forward, sigma=20, axis=0, mode="nearest")
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    direction = torch.from_numpy(forward).float()
    root = between(direction, torch.tensor([0., 0., 1.]).expand_as(direction))
    root[0] = torch.tensor([1., 0., 0., 0.])
    world = torch.from_numpy(xyz)
    bone = world[:, 1:] - world[:, PARENT]
    bone /= torch.linalg.vector_norm(bone, dim=-1, keepdim=True)
    bone_q = between(DIRECTION.expand_as(bone), bone)
    # IK chain product telescopes to bone_q at the parent.
    previous = torch.cat([root[:, None], bone_q], 1)[:, IK_PARENT]
    rot6 = local_axes(multiply(qinv(previous), bone_q))

    delta = world.diff(dim=0)
    turn = torch.asin(multiply(root[1:], qinv(root[:-1]))[:, 2:3])
    travel = qrot(root[1:], delta[:, 0])[:, [0, 2]]
    centered = world[:, 1:] - world[:, :1] * torch.tensor([1., 0., 1.])
    ric = qrot(root[:, None].expand(-1, 21, -1), centered)
    speeds = qrot(root[:-1, None].expand(-1, 22, -1), delta)
    contact = (delta[:, [7, 10, 8, 11]].square().sum(-1) < .002).float()

    full = torch.cat([turn, travel, world[:-1, 0, 1:2], ric[:-1].flatten(1),
                      rot6[:-1].flatten(1), speeds.flatten(1), contact], dim=1)
    if full.shape != (len(joints), 263) or not torch.isfinite(full).all():
        raise ValueError("Invalid HumanML3D feature reconstruction")
    return full.numpy()

