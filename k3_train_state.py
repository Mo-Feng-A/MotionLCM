"""Continuation sidecars for K3. The official checkpoint remains the online model.

Only a drained epoch with a completed official validation is a recovery point.
The pinned loader is map-style, round-robin, in order, with persistent workers.
We observe the RNGs after each worker's last collate in a checkpoint epoch.
"""
import os
from pathlib import Path
import random

from k3_g0 import require, sha256, write_json


def capture_rng(cuda=False):
    import numpy as np
    import torch
    np_state = list(np.random.get_state())
    np_state[1] = np_state[1].tolist()
    state = {"python": random.getstate(), "numpy": np_state, "torch": torch.get_rng_state()}
    if cuda:
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng(state, cuda=False):
    import numpy as np
    import torch
    np_state = list(state["numpy"])
    np_state[1] = np.array(np_state[1], dtype=np.uint32)
    np.random.set_state(tuple(np_state))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda"])


def save_state(path, payload):
    import torch
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_state(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


class ObserveCollate:
    """Pass the batch to the unmodified collate_fn exactly once."""
    def __init__(self, loader, folder, period, completed):
        self.collate = loader.collate_fn
        self.folder = folder
        self.batches, self.period = len(loader), period
        self.epochs, self.count = completed, 0

    def __call__(self, rows):
        from torch.utils.data import get_worker_info
        batch = self.collate(rows)
        worker = get_worker_info()
        self.count += 1
        if self.count == (self.batches - 1 - worker.id) // worker.num_workers + 1:
            self.epochs += 1
            self.count = 0
            if self.epochs % self.period == 0:
                state = {"epoch": self.epochs, "id": worker.id, "rng": capture_rng()}
                save_state(self.folder / f"{worker.id}.pt", state)
        return batch


class RestoreWorker:
    def __init__(self, states):
        self.states = states

    def __call__(self, worker_id):
        restore_rng(self.states[worker_id])


def observe(loader, folder, period, completed=0, states=None):
    import torch
    require(loader.persistent_workers and len(loader) >= loader.num_workers > 0
            and loader.worker_init_fn is None and loader.in_order
            and loader.generator is None and getattr(loader.sampler, "generator", None) is None
            and loader._iterator is None and not loader.drop_last,
            "Unexpected loader. Cannot preserve the worker stream.")
    folder.mkdir(parents=True, exist_ok=False)
    loader.collate_fn = ObserveCollate(loader, folder, period, completed)
    if states is not None:
        require(len(states) == loader.num_workers and completed > 0, "Worker count mismatch")
        loader.worker_init_fn = RestoreWorker(states)
        # Recreating workers would draw a new base_seed from the main CPU RNG.
        # Isolate just that draw. The existing RandomSampler still has generator=None.
        loader.generator = torch.Generator()
        require(getattr(loader.sampler, "generator", None) is None, "Sampler RNG changed")


def collect(loader, epoch):
    records = []
    for worker in range(loader.num_workers):
        payload = read_state(loader.collate_fn.folder / f"{worker}.pt")
        require(payload["epoch"] == epoch and payload["id"] == worker, "Worker not drained")
        records.append(payload["rng"])
    return records


def save_continuation(out, step, official, online_sha, payload):
    # Two alternating generations. A crash cannot replace the previous state until
    # the new sidecar and official checkpoint are both complete and checksummed.
    path = out / f"continuation-{payload['validation_index'] % 2}.pt"
    save_state(path, dict(payload, step=step))
    manifest = {"step": step, "official": str(official.relative_to(out)),
                "official_sha256": online_sha, "state": path.name, "state_sha256": sha256(path)}
    write_json(out / "continuation.json", manifest)


def read_continuation(out, manifest):
    state = out / manifest["state"]
    model = out / manifest["official"]
    for path, key in ((state, "state_sha256"), (model, "official_sha256")):
        require(path.resolve().is_relative_to(out) and sha256(path) == manifest[key],
                f"Incomplete or changed recovery checkpoint {path.name}")
    data = read_state(state)
    require(data["step"] == manifest["step"], "Step mismatch")
    return data, model


def restore_models(official, state, model, online, target, optimizer, scheduler):
    model.denoiser = online
    model.load_state_dict(read_state(official)["state_dict"], strict=True)
    target.load_state_dict(state["target"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    model.train()  # mirror the final lines of upstream validation()
    require(scheduler.last_epoch == state["step"]
            and scheduler.get_last_lr() == [g["lr"] for g in optimizer.param_groups]
            and optimizer.state and all(int(s["step"]) == state["step"] for s in optimizer.state.values()),
            "Optimizer or scheduler continuation mismatch")
