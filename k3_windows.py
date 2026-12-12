"""Windows-only K3 seed 1234 admission and data-loading exception (gate 7019c0e)."""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

GATE = "7019c0e307d023cd86089fdca09d9663f494f885"
GATE_SHA256 = "2b65dc37634f93a5824105f9ee0a3b6744537e7eaadf04c959357aad8b7e01cf"
DEVICE = "NVIDIA GeForce RTX 4070 SUPER"
WORKERS = {"TRAIN.NUM_WORKERS": 0, "TRAIN.PERSISTENT_WORKERS": False,
           "VAL.NUM_WORKERS": 0, "VAL.PERSISTENT_WORKERS": False}
DIFFERENCES = sorted(["FOLDER", "VAL.SPLIT", *WORKERS])


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def configure(cfg):
    require(sys.platform == "win32" and cfg.SEED_VALUE == 1234 and cfg.VAL.SPLIT == "val",
            "The 4070S amendment applies only to Windows seed 1234 with validation on val")
    for section in (cfg.TRAIN, cfg.VAL):
        section.NUM_WORKERS = 0
        section.PERSISTENT_WORKERS = False


def check_overrides(active, changed):
    require(sys.platform == "win32" and sorted(changed) == DIFFERENCES
            and active["SEED_VALUE"] == 1234 and active["VAL.SPLIT"] == "val"
            and all(type(active[k]) is type(v) and active[k] == v for k, v in WORKERS.items()),
            "Unexpected override in Windows recipe")


def observe():
    """WDDM lists unrelated desktop applications and reports process memory as N/A."""
    def query(what):
        return subprocess.check_output(["nvidia-smi", "--query-" + what, "--format=csv,noheader,nounits"],
                                       text=True, errors="replace", timeout=15).strip().splitlines()
    gpu, = query("gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu")
    index, uid, model, used, free, total, util = (s.strip() for s in gpu.split(","))
    require(model == DEVICE and uid.startswith("GPU-"), "Expected the local 4070 SUPER")
    other = []
    for row in query("compute-apps=pid,process_name"):
        pid, name = (v.strip() for v in row.split(",", 1))
        if int(pid) != os.getpid() and Path(name).name.lower().startswith(("python", "pypy")):
            other.append(int(pid))
    return dict(at=time.time(), gpu_index=int(index), uuid=uid, gpu_name=model, used_mib=int(used),
                free_mib=int(free), total_mib=int(total), utilization_pct=int(util),
                other_gpu_python_pids=other, accounting="Windows WDDM, Python compute processes only")


def recheck():
    observed = observe()
    require(os.getenv("CUDA_VISIBLE_DEVICES") == observed["uuid"] and not observed["other_gpu_python_pids"],
            f"Local GPU changed or occupied: {observed}")
    return observed


def kernel():
    lib = c.WinDLL("kernel32", use_last_error=True)
    def bind(name, ret, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = ret, args
    bind("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR)
    bind("OpenJobObjectW", w.HANDLE, w.DWORD, w.BOOL, w.LPCWSTR)
    bind("SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
    bind("GetCurrentProcess", w.HANDLE)
    bind("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
    bind("CloseHandle", w.BOOL, w.HANDLE)
    return lib


def checked(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


@contextmanager
def fence():
    """Children join a kill-on-close job; a lost supervisor cannot leave a GPU worker running."""
    class Basic(c.Structure):
        _fields_ = [("times", c.c_int64 * 2), ("flags", w.DWORD), ("working_set", c.c_size_t * 2),
                    ("processes", w.DWORD), ("affinity", c.c_size_t), ("priority", w.DWORD * 2)]

    class Extended(c.Structure):
        _fields_ = [("basic", Basic), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]

    lib = kernel()
    name = "Local\\K3-" + uuid.uuid4().hex
    handle = checked(lib.CreateJobObjectW(None, name))
    try:
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        checked(lib.SetInformationJobObject(handle, 9, c.byref(limits), c.sizeof(limits)))
        os.environ["K3_WINDOWS_JOB"] = name
        yield
    finally:
        os.environ.pop("K3_WINDOWS_JOB", None)
        checked(lib.CloseHandle(handle))


def join():
    """Join by named job, also when the venv redirector is the direct parent."""
    name = os.environ.get("K3_WINDOWS_JOB", "")
    require(sys.platform == "win32" and name.startswith("Local\\K3-"), "Missing Windows supervisor")
    lib = kernel()
    job = checked(lib.OpenJobObjectW(1, False, name))  # JOB_OBJECT_ASSIGN_PROCESS
    try:
        checked(lib.AssignProcessToJobObject(job, lib.GetCurrentProcess()))
    finally:
        checked(lib.CloseHandle(job))
    return recheck()


@contextmanager
def lease():
    """One cross-run lock, then inspect the physical device before exposing it to a worker."""
    require(sys.platform == "win32" and "K3_WINDOWS_JOB" not in os.environ
            and "MOFENG_LEASE_PROTOCOL" not in os.environ and "MOFENG_CUDA_SLOT_MIB" not in os.environ,
            "A local 4070S run cannot use a server lease")
    import msvcrt
    path = Path(__file__).resolve().parents[1] / "k3-windows-4070s.lock"
    with path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        current = observe()
        require(not current["other_gpu_python_pids"], f"4070S already in use: {current}")
        os.environ.update(CUDA_VISIBLE_DEVICES=current["uuid"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        with fence():
            yield current
