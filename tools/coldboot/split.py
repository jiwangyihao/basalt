"""Linux memory admission and page accounting for the native Engram store."""
import ctypes
import mmap
import os
from pathlib import Path
import numpy as np

SHA = "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"
N = 768022850
H = 349376260
MIB = 1 << 20
WORK = 256 * MIB


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def up(n):
    return (n+4095)//4096*4096


def segment(stack, name, size):
    fd = os.memfd_create(name, os.MFD_CLOEXEC)
    stack.callback(os.close, fd)
    os.ftruncate(fd, size)
    return fd, stack.enter_context(mmap.mmap(fd, size))


def available():
    fields = Path("/proc/meminfo").read_text().splitlines()
    free = next(int(l.split()[1])*1024 for l in fields if l.startswith("MemAvailable:"))
    cg = Path("/sys/fs/cgroup")
    for name in ("memory.max", "memory.high"):
        if (cg/name).exists():
            limit = (cg/name).read_text().strip()
            if limit != "max":
                free = min(free, int(limit)-int((cg/"memory.current").read_text()))
    return free


def admit(size, floor_mib):
    check(floor_mib > 0, "invalid memory floor")
    free = available()
    required = size + WORK + floor_mib*MIB
    if free < required:
        raise MemoryError(f"Hot50 memfd available={free} required={required} bytes")
    return free


def residency(mapping, offset=0, length=None):
    """Count file-cache pages without touching the mapped data."""
    PAGE, STEP = mmap.PAGESIZE, 16*MIB
    _libc = ctypes.CDLL(None, use_errno=True)
    length = len(mapping) - offset if length is None else length
    if offset < 0 or offset % PAGE or length < 0 or offset + length > len(mapping):
        raise ValueError("invalid mapping range")
    total = 0
    base = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
    vec = np.empty(STEP // PAGE, dtype=np.uint8)
    for pos in range(offset, offset + length, STEP):
        size = min(STEP, offset + length - pos)
        count = (size + PAGE - 1) // PAGE
        ptr = base + pos
        if _libc.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(size), ctypes.c_void_p(vec.ctypes.data)):
            raise OSError(ctypes.get_errno(), "mincore")
        total += int(np.count_nonzero(vec[:count] & 1)) * PAGE
    return total
