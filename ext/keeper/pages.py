"""Evict only complete pages after promotion. Caller owns worker quiescence."""
import ctypes
import os
from contextlib import contextmanager


def page_ranges(rows, size):
    end = 0
    ranges = []
    for _, offset, length in rows:
        if length <= 0 or offset < end or offset + length > size:
            raise ValueError("invalid or overlapping CPU pool range")
        end = offset + length
        lo, hi = (offset + 4095) & ~4095, end & ~4095
        if lo < hi:
            ranges.append((lo, hi - lo))
    return ranges


def chunks(ranges):
    for offset, length in ranges:
        while length:
            n = min(length, 4 << 20)
            yield offset, n
            offset += n
            length -= n


def restore(fd, ranges, backup):
    backup.seek(0)
    for offset, n in chunks(ranges):
        data = backup.read(n)
        if len(data) != n or os.pwrite(fd, data, offset) != n:
            raise OSError("incomplete refill")
        if os.pread(fd, n, offset) != data:
            raise OSError("refill mismatch")


@contextmanager
def evicted(fd, rows, backup_path):
    """Hold the context in the supervisor, not the worker. Keep backup for crash recovery."""
    if os.sysconf("SC_PAGE_SIZE") != 4096:
        raise RuntimeError("4 KiB pages required")
    ranges = page_ranges(rows, os.fstat(fd).st_size)
    punch = ctypes.CDLL(None, use_errno=True).fallocate
    punch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
    with open(backup_path, "x+b", opener=lambda p, flags: os.open(p, flags, 0o600)) as backup:
        for offset, n in chunks(ranges):
            data = os.pread(fd, n, offset)
            if len(data) != n or backup.write(data) != n:
                raise OSError("incomplete backup")
        backup.flush()
        os.fsync(backup.fileno())
        backup.seek(0)
        for offset, n in chunks(ranges):
            if backup.read(n) != os.pread(fd, n, offset):
                raise OSError("backup mismatch")
        try:
            for offset, n in ranges:
                if punch(fd, 3, offset, n):  # KEEP_SIZE | PUNCH_HOLE
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error))
            yield sum(n for _, n in ranges)
        finally:
            restore(fd, ranges, backup)
