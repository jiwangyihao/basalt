"""Pinned logical-to-physical cold slots and bounded, page-aligned external scatter."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
import hashlib
import math
import time
import fcntl
import struct
import os
import re
import secrets
from pathlib import Path
import tempfile
import zlib

import numpy as np
from split import N, H, MIB, check, admit

HOT = 0xffffffff
MASK_PIN = "079d80d0ed97be3d2fe91f510ff2631cafea8d22b3e48d36709a5eecbaef852a"
BUCKETS = 128
EXTRA = 1280 * MIB  # two 457 MiB page buffers + 128 MiB staging + bounded scratch
RECORD = np.dtype([("slot", "<u4"), ("row", "u1", (144,))])


def validate_config(layout):
    check(isinstance(layout, dict), "cold_layout required")
    if layout == {"kind": "original"}:
        return
    check(set(layout) == {"kind", "path", "sha256"} and layout["kind"] == "reordered" and
          isinstance(layout["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", layout["sha256"]) and
          isinstance(layout["path"], str) and layout["path"].strip() and
          layout["path"] not in (".", "/") and all(ord(c)>=32 for c in layout["path"]) and
          ".." not in Path(layout["path"]).parts, "invalid or unpinned cold_layout")


# Linux UAPI (some Python builds omit these names). Never skip the kernel checks.
ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
SEALS = 0x0f  # SEAL | SHRINK | GROW | WRITE
HEADER = struct.Struct("<32sQQQQQ")


def identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def snapshot_bytes(n=N, h=H):
    return (HEADER.size + 4*(n-h) + 4095) & ~4095


def validate_snapshot(snapshot, layout, n, h):
    # Only a trusted supervisor passes this descriptor, never a path from config.
    fd = snapshot.fileno()
    check(fcntl.fcntl(fd, GET_SEALS) & SEALS == SEALS and
          os.fstat(fd).st_size == HEADER.size+4*(n-h), "invalid sealed snapshot")
    pin, *source = HEADER.unpack(os.pread(fd, HEADER.size, 0))
    check(pin.hex() == layout["sha256"] and tuple(source) == identity(os.stat(layout["path"])),
          "cold map changed after preflight")


def slots(snapshot, offset, count):
    data = os.pread(snapshot.fileno(), count*4, HEADER.size+offset*4)
    check(len(data) == count*4, "short cold snapshot")
    return np.frombuffer(data, "<u4")


def scan_map(layout, bits, n, h, emit, *, io=None, mask_sha256=None):
    validate_config(layout)
    check(len(bits) == (n+7)//8 and hashlib.sha256(bits).hexdigest() == (MASK_PIN if mask_sha256 is None else mask_sha256), "Hot50 mask pin")
    mask = np.frombuffer(bits, np.uint8)
    seen = np.zeros(n-h, np.bool_)
    digest = hashlib.sha256()
    with open(layout["path"], "rb") as f:
        source = identity(os.fstat(f.fileno()))
        check(source[2] == n*4, "cold map size")

        for start in range(0, n, MIB):
            count = min(n-start, MIB)
            block = (io.read if io else np.fromfile)(f, "<u4", count)
            check(len(block) == count, "short cold map")
            digest.update(block)
            hot = block == HOT
            check(np.array_equal(np.packbits(hot, bitorder="little"), mask[start//8:(start+count+7)//8]),
                  "cold map hot set mismatch")
            values = block[~hot]
            check(np.all(values < n-h), "cold slot out of range")
            seen[values] = True
            emit(values)
    check(seen.all(), "cold slots not bijective")
    check(digest.hexdigest() == layout["sha256"], "cold map digest")
    check(identity(os.stat(layout["path"])) == source, "cold map changed after preflight")
    return source

def preflight(layout, bits, n=N, h=H, *, mask_sha256=None):
    validate_config(layout)
    if layout["kind"] == "original":
        check(len(bits) == (n+7)//8 and hashlib.sha256(bits).hexdigest() == (MASK_PIN if mask_sha256 is None else mask_sha256), "Hot50 mask pin")
        return None
    admit(snapshot_bytes(n,h) + n-h, 4096)
    snapshot = os.fdopen(os.memfd_create("verified-cold-slots", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING), "w+b", buffering=0)
    try:
        write_all(snapshot, bytes(HEADER.size))
        source = scan_map(layout, bits, n, h, lambda values: write_all(snapshot, values), mask_sha256=mask_sha256)
        snapshot.seek(0)
        write_all(snapshot, HEADER.pack(bytes.fromhex(layout["sha256"]), *source))
        fcntl.fcntl(snapshot.fileno(), ADD_SEALS, SEALS)
        validate_snapshot(snapshot,layout,n,h)
        return snapshot
    except BaseException:
        snapshot.close()
        raise


def disk_bytes(cold_rows):
    # Unlink the consumed bucket before writing its final pages.
    return cold_rows * RECORD.itemsize + BUCKETS * 4096


@contextmanager
def atomic_output(target, size, *, reordered=True):
    """Publish with no replacement, including on overlays without O_TMPFILE."""
    directory = os.open(target.parent, os.O_DIRECTORY | os.O_RDONLY)
    tmp_name = None
    try:
        check(not os.path.lexists(target), "output already exists")
        try:
            fd = os.open(".", os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=directory)
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.EISDIR, errno.EINVAL, errno.ENOENT):
                raise
            name = ".cold-" + secrets.token_hex(16)
            fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
            tmp_name = name  # Only unlink a name we successfully created.
        with os.fdopen(fd, "w+b", buffering=0) as dst:
            yield dst
            check(dst.tell() == size, "cold output length")
            if reordered:
                os.fdatasync(fd)
            else:
                os.fsync(fd)
            os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
            if tmp_name is None:
                os.link(f"/proc/self/fd/{fd}", target.name, dst_dir_fd=directory, follow_symlinks=True)
                os.fsync(directory)
            else:
                os.link(tmp_name, target.name, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        try:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=directory)
                finally:
                    os.fsync(directory)
        finally:
            os.close(directory)


def write_all(dst, data):
    view = memoryview(data).cast("B")
    while view:
        written = dst.write(view)
        check(written and written > 0, "short cold write")
        view = view[written:]


class ReorderIO:
    """One monotonic budget for all offline reads and writes, with bounded idle credit."""
    def __init__(self, mib_per_sec):
        check(math.isfinite(mib_per_sec) and mib_per_sec >= 0, "invalid I/O rate")
        self.rate = mib_per_sec * MIB
        check(math.isfinite(self.rate) and (not self.rate or self.rate >= 1), "invalid byte rate")
        self.chunk = max(4096, int(min(MIB, self.rate / 20)))
        self.deadline = time.monotonic()
        self.total = 0

    def pieces(self, data):
        view = memoryview(data).cast("B")
        for offset in range(0, len(view), self.chunk):
            piece = view[offset:offset+self.chunk]
            now = time.monotonic()
            self.deadline = max(self.deadline, now - self.chunk / self.rate) + len(piece) / self.rate
            while now < self.deadline:
                time.sleep(self.deadline - now)
                now = time.monotonic()
            self.total += len(piece)
            yield piece

    def read(self, f, dtype, count):
        if not self.rate:
            return np.fromfile(f, dtype, count)
        result = np.empty(count, dtype=dtype)
        for piece in self.pieces(result):
            while piece:
                got = f.readinto(piece)
                check(got, "short paced read")
                piece = piece[got:]
        return result

    def write(self, f, data):
        if not self.rate:
            return write_all(f, data)
        for piece in self.pieces(data):
            write_all(f, piece)


class SlotBuckets:
    def __init__(self, stack, root, n, h, *, io=None):
        self.io = io
        self.count = n-h
        self.width = ((self.count+28*BUCKETS-1)//(28*BUCKETS))*28
        self.files = [stack.enter_context(tempfile.TemporaryFile(dir=root, buffering=0 if io and io.rate else MIB))
                      for _ in range(0, self.count, self.width)]
        self.crcs = [0] * len(self.files)
        self.written = 0

    def stage_slots(self, rows, plain, dest):
        check(len(plain) == len(dest), "cold destination count")
        if not len(dest):
            return
        # At most 128 buckets; one byte keys keep stable sorting cache-local.
        check(len(self.files) <= 256, "bucket index width")
        groups = (dest // self.width).astype(np.uint8)
        order = np.argsort(groups, kind="stable")
        slab = np.empty(len(dest), RECORD)
        slab["slot"] = dest[order] % self.width
        slab["row"] = np.take(rows.view("V144").reshape(-1), plain[order], mode="clip").view(np.uint8).reshape(-1,144)
        offset = 0
        for bucket, size in enumerate(np.bincount(groups)):
            if size:
                data = memoryview(slab[offset:offset+size]).cast("B")
                if self.io:
                    self.io.write(self.files[bucket], data)
                else:
                    check(self.files[bucket].write(data) == len(data), "short bucket write")
                self.crcs[bucket] = zlib.crc32(data, self.crcs[bucket])
                self.written += len(data)
                offset += size

    def _scatter(self, index):
        f = self.files[index]
        count = min(self.width, self.count-index*self.width)
        f.seek(0)
        check(os.fstat(f.fileno()).st_size == count*RECORD.itemsize, "bucket length")
        pages = np.zeros(((count+27)//28, 4096), np.uint8)
        rows = pages[:, :4032].reshape(-1, 28, 144)
        seen = np.zeros(count, np.bool_)
        crc = 0
        for start in range(0, count, 65536):
            nr = min(count-start, 65536)
            batch = (self.io.read if self.io else np.fromfile)(f, RECORD, nr)
            check(len(batch) == nr, "truncated bucket")
            crc = zlib.crc32(batch, crc)
            ids = batch["slot"]
            check(np.all(ids < count), "bucket slot")
            seen[ids] = True
            rows[ids//28, ids%28] = batch["row"]
        check(seen.all(), "bucket duplicate")
        check(crc == self.crcs[index], "corrupt bucket")
        check(not pages[:, 4032:].any(), "page padding")
        if count % 28:
            check(not rows[-1, count%28:].any(), "last page padding")
        f.close()
        return pages

    def finish_serial(self, dst):
        check(self.written == self.count * RECORD.itemsize, "bucket accounting")
        digest = hashlib.sha256()
        for i in range(len(self.files)):
            pages = self._scatter(i)
            digest.update(pages)
            (self.io.write if self.io else write_all)(dst, pages)
            del pages
            os.posix_fadvise(dst.fileno(), 0, dst.tell(), os.POSIX_FADV_DONTNEED)
        return digest.hexdigest()


class Buckets(SlotBuckets):
    def __init__(self, stack, root, layout, n, h, snapshot):
        super().__init__(stack, root, n, h)
        self.snapshot = stack.enter_context(snapshot)
        self.layout, self.n, self.h = layout, n, h
        validate_snapshot(snapshot, layout, n, h)
        self.written = 0

    def stage(self, rows, plain, directory):
        dest = slots(self.snapshot, self.written // RECORD.itemsize, len(plain))
        if directory is not None:
            directory[plain] = dest
        self.stage_slots(rows, plain, dest)

    def finish(self, dst, fail):
        validate_snapshot(self.snapshot,self.layout,self.n,self.h)
        self.snapshot.close()
        check(self.written == self.count * RECORD.itemsize, "bucket accounting")
        digest = hashlib.sha256()
        # One pending scatter at most. Hash the same immutable buffer the writer
        # is consuming; join before submitting the next ordered digest update.
        dropped = 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(self._scatter, 0)
            for index in range(len(self.files)):
                pages = pending.result()
                pending = None
                fail(("scatter", index))
                if index+1 < len(self.files):
                    pending = pool.submit(self._scatter, index+1)
                hashing = pool.submit(digest.update, pages)
                write_all(dst, pages)
                hashing.result()
                del pages
                # Advisory only: the kernel may retain dirty pages until writeback.
                end = dst.tell() - 64*MIB
                if end-dropped >= 64*MIB:
                    os.posix_fadvise(dst.fileno(), dropped, end-dropped, os.POSIX_FADV_DONTNEED)
                    dropped = end
        return digest.hexdigest()
