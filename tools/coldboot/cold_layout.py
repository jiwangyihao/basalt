"""Pinned logical-to-physical cold slots and bounded, page-aligned external scatter."""
import hashlib
import os
import re
from pathlib import Path
import tempfile

import numpy as np
from split import N, H, MIB, check

HOT = 0xffffffff
MASK_PIN = "079d80d0ed97be3d2fe91f510ff2631cafea8d22b3e48d36709a5eecbaef852a"
BUCKETS = 128
EXTRA = 640 * MIB  # 457 MiB scatter, bounded input slabs, allocator and map scratch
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


def preflight(layout, bits, n=N, h=H):
    validate_config(layout)
    check(len(bits) == (n+7)//8 and hashlib.sha256(bits).hexdigest() == MASK_PIN, "Hot50 mask pin")
    if layout["kind"] == "original":
        return
    mask = np.frombuffer(bits, np.uint8)
    seen = np.zeros(n-h, np.bool_)
    digest = hashlib.sha256()
    with open(layout["path"], "rb") as f:
        check(os.fstat(f.fileno()).st_size == n*4, "cold map size")
        for start in range(0, n, MIB):
            count = min(n-start, MIB)
            slots = np.fromfile(f, "<u4", count)
            check(len(slots) == count, "short cold map")
            digest.update(slots)
            hot = slots == HOT
            check(np.array_equal(np.packbits(hot, bitorder="little"), mask[start//8:(start+count+7)//8]),
                  "cold map hot set mismatch")
            values = slots[~hot]
            check(np.all(values < n-h), "cold slot out of range")
            seen[values] = True
    # Exact mask fixes the number of assignments; coverage thus proves injectivity too.
    check(seen.all(), "cold slots not bijective")
    check(digest.hexdigest() == layout["sha256"], "cold map digest")


def disk_bytes(cold_rows):
    # Unlink the consumed bucket before writing its final pages.
    return cold_rows * RECORD.itemsize + BUCKETS * 4096


class Buckets:
    def __init__(self, stack, root, layout, n, h):
        self.count = n-h
        self.width = ((self.count+28*BUCKETS-1)//(28*BUCKETS))*28
        self.files = [stack.enter_context(tempfile.TemporaryFile(dir=root, buffering=MIB))
                      for _ in range(0, self.count, self.width)]
        self.source = stack.enter_context(open(layout["path"], "rb"))
        self.digest = hashlib.sha256()
        self.pin = layout["sha256"]
        self.written = 0

    def stage(self, rows, plain, directory):
        slots = np.fromfile(self.source, "<u4", len(rows))
        check(len(slots) == len(rows), "short cold map")
        self.digest.update(slots)
        dest = slots[plain]
        check(np.count_nonzero(slots == HOT) == len(rows)-len(plain) and np.all(dest < self.count),
              "cold map changed")
        directory[plain] = dest
        if not len(dest):
            return
        groups = dest // self.width
        order = np.argsort(groups, kind="stable")
        slab = np.empty(len(dest), RECORD)
        slab["slot"] = dest[order] % self.width
        slab["row"] = rows[plain[order]]
        offset = 0
        for bucket, size in enumerate(np.bincount(groups)):
            if size:
                data = memoryview(slab[offset:offset+size]).cast("B")
                check(self.files[bucket].write(data) == len(data), "short bucket write")
                self.written += len(data)
                offset += size

    def finish(self, dst, write, fail):
        check(not self.source.read(1) and self.digest.hexdigest() == self.pin, "cold map changed after preflight")
        self.source.close()
        check(self.written == self.count * RECORD.itemsize, "bucket accounting")
        for index, f in enumerate(self.files):
            count = min(self.width, self.count-index*self.width)
            f.seek(0)
            check(os.fstat(f.fileno()).st_size == count*RECORD.itemsize, "bucket length")
            pages = np.zeros(((count+27)//28, 4096), np.uint8)
            seen = np.zeros(count, np.bool_)
            for start in range(0, count, 65536):
                nr = min(count-start, 65536)
                batch = np.fromfile(f, RECORD, nr)
                check(len(batch) == nr, "truncated bucket")
                ids = batch["slot"]
                check(np.all(ids < count), "bucket slot")
                seen[ids] = True
                pages[:, :4032].reshape(-1, 28, 144)[ids//28, ids%28] = batch["row"]
            check(seen.all(), "bucket duplicate")
            f.close()
            fail(("scatter", index))
            write(pages)
            del pages
            dst.flush()
            os.fdatasync(dst.fileno())
            os.posix_fadvise(dst.fileno(), 0, dst.tell(), os.POSIX_FADV_DONTNEED)
