#!/usr/bin/env python3
"""Build a reordered arm from a verified original or reordered cold file."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import tempfile
import subprocess
import sys
from pathlib import Path

import numpy as np
import cold_layout
import cold_proof
from split import admit


def ionice_idle():
    """Best effort only: the aggregate rate limit never depends on kernel policy."""
    try:
        subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        print("ionice idle unavailable; continuing with the configured I/O rate", file=sys.stderr)
        return False
    return True


def source_record(c, cold, st):
    if cold_proof.sidecar(cold).exists():
        body = cold_proof.receipt(cold, st)
        return body["target_layout_sha256"], body["target_cold_sha256"]
    record = json.loads(cold.with_name("verified.json").read_bytes())
    pin = record.get("layout_sha256")
    c.check(record["cold_layout"] == ("original" if pin is None else "reordered") and
            record["mask_sha256"] == c.MASK_PIN and
            record.get("cold_identity", list(c.identity(st))) == list(c.identity(st)),
            "unverified cold source")
    return pin, record.get("cold_sha256")


def admit_build(c):
    # Serial scatter: one 457 MiB bucket, 128 MiB file buffers, 92 MiB mask,
    # bounded NumPy scratch. split.admit adds 256 MiB WORK separately.
    return admit(896*c.MIB, 5120)


def rewind(f):
    f.flush()
    os.fsync(f.fileno())
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    f.seek(0)


def compose(c, root, source_map, pin, layout, bits, count, perm, io):
    digest = hashlib.sha256()
    def emit(values):
        digest.update(values)
        io.write(perm, values)
    if pin is None:
        c.scan_map(layout, bits, c.N, c.H, emit, io=io)
    else:
        old_layout = dict(kind="reordered", path=str(source_map.resolve(strict=True)), sha256=pin)
        width = (count+15)//16
        with ExitStack() as temps:
            def scratch():
                return temps.enter_context(tempfile.TemporaryFile(dir=root, buffering=0))
            old = scratch()
            original, replay = hashlib.sha256(), hashlib.sha256()
            def save(values):
                original.update(values)
                io.write(old, values)
            old_id = c.scan_map(old_layout, bits, c.N, c.H, save, io=io)
            rewind(old)
            buckets = [scratch() for _ in range(0, count, width)]
            hashes = [hashlib.sha256() for _ in buckets]
            def pair(values):
                keys = io.read(old, "<u4", len(values))
                c.check(len(keys) == len(values), "short source slots")
                replay.update(keys)
                groups = (keys//width).astype(np.uint8)
                for i, f in enumerate(buckets):
                    take = groups == i
                    pairs = np.column_stack((keys[take], values[take]))
                    hashes[i].update(pairs)
                    io.write(f, pairs.reshape(-1))
            c.scan_map(layout, bits, c.N, c.H, pair, io=io)
            c.check(original.digest() == replay.digest() and old.tell() == 4*count, "source slot replay")
            old.close()
            c.check(c.identity(os.stat(source_map)) == old_id, "source map changed")
            for i, f in enumerate(buckets):
                rewind(f)
                part = np.full(min(width, count-i*width), c.HOT, dtype="<u4")
                check_hash = hashlib.sha256()
                c.check(os.fstat(f.fileno()).st_size == len(part)*8, "permutation bucket size")
                for at in range(0, len(part), c.MIB):
                    pairs = io.read(f, "<u4", 2*min(c.MIB, len(part)-at)).reshape(-1,2)
                    check_hash.update(pairs)
                    indices = pairs[:,0] - i*width
                    c.check(np.all(indices < len(part)), "source bucket bounds")
                    part[indices] = pairs[:,1]
                c.check(check_hash.digest() == hashes[i].digest() and np.all(part < count), "invalid permutation bucket")
                emit(part)
                del part
                f.close()
    c.check(perm.tell() == 4*count, "permutation length")
    rewind(perm)
    return digest.digest()

def build(c, target, layout, bits_path, cold, *, runtime, block=262144, source_map=None, io_mib_per_sec=0):
    io = c.ReorderIO(io_mib_per_sec)
    root = target.parent
    n, h = c.N, c.H
    count = n-h
    size = ((count+27)//28)*4096
    receipt = cold_proof.sidecar(target)
    c.check(not os.path.lexists(receipt), "output receipt already exists")
    c.check(0 < block <= 262144 and block % 8 == 0, "block size")
    c.check(layout["kind"] == "reordered", "reordered configuration required")
    c.check(bits_path.stat().st_size == (n+7)//8, "mask size")
    fs = os.statvfs(root)
    c.check(fs.f_bavail*fs.f_frsize >= max(size, c.disk_bytes(count)) + 4*count + (128<<20), "bucket disk headroom")
    with ExitStack() as stack, cold.open("rb") as src:
        before = os.fstat(src.fileno())
        c.check(before.st_size == size, "source cold size")
        pin, expected = source_record(c, cold, before)
        c.check((source_map is None) == (pin is None), "--source-map required only for reordered sources")
        admit_build(c)
        with bits_path.open("rb") as f:
            bits = io.read(f, np.uint8, (n+7)//8)
        perm = stack.enter_context(tempfile.TemporaryFile(dir=root, buffering=0))
        expected_perm = compose(c, root, source_map, pin, layout, bits, count, perm, io)
        del bits
        replay = hashlib.sha256()
        buckets = c.SlotBuckets(stack, root, n, h, io=io)
        source_hash = hashlib.sha256()
        step = max(1, block//28)*28
        for start in range(0, count, step):
            length = min(step, count-start)
            amount = ((length+27)//28)*4096
            batch = io.read(src, np.uint8, amount)
            c.check(len(batch) == amount, "short source cold read")
            source_hash.update(batch)
            rows = batch.reshape(-1,4096)[:,:4032].reshape(-1,144)[:length]
            plain = np.arange(length)
            dest = io.read(perm, "<u4", length)
            c.check(len(dest) == length and np.all(dest < count), "invalid permutation")
            replay.update(dest)
            buckets.stage_slots(rows, plain, dest)
            del batch, rows
        c.check(replay.digest() == expected_perm, "permutation digest")
        perm.close()
        source_sha = source_hash.hexdigest()
        c.check(src.tell() == size and c.identity(before) == c.identity(os.fstat(src.fileno())), "source changed")
        c.check(expected is None or expected == source_sha, "source cold digest mismatch")
        with c.atomic_output(target, size) as dst:
            digest = buckets.finish_serial(dst)
            os.fchmod(dst.fileno(), 0o400)
            st = os.fstat(dst.fileno())
            body = dict(source_cold_sha256=source_sha, source_identity=list(c.identity(before)),
                        source_layout_sha256=pin, target_layout_sha256=layout["sha256"],
                        mask_sha256=c.MASK_PIN, target_cold_sha256=digest, target_bytes=size,
                        target_inode=st.st_ino, target_device=st.st_dev)
        data = (json.dumps(body, sort_keys=True)+chr(10)).encode()
        with c.atomic_output(receipt, len(data), reordered=False) as out:
            io.write(out, data)
            os.fchmod(out.fileno(), 0o400)
    print(f"OK path={target} bytes={size} sha256={digest}", flush=True)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "config", "cold", "target"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--source-map", type=Path)
    parser.add_argument("--io-mib-per-sec", type=float, default=0,
                        help="Aggregate reads + writes in MiB/s, including temporary files (0: unlimited)")
    parser.add_argument("--ionice-idle", action="store_true", help="Request Linux idle I/O priority if supported")
    args = parser.parse_args()
    if args.ionice_idle:
        ionice_idle()
    release = args.release.resolve(strict=True)
    cfg = json.loads(args.config.read_text())
    layout = cfg["cold_layout"]
    cold_layout.validate_config(layout)
    layout["path"] = str((release/layout["path"]).resolve(strict=True))
    build(cold_layout, args.target, layout, release/cfg["mask"], args.cold, runtime=release/cfg["root"],
          source_map=args.source_map, io_mib_per_sec=args.io_mib_per_sec)
