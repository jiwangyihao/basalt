#!/usr/bin/env python3
"""Build a reordered arm from a verified original or reordered cold file."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import cold_layout
import cold_proof
from split import admit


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


def compose(c, source_map, pin, snapshot, bits, count, block):
    # Both sealed snapshots are bijections indexed by the same compact cold row.
    layout = dict(kind="reordered", path=str(source_map.resolve(strict=True)), sha256=pin)
    with c.preflight(layout, bits, c.N, c.H) as old:
        perm = np.empty(count, dtype="<u4")
        for start in range(0, count, block):
            length = min(block, count-start)
            perm[c.slots(old, start, length)] = c.slots(snapshot, start, length)
        c.validate_snapshot(old, layout, c.N, c.H)
    return perm


def build(c, target, layout, bits_path, cold, *, runtime, block=262144, source_map=None):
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
    c.check(fs.f_bavail*fs.f_frsize >= max(size, c.disk_bytes(count)) + (128<<20), "bucket disk headroom")
    with ExitStack() as stack, cold.open("rb") as src:
        before = os.fstat(src.fileno())
        c.check(before.st_size == size, "source cold size")
        pin, expected = source_record(c, cold, before)
        c.check((source_map is None) == (pin is None), "--source-map required only for reordered sources")
        # Two snapshots plus one uint32 permutation during composition.
        snap = c.snapshot_bytes(n,h)
        admit(max(c.EXTRA+snap, 3*snap if pin else 0), 5120)
        bits = bits_path.read_bytes()
        snapshot = stack.enter_context(c.preflight(layout, bits, n, h))
        perm = compose(c, source_map, pin, snapshot, bits, count, block) if pin else None
        buckets = c.Buckets(stack, root, layout, n, h, snapshot)
        source_hash = hashlib.sha256()
        step = max(1, block//28)*28
        for start in range(0, count, step):
            length = min(step, count-start)
            amount = ((length+27)//28)*4096
            batch = np.fromfile(src, np.uint8, amount)
            c.check(len(batch) == amount, "short source cold read")
            source_hash.update(batch)
            rows = batch.reshape(-1,4096)[:,:4032].reshape(-1,144)[:length]
            plain = np.arange(length)
            if perm is None:
                buckets.stage(rows, plain, None)
            else:
                buckets.stage_slots(rows, plain, perm[start:start+length])
            del batch, rows
        del perm
        source_sha = source_hash.hexdigest()
        c.check(src.tell() == size and c.identity(before) == c.identity(os.fstat(src.fileno())), "source changed")
        c.check(expected is None or expected == source_sha, "source cold digest mismatch")
        with c.atomic_output(target, size) as dst:
            digest = buckets.finish(dst, lambda _: None)
            os.fchmod(dst.fileno(), 0o400)
            st = os.fstat(dst.fileno())
            body = dict(source_cold_sha256=source_sha, source_identity=list(c.identity(before)),
                        source_layout_sha256=pin, target_layout_sha256=layout["sha256"],
                        mask_sha256=c.MASK_PIN, target_cold_sha256=digest, target_bytes=size,
                        target_inode=st.st_ino, target_device=st.st_dev)
        data = (json.dumps(body, sort_keys=True)+chr(10)).encode()
        with c.atomic_output(receipt, len(data), reordered=False) as out:
            c.write_all(out, data)
            os.fchmod(out.fileno(), 0o400)
    print(f"OK path={target} bytes={size} sha256={digest}", flush=True)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "config", "cold", "target"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--source-map", type=Path)
    args = parser.parse_args()
    release = args.release.resolve(strict=True)
    cfg = json.loads(args.config.read_text())
    layout = cfg["cold_layout"]
    cold_layout.validate_config(layout)
    layout["path"] = str((release/layout["path"]).resolve(strict=True))
    build(cold_layout, args.target, layout, release/cfg["mask"], args.cold, runtime=release/cfg["root"],
          source_map=args.source_map)
