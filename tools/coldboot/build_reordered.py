#!/usr/bin/env python3
"""Build a separate ABBA arm from an immutable original cold table."""
import argparse
import hashlib
import cold_proof
from contextlib import ExitStack
import json
import os
from pathlib import Path
import numpy as np
import cold_layout
from split import admit


def build(c, target, layout, bits_path, cold, *, runtime, block=262144):
    root = target.parent
    secret = cold_proof.key(runtime)
    source_hash = hashlib.sha256()
    n, h = c.N, c.H
    count = n-h
    size = ((count+27)//28)*4096
    c.check(block > 0 and block % 8 == 0, "mask alignment")
    c.check(layout["kind"] == "reordered", "reordered configuration required")
    c.check(bits_path.stat().st_size == (n+7)//8, "mask size")
    fs = os.statvfs(root)
    c.check(fs.f_bavail*fs.f_frsize >= max(size, c.disk_bytes(count)) + (128<<20), "bucket disk headroom")
    admit(c.EXTRA+c.snapshot_bytes(n,h), 4096)
    bits = bits_path.read_bytes()
    mask = np.frombuffer(bits, np.uint8)
    with ExitStack() as stack, c.preflight(layout,bits,n,h) as snapshot, cold.open("rb") as src, c.atomic_output(target, size) as dst:
        before = os.fstat(src.fileno())
        c.check(before.st_size == size, "original cold size")
        record = json.loads(cold.with_name("verified.json").read_bytes())
        c.check(record["cold_layout"] == "original" and record["layout_sha256"] is None and
                record["mask_sha256"] == c.MASK_PIN and record["cold_identity"] == list(c.identity(before)),
                "unverified original cold source")
        buckets = c.Buckets(stack, root, layout, n, h, snapshot)
        # A single sequential source pass, even when a logical block splits a page.
        tail = np.empty((0,144), np.uint8)
        for start in range(0, n, block):
            length = min(block, n-start)
            hot = np.unpackbits(mask[start//8:(start+length+7)//8], bitorder="little", count=length)
            plain = np.flatnonzero(hot == 0)
            rows = np.empty((length, 144), np.uint8)
            used = min(len(tail), len(plain))
            rows[plain[:used]] = tail[:used]
            tail = tail[used:]
            need = len(plain)-used
            if need:
                pages = (need+27)//28
                batch = np.fromfile(src, np.uint8, pages*4096)
                c.check(len(batch) == pages*4096, "short original cold read")
                source_hash.update(batch)
                data = batch.reshape(-1,4096)[:,:4032].reshape(-1,144)
                rows[plain[used:]] = data[:need]
                tail = data[need:].copy()
                del batch, data
            buckets.stage(rows, plain, None)
        after = os.fstat(src.fileno())
        c.check(src.tell() == size and (before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                (after.st_size, after.st_mtime_ns, after.st_ctime_ns), "source changed")
        del rows
        digest = buckets.finish(dst, lambda _: None)
        cold_proof.attach(dst.fileno(),secret,before,source_hash.hexdigest(),layout,digest)
    print(f"OK path={target} bytes={size} sha256={digest}", flush=True)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "config", "cold", "target"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    release = args.release.resolve(strict=True)
    cfg = json.loads(args.config.read_text())
    layout = cfg["cold_layout"]
    cold_layout.validate_config(layout)
    layout["path"] = str((release/layout["path"]).resolve(strict=True))
    build(cold_layout, args.target, layout, release/cfg["mask"], args.cold,runtime=release/cfg["root"])
