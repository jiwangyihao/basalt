"""Offline CR11 candidate builder. No database access or configuration activation."""
import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import uuid

import numpy as np
import cold_layout as cl
from split import check


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), "duplicate JSON key")
    return obj


def frozen(path, pin):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line, object_pairs_hook=unique)
    check(digest.hexdigest() == pin, "statistics digest")


def valid_row(text, old):
    x = int(text)
    check(str(x) == text and 0 <= x < len(old) and old[x] != cl.HOT, "invalid or hot row")
    return x


def add(db, shard, day, old):
    def records():
        for field in ("row_freq", "edge_freq"):
            for key, count in shard[field].items():
                check(type(count) is int and 0 < count < 2**63, "invalid frequency")
                if field == "row_freq":
                    a, b = valid_row(key, old), -1
                else:
                    a, b = (valid_row(x, old) for x in key.split(":"))
                    check(a < b, "unordered edge")
                yield a, b, day, count
    db.executemany("INSERT INTO freq VALUES(?,?,?,?) ON CONFLICT(a,b,day) DO UPDATE SET n=n+excluded.n", records())


def load(db, root, cfg, old):
    db.executescript("""PRAGMA temp_store=FILE; PRAGMA cache_size=-65536;
        CREATE TABLE freq(a INTEGER,b INTEGER,day INTEGER,n INTEGER CHECK(typeof(n)='integer'),
                          PRIMARY KEY(a,b,day)) WITHOUT ROWID;
        CREATE TABLE keys(stream TEXT,seq INTEGER,PRIMARY KEY(stream,seq)) WITHOUT ROWID;""")
    cutoff = dt.datetime.fromisoformat(cfg["data_cutoff_bjt"])
    check(cutoff.utcoffset() == dt.timedelta(hours=8) and cutoff.time() == dt.time(), "BJT midnight")

    for item in frozen(root/cfg["public"], cfg["public_sha256"]):
        check(item["base_version"] == cfg["base_version"] and item["identity_spec"] == cfg["identity_spec"], "public identity")
        add(db, item, -1, old)
    batches = frames = 0
    run = str(uuid.UUID(cfg["run_id"]))
    for item in frozen(root/cfg["daily"], cfg["daily_sha256"]):
        check(item["identity_spec"] == cfg["identity_spec"], "daily identity")
        age = (cutoff.date()-dt.date.fromisoformat(item["day_bjt"])).days
        check(age > 0, "future shard")
        seq = int(item["batch_seq"])
        check(0 <= seq < 2**53, "invalid batch")
        db.execute("INSERT INTO keys VALUES(?,?)", (str(uuid.UUID(item["stream_id"])), seq))
        if str(uuid.UUID(item["run_id"])) == run:
            check(type(item["frames"]) is int and 1 <= item["frames"] <= 1024, "frame count")
            frames += item["frames"]
            batches += 1
        add(db, item, age, old)
    check(batches and frames, "zero increment")
    return batches, frames


def holdout(path):
    """Index the last fifth of ordered batches, without storing row IDs on disk."""
    import struct
    offsets = []
    held = set()
    windows = []
    last = None
    size = path.stat().st_size
    with path.open("rb") as f:
        while f.tell() < size:
            offsets.append(f.tell())
            _, nf, _, words = struct.unpack("<4I", f.read(16))
            length = 28*nf + 4*words
            check(0 < nf <= 1024 and length <= 1 << 20, "batch bounds")
            f.seek(length, 1)
        split = len(offsets)*4//5
        check(0 < split < len(offsets), "not enough batches for holdout")
        for offset in offsets[split:]:
            f.seek(offset)
            stream, nf, _, _ = struct.unpack("<4I", f.read(16))
            for _ in range(nf):
                _, _, _, domain, pos, n, w = struct.unpack("<7I", f.read(28))
                check(0 < n <= 256 and w <= n*48, "holdout bounds")
                payload = f.read(4*w)
                held.add(hashlib.sha256(payload).digest())
                if last != (stream, domain, pos) or length+n > 65536:
                    windows.append([])
                    length = 0
                windows[-1].append(payload)
                length += n
                last = stream, domain, pos+n
    ids = [np.unique(np.frombuffer(b"".join(parts), "<u4") & 0x7fffffff) for parts in windows]
    return split, held, [v for v in ids if len(v)]


def select(freq, ladder, assess):
    check(isinstance(ladder, list) and ladder and all(type(x) is int and x >= 2 for x in ladder)
          and ladder == sorted(set(ladder)), "invalid min_freq ladder")
    for threshold in ladder:
        slots = permutation(freq, threshold)
        report = assess(slots, threshold) if assess else None
        if report is None and assess is None:
            return threshold, slots, report
        if report["passed"] and report["production_trial"][2] < report["production_base"][2]:
            return threshold, slots, report
        del slots
    raise ValueError("domain budget exceeded or no production gain")


def ingest(path, cfg, old, freq, split=None, held=None):
    """Read ordered, integer-only CR11 batches. Never materialize an edge graph."""
    import struct
    digest = hashlib.sha256()
    batches = frames = 0
    used = {}
    with path.open("rb") as f:
        while header := f.read(16):
            check(len(header) == 16, "short batch")
            stream, nf, positions, words = struct.unpack("<4I", header)
            size = 28*nf + 4*words
            check(0 < nf <= 1024 and size <= 1 << 20, "batch bounds")
            data = f.read(size)
            check(len(data) == size, "short payload")
            digest.update(header)
            digest.update(data)
            at = total = 0
            for _ in range(nf):
                check(at+28 <= size, "short frame")
                magic, session, _, domain, pos, n, w = struct.unpack_from("<7I", data, at)
                at += 28
                check(magic == 0x43523131 and domain <= 1 and 0 < n <= 256 and
                      pos+n <= 1048576 and w <= n*48 and at+4*w <= size, "invalid CR11")
                total += n
                key = stream, session
                before = used.get(key, 0)
                used[key] = min(4096, before+n)
                v = np.frombuffer(data, "<u4", w, at)
                at += w*4
                if not w:
                    continue
                starts = np.flatnonzero(v >> 31)
                check(0 < len(starts) <= 6*n and starts[0] == 0 and
                      np.diff(np.append(starts, w)).max() <= 8, "invalid group")
                rows = v & 0x7fffffff
                check(rows.max() < len(old), "row bounds")
                slots = old[rows]
                check(not np.any(slots == cl.HOT), "hot row")
                if split is not None and (batches >= split or hashlib.sha256(v).digest() in held):
                    continue
                if before+n <= 4096:
                    # Pack group index above the slot to count each co-visit once.
                    codes = (np.cumsum(v >> 31, dtype=np.uint64) << 32) | slots
                    np.add.at(freq, np.unique(codes).astype(np.uint32), 1)
            check(at == size and total == positions, "batch counts")
            batches += 1
            frames += nf
    check(batches > 0, "zero increment")
    check(digest.hexdigest() == cfg["daily_sha256"], "snapshot digest")
    return batches, frames


def permutation(freq, min_freq=2):
    """Map old cold slots to new slots. Only selected full pages may split."""
    check(freq.ndim == 1 and freq.dtype.kind == "u", "invalid frequencies")
    end = len(freq) // 28 * 28
    chosen = (freq[:end].reshape(-1, 28).max(axis=1) >= min_freq)
    result = np.arange(len(freq), dtype="<u4")
    hot = np.flatnonzero(freq[:end] >= min_freq).astype(np.uint32)
    check(len(hot) > 0, "no eligible rows")
    # Stable descending counts; the input already has ascending previous slots.
    hot = hot[np.argsort(~freq[hot], kind="stable")]
    result[hot] = np.arange(len(hot), dtype=np.uint32)
    fill = len(hot)
    frozen = int(chosen.sum()) * 28
    for first in range(0, len(chosen), 65536):
        take = np.repeat(chosen[first:first+65536], 28)
        start = first * 28
        block = result[start:start+len(take)]
        rest = take & (freq[start:start+len(take)] < min_freq)
        count = int(rest.sum())
        block[rest] = np.arange(fill, fill+count, dtype=np.uint32)
        fill += count
        count = len(take) - int(take.sum())
        block[~take] = np.arange(frozen, frozen+count, dtype=np.uint32)
        frozen += count
    check(fill == int(chosen.sum())*28 and frozen == end, "slot accounting")
    return result


def generate(old, slots, target):
    digest = hashlib.sha256()
    with target.open("xb") as f:
        for i in range(0, len(old), 1 << 20):
            part = old[i:i+(1 << 20)].copy()
            cold = part != cl.HOT
            part[cold] = slots[part[cold]]
            digest.update(part)
            cl.write_all(f, part)
        f.flush()
        os.fsync(f.fileno())
    return digest.hexdigest()


def syncdir(path):
    fd = os.open(path,os.O_DIRECTORY | os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def build(config, output, n=cl.N, h=cl.H, evaluator=None):
    cfg = json.loads(config.read_bytes(),object_pairs_hook=unique)
    root = config.parent
    version = cfg["map_version"]
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,95}",version) and version != cfg["previous_version"],"invalid version")
    check(cfg["purpose"] in ("format-test","candidate") and cfg["base_version"] and cfg["previous_version"],"missing provenance")
    dest = output/version
    check(not os.path.lexists(dest),"immutable version exists")
    mask = (root/cfg["mask"]).resolve(strict=True)
    mask_pin = cfg["mask_sha256"]
    identity = cfg["identity_spec"]
    check(re.fullmatch("[0-9a-f]{64}", mask_pin) and identity["mask"] == mask_pin and
          identity["schema"] == "CR11" and identity["model"] and identity["hashParams"], "stream identity")
    bits = mask.read_bytes()
    previous = (root/cfg["previous"]).resolve(strict=True)
    layout = dict(kind="reordered", path=str(previous), sha256=cfg["previous_sha256"])
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        stage = work/"version"
        stage.mkdir()
        with cl.preflight(layout,bits,n,h,mask_sha256=mask_pin) as snap:
            # Reconstruct the old order only from the verified, sealed snapshot.
            old = np.full(n,cl.HOT,dtype="<u4")
            offset = 0
            for start in range(0,n,1<<20):
                part = old[start:start+(1<<20)]
                hot = np.unpackbits(np.frombuffer(bits,np.uint8,count=(len(part)+7)//8,offset=start//8),bitorder="little",count=len(part))
                nr = len(part)-int(hot.sum())
                part[hot==0] = cl.slots(snap,offset,nr)
                offset += nr
            check(offset==n-h,"old layout length")
        target = stage/"map.bin"
        freq = np.zeros(n-h, dtype=np.uint64)
        assess = None
        if "snapshot" in cfg:
            check(evaluator is not None, "missing budget evaluator")
            raw = root/cfg["snapshot"]
            split, held, windows = holdout(raw)
            batches, frames = ingest(raw, cfg, old, freq, split, held)
            assess = evaluator(old, windows)
        else:
            db = sqlite3.connect(work/"freq.sqlite")
            try:
                batches, frames = load(db, root, cfg, old)
                check(db.execute("SELECT 1 FROM freq WHERE day=-1 LIMIT 1").fetchone(), "missing public statistics")
                for row, count in db.execute("SELECT a,sum(n) FROM freq WHERE day>0 AND b=-1 GROUP BY a"):
                    freq[old[row]] = count
            finally:
                db.close()
        ladder = cfg.get("min_freq_ladder", [2, 3, 5]) if assess else [2]
        threshold, slots, report = select(freq, ladder, assess)
        del freq, assess
        pin = generate(old, slots, target)
        del slots
        del old
        with cl.preflight(dict(kind="reordered",path=str(target.resolve()),sha256=pin),bits,n,h,mask_sha256=mask_pin): pass
        manifest = {key:cfg[key] for key in ("data_cutoff_bjt","map_version","run_id","base_version",
            "previous_version","previous_sha256","identity_spec","daily_sha256","purpose")}
        if "snapshot" in cfg:
            manifest.update(start_bjt=cfg["start_bjt"], min_row_freq=threshold, min_hot_per_page=1,
                            min_freq=threshold, min_freq_ladder=ladder, evaluation=report,
                            training_batches=split, holdout_batches=batches-split,
                            streams=cfg["streams"], evaluation_sha256=cfg["evaluation_sha256"],
                            baseline_sha256=cfg["baseline_sha256"])
        else:
            manifest.update(weights=cfg["weights"], public_sha256=cfg["public_sha256"])
        manifest.update(algorithm="pack-2-1", delta_batches=batches,delta_frames=frames,stream_schema="CR11",mask=str(mask), mask_sha256=mask_pin,
                        code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),map_sha256=pin,
                        map_bytes=target.stat().st_size,n=n,hot=h,cold=n-h)
        with (stage/"manifest.json").open("x") as f:
            json.dump(manifest,f,sort_keys=True,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        for p in stage.iterdir(): p.chmod(0o444)
        syncdir(stage)
        # Linux RENAME_NOREPLACE also protects a concurrent empty destination.
        rename = ctypes.CDLL(None,use_errno=True).renameat2
        if rename(-100,os.fsencode(stage),-100,os.fsencode(dest),1):
            raise OSError(ctypes.get_errno(),"version publish failed")
        dest.chmod(0o555)
        syncdir(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.config,args.output),sort_keys=True))
