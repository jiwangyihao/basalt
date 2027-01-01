"""Read-only CR11 snapshot and local, versioned pack-2-1 publication."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import urllib.parse
import uuid

import numpy as np
import daily_reorder as daily
from split import check

BJT = dt.timezone(dt.timedelta(hours=8))


def freeze(lines, out, stream_masks, mask_pin):
    # The wire format does not carry a mask. Do not silently filter late streams.
    streams = {}
    digest = hashlib.sha256()
    for line in lines:
        key, *fields, payload = line.rstrip().split(b"|")
        key = key.decode("ascii")
        check(stream_masks.get(key) == mask_pin, "untrusted CR11 stream generation")
        index = streams.setdefault(key, len(streams)+1)
        record = struct.pack("<4I", index, *map(int, fields)) + bytes.fromhex(payload.decode("ascii"))
        out.write(record)
        digest.update(record)
    return digest.hexdigest(), list(streams)


def export(path, start, cutoff, stream_masks, mask_pin):
    uri = urllib.parse.urlsplit(os.environ["DATABASE_URL"])
    check(uri.scheme in ("postgres", "postgresql"), "expected PostgreSQL")
    env = {"PGOPTIONS": "-c default_transaction_read_only=on -c statement_timeout=90000 -c lock_timeout=1000",
           "PGCONNECT_TIMEOUT": "5", "PGDATABASE": urllib.parse.unquote(uri.path[1:])}
    for key, value in (("host", uri.hostname), ("port", uri.port), ("user", uri.username), ("password", uri.password)):
        if value is not None:
            env["PG"+key.upper()] = urllib.parse.unquote(str(value))
    for key, value in urllib.parse.parse_qsl(uri.query):
        check(key in ("host", "port", "sslmode", "sslrootcert"), "unsupported connection option")
        env["PG"+key.upper()] = value
    sql = f"""SET default_transaction_read_only = on;
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SELECT current_setting('transaction_read_only');
SELECT encode(sha256(convert_to(stream_id::text,'UTF8')),'hex'), frames, positions, cold_rows, encode(payload,'hex')
FROM engram_cooccur_batches
WHERE received_at >= '{start.isoformat()}' AND received_at < '{cutoff.isoformat()}'
ORDER BY received_at, stream_id, batch_seq;
ROLLBACK;"""
    with path.open("xb") as out, subprocess.Popen(
            ["psql", "-XqAtw", "-v", "ON_ERROR_STOP=1", "-v", "FETCH_COUNT=16", "-f", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env) as p:
        p.stdin.write(sql.encode())
        p.stdin.close()
        check(p.stdout.readline().strip() == b"on", "read-only transaction not confirmed")
        result = freeze(p.stdout, out, stream_masks, mask_pin)
        check(p.wait() == 0, "read-only export failed")
    return result


def metrics(mapping, windows, perm=None, production=False):
    result = np.zeros((4, 3), np.int64)
    for i, ids in enumerate(windows):
        slots = mapping[ids]
        check(np.all(slots < daily.cl.N-daily.cl.H), "invalid evaluation rows")
        if perm is not None:
            slots = perm[slots]
        pages = np.unique(slots // 28).astype(np.int64)
        cuts = np.flatnonzero(np.diff(pages) > 33) + 1
        starts, ends = np.r_[0, cuts], np.r_[cuts, len(pages)]
        spans = pages[ends-1] - pages[starts] + 1
        reads, total = len(starts), spans.sum()
        for a, b in zip(starts[spans > 256], ends[spans > 256]):
            while pages[b-1]-pages[a] >= 256:
                c = np.searchsorted(pages, pages[a]+256)
                total -= pages[c]-pages[c-1]-1
                reads += 1
                a = c
        result[0 if production else i//4] += (len(pages), reads, total*4096)
    return result[0] if production else result


def evaluate(cfg, old, production):
    raw = Path(cfg["evaluation"]).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == cfg["evaluation_sha256"], "evaluation digest")
    x = np.frombuffer(raw, "<u4")
    cuts = np.flatnonzero(x == daily.cl.HOT)
    check(len(cuts) == 16 and cuts[0] == 0, "evaluation windows")
    windows = [x[a+1:b] & 0x7fffffff for a, b in zip(cuts, [*cuts[1:], len(x)])]
    check(production, "empty production holdout")
    base = metrics(np.memmap(cfg["baseline"], "<u4", "r"), windows)
    before = metrics(old, production, production=True)
    check(np.all(base > 0) and before[2] > 0, "empty baseline")

    def assess(slots, threshold):
        trial = metrics(old, windows, slots)
        after = metrics(old, production, slots, production=True)
        report = dict(min_freq=threshold, baseline=base.tolist(), trial=trial.tolist(),
                      domains=["Python", "zhPDF", "Torch", "NumPy"],
                      metrics=["pages", "reads", "bytes"], production_base=before.tolist(),
                      production_trial=after.tolist(), production_windows=len(production),
                      passed=bool(np.all(trial*100 <= base*102)))
        print(json.dumps(report), flush=True)
        return report
    return assess


def resolve(root, version="latest"):
    folder = (root/version if version == "latest" else root/"layouts"/version).resolve(strict=True)
    check(folder.parent == (root/"layouts").resolve(), "invalid layout target")
    manifest = json.loads((folder/"manifest.json").read_bytes(), object_pairs_hook=daily.unique)
    check(manifest["map_version"] == folder.name, "version mismatch")
    layout = dict(kind="reordered", path=str(folder/"map.bin"), sha256=manifest["map_sha256"])
    daily.cl.validate_config(layout)
    pin = manifest["mask_sha256"]
    check(manifest["identity_spec"]["mask"] == pin and Path(manifest["mask"]).is_absolute() and
          re.fullmatch("[0-9a-f]{64}",pin), "manifest mask mismatch")
    return dict(mask=manifest["mask"], mask_sha256=pin, cold_layout=layout), manifest


def promote(root, folder):
    tmp = root/(".latest-" + uuid.uuid4().hex)
    tmp.symlink_to(folder.relative_to(root))
    os.replace(tmp, root/"latest")
    daily.syncdir(root)


def prune(root, keep):
    check(keep >= 2, "retain at least two versions")
    layouts = root/"layouts"
    versions = sorted((p for p in layouts.iterdir() if p.is_dir() and not p.is_symlink()
                       and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}",p.name)), reverse=True)
    for p in versions[keep:]:
        if p == (root/"latest").resolve() or set(x.name for x in p.iterdir()) != {"manifest.json", "map.bin"}:
            continue
        _, m = resolve(root,p.name)
        if m.get("algorithm") != "pack-2-1":
            continue
        p.chmod(0o700)
        for name in ("manifest.json", "map.bin"):
            (p/name).unlink()
        p.rmdir()


def run(cfg, root, trial=False):
    layouts = root/"layouts"
    layouts.mkdir(parents=True, exist_ok=True, mode=0o700)
    now = dt.datetime.now(BJT)
    cutoff = now if trial else now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = dt.datetime.fromisoformat(cfg["initial_bjt"])
    previous, pin, version = cfg["baseline"], cfg["baseline_sha256"], cfg["baseline_version"]
    mask_pin = cfg["mask_sha256"]
    check(start.utcoffset() == dt.timedelta(hours=8) and start.time() == dt.time(), "generation midnight")
    check(cfg["identity_spec"]["mask"] == mask_pin and re.fullmatch("[0-9a-f]{64}", mask_pin)
          and cfg["stream_masks"] and all(re.fullmatch("[0-9a-f]{64}", key) and value == mask_pin
                                          for key,value in cfg["stream_masks"].items()), "generation binding")
    if not trial and os.path.lexists(root/"latest"):
        prior, m = resolve(root)
        check(m["identity_spec"] == cfg["identity_spec"] and m["purpose"] == "candidate" and
              m["baseline_sha256"] == cfg["baseline_sha256"] and m["evaluation_sha256"] == cfg["evaluation_sha256"],
              "latest belongs to another generation")
        prior = prior["cold_layout"]
        last = dt.datetime.fromisoformat(m["data_cutoff_bjt"])
        check(last >= start, "latest before generation")
        start = last
        previous, pin, version = prior["path"], prior["sha256"], m["map_version"]
    if cutoff <= start:
        return {"status":"up-to-date"}
    name = cutoff.strftime("%Y-%m-%d-%H%M%S") if trial else cutoff.date().isoformat()
    with tempfile.TemporaryDirectory(dir=root) as work:
        stage = Path(work)
        raw = stage/"snapshot"
        digest, streams = export(raw, start, cutoff, cfg["stream_masks"], mask_pin)
        if not raw.stat().st_size:
            return {"status":"empty"}
        job = dict(snapshot=str(raw), mask=cfg["mask"], mask_sha256=mask_pin, streams=streams,
                   evaluation_sha256=cfg["evaluation_sha256"], baseline_sha256=cfg["baseline_sha256"],
                   previous=previous, previous_sha256=pin,
                   previous_version=version, map_version=name, data_cutoff_bjt=cutoff.isoformat(),
                   start_bjt=start.isoformat(), purpose="format-test" if trial else "candidate",
                   run_id=str(uuid.uuid5(uuid.NAMESPACE_OID,pin+digest)), daily_sha256=digest,
                   identity_spec=cfg["identity_spec"], base_version=cfg["baseline_version"])
        job["min_freq_ladder"] = cfg.get("min_freq_ladder", [2, 3, 5])
        config = stage/"config.json"
        config.write_text(json.dumps(job))
        folder = stage/name
        if previous != cfg["baseline"]:
            with open(cfg["baseline"],"rb") as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==cfg["baseline_sha256"],"baseline pin")
        m = daily.build(config, stage, evaluator=lambda old, windows: evaluate(cfg, old, windows))
        report = m["evaluation"]
        check(report["passed"] and report["production_trial"][2] < report["production_base"][2],
              "domain budget exceeded or no production gain")
        dest = layouts/name
        if dest.exists():
            check((dest/"manifest.json").read_bytes()==(folder/"manifest.json").read_bytes(), "version collision")
            layout, _ = resolve(root,name)
            with daily.cl.preflight(layout["cold_layout"],Path(cfg["mask"]).read_bytes(),mask_sha256=mask_pin): pass
        else:
            folder.rename(dest)
            daily.syncdir(layouts)
        promote(root,dest)
        prune(root,cfg.get("keep",7))
        return dict(status="drill" if trial else "published", budget_passed=report["passed"],min_freq=m["min_freq"],version=name,sha256=m["map_sha256"],
                    frames=m["delta_frames"],batches=m["delta_batches"],read_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--trial",action="store_true")
    parser.add_argument("--resolve",nargs="?",const="latest")
    args = parser.parse_args()
    os.umask(0o077)
    cfg = json.loads(args.config.read_bytes(),object_pairs_hook=daily.unique)
    root = Path(cfg["root"]).resolve()
    if args.trial: root = root/"drill"
    if args.resolve:
        print(json.dumps(resolve(root,args.resolve)[0]))
    else:
        started = time.monotonic()
        root.mkdir(parents=True,exist_ok=True,mode=0o700)
        with (root/"lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result = run(cfg,root,args.trial)
            print(json.dumps(dict(result,seconds=round(time.monotonic()-started,3))))
