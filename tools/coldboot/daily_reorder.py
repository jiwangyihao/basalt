"""Offline CR11 candidate builder. No database access or configuration activation."""
import argparse
import ctypes
import datetime as dt
from decimal import Decimal, localcontext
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
    check(cfg["identity_spec"]["mask"] == cl.MASK_PIN and cfg["identity_spec"]["schema"] == "CR11" and
          cfg["identity_spec"]["model"] and cfg["identity_spec"]["hashParams"], "stream identity")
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


def mix(db, old, weights):
    alpha = Decimal(str(weights["alpha"]))
    half = Decimal(str(weights["half_life_days"]))
    k = weights["K"]
    check(0 < alpha < 1 and half.is_finite() and half > 0 and type(k) is int and 1 <= k <= 128, "weights")
    db.executescript("""CREATE TABLE seeds(id INTEGER PRIMARY KEY,score REAL,slot INTEGER);
        CREATE TABLE edges(a INTEGER,b INTEGER,score REAL,slot INTEGER);""")
    with localcontext() as ctx:
        ctx.prec = 40
        factors = {-1: Decimal(1)}
        totals = {}
        for day, edge, n in db.execute("SELECT day,b>=0,sum(n) FROM freq GROUP BY day,b>=0 ORDER BY day"):
            if day > 0:
                factors[day] = Decimal(2) ** (-Decimal(day)/half)
            key = (day > 0, edge)
            totals[key] = totals.get(key, Decimal(0)) + n*factors[day]
        check(all(totals.get((False,e)) for e in (0,1)), "missing public statistics")
        check(totals.get((True,0)), "empty online frequencies")
        def flush(a,b,score):
            if b < 0:
                db.execute("INSERT INTO seeds VALUES(?,?,?)", (a,float(score),int(old[a])))
            else:
                db.executemany("INSERT INTO edges VALUES(?,?,?,?)",
                               [(x,y,float(score),int(old[y])) for x,y in ((a,b),(b,a))])
        last = None
        for a,b,day,n in db.execute("SELECT a,b,day,n FROM freq ORDER BY a,b,day"):
            if last != (a,b):
                if last is not None: flush(*last, score)
                last = (a,b)
                score = Decimal(0)
            online = day>0
            edge = b>=0
            fraction = alpha if online else 1-alpha if (True,edge) in totals else Decimal(1)
            score += fraction*n*factors[day]/totals[online,edge]
        if last is not None: flush(*last, score)
    check(not db.execute("SELECT 1 FROM edges LEFT JOIN seeds ON a=id WHERE id IS NULL LIMIT 1").fetchone(), "edge without row")
    db.executescript("""CREATE INDEX neighbors ON edges(a,score DESC,slot,b);
        CREATE INDEX ranking ON seeds(score DESC,slot,id);""")
    return k


def order(db, old, k):
    placed = np.zeros(len(old), np.bool_)
    seeds = (x for x, in db.execute("SELECT id FROM seeds ORDER BY score DESC,slot,id") if not placed[x])
    scores = {}
    for slot in range(len(old)):
        if slot % 28 == 0: scores.clear()
        x = min(scores,key=lambda i:(-scores[i],int(old[i]),i)) if scores else next(seeds,None)
        if x is None: return
        placed[x] = True
        yield x
        scores.pop(x,None)
        for y,v in db.execute("SELECT b,score FROM edges WHERE a=? ORDER BY score DESC,slot,b LIMIT ?", (x,k)):
            if not placed[y]: scores[y] = scores.get(y,0.0)+v


def generate(db, old, k, count, target):
    # Unscored slots retain their relative order. Mark them in old-slot space.
    used = np.zeros(count, np.bool_)
    out = np.full(len(old),cl.HOT,dtype="<u4")
    for i,x in enumerate(order(db,old,k)):
        used[old[x]] = True
        out[x] = i
    rank = np.empty(count,dtype="<u4")
    base = int(used.sum())
    for i in range(0,count,1<<20):
        keep = ~used[i:i+(1<<20)]
        rank[i:i+len(keep)] = base + np.cumsum(keep,dtype=np.uint32) - 1
        base += int(keep.sum())
    check(base==count,"slot accounting")
    digest = hashlib.sha256()
    with target.open("xb") as f:
        for i in range(0,len(old),1<<20):
            src = old[i:i+(1<<20)]
            block = out[i:i+len(src)]
            fill = (src!=cl.HOT) & (block==cl.HOT)
            block[fill] = rank[src[fill]]
            digest.update(block)
            cl.write_all(f,block)
        f.flush()
        os.fsync(f.fileno())
    return digest.hexdigest()


def syncdir(path):
    fd = os.open(path,os.O_DIRECTORY | os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def build(config, output, n=cl.N, h=cl.H):
    cfg = json.loads(config.read_bytes(),object_pairs_hook=unique)
    root = config.parent
    version = cfg["map_version"]
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,95}",version) and version != cfg["previous_version"],"invalid version")
    check(cfg["purpose"] in ("format-test","candidate") and cfg["base_version"] and cfg["previous_version"],"missing provenance")
    dest = output/version
    check(not os.path.lexists(dest),"immutable version exists")
    bits = (root/cfg["mask"]).read_bytes()
    previous = (root/cfg["previous"]).resolve(strict=True)
    layout = dict(kind="reordered", path=str(previous), sha256=cfg["previous_sha256"])
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        stage = work/"version"
        stage.mkdir()
        with cl.preflight(layout,bits,n,h) as snap:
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
        db = sqlite3.connect(work/"freq.sqlite")
        try:
            batches,frames = load(db,root,cfg,old)
            k = mix(db,old,cfg["weights"])
            target = stage/"map.bin"
            pin = generate(db,old,k,n-h,target)
        finally: db.close()
        del old
        with cl.preflight(dict(kind="reordered",path=str(target.resolve()),sha256=pin),bits,n,h): pass
        manifest = {key:cfg[key] for key in ("data_cutoff_bjt","map_version","run_id","base_version","weights",
            "previous_version","previous_sha256","identity_spec","public_sha256","daily_sha256","purpose")}
        manifest.update(delta_batches=batches,delta_frames=frames,stream_schema="CR11",mask_sha256=cl.MASK_PIN,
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
