"""Manual next-start configuration promotion. Never contact a running engine."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import uuid

import cold_layout as cl
import daily_reorder as daily
from split import check


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+chr(10)).encode()


def verified(layout, release, bits):
    cl.validate_config(layout)
    check(layout["kind"] == "reordered", "expected versioned layout")
    path = (release/layout["path"]).resolve(strict=True)
    with cl.preflight(dict(layout,path=str(path)),bits,cl.N,cl.H):
        pass
    return path


def candidate(folder, approval, previous, public):
    path = folder/"manifest.json"
    for p in (folder,path,folder/"map.bin"):
        check(not p.is_symlink() and not p.stat().st_mode & 0o222, "mutable candidate")
    raw = path.read_bytes()
    check(sha(raw)==approval,"manifest approval mismatch")
    m = json.loads(raw,object_pairs_hook=daily.unique)
    check(m["purpose"]=="candidate", "not a production candidate")
    check(m["map_version"]==folder.name and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,95}",folder.name)
          and folder.name!=previous and m["previous_version"]==previous, "version mismatch")
    for field in ("code_sha","public_sha256","daily_sha256","map_sha256","previous_sha256"):
        check(re.fullmatch("[0-9a-f]{64}",m[field]) and m[field]!=sha(b""), "invalid digest")
    check(m["code_sha"]==sha(Path(daily.__file__).read_bytes()),"generator mismatch")
    check(m["mask_sha256"]==cl.MASK_PIN and m["stream_schema"]=="CR11", "mask/schema")
    check((m["n"],m["hot"],m["cold"],m["map_bytes"])==(cl.N,cl.H,cl.N-cl.H,4*cl.N),"geometry")
    check(isinstance(m["base_version"],str) and m["base_version"].strip(),"missing public version")
    check(all(type(m[k]) is int for k in ("delta_frames","delta_batches")) and
          0<m["delta_batches"]<=m["delta_frames"]<=1024*m["delta_batches"],"empty increment")
    check(uuid.UUID(m["run_id"]).int>0,"invalid run")
    cutoff = dt.datetime.fromisoformat(m["data_cutoff_bjt"])
    check(cutoff.utcoffset()==dt.timedelta(hours=8) and cutoff.time()==dt.time(),"cutoff")
    identity=m["identity_spec"]
    check(identity["schema"]=="CR11" and identity["mask"]==cl.MASK_PIN and identity["model"]
          and isinstance(identity["hashParams"],dict) and identity["hashParams"],"identity")
    w=m["weights"]
    check(type(w["K"]) is int and 1<=w["K"]<=128 and 0<w["alpha"]<1 and 0<w["half_life_days"]<float("inf"),"weights")
    rows = edges = False
    for obj in daily.frozen(public,m["public_sha256"]):
        check(obj["base_version"]==m["base_version"] and obj["identity_spec"]==identity,"public identity")
        rows |= bool(obj["row_freq"])
        edges |= bool(obj["edge_freq"])
    check(rows and edges,"missing public statistics")
    return m


def replace(path, data, expected):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        name=Path(tmp.name)
        try:
            os.fchmod(tmp.fileno(),stat.S_IMODE(path.stat().st_mode))
            tmp.write(data); tmp.flush(); os.fsync(tmp.fileno())
            check(sha(path.read_bytes())==expected,"config CAS")
            os.replace(name,path)
            daily.syncdir(path.parent)
        finally:
            name.unlink(missing_ok=True)


def switch(config, release, expected, version, *, folder=None, approval=None, public=None, previous_cold=None):
    check(not config.is_symlink() and config.is_file(),"regular config required")
    lock=os.open(config.parent,os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=config.read_bytes()
        check(sha(data)==expected,"config CAS")
        cfg=json.loads(data,object_pairs_hook=daily.unique)
        bits=(release/cfg["mask"]).read_bytes()
        old=cfg["cold_layout"]
        def record(pin): return config.with_name("."+config.name+".rollback-"+pin)
        if folder is not None:
            m=candidate(folder,approval,version,public)
            check(old.get("sha256")==m["previous_sha256"],"previous digest")
            old_path=verified(old,release,bits)
            if old_path.name=="map.bin":
                check(old_path.parent.name==version,"previous directory version")
            new=dict(kind="reordered",path=str((folder/"map.bin").resolve()),sha256=m["map_sha256"])
            verified(new,release,bits)
            result=encode(dict(cfg,cold_layout=new))
            pairing=None
            if previous_cold is not None:
                pairing=dict(path=str(previous_cold.resolve(strict=True)),identity=list(cl.identity(previous_cold.stat())))
            history=dict(previous=old,previous_version=version,previous_cold=pairing,
                         current=new,version=folder.name,approval=approval)
            path=record(sha(result))
            raw=encode(history)
            if path.exists():
                check(path.read_bytes()==raw,"rollback record conflict")
            else:
                with cl.atomic_output(path,len(raw),reordered=False) as dst: cl.write_all(dst,raw)
        else:
            history=json.loads(record(expected).read_bytes(),object_pairs_hook=daily.unique)
            check(history["version"]==version and history["current"]==old,"rollback CAS")
            new=history["previous"]
            verified(new,release,bits)
            result=encode(dict(cfg,cold_layout=new))
        replace(config,result,expected)
        return dict(config_sha256=sha(result),layout_sha256=new["sha256"],history=history)
    finally:
        os.close(lock)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    for op in ("publish","rollback"):
        cmd=commands.add_parser(op)
        cmd.add_argument("--config",type=Path,required=True)
        cmd.add_argument("--release",type=Path,required=True)
        cmd.add_argument("--expected",required=True,help="current config SHA256")
        cmd.add_argument("--version",required=True,help="expected current version")
        if op=="publish":
            cmd.add_argument("--folder",type=Path,required=True)
            cmd.add_argument("--approval",required=True,help="independently approved manifest SHA256")
            cmd.add_argument("--public",type=Path,required=True)
            cmd.add_argument("--previous-cold",type=Path)
    args=vars(parser.parse_args()); args.pop("action")
    print(json.dumps(switch(**args),sort_keys=True))
