#!/usr/bin/env python3
"""Foreground supervisor for one fresh direct1 generation."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fcntl
import stat
import select
import struct
import secrets
import re
import shutil
import reuse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

BASE = Path(__file__).resolve().parents[2]
KEEP = BASE / "ext/keeper"
sys.path.insert(0, str(KEEP))
import direct
import direct_stream as stream
import lease
import split
import cold_layout as cl

PROFILE = BASE / "heliostat/deepseek-v4.1-flash-1214.json"
POOLS = dict(gpu=76716943872, cpu=120193402368, shared=19200646767)
HOT = 53382279168
COLD = 61242015744
SOURCE = 110595290720
PY = [sys.executable, "-B"]
clock = time.monotonic


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def config(path):
    c = json.loads(Path(path).read_text())
    allowed = {"trunk_url","engram_url","gen","workers","engram_workers","port","reserve_mib",
               "table","root","expert_profile","proj_edit","mask","mask_sha256","cold_layout"}
    check(isinstance(c,dict) and set(c)<=allowed, "unsupported launch option")
    for key in ("trunk_url", "engram_url"):
        u = urlsplit(c[key])
        check(u.scheme in ("http", "https") and u.hostname and not u.username and not u.password, key)
    pin = c.setdefault("mask_sha256", cl.MASK_PIN)
    check(isinstance(pin,str) and re.fullmatch("[0-9a-f]{64}", pin), "mask_sha256")
    cl.validate_config(c.get("cold_layout"))
    if c["cold_layout"]["kind"] == "reordered":
        c["cold_layout"]["path"] = str((BASE / c["cold_layout"]["path"]).resolve())
    c.setdefault("gen", 1)
    c.setdefault("workers", 28)
    c.setdefault("engram_workers", 12)
    c.setdefault("port", 18090)
    c.setdefault("reserve_mib", 8192)
    c.setdefault("table", "data/experts.tsv")
    for name, limit in (("gen", 2**63-1), ("workers", 32), ("engram_workers", 16), ("port", 65535), ("reserve_mib", 2**31)):
        check(type(c[name]) is int and 0 < c[name] <= limit, name)
    for key in ("root", "mask", "expert_profile", "proj_edit", "table"):
        check(isinstance(c[key], str) and c[key], key)
        c[key] = (BASE / c[key]).resolve()
    return c


def resources(root):
    raw = subprocess.check_output(["nvidia-smi", "-i", "0",
        "--query-gpu=compute_cap,memory.used,memory.free", "--format=csv,noheader,nounits"],
        timeout=8, text=True)
    cc, used, free = raw.strip().split(",")
    fs = os.statvfs(root)
    return dict(sm=cc.strip(), gpu_used=int(used)*split.MIB, gpu_free=int(free)*split.MIB,
                ram_available=split.available(), disk_free=fs.f_bavail*fs.f_frsize)


def admit(c, r):
    check(r["sm"] == "12.0", "SM120 required")
    check(r["gpu_free"] >= POOLS["gpu"] + (12 << 30) + 1792*split.MIB, "GPU headroom")
    check(r["ram_available"] >= POOLS["cpu"] + HOT + (5 << 30) + buffer_budget(c), "RAM headroom")
    cold = cl.disk_bytes(split.N-split.H) if c["cold_layout"]["kind"] == "reordered" else COLD
    check(r["disk_free"] >= POOLS["shared"] + cold + c["reserve_mib"]*split.MIB + (128 << 20), "disk headroom")


def preflight(c):
    for p in (KEEP/"keeper-standalone", BASE/"bin/basalt"):
        check(p.is_file() and os.access(p, os.X_OK), f"missing executable {p.name}")
    for name in ("expert_profile", "proj_edit", "mask", "table"):
        check(c[name].is_file() and c[name].stat().st_size, name)
    check(c["mask"].stat().st_size == (split.N+7)//8, "bitmap size")
    check(hashlib.sha256(c["table"].read_bytes()).hexdigest() == direct.TABLE_PIN, "expert table")
    for sock in (c["root"]/"keeper/s", c["root"]/"hot.sock"):
        check(len(os.fsencode(sock)) < 108, "shorter state root required")
    check_idle(c["port"])
    plan = json.loads(subprocess.check_output(PY+[str(KEEP/"direct.py"), "--plan-only", "--table", str(c["table"])], cwd=BASE))
    check(plan["pools"] == POOLS and plan["abi"] == direct.ABI, "wrong direct plan")
    bits = c["mask"].read_bytes()
    check(sum(map(int.bit_count, bits)) == split.H and (not split.N%8 or bits[-1] >> (split.N%8) == 0), "mask population")
    return plan, cl.preflight(c["cold_layout"], bits, split.N, split.H, mask_sha256=c.get("mask_sha256", cl.MASK_PIN))


def hash_budget(meta, rec):
    """Payload only: route tables, placement masks and lease metadata are control data."""
    total = hashed = 0
    for stage in (meta, rec):
        n = stage["payload_bytes_total"]
        count = stage["hash_bytes_total"]
        check(type(n) is int and n > 0 and count == n, "invalid hash coverage")
        total += n
        hashed += count
    check(hashed <= total, "duplicate payload hashing")
    return dict(hash_bytes_total=hashed, payload_bytes_total=total, hash_ratio=hashed/total)


def validate_meta(meta, plan, directory, gen):
    check(meta["abi"] == direct.ABI and meta["gen"] == str(gen) and meta["socket"] == str(directory/"s"), "Keeper identity")
    check(meta["source_sha256"] == plan["source_pin"] and meta["logical_model"] == stream.LOGICAL, "route")
    check(meta["pools"] == POOLS and meta["total_bytes_written"] == sum(POOLS.values()), "incomplete pools")
    check(meta["summary"]["gpu_experts"] == 5363 and meta["summary"]["cpu_experts"] == 9997, "expert count")
    check(meta["experts_sha256"] == stream.EXPERTS_SHA and meta["header_sha256"] == stream.HEADER_SHA, "content")
    for name in ("map", "meta_view"):
        p = directory/name
        check(meta[name+"_path"] == str(p) and hashlib.sha256(p.read_bytes()).hexdigest() == meta[name+"_sha256"], name)


def pump(url, pipe, total=SOURCE, workers=12, progress=None):
    """At most workers ranges in flight, plus the block being written."""
    check(1 <= workers <= 16, "engram_workers")
    def fetch(start):
        length = min(total-start, stream.MAX)
        part = stream.fetch_range(url, start, length, total=total)
        check(len(part) == length, "short Engram stream")
        return part
    done = 0
    with pipe, ThreadPoolExecutor(max_workers=workers) as pool:
        for part in stream.ordered(pool, fetch, range(0, total, stream.MAX), workers,
                                   budget=workers*stream.MAX, charge=lambda at: min(stream.MAX,total-at)):
            check(pipe.write(part) == len(part), "short Engram pipe write")
            done += len(part)
            del part
            if progress:
                progress(done)
    check(done == total, "incomplete Engram stream")


def buffer_budget(c):
    # Include HTTP scratch, Keeper receive buffers, metadata and packer work.
    direct = stream.direct_budget(c.get("workers",28))
    engram = c.get("engram_workers",12)*stream.MAX
    return direct + engram + 4*stream.MAX + split.WORK + (cl.EXTRA + cl.snapshot_bytes() if c["cold_layout"]["kind"] == "reordered" else 0)


def receipt_progress(directory, start, done, finished=None):
    path = directory / "progress.json"
    direct_stats = json.loads(path.read_text()) if path.exists() else dict(
        bytes_done=0, mb_s=0, retry_count=0, redirect_refreshes=0)
    elapsed = max(.001, (finished or clock())-start)
    hot_stats = dict(bytes_done=done, elapsed_s=elapsed, mb_s=done/elapsed/1e6, **stream.stats())
    return dict(direct1=direct_stats, engram=hot_stats)


def validate_hot(rec, gen, mask_sha256=None):
    check(rec["gen"]==gen and rec["n"]==split.N and rec["h"]==split.H and rec["mode"]==0, "Hot50 geometry")
    check(rec["sha256"]==split.SHA and rec["source_bytes"]==SOURCE and rec["cold_bytes"]==COLD, "Engram content")
    check(rec["mask_sha256"] == (mask_sha256 or cl.MASK_PIN), "Hot50 mask changed")
    check(rec["hot_backing"]=="memfd" and rec["resident_bytes"]==rec["mapped_bytes"]==HOT, "Hot50 residency")


def service(c, meta, cold, env):
    profile = json.loads(PROFILE.read_text())
    env.update(profile["env"])
    env["BASALT_KV_DIR"] = str(c["root"] / env["BASALT_KV_DIR"])
    for name in ("abi","gen","socket","map_path","map_sha256","meta_view_path","meta_view_sha256","source_sha256"):
        var = {"map_path":"MAP", "meta_view_path":"META_VIEW", "meta_view_sha256":"META_SHA256"}.get(name,name.upper())
        env["BASALT_KEEPER_"+var] = meta[name]
    files = {"--ple-file":cold,"--proj-edit":str(c["proj_edit"]),"--expert-profile":str(c["expert_profile"])}
    args = PY + ["-m","serve.server","--engine-bin",str(BASE/"bin/basalt"),"--model",meta["logical_model"],
                 "--host","127.0.0.1","--port",str(c["port"]),*profile["flags"]]
    for key in profile["external_files"]:
        args.extend([key,files[key]])
    return args


@contextlib.contextmanager
def telemetry_fds(c, env):
    """Pass only a validated anonymous read pipe and a sealed, pinned Hot50 mask."""
    mask = None
    inherited = ()
    try:
        try:
            origin = os.environ.get("BASALT_TELEMETRY_URL", "")
            url = urlsplit(origin)
            check(os.environ.get("BASALT_TELEMETRY_ON") == "1" and url.scheme == "https" and
                  url.hostname and not url.username and not url.password and not url.query and
                  not url.fragment and url.path in ("", "/") and url.port != 0, "invalid telemetry origin")
            fd = int(os.environ["BASALT_TELEMETRY_TOKEN_FD"])
            check(fd > 2 and stat.S_ISFIFO(os.fstat(fd).st_mode) and
                  os.readlink(f"/proc/self/fd/{fd}").startswith("pipe:[") and
                  (fcntl.fcntl(fd,fcntl.F_GETFL) & os.O_ACCMODE) == os.O_RDONLY, "anonymous read pipe required")
            check(c["mask"].stat().st_size == (split.N+7)//8, "telemetry mask size")
            bits = c["mask"].read_bytes()
            check(hashlib.sha256(bits).hexdigest() == c.get("mask_sha256", cl.MASK_PIN), "telemetry mask pin")
            mask = os.memfd_create("cr11-mask", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            with os.fdopen(mask,"wb",closefd=False) as stream:
                cl.write_all(stream,bits)
            del bits
            fcntl.fcntl(mask,cl.ADD_SEALS,cl.SEALS)
            os.lseek(mask,0,os.SEEK_SET)
            env.update(BASALT_TELEMETRY_ON="1", BASALT_TELEMETRY_URL=origin,
                       BASALT_TELEMETRY_TOKEN_FD=str(fd), BASALT_TELEMETRY_MASK_FD=str(mask))
            inherited = (fd,mask)
        except (KeyError, ValueError, RuntimeError, OverflowError, OSError, MemoryError):
            pass  # optional telemetry never gates serving
        yield inherited
    finally:
        if mask is not None: os.close(mask)


def ensure_alive(children):
    for name, proc in children.items():
        check(proc.poll() is None, f"{name} exited: {proc.returncode}")


def until(ready, children, timeout):
    deadline = clock()+timeout
    while clock() < deadline:
        ensure_alive(children)
        if ready():
            return
        time.sleep(.25)
    raise TimeoutError("stage readiness timeout")


def healthy(port):
    try:
        with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
            return json.load(r).get("loaded") is True
    except (OSError,ValueError):
        return False


def terminate_owned(children, detach=False):
    for name, proc in reversed(list(children.items())):
        if detach and name in ("keeper", "hot"):
            continue
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=30 if name == "serve" else 4)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def check_idle(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1",port))
        s.listen(1)


def pack_command(c, store, hot, snapshot):
    args = PY + [str(BASE/"tools/coldboot/pack_stream.py"), "-", str(c["mask"]), str(store),
                 "--mask-sha256", c.get("mask_sha256", cl.MASK_PIN),
                 "--cold-layout", json.dumps(c["cold_layout"]), "--gen", str(c["gen"]),
                 "--hold", str(hot), "--reserve-mib", str(c["reserve_mib"])]
    if snapshot is not None:
        args.extend(["--verified-slots-fd", str(snapshot.fileno())])
    return args


def active_store(root, receipt):
    name = receipt.get("store", "store")
    check(name == "store" or re.fullmatch(r"store-[0-9a-f]{16}", name), "invalid store")
    check(not (root/name).is_symlink(), "store symlink")
    return root/name

def reuse_pools(c, cold_file):
    root = c["root"]
    st = root.stat()
    check(st.st_uid == os.geteuid() and not st.st_mode & 0o077, "private runtime required")
    directory = root/"keeper"
    hot = root/"hot.sock"
    start = clock()
    children = {}
    with contextlib.ExitStack() as stack:
        lock = os.open(root,os.O_DIRECTORY | os.O_RDONLY)
        stack.callback(os.close,lock)
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads((root/"receipt.json").read_text())
        store = active_store(root, old)/f"gen-{c['gen']}"
        pids = old["pids"]
        check(str(old["generation"]) == str(c["gen"]) and old["port"] == c["port"], "generation/port mismatch")
        check(hot.is_socket() and (directory/"s").is_socket(), "missing pool sockets")
        check_idle(c["port"])
        plan, snapshot = preflight(c)
        if snapshot is not None: stack.callback(snapshot.close)
        meta = json.loads((directory/"stream_meta.json").read_text())
        rec = json.loads((store/"verified.json").read_text())
        validate_meta(meta,plan,directory,c["gen"])
        validate_hot(rec,c["gen"],c.get("mask_sha256"))
        check(rec == old["engram"] and meta == old["direct1"], "cold boot receipt mismatch")
        hash_budget(meta,rec)
        reuse.keeper(directory/"s",pids["keeper"],meta["abi"],meta["gen"],POOLS)
        env = {k:v for k,v in os.environ.items() if not k.startswith("BASALT_")}
        layout = c["cold_layout"]
        report = dict(loaded=False,generation=c["gen"],port=c["port"],cold_layout=layout["kind"],
                      layout_sha256=layout.get("sha256"),pids={k:pids[k] for k in ("keeper","hot")})
        def save():
            tmp=root/"reload_receipt.tmp"
            tmp.write_text(json.dumps(report,sort_keys=True))
            tmp.replace(root/"reload_receipt.json")
        try:
            report["stage"]="validate"; save()
            with contextlib.ExitStack() as leases:
                lease.receive(hot,c["gen"],owner=pids["hot"],env=env)
                d,h,original = map(int,env["BASALT_ENGRAM_SPLIT"].split(":")[:3])
                prefix=int(env["BASALT_ENGRAM_PREFIX"])
                for fd in (d,h,original,prefix): leases.callback(os.close,fd)
                check(os.path.samestat(os.fstat(original),(store/"cold.bin").stat()), "leased cold inode")
                check(os.pread(prefix,4,0)==b"GGUF", "prefix magic")
                target=os.open(cold_file,os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
                leases.callback(os.close,target)
                info=os.fstat(target)
                check(stat.S_ISREG(info.st_mode) and info.st_size==COLD, "target cold geometry")
                same=os.path.samestat(info,os.fstat(original))
                report["cold_proof"] = reuse.verify_pair(root,rec,original,target,layout)
                source_pin = rec.get("layout_sha256")
                check((rec.get("cold_layout","original") == "original") == (source_pin is None), "invalid source layout receipt")
                check(same == (source_pin == layout.get("sha256")), "cold arm inode mismatch")
                check_idle(c["port"])
                reuse.quiescent(d,pids["hot"])
                report.update(stage="directory",cold_inode=info.st_ino,cold_device=info.st_dev); save()
                report.update(reuse.rewrite(d,h,c["mask"].read_bytes(),layout,split.N,split.H,snapshot,mask_sha256=c.get("mask_sha256")))
                if snapshot is not None: snapshot.close()
                env["BASALT_ENGRAM_SPLIT"]=f"{d}:{h}:{target}:{split.N}:{split.H}:{c['gen']}"
                check(cl.identity(os.fstat(target))==cl.identity(info), "cold target changed")
                inherited=[d,h,target,prefix]
                check_idle(c["port"])
                with telemetry_fds(c,env) as extra, (root/"serve.log").open("ab") as log:
                    children["serve"]=subprocess.Popen(service(c,meta,f"/proc/self/fd/{target}",env),cwd=BASE,
                        stdout=log,stderr=log,env=env,pass_fds=tuple(inherited)+extra)
            report["pids"]["serve"]=children["serve"].pid
            report["stage"]="serve"; save()
            until(lambda:healthy(c["port"]),children,300)
            ensure_alive(children)
            report.update(loaded=True,stage="ready",ready_s=clock()-start); save()
            print(json.dumps(report),flush=True)
            while True:
                ensure_alive(children); time.sleep(1)
        except Exception as exc:
            report["failure"]=type(exc).__name__; raise
        finally:
            terminate_owned(children)
            report.update(loaded=False,closed_s=clock()-start); save()


def kv_owner(root):
    path = root / json.loads(PROFILE.read_text())["env"]["BASALT_KV_DIR"] / "lease.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
        sock.settimeout(2)
        sock.connect(str(path))
        pid, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        check(pid > 0 and uid == os.geteuid(), "KV owner mismatch")
        return pid


@contextlib.contextmanager
def hot_lease(c, owner, env):
    path = lease.receive(c["root"]/"hot.sock", c["gen"], owner=owner, env=env)
    fds = tuple(map(int, env["BASALT_ENGRAM_SPLIT"].split(":")[:3])) + (int(env["BASALT_ENGRAM_PREFIX"]),)
    try:
        check(os.pread(fds[3], 4, 0) == b"GGUF", "prefix magic")
        yield path, fds
    finally:
        for fd in fds: os.close(fd)


def release_hot(c, old):
    root = c["root"]
    hot = root/"hot.sock"
    check_idle(c["port"])
    if not os.path.lexists(hot): return
    info = hot.lstat()
    check(stat.S_ISSOCK(info.st_mode), "invalid hot socket")
    owner = old["pids"]["hot"]
    check(owner > 1 and owner not in (os.getpid(), old["pids"]["keeper"]), "invalid hot owner")
    try:
        with hot_lease(c, owner, {}) as (_, fds):
            cold = active_store(root, old)/f"gen-{c['gen']}"/"cold.bin"
            check(os.path.samestat(os.fstat(fds[2]), cold.stat()), "leased cold inode")
            # Pin the process, then authenticate the peer again before signalling.
            with contextlib.ExitStack() as stack:
                pidfd = os.pidfd_open(owner)
                stack.callback(os.close, pidfd)
                with hot_lease(c, owner, {}) as (_, again):
                    check(os.path.samestat(os.fstat(fds[0]), os.fstat(again[0])), "hot owner changed")
                reuse.quiescent(fds[0], owner)
                check_idle(c["port"])
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
                check(select.select([pidfd], [], [], 10)[0], "hot owner still running")
    except ConnectionRefusedError:
        pass  # interrupted after holder exit; never signal an unauthenticated PID
    if os.path.lexists(hot):
        check(os.path.samestat(info, hot.lstat()), "hot socket replaced")
        hot.unlink()


def stream_hot(c, store, hot, snapshot, children, env):
    inherited = () if snapshot is None else (snapshot.fileno(),)
    with (c["root"]/"hot.log").open("ab") as log:
        proc = subprocess.Popen(pack_command(c, store, hot, snapshot), cwd=BASE, env=env,
                                stdin=subprocess.PIPE, stdout=log, stderr=log, pass_fds=inherited)
    children["hot"] = proc
    if snapshot is not None: snapshot.close()
    pump(c["engram_url"], proc.stdin, workers=c["engram_workers"])
    until(hot.is_socket, children, 1800 if c["cold_layout"]["kind"] == "reordered" else 180)
    rec = json.loads((store/f"gen-{c['gen']}"/"verified.json").read_text())
    validate_hot(rec, c["gen"], c.get("mask_sha256"))
    layout = c["cold_layout"]
    check(rec["cold_layout"] == layout["kind"] and rec["layout_sha256"] == layout.get("sha256"), "layout receipt")
    return rec


def rebuild_engram(c):
    """Run after the previous supervisor has detached. Only Engram and serve are owned here."""
    root = c["root"]
    st = root.stat()
    check(st.st_uid == os.geteuid() and not st.st_mode & 0o077, "private runtime required")
    directory, hot = root/"keeper", root/"hot.sock"
    receipt = root/"receipt.json"
    start = clock()
    detach = threading.Event()
    children = {}
    committed = False
    env = {k:v for k,v in os.environ.items() if not k.startswith("BASALT_")}
    with contextlib.ExitStack() as stack:
        lock = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
        stack.callback(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads(receipt.read_text())
        check(str(old["generation"]) == str(c["gen"]) and old["port"] == c["port"], "generation/port mismatch")
        check(not old.get("loaded"), "detach previous supervisor first")
        pids = {"keeper": old["pids"]["keeper"], "kv": kv_owner(root)}
        check(old["pids"].get("kv", pids["kv"]) == pids["kv"], "KV owner changed")
        store = root/("store-" + secrets.token_hex(8))
        report = dict(generation=c["gen"], port=c["port"], pids=pids, loaded=False, store=store.name)
        def publish(path, data):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, sort_keys=True))
            tmp.replace(path)
        def stage(name):
            report["stage"] = name
            publish(root/"rebuild_receipt.json", report)
        def retained():
            reuse.keeper(directory/"s", pids["keeper"], meta["abi"], meta["gen"], POOLS)
            check(kv_owner(root) == pids["kv"], "KV owner changed")
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGUSR1, lambda *_: detach.set())
            stack.callback(signal.signal, signal.SIGUSR1, previous)
        created = False
        try:
            stage("validate")
            check_idle(c["port"])
            plan, snapshot = preflight(c)
            if snapshot is not None: stack.callback(snapshot.close)
            meta = json.loads((directory/"stream_meta.json").read_text())
            validate_meta(meta, plan, directory, c["gen"])
            check(meta == old["direct1"], "Keeper receipt mismatch")
            retained()
            layout = c["cold_layout"]
            rec = old["engram"]
            matching = (rec["mask_sha256"] == c.get("mask_sha256", cl.MASK_PIN) and
                        rec.get("layout_sha256") == layout.get("sha256") and hot.is_socket())
            if matching:
                try:
                    with hot_lease(c, old["pids"]["hot"], {}):
                        validate_hot(rec, c["gen"], c.get("mask_sha256"))
                except (FileNotFoundError, ConnectionRefusedError):
                    matching = False
            if matching:
                store = active_store(root, old)
                report["store"] = store.name
                pids["hot"] = old["pids"]["hot"]
                stage("reuse")
            else:
                budget = cl.disk_bytes(split.N-split.H) if c["cold_layout"]["kind"] == "reordered" else COLD
                fs = os.statvfs(root)
                check(fs.f_bavail * fs.f_frsize >= budget + c["reserve_mib"]*split.MIB + 8192, "disk headroom")
                store.mkdir(mode=0o700)
                created = True
                stage("release")
                release_hot(c, old)
                stage("stream")
                rec = stream_hot(c, store, hot, snapshot, children, env)
                pids["hot"] = children["hot"].pid
            report.update(hash_budget(meta, rec), engram=rec)
            retained()
            check_idle(c["port"])
            stage("serve")
            with hot_lease(c, pids["hot"], env) as (path, fds):
                cold = store/f"gen-{c['gen']}"/"cold.bin"
                info = os.fstat(fds[2])
                check(os.path.samestat(info, cold.stat()) and list(cl.identity(info)) == rec["cold_identity"], "cold identity")
                if matching:
                    reuse.quiescent(fds[0], pids["hot"])
                    reuse.rewrite(fds[0], fds[1], c["mask"].read_bytes(), layout, split.N, split.H, snapshot,
                                  mask_sha256=c.get("mask_sha256"))
                    if snapshot is not None: snapshot.close()
                with telemetry_fds(c, env) as extra, (root/"serve.log").open("ab") as log:
                    children["serve"] = subprocess.Popen(service(c, meta, path, env), cwd=BASE, env=env,
                        stdout=log, stderr=log, pass_fds=fds+extra)
            pids["serve"] = children["serve"].pid
            until(lambda: healthy(c["port"]), children, 300)
            retained()
            ensure_alive(children)
            report.update(loaded=True, stage="ready", ready_s=clock()-start, detached=False)
            publish(receipt, dict(report, direct1=meta))
            committed = True
            stage("ready")
            print(json.dumps(report), flush=True)
            while not detach.wait(1): ensure_alive(children)
            ensure_alive(children)
        except BaseException as exc:
            report["failure"] = type(exc).__name__
            raise
        finally:
            terminate_owned(children, committed)
            report.update(loaded=False, detached=committed, closed_s=clock()-start)
            if committed:
                publish(receipt, dict(report, direct1=meta))
            elif created and store.parent == root and store.resolve() == store:
                shutil.rmtree(store)
            stage(report["stage"])

def run(c):
    detach=threading.Event()
    keep=False
    signal.signal(signal.SIGUSR1, lambda *_: detach.set())
    root=c["root"]
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(not any(root.iterdir()) and root.stat().st_uid==os.geteuid() and not root.stat().st_mode & 0o077,
          "need a fresh private runtime directory")
    directory=root/"keeper"; directory.mkdir(mode=0o700)
    hot=root/"hot.sock"; gen=str(c["gen"])
    children={}; start=clock(); stop=threading.Event(); samples=[]
    report=dict(loaded=False, seconds={}, pids={}, peaks={}, generation=gen)
    lock = threading.RLock()
    transfer_start = hot_done = None
    hot_bytes = 0
    def save():
        with lock:
            publish()
    def publish():
        if transfer_start is not None:
            metrics = receipt_progress(directory, transfer_start, hot_bytes, hot_done)
            report["progress"] = metrics
            for key in ("retry_count", "redirect_refreshes"):
                report[key] = sum(item[key] for item in metrics.values())
        if samples:
            report["peaks"] = dict(samples=len(samples),gpu_used=max(s["gpu_used"] for s in samples),
                ram_available_min=min(s["ram_available"] for s in samples),disk_free_min=min(s["disk_free"] for s in samples),
                ram_delta=samples[0]["ram_available"]-min(s["ram_available"] for s in samples),
                disk_delta=samples[0]["disk_free"]-min(s["disk_free"] for s in samples))
        tmp=root/"receipt.tmp";tmp.write_text(json.dumps(report,sort_keys=True));tmp.replace(root/"receipt.json")
    def sample():
        deadline = clock()+15
        while not stop.wait(min(2, max(0, deadline-clock()))):
            try:samples.append(resources(root))
            except (OSError,ValueError,subprocess.SubprocessError):report["sampling_error"]=True
            if clock() >= deadline:
                save()
                deadline += 15
    @contextlib.contextmanager
    def stage(name):
        report["stage"]=name;save();t=clock()
        try:yield
        finally:report["seconds"][name]=clock()-t
    env={k:v for k,v in os.environ.items() if not k.startswith("BASALT_")}
    def spawn(name,args,**kwargs):
        with (root/(name+".log")).open("ab") as log:
            proc=subprocess.Popen(args,cwd=BASE,stdout=log,stderr=log,**kwargs)
        children[name]=proc;report["pids"][name]=proc.pid;save();return proc
    snapshot=None
    monitor=threading.Thread(target=sample,daemon=True)
    try:
        with stage("preflight"):
            samples.append(resources(root));admit(c,samples[0]);report["initial"]=samples[0]
            plan,snapshot=preflight(c)
        monitor.start()
        with stage("keeper"):
            spawn("keeper",[str(KEEP/"keeper-standalone"),str(directory/"s"),direct.ABI,gen,"cuda",*plan["keeper_args_shared_file"]],env=env)
            until(lambda:(directory/"s").is_socket(),children,60)
        with stage("parallel_load"):
            transfer_start = clock()
            report["buffer_budget"] = buffer_budget(c)
            dl=env.copy();dl["BASALT_TRUNK_URL"]=c["trunk_url"]
            if os.getenv("BASALT_DOWNLOAD_TOKEN"):dl["BASALT_DOWNLOAD_TOKEN"]=os.environ["BASALT_DOWNLOAD_TOKEN"]
            loader=spawn("loader",PY+[str(KEEP/"direct.py"),"--directory",str(directory),"--gen",gen,
                             "--table",str(c["table"]),"--workers",str(c["workers"])],env=dl)
            # Both children are live before the first Engram range is fetched.
            inherited_map = () if snapshot is None else (snapshot.fileno(),)
            proc=spawn("hot", pack_command(c,root/"store",hot,snapshot),
                       env=env,stdin=subprocess.PIPE,pass_fds=inherited_map)
            if snapshot is not None: snapshot.close()
            def progress(done):
                nonlocal hot_bytes
                hot_bytes = done
                check(loader.poll() in (None, 0), "direct1 failed")
                check(children["keeper"].poll() is None, "Keeper exited")
            pump(c["engram_url"], proc.stdin, workers=c["engram_workers"], progress=progress)
            hot_done = clock()
            until(hot.is_socket,{"hot":proc,"keeper":children["keeper"]},1800 if c["cold_layout"]["kind"] == "reordered" else 180)
            rec=json.loads((root/"store"/("gen-"+gen)/"verified.json").read_text());validate_hot(rec,c["gen"],c.get("mask_sha256"))
            check(rec["cold_layout"] == c["cold_layout"]["kind"] and rec["layout_sha256"] == c["cold_layout"].get("sha256"), "layout receipt")
            report["engram"]=rec
            report["seconds"]["engram"] = clock()-transfer_start
            save()
            check(loader.wait()==0,"direct1 failed");del children["loader"]
            meta=json.loads((directory/"stream_meta.json").read_text());validate_meta(meta,plan,directory,gen)
            report.update(hash_budget(meta,rec))
            report["direct1"]=meta
            report.update({k:meta[k] for k in ("experts_s","shared_s","coalesced_batches")})
            report["seconds"]["direct1"]=meta["elapsed_s"]
            save()
        with stage("serve"):
            cold=lease.receive(hot,c["gen"])
            env.update({k:os.environ[k] for k in ("BASALT_ENGRAM_SPLIT","BASALT_ENGRAM_PREFIX")})
            fds=list(map(int,env["BASALT_ENGRAM_SPLIT"].split(":")[:3]))+[int(env["BASALT_ENGRAM_PREFIX"])]
            try:
                with telemetry_fds(c,env) as extra:
                    spawn("serve",service(c,meta,cold,env),env=env,pass_fds=tuple(fds)+extra)
            finally:
                for fd in fds:os.close(fd)
            until(lambda:healthy(c["port"]),children,300)
        stop.set();monitor.join();samples.append(resources(root))
        report.update(loaded=True,stage="ready",ready_s=clock()-start,port=c["port"])
        save();print(json.dumps(dict(loaded=True,port=c["port"],receipt=str(root/"receipt.json"))),flush=True)
        while not detach.wait(1):
            ensure_alive(children)
        ensure_alive(children)
        keep=True
    except Exception as exc:
        report["failure"]=type(exc).__name__;raise
    finally:
        stop.set()
        if snapshot is not None: snapshot.close()
        if monitor.is_alive():monitor.join()
        terminate_owned(children,keep)
        report["detached"]=keep
        report["loaded"]=False;report["closed_s"]=clock()-start;save()


def launch(c):
    if (c["root"] / "receipt.json").is_file():
        return rebuild_engram(c)
    return run(c)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-pools",action="store_true")
    mode.add_argument("--rebuild-engram",action="store_true")
    parser.add_argument("--cold-file",type=Path)
    args=parser.parse_args();os.umask(0o077)
    def shutdown(*_):raise SystemExit(0)
    signal.signal(signal.SIGTERM,shutdown)
    if args.reuse_pools != (args.cold_file is not None):
        parser.error("--reuse-pools and --cold-file must be supplied together")
    c=config(args.config)
    if args.rebuild_engram: rebuild_engram(c)
    elif args.reuse_pools: reuse_pools(c,args.cold_file)
    else: launch(c)


if __name__=="__main__":
    main()
