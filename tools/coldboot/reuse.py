"""Quiescent Hot50 directory replacement; never map the hot payload writable."""
import hashlib
import cold_proof
import mmap
import os
import socket
import struct
import numpy as np
from split import check, up, residency
import cold_layout as cl


def quiescent(fd, owner):
    from pathlib import Path
    st = os.fstat(fd)
    dev = (os.major(st.st_dev), os.minor(st.st_dev))
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal() or int(proc.name) in (owner, os.getpid()):
            continue
        try:
            if proc.stat().st_uid != os.geteuid(): continue
            for link in (proc / "fd").iterdir():
                try: check(not os.path.samestat(st, link.stat()), "active Hot50 descriptor")
                except FileNotFoundError: continue
            with (proc / "maps").open() as maps:
                for line in maps:
                    fields = line.split(None, 5)
                    if fields[4] == str(st.st_ino):
                        check(tuple(int(x,16) for x in fields[3].split(":")) != dev, "active Hot50 mapping")
        except (FileNotFoundError, ProcessLookupError):
            continue


def peer(sock, pid):
    actual, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    check(actual == pid and uid == os.geteuid(), "pool owner changed")


def keeper(path, pid, abi, gen, pools):
    for name, size in pools.items():
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(5)
            sock.connect(str(path))
            peer(sock, pid)
            cmd = f"MOUNT1 {abi} {gen} {name}"
            sock.sendall((cmd+"\n").encode())
            data, fds, flags, _ = socket.recv_fds(sock, 1024, 1)
            try:
                check(len(fds)==1 and not flags & socket.MSG_CTRUNC, "Keeper descriptor")
                while not data.endswith(b"\n"):
                    more = sock.recv(1024-len(data))
                    check(more, "short mount")
                    data += more
                kind = {"gpu":"cuda", "shared":"file", "cpu":"memfd"}[name]
                prefix = f"OK {cmd} {kind} {size} ".encode()
                check(data.startswith(prefix) and int(data[len(prefix):]) >= size, "Keeper mount mismatch")
                if name != "gpu":
                    check(os.fstat(fds[0]).st_size == size, "Keeper geometry")
            finally:
                for fd in fds: os.close(fd)


def check_resident(fd, total):
    with mmap.mmap(fd, total, access=mmap.ACCESS_READ) as view:
        check(residency(view) == total, "Hot50 not resident")


def walk(view, bits, n, h, layout, mode, snapshot):
    hot = cold = 0
    seen = np.zeros(n-h, np.bool_) if mode == "verify" else None
    for start in range(0, n, 1 << 20):
        count = min(1 << 20, n-start)
        mask = np.unpackbits(np.frombuffer(bits, np.uint8, (count+7)//8, start//8), bitorder="little")[:count].astype(bool)
        # Use a bounded copy on readback so exceptions never retain a mapped buffer.
        slots = np.frombuffer(view[start*4:(start+count)*4], "<u4")
        end = hot + int(mask.sum())
        check(np.array_equal(slots[mask], np.arange(hot,end,dtype="<u4") | 0x80000000), "hot slot changed")
        check(not np.any(slots[~mask] >> 31), "cold mask changed")
        hot = end
        if mode == "before": continue
        idx = np.flatnonzero(~mask)
        original = layout["kind"] == "original"
        if mode == "write":
            if original:
                values = np.arange(cold, cold+len(idx), dtype="<u4")
            else:
                values = cl.slots(snapshot,cold,len(idx))
            np.ndarray((count,), "<u4", buffer=view, offset=start*4)[idx] = values
        else:
            values = slots[idx]
            check(np.all(values < n-h), "cold range")
            seen[values] = True
            if original:
                check(np.array_equal(values,np.arange(cold,cold+len(idx))), "original cold order")
            else:
                check(np.array_equal(values,cl.slots(snapshot,cold,len(idx))), "cold snapshot mismatch")
        cold += len(idx)
    check(hot == h, "hot cardinality")
    if mode == "verify": check(cold == n-h and seen.all(), "cold coverage")


def verify_pair(root, rec, original, target, layout):
    source = os.fstat(original)
    if "cold_identity" in rec:
        check(rec["cold_identity"] == list(cl.identity(source)), "unverified leased cold identity")
    if os.path.samestat(source,os.fstat(target)):
        check(rec.get("layout_sha256") == layout.get("sha256"), "leased layout mismatch")
        return None
    pin = rec.get("layout_sha256")
    check(layout["kind"] == "reordered" and rec.get("cold_layout", "original") ==
          ("original" if pin is None else "reordered"), "invalid cold layout pair")
    st = os.fstat(target)
    try:
        body = cold_proof.receipt(os.readlink(f"/proc/self/fd/{target}"), st)
    except FileNotFoundError:
        check("cold_identity" in rec, "unverified leased cold identity")
        check(pin is None, "legacy proof requires original source")
        return cold_proof.verify(target,root,source,layout)
    check(body["source_layout_sha256"] == pin and body["target_layout_sha256"] == layout["sha256"],
          "cold receipt layout mismatch")
    if rec.get("cold_sha256"):
        check(body["source_cold_sha256"] == rec["cold_sha256"], "cold source digest mismatch")
    if "source_identity" in body:
        check(body["source_identity"] == list(cl.identity(source)), "cold source identity mismatch")
    return cold_proof.verify_content(target, st, body)


def rewrite(d, hfd, bits, layout, n, h, snapshot=None, *, mask_sha256=None):
    directory = up(n*4)
    total = directory + up(h*144)
    st = os.fstat(d)
    check(os.path.samestat(st,os.fstat(hfd)) and st.st_size == total, "Hot50 inode/size")
    check(hashlib.sha256(bits).hexdigest() == (cl.MASK_PIN if mask_sha256 is None else mask_sha256), "Hot50 mask changed")
    cl.validate_config(layout)
    check_resident(d,total)
    with mmap.mmap(d,directory,access=mmap.ACCESS_WRITE) as view:
        walk(view,bits,n,h,layout,"before",snapshot)
        if layout["kind"] == "reordered":
            check(snapshot is not None, "missing verified slots")
            cl.validate_snapshot(snapshot,layout,n,h)
        walk(view,bits,n,h,layout,"write",snapshot)
        walk(view,bits,n,h,layout,"verify",snapshot)
        if snapshot is not None: cl.validate_snapshot(snapshot,layout,n,h)
    check_resident(d,total)
    return dict(hot_inode=st.st_ino,hot_device=st.st_dev,hot_resident=total,cold_slots=n-h)
