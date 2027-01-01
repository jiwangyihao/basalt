"""Authenticated local pairing. The supervisor runtime and key are trusted, not the external volume."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat
import cold_layout as cl
from split import check

ATTR = "user.basalt.cold.v1"


def key(root):
    fd = os.open(root/"cold-proof.key", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        st = os.fstat(fd)
        check(stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o077, "unsafe proof key")
        secret = f.read(33)
        check(len(secret)==32, "expected a private 32-byte proof key")
        return secret


def code_sha():
    h = hashlib.sha256()
    for name in ("build_reordered.py", "cold_layout.py", "cold_proof.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def sign(body, secret):
    raw = json.dumps(body,sort_keys=True,separators=(",", ":"),allow_nan=False).encode()
    return hmac.digest(secret,raw,"sha256").hex()


def attach(fd, secret, source, source_sha, layout, target_sha):
    os.fchmod(fd,0o400)
    st = os.fstat(fd)
    body = dict(source_cold_sha256=source_sha, source_identity=list(cl.identity(source)),
                layout_sha256=layout["sha256"],mask_sha256=cl.MASK_PIN,target_cold_sha256=target_sha,
                target_bytes=st.st_size,target_inode=st.st_ino,target_device=st.st_dev,code_sha=code_sha())
    os.setxattr(fd,ATTR,json.dumps(dict(body=body,mac=sign(body,secret))).encode(),os.XATTR_CREATE)
    os.fsync(fd)  # commit the attribute as well as data before linkat publication


def verify(fd, root, source, layout):
    proof = json.loads(os.getxattr(fd,ATTR))
    body = proof["body"]
    check(hmac.compare_digest(sign(body,key(root)),proof["mac"]), "cold proof authentication")
    st = os.fstat(fd)
    check(body["source_identity"] == list(cl.identity(source)) and
          body["layout_sha256"] == layout["sha256"] and body["mask_sha256"] == cl.MASK_PIN and
          body["code_sha"] == code_sha() and body["target_bytes"] == st.st_size and
          (body["target_device"],body["target_inode"]) == (st.st_dev,st.st_ino) and
          not st.st_mode & 0o222, "cold proof binding")
    return verify_content(fd, st, body)


def sidecar(path):
    return Path(str(path) + ".receipt.json")


def receipt(path, st):
    fd = os.open(sidecar(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        check(stat.S_ISREG(info.st_mode) and not info.st_mode & 0o222 and info.st_size <= 16384,
              "invalid cold receipt file")
        body = json.load(f)
    check(body["target_bytes"] == st.st_size and body["mask_sha256"] == cl.MASK_PIN and
          (body["target_device"], body["target_inode"]) == (st.st_dev, st.st_ino) and
          stat.S_ISREG(st.st_mode) and not st.st_mode & 0o222, "cold receipt binding")
    return body


def verify_content(fd, st, body):
    digest = hashlib.sha256()
    for offset in range(0,st.st_size,8<<20):
        size = min(8<<20,st.st_size-offset)
        data = os.pread(fd,size,offset)
        check(len(data) == size, "short cold proof read")
        digest.update(data)
    check(digest.hexdigest()==body["target_cold_sha256"] and cl.identity(os.fstat(fd))==cl.identity(st),
          "cold proof content")
    return body
