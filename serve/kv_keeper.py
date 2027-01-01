"""Process-independent local KV leases. No conversation files or exit hooks."""
import array
import collections
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def memory_fs(root):
    import ctypes
    # Linux statfs begins with f_type. Reserve space for the entire native struct.
    buf = (ctypes.c_long * 64)()
    if ctypes.CDLL(None).statfs(os.fsencode(root), buf):
        raise OSError("KV statfs")
    return buf[0] & 0xffffffff in (0x01021994, 0x858458F6)  # tmpfs, ramfs


def start():
    weight = os.environ.get("BASALT_KEEPER_SOCKET")
    if not weight or not sys.platform.startswith("linux"):
        return
    try:
        root = Path(weight).resolve().parent / os.getenv("BASALT_KV_DIR", "kv-cache")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if memory_fs(root):
            return
        path = str(root / "lease.sock")
        os.environ["BASALT_KV_SOCKET"] = path
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as probe:
            probe.settimeout(0.1)
            if probe.connect_ex(path) == 0:
                return
        return subprocess.Popen([sys.executable, __file__, path, weight], start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass  # cache unavailable: the engine continues without it


class Pool:
    def __init__(self, root, limit):
        self.root = root
        self.limit = limit
        self.used = 0
        self.items = collections.OrderedDict()

    def drop(self, key):
        file, size, _ = self.items.pop(key)
        self.used -= size
        file.close()

    def serve(self, client):
        # One connection owns the lease until ACK or EOF. Never evict in-use pages.
        op, identity, *args = client.recv(512).split()
        if op == b"list":
            lengths = {k[1] for k in self.items if k[0] == identity}
            client.send(b" ".join(sorted(lengths, key=int, reverse=True)) or b"0")
            return
        length, prefix, raw_size = args
        key = identity, length, prefix
        size = int(raw_size)
        if not 0 < size <= self.limit or len(identity) != 64 or len(prefix) != 64:
            return
        if op == b"get":
            file, actual, digest = self.items[key]
            if actual != size or os.fstat(file.fileno()).st_size != size:
                self.drop(key)
                return
            client.sendmsg([digest], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [file.fileno()]))])
            ack = client.recv(8)
            if ack == b"ok":
                self.items.move_to_end(key)
            elif ack == b"bad":
                self.drop(key)
            return
        if op != b"put" or key in self.items:
            return
        while self.used + size > self.limit or len(self.items) >= 512:
            self.drop(next(iter(self.items)))
        fd, name = tempfile.mkstemp(dir=self.root)
        with os.fdopen(fd, "w+b") as file:
            os.unlink(name)
            os.posix_fallocate(fd, 0, size)
            client.sendmsg([b"write"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])
            digest = client.recv(65)
            if len(digest) == 64 and os.fstat(fd).st_size == size:
                self.items[key] = os.fdopen(os.dup(fd), "rb"), size, digest
                self.used += size
                client.send(b"ok")


def run(path, weight):
    import fcntl

    os.umask(0o077)
    pool = Pool(Path(path).parent, int(os.getenv("BASALT_KV_MIB", "8192")) << 20)
    with open(path + ".lock", "a") as lock, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path(path).unlink(missing_ok=True)
        server.bind(path)
        server.listen(16)
        server.settimeout(30)
        while Path(weight).is_socket():
            try:
                client, _ = server.accept()
                with client:
                    client.settimeout(15)
                    pool.serve(client)
            except (OSError, ValueError, KeyError, OverflowError):
                continue


if __name__ == "__main__":
    run(*sys.argv[1:])
