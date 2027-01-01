"""Process-independent local KV leases. No conversation files or exit hooks."""
import array
import collections
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading


def memory_fs(root):
    import ctypes
    # Linux statfs begins with f_type. Reserve space for the entire native struct.
    buf = (ctypes.c_long * 64)()
    if ctypes.CDLL(None).statfs(os.fsencode(root), buf):
        raise OSError("KV statfs")
    return buf[0] & 0xffffffff in (0x01021994, 0x858458F6)  # tmpfs, ramfs


def start(token_file=None):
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
        env = os.environ.copy()
        if token_file:
            env["BASALT_KV_BEARER_TOKEN_FILE"] = token_file
        return subprocess.Popen([sys.executable, __file__, path, weight], env=env, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass  # cache unavailable: the engine continues without it


class Pool:
    def __init__(self, root, limit):
        self.root, self.limit = root, limit
        self.used = 0
        self.items = collections.OrderedDict()
        self.lock = threading.RLock()
        self.sync = None

    def drop(self, key):
        file, size, _, name = self.items.pop(key)
        if name:
            name.unlink(missing_ok=True)
        file.close()
        self.used -= size

    def reserve(self, size, remote=False):
        with self.lock:
            if not 0 < size <= self.limit:
                return False
            if remote and (self.used + size > self.limit or len(self.items) >= 512):
                return False  # speculative downloads never displace local prefixes
            while self.items and (self.used + size > self.limit or len(self.items) >= 512):
                self.drop(next(iter(self.items)))
            if self.used + size > self.limit:
                return False
            self.used += size
            return True

    def publish(self, key, file, size, digest, name=None):
        with self.lock:
            if key in self.items:
                return False
            self.items[key] = os.fdopen(os.dup(file.fileno()), "rb"), size, digest, name
            return True

    def snapshot(self, key):
        with self.lock:
            file, size, digest, name = self.items[key]
            self.items.move_to_end(key)
            if name:
                os.utime(name, None)
            return os.fdopen(os.dup(file.fileno()), "rb"), size, digest

    def serve(self, client):
        op, identity, *args = client.recv(512).split()
        if op in (b"warm", b"list"):
            with self.lock:
                lengths = {k[1] for k in self.items if k[0] == identity}
            if self.sync:
                lengths.update(self.sync.hint(identity))
            if op == b"list":
                client.send(b" ".join(sorted(lengths, key=int, reverse=True)[:512]) or b"0")
            return
        length, prefix, raw_size = args
        key = identity, length, prefix
        size = int(raw_size)
        if not 0 < size <= self.limit or len(identity) != 64 or len(prefix) != 64:
            return
        if op == b"get":
            try:
                file, actual, digest = self.snapshot(key)
            except KeyError:
                if self.sync:
                    self.sync.enqueue("fetch", key)
                return
            with file:
                if actual == size and os.fstat(file.fileno()).st_size == size:
                    client.sendmsg([digest], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [file.fileno()]))])
                    if client.recv(8) != b"bad":
                        return
                with self.lock:
                    if key in self.items and os.path.sameopenfile(file.fileno(), self.items[key][0].fileno()):
                        self.drop(key)
            return
        with self.lock:
            if op != b"put" or key in self.items or not self.reserve(size):
                return
        committed = False
        try:
            fd, name = tempfile.mkstemp(dir=self.root)
            with os.fdopen(fd, "w+b") as file:
                os.unlink(name)
                os.posix_fallocate(fd, 0, size)
                client.sendmsg([b"write"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])
                digest = client.recv(65)
                if len(digest) == 64 and os.fstat(fd).st_size == size:
                    committed = self.publish(key, file, size, digest)
                    if committed and self.sync:
                        self.sync.enqueue("mirror", key)
                    client.send(b"ok")
        finally:
            if not committed:
                with self.lock:
                    self.used -= size


def run(path, weight, configure=None):
    import fcntl

    os.umask(0o077)
    pool = Pool(Path(path).parent, int(os.getenv("BASALT_KV_MIB", "8192")) << 20)
    with open(path + ".lock", "a") as lock, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path(path).unlink(missing_ok=True)
        server.bind(path)
        server.listen(16)
        if configure:
            configure(pool)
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ext.keeper.kv_keeper import main
    main()
