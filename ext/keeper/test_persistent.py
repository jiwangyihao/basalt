"""Exercise the standalone binary over real Unix streams without a GPU."""
import concurrent.futures
import mmap
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest


EXE = Path(__file__).resolve().with_name("keeper-standalone")
from direct import ABI
GEN = "test"
IDENTITY = f"{ABI} {GEN}"
BLOCK = 1024 * 1024 + 13
COUNT = 8


def frame(offset, data, pool="gpu"):
    return f"WRITE1 {IDENTITY} {pool} {offset} {len(data)}\n".encode()


POOLS = [f"gpu:gpu:{COUNT*BLOCK}", "cpu:host:16", "shared:file:32"]

class Persistent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.fixture = Path(build.name) / "keeper-test"
        subprocess.run(["g++", "-x", "c++", "-std=c++17", "-O2", "-DKEEPER_DIRECT_TEST",
                        EXE.with_name("keeper.cu"), "-o", cls.fixture], check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.path = os.path.relpath(Path(tmp.name) / "s")
        self.proc = subprocess.Popen([self.fixture, self.path, ABI, GEN, "cuda", *POOLS],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(self.close_server)
        self.assertEqual(self.proc.stdout.readline(), f"READY {IDENTITY}\n".encode())

    def close_server(self):
        self.proc.terminate()
        try:
            _, err = self.proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.communicate()
            raise
        self.assertEqual(self.proc.returncode, 0, err)
        self.assertFalse(os.path.lexists(self.path))

    def connect(self):
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(5)
        s.connect(self.path)
        return s

    def exchange(self, s, line, data=b"", expected=None):
        s.sendall(line + data)
        with s.makefile("rb") as f:
            self.assertEqual(f.readline(1024), expected or b"OK " + line)

    def reject(self, line, reason, data=b""):
        with self.connect() as s:
            self.exchange(s, line, data, b"ERR " + reason + b"\n")

    def mount(self, pool, expected):
        with self.connect() as s:
            line = f"MOUNT1 {IDENTITY} {pool}".encode()
            s.sendall(line + b"\n")
            msg, fds, flags, _ = socket.recv_fds(s, 1024, 1)
            try:
                self.assertEqual(flags, 0)
                self.assertEqual(len(fds), 1)
                kind = "file" if pool == "shared" else "memfd"
                self.assertEqual(msg, b"OK " + line + f" {kind} {len(expected)} {len(expected)}\n".encode())
                self.assertEqual(os.pread(fds[0], len(expected), 0), expected)
            finally:
                for fd in fds:
                    os.close(fd)

    def mapped(self, pool):
        with self.connect() as s:
            line = f"MAP1 {IDENTITY} {pool}\n".encode()
            s.sendall(line)
            msg, fds, flags, _ = socket.recv_fds(s, 1024, 1)
            try:
                self.assertEqual((msg, flags, len(fds)), (b"OK " + line, 0, 1))
                m = mmap.mmap(fds[0], 0, access=mmap.ACCESS_WRITE)
                self.addCleanup(m.close)
                return m
            finally:
                for fd in fds:
                    os.close(fd)

    def fill(self, s, pool, mapping, start, data):
        key = f"{IDENTITY} {pool} {start} {len(data)}\n".encode()
        self.exchange(s, b"BEGIN1 " + key)
        mapping[start:start+len(data)] = data
        self.exchange(s, b"COMMIT1 " + key)

    def test_python_client(self):
        from direct_stream import Keeper
        client = Keeper(self.path, ABI, GEN)
        try:
            client.map_hosts({"cpu": 16, "shared": 32})
            client.write("cpu", 8, b"abcdefgh")
            client.write("shared", 0, bytearray(b"s"*32))
            for i in reversed(range(COUNT)):
                client.write("gpu", i*BLOCK, bytearray([i+1])*BLOCK)
            client.write("cpu", 0, b"01234567")
            client.seal()
            self.assertFalse(client.views)
        finally:
            client.close()
        self.mount("cpu", b"01234567abcdefgh")
        self.mount("shared", b"s"*32)
        self.mount("gpu", b"".join(bytes([i+1])*BLOCK for i in range(COUNT)))

    def test_transactions(self):
        key = f"{IDENTITY} cpu 0 8\n".encode()
        begin, commit = b"BEGIN1 " + key, b"COMMIT1 " + key
        cpu = self.mapped("cpu")
        with self.connect() as owner:
            self.exchange(owner, begin)
            self.reject(commit, b"reservation")
            self.reject(begin, b"overlap")
            self.exchange(owner, commit.replace(b"cpu", b"shared"), expected=b"ERR reservation\n")
        with self.connect() as s:
            self.exchange(s, begin)
            s.shutdown(socket.SHUT_WR)
            self.assertEqual(s.recv(1), b"")
        with self.connect() as s:
            self.fill(s,"cpu",cpu,0,b"12345678")
            self.reject(begin,b"overlap")
            self.exchange(s, commit, expected=b"ERR reservation\n")
        self.reject(f"MAP1 {IDENTITY} gpu\n".encode(), b"map")
        self.reject(f"BEGIN1 {IDENTITY} gpu 0 1\n".encode(), b"mapped-pool")
        self.reject(frame(0, b"x", "cpu"), b"write-pool")
        self.reject(frame(0, b"x", "shared"), b"write-pool")

    def test_out_of_order_and_idle(self):
        # Neither an idle connection nor a client with a partial body can
        # block a different writer or let it overlap a pending interval.
        chunks = [bytes([n+1])*BLOCK for n in range(COUNT)]
        with self.connect() as idle, self.connect() as slow:
            cpu = self.mapped("cpu")
            self.fill(idle,"cpu",cpu,8,b"abcdefgh")
            self.fill(idle,"shared",self.mapped("shared"),0,b"s"*32)
            line = frame(0, chunks[0])
            slow.sendall(line[:3])
            slow.sendall(line[3:] + chunks[0][:23])
            def sender(indices):
                with self.connect() as s:
                    for i in indices:
                        self.exchange(s, frame(i*BLOCK, chunks[i]), chunks[i])
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                list(pool.map(sender, [(7, 3, 1), (4, 2), (5, 6)]))
            self.reject(frame(1, b"z"), b"overlap")
            self.reject(f"SEAL1 {IDENTITY}\n".encode(), b"incomplete")
            self.exchange(slow, b"", chunks[0][23:], b"OK " + line)
            self.fill(idle,"cpu",cpu,0,b"01234567")
            self.reject(frame(8, b"x", "gpu"), b"overlap")
            with self.connect() as s:
                self.exchange(s, f"SEAL1 {IDENTITY}\n".encode())
            self.exchange(idle, frame(0, b"x"), expected=b"ERR sealed\n")
        self.mount("gpu", b"".join(chunks))
        self.mount("cpu", b"01234567abcdefgh")
        self.mount("shared", b"s"*32)
        self.reject(f"MAP1 {IDENTITY} shared\n".encode(), b"map")

    def test_rollback_and_protocol_errors(self):
        data = b"a"*BLOCK
        self.reject(f"MOUNT1 {IDENTITY} cpu\n".encode(), b"unsealed")
        self.reject(b"SEAL1 wrong identity\n", b"identity")
        self.reject(frame(COUNT*BLOCK, b"a"), b"bounds")
        self.reject(frame(0, data)[:-1]+b" "+b"0"*64+b"\n", b"operation")
        with self.connect() as s:
            s.sendall(frame(0, data)+data[:-1])
            s.shutdown(socket.SHUT_WR)
            self.assertEqual(s.recv(128), b"ERR short\n")
        with self.connect() as s:
            self.exchange(s, frame(0, data), data)
            self.exchange(s, frame(BLOCK, data), data)
        self.reject(b"a"*1024, b"header")
        self.reject(f"SEAL1 {IDENTITY}\n".encode(), b"incomplete")

    def test_production_identity_cannot_use_cpu_fixture(self):
        p = subprocess.run([EXE, self.path+"2", ABI, GEN, "cuda", *POOLS],
                           capture_output=True, timeout=3)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(b"direct1-layout", p.stderr)


if __name__ == "__main__":
    unittest.main()
