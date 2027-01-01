"""Real Linux FD leases; no GPU or production Keeper needed."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from serve import kv_keeper


def disk_tmp():
    for root in (tempfile.gettempdir(), "/var/tmp", os.getcwd()):
        if os.access(root, os.W_OK) and not kv_keeper.memory_fs(root):
            return tempfile.TemporaryDirectory(dir=root)
    raise unittest.SkipTest("disk-backed temporary directory required")


class Restart(unittest.TestCase):
    def test_ram_disk(self):
        shm = Path("/dev/shm")
        if not shm.is_dir() or not kv_keeper.memory_fs(shm):
            self.skipTest("no shared memory filesystem")
        with tempfile.TemporaryDirectory(dir=shm) as tmp, patch.dict(os.environ):
            os.environ.pop("BASALT_KV_SOCKET", None)
            os.environ.update(BASALT_KEEPER_SOCKET=tmp + "/weight", BASALT_KV_DIR=tmp)
            self.assertIsNone(kv_keeper.start())
            self.assertNotIn("BASALT_KV_SOCKET", os.environ)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_start(self):
        with disk_tmp() as tmp, socket.socket(socket.AF_UNIX) as weight, patch.dict(os.environ):
            os.environ.pop("BASALT_KEEPER_SOCKET", None)
            self.assertIsNone(kv_keeper.start())
            weight.bind(tmp + "/weight")
            os.environ.update(BASALT_KEEPER_SOCKET=tmp + "/weight", BASALT_KV_DIR="cache")
            child = kv_keeper.start()
            try:
                for _ in range(200):
                    if Path(os.environ["BASALT_KV_SOCKET"]).is_socket():
                        break
                    time.sleep(.01)
                self.assertIsNone(kv_keeper.start())
                self.assertIsNone(child.poll())
            finally:
                child.terminate()
                child.wait(5)

    def test_restart(self):
        root = Path(__file__).resolve().parents[2]
        with disk_tmp() as tmp, socket.socket(socket.AF_UNIX) as weight:
            probe = Path(tmp) / "probe"
            subprocess.run(["g++", "-std=c++17", "-O2", "-I", root / "include",
                            Path(__file__).with_name("kv_probe.cpp"), "-Wl,--wrap=connect", "-o", probe], check=True)
            path = str(Path(tmp) / "kv")
            weight.bind(path + ".weight")
            env = dict(os.environ, BASALT_KV_SOCKET=path, BASALT_KV_MIB="800")
            server = subprocess.Popen([sys.executable, root / "serve/kv_keeper.py", path, path + ".weight"], env=env)
            self.addCleanup(server.wait, 5)
            self.addCleanup(server.terminate)
            for _ in range(200):
                if Path(path).is_socket():
                    break
                time.sleep(.01)

            def run(op, key, expected=0, model="a"):
                t = time.monotonic()
                rc = subprocess.run([probe, op, str(key), model, "414000000"], env=env, timeout=10).returncode
                print(op, key, rc, round(time.monotonic() - t, 3))
                self.assertEqual(rc, expected)

            def files():
                return {f.stat().st_ino: f for f in Path(f"/proc/{server.pid}/fd").iterdir()
                        if str(os.readlink(f)).startswith(tmp + "/tmp")}

            run("put", 1)
            inode, = files()
            run("get", 1)
            self.assertIn(inode, files())
            run("partial", 2, -signal.SIGKILL)
            run("get", 2, 1)
            run("kill", 2, -signal.SIGKILL)
            run("get", 2)
            run("get", 2, 1, "b")
            run("get", 1)
            run("put", 3)
            run("get", 2, 1)
            run("get", 1)
            run("get", 3)
            with files()[inode].open("r+b") as f:
                self.assertEqual(f.read(4096), b"Z" * 4096)
                f.seek(0)
                f.write(b"!")
            run("get", 1, 1)
            run("get", 3)
            self.assertEqual(len(files()), 1)
            os.truncate(next(iter(files().values())), 1024)
            run("get", 3, 1)
            self.assertFalse(files())
            run("progress", 4)
            run("resume", 4)
            self.assertEqual(len(files()), 3)
            server.terminate()
            server.wait(5)
            run("get", 3, 1)
