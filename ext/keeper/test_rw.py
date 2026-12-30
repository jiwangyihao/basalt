import mmap
import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

from pages import evicted, page_ranges


class PageTest(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(page_ranges([(1, 1, 12286)], 12288), [(4096, 4096)])
        self.assertEqual(page_ranges([(1, 1, 4096)], 8192), [])
        with self.assertRaises(ValueError):
            page_ranges([(1, 0, 4096), (2, 4095, 1)], 8192)

    def test_restore_after_failure(self):
        fd = os.memfd_create("pool", os.MFD_CLOEXEC)
        self.addCleanup(os.close, fd)
        data = os.urandom(12288)
        self.assertEqual(os.write(fd, data), len(data))
        blocks = os.fstat(fd).st_blocks
        with tempfile.TemporaryDirectory() as tmp, mmap.mmap(fd, len(data), access=mmap.ACCESS_READ) as view:
            self.assertEqual(view[:], data)
            with self.assertRaisesRegex(RuntimeError, "worker exited"):
                with evicted(fd, [(1, 1, len(data)-2)], Path(tmp)/"backup") as n:
                    self.assertEqual(n, 4096)
                    self.assertLess(os.fstat(fd).st_blocks, blocks)
                    self.assertEqual(view[:], data[:4096]+bytes(4096)+data[8192:])
                    raise RuntimeError("worker exited")
            self.assertEqual(view[:], data)
            self.assertEqual(os.fstat(fd).st_blocks, blocks)

    def test_client(self):
        fd = os.memfd_create("pool", os.MFD_CLOEXEC)
        self.addCleanup(os.close, fd)
        data = os.urandom(12288)
        os.write(fd, data)
        with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as server:
            path = tmp + "/socket"
            server.bind(path)
            server.listen(1)
            server.settimeout(3)
            with subprocess.Popen([str(Path(__file__).resolve().with_name("test_mount"))],
                                  env=dict(os.environ, BASALT_KEEPER_SOCKET=path), stdout=subprocess.PIPE) as client:
                with server.accept()[0] as conn:
                    self.assertEqual(conn.recv(512), b"MOUNT k1124 test cpu\n")
                    socket.send_fds(conn, [b"OK MOUNT k1124 test cpu memfd 12288 12288\n"], [fd])
                self.assertEqual(client.communicate(timeout=3)[0], data)
                self.assertEqual(client.returncode, 0)
