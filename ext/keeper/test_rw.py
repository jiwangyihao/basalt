import mmap
import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

class MountTest(unittest.TestCase):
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
