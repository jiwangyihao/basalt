"""Offline CR11 transport and real Python parent/child boundary. No live HTTPS."""
import fcntl
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.heldout import panel_capture as sender
from serve.engine.process import ProcessEngine
from serve.engine.vision_env import child_env
from serve.engine.lifeline import engine_fds

BODY = struct.pack("<8I", 0x43523131, 1, 1, 0, 0, 1, 1, 0x80000001)
ORIGIN = "https://example.invalid"


def response(status, delay=""):
    result = Mock(status=status)
    result.read.return_value = b'{"ok":true}'
    result.getheader.return_value = delay
    return result


class Delivery(unittest.TestCase):
    def setUp(self):
        self.fd, self.writer = os.pipe()
        for fd in (self.fd, self.writer):
            self.addCleanup(os.close, fd)
        self.tokens = sender.IngestTokens(self.fd)
        self.sender = sender.Sender(ORIGIN, self.tokens)
        self.connect = self.enterContext(patch.object(sender.http.client, "HTTPSConnection"))
        self.conn = self.connect.return_value
        self.conn.getresponse.return_value = response(200)
        self.enterContext(patch.object(sender.ssl, "create_default_context"))

    def token(self, token):
        os.write(self.writer, token.encode()+bytes([10]))

    def test_empty_partial_rotate_twice(self):
        self.assertFalse(self.sender.deliver(BODY))
        self.connect.assert_not_called()
        os.write(self.writer,b"fi")
        self.assertIsNone(self.tokens.latest())
        for name in ("rst", "second", "third"):
            self.token(name)
            self.assertTrue(self.sender.deliver(BODY))
        self.assertEqual([c.args[3]["Authorization"] for c in self.conn.request.call_args_list],
                         ["Bearer first", "Bearer second", "Bearer third"])

    def test_idempotent_retry(self):
        self.token("first")
        self.conn.getresponse.side_effect = [response(429), response(503), response(200)]
        self.assertTrue(self.sender.deliver(BODY))
        self.assertEqual(len(self.conn.request.call_args_list), 3)
        for call in self.conn.request.call_args_list:
            self.assertEqual(call.args, self.conn.request.call_args_list[0].args)
            self.assertEqual(call.args[:3], ("POST", "/api/telemetry/engram_cooccur", BODY))

    def test_disconnect_bounded_then_recover(self):
        self.token("first")
        self.conn.request.side_effect = OSError("offline")
        self.assertFalse(self.sender.deliver(BODY))
        self.assertEqual(self.conn.request.call_count, 3)
        self.conn.request.side_effect = None
        self.assertTrue(self.sender.deliver(BODY))
        self.assertEqual(self.conn.request.call_args.args[3]["X-CR11-Seq"], "1")

    def test_401_no_resend_before_rotation(self):
        self.token("first")
        self.conn.getresponse.side_effect = [response(401),response(200)]
        self.assertFalse(self.sender.deliver(BODY))
        self.assertFalse(self.sender.deliver(BODY))
        self.assertEqual(self.conn.request.call_count, 1)
        self.token("second")
        self.assertTrue(self.sender.deliver(BODY))

    def test_reject_non_cr11(self):
        self.token("first")
        for body in (b"", b"Rcounter", b"E", BODY[:-1], BODY[:-4]+bytes(4)):
            self.assertFalse(self.sender.deliver(body))
        self.connect.assert_not_called()

    def test_security_and_fail_open(self):
        for url in ("http://example.invalid", ORIGIN+"?token", ORIGIN+"/path", "https://user@example.invalid"):
            with self.assertRaises(ValueError): sender.panel_host(url)
        self.token("first")
        self.conn.getresponse.side_effect = [response(409),response(503,"10")]
        self.assertFalse(self.sender.deliver(BODY))
        self.assertFalse(self.sender.deliver(BODY))
        self.assertEqual(self.conn.request.call_count,2)

    def test_parent_pipe(self):
        env = self._env()
        with patch.dict(os.environ,env):
            engine = self._launch(child_env({}))
        self.assertEqual(engine_fds(env)["pass_fds"], self.leases)
        for i,name in enumerate((None, "one", "two", "three")):
            if name: self.token(name)
            self.assertEqual(list(engine.generate([1], 1, {}, threading.Event())), [120])
        self.assertEqual([c.args[3]["Authorization"] for c in self.conn.request.call_args_list],
                         ["Bearer one", "Bearer two", "Bearer three"])

    def test_missing_mask_does_not_break_engine(self):
        env = self._env()
        del env["BASALT_TELEMETRY_MASK_FD"]
        env["TEST_DISABLED"]="1"
        self._launch(env)
        self.connect.assert_not_called()

    def _env(self):
        mask = os.memfd_create("mask", os.MFD_ALLOW_SEALING)
        self.addCleanup(os.close,mask)
        os.write(mask,b"mask")
        fcntl.fcntl(mask,getattr(fcntl,"F_ADD_SEALS",1033),15)
        self.leases = tuple(os.memfd_create("lease") for _ in range(4))
        for fd in self.leases: self.addCleanup(os.close,fd)
        return dict(os.environ, BASALT_TELEMETRY_ON="1", BASALT_TELEMETRY_TOKEN_FD=str(self.fd),
                    BASALT_TELEMETRY_URL=ORIGIN, BASALT_TELEMETRY_MASK_FD=str(mask),
                    BASALT_DIRECT_LAYOUT="1", BASALT_ENGRAM_SPLIT=":".join(map(str,self.leases[:3])),
                    BASALT_ENGRAM_PREFIX=str(self.leases[3]), TEST_PIPE=os.readlink(f"/proc/self/fd/{self.fd}"))

    def _launch(self, env):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/"engine"
        path.write_text("#!"+sys.executable+" -B"+chr(10)+CHILD)
        path.chmod(0o700)
        engine = ProcessEngine(str(path), [], env=env)
        self.addCleanup(engine.close)
        return engine


CHILD = """
import socket, os, struct, sys
assert "BASALT_TELEMETRY_TOKEN_FD" not in os.environ and "BASALT_TELEMETRY_URL" not in os.environ
for fd in os.listdir("/proc/self/fd"):
    try: assert os.readlink("/proc/self/fd/"+fd) != os.environ["TEST_PIPE"]
    except FileNotFoundError: pass
for fd in os.environ["BASALT_ENGRAM_SPLIT"].split(":")+[os.environ["BASALT_ENGRAM_PREFIX"]]: os.fstat(int(fd))
if "TEST_DISABLED" in os.environ:
    assert "BASALT_CR11_FD" not in os.environ
else:
    assert os.pread(int(os.environ["BASALT_TELEMETRY_MASK_FD"]),4,0)==b"mask"
    sock=socket.socket(fileno=int(os.environ["BASALT_CR11_FD"]))
    sock.settimeout(3)
print("READY 4096 stop",flush=True)
seq=0
for line in sys.stdin:
    if line.startswith("QUIT"): break
    if line.startswith("GEN "):
        tag=struct.pack("<Q",seq)
        sock.sendall(tag+struct.pack("<8I",0x43523131,1,seq,0,0,1,1,0x80000001))
        assert sock.recv(9)==tag+bytes([seq>0])
        seq+=1
        print("T 120",flush=True)
        print("DONE 1 1 1 1 length 0 0 0",flush=True)
"""

if __name__ == "__main__":
    unittest.main()
