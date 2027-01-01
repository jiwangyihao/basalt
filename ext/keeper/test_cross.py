"""Real loopback peers, disk mirror and production lease client; no GPU required."""
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import unittest

from ext.keeper.test_kv import disk_tmp

ROOT = Path(__file__).resolve().parents[2]
MODEL = hashlib.sha256(b"a").hexdigest()
INDEX = "/kv/index?model_fingerprint=" + MODEL


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(fn):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            if fn():
                return
        except OSError:
            pass
        time.sleep(.02)
    raise AssertionError("peer not ready")


class Exchange(unittest.TestCase):
    def setUp(self):
        tmp = disk_tmp()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.token = secrets.token_hex(24)
        self.file = self.root / "credential"
        self.file.write_text(self.token)
        self.file.chmod(0o600)
        weight = socket.socket(socket.AF_UNIX)
        self.addCleanup(weight.close)
        self.weight = str(self.root / "weight")
        weight.bind(self.weight)
        self.probe = self.root / "probe"
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", ROOT / "include",
                        ROOT / "ext/keeper/kv_probe.cpp", "-Wl,--wrap=connect", "-o", self.probe], check=True)

    def request(self, p, path=INDEX, token=None, data=None):
        conn = http.client.HTTPConnection("127.0.0.1", p, timeout=4)
        headers = {"Authorization": "Bearer " + (token or self.token)}
        if data is not None:
            headers["X-KV-Sha256"] = hashlib.sha256(data).hexdigest()
        try:
            conn.request("GET" if data is None else "PUT", path, data, headers)
            with conn.getresponse() as r:
                return r.status, r.read()
        finally:
            conn.close()

    def launch(self, name, p, *args):
        root = self.root / name
        root.mkdir(exist_ok=True)
        local = [str(root / "sock"), self.weight] if name != "host" else ["--mirror-dir", str(root)]
        child = subprocess.Popen([sys.executable, ROOT / "ext/keeper/kv_keeper.py", *local,
                                  "--port", str(p), "--bearer-token-file", self.file, *args])
        self.addCleanup(child.wait, 5)
        self.addCleanup(child.terminate)
        until(lambda: self.request(p, token="bad")[0] == 401)
        return child

    def lease(self, name, op, size, rc=0):
        env = dict(os.environ, BASALT_KV_SOCKET=str(self.root / name / "sock"))
        result = subprocess.run([self.probe, op, "1", "a", str(size)], env=env, timeout=20)
        self.assertEqual(result.returncode, rc)

    def exchange(self, size):
        host, a, b, c = (port() for _ in range(4))
        urls = [f"http://127.0.0.1:{p}" for p in (a, host)]
        mirror = self.launch("host", host)
        old = self.launch("a", a, "--mirror-url", urls[1])
        self.lease("a", "put", size)
        until(lambda: self.request(host)[0] == 200)
        row, = json.loads(self.request(a)[1])
        self.assertEqual(set(row), {"prefix_hash", "length", "sha256"})
        self.assertEqual(row["length"], 450000)
        self.assertEqual(self.request(a, INDEX.replace(MODEL, "0" * 64))[0], 404)
        self.assertEqual(self.request(a, "/kv/" + MODEL + "/" + row["prefix_hash"] + "/450000", data=b"!")[0], 405)
        self.assertNotIn(self.token.encode(), self.request(a)[1])
        if size == 4096:
            payload, = (self.root / "host").iterdir()
            self.assertEqual(payload.read_bytes(), b"Z" * size)
        self.assertEqual(self.request(a, token="bad"), (401, b""))
        mirror.terminate()
        mirror.wait(5)
        for name, p in (("b", b), ("c", c)):
            if name == "c":
                old.kill()
                self.assertEqual(old.wait(5), -9)
                self.launch("host", host)
            start = time.monotonic()
            self.launch(name, p, "--model-fingerprint", MODEL, "--peer-urls", *urls)
            until(lambda: self.request(p)[0] == 200)
            elapsed = time.monotonic() - start
            before = time.monotonic()
            self.lease(name, "get", size)
            print(name, size, "transfer_s", round(elapsed, 3), "MB/s", round(size / elapsed / 1e6, 2),
                  "lease_s", round(time.monotonic() - before, 3))
            self.assertFalse(list((self.root / name).glob(".part-*")))

    def test_large(self):
        self.exchange(414000000)

    def test_small(self):
        self.exchange(4096)

    def test_faults(self):
        data = b"Z" * 4096
        digest = hashlib.sha256(data).hexdigest()
        prefix = hashlib.sha256(bytes([1, 0, 0, 0]) * 450000).hexdigest()
        index = json.dumps([dict(prefix_hash=prefix, length=450000, sha256=digest)]).encode()
        seen = threading.Event()

        class Fault(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == INDEX:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(index)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-KV-Sha256", digest)
                self.end_headers()
                if self.server.mode == "timeout":
                    seen.set()
                    time.sleep(.6)
                    return
                self.wfile.write(data[:17] if self.server.mode == "short" else b"!" * len(data))
                seen.set()

        fault = HTTPServer(("127.0.0.1", 0), Fault)
        self.addCleanup(fault.server_close)
        self.addCleanup(fault.shutdown)
        threading.Thread(target=fault.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{fault.server_port}"
        for mode in ("short", "corrupt", "timeout", "offline"):
            fault.mode = mode
            seen.clear()
            p = port()
            peer = url if mode != "offline" else f"http://127.0.0.1:{port()}"
            child = self.launch(mode, p, "--timeout", "0.25", "--stream-timeout", "0.25",
                                "--model-fingerprint", MODEL, "--peer-urls", peer)
            if mode != "offline":
                self.assertTrue(seen.wait(3))
            start = time.monotonic()
            self.lease(mode, "get", len(data), 1)
            ms = (time.monotonic() - start) * 1000
            self.assertLess(ms, 250)
            until(lambda: not list((self.root / mode).glob(".part-*")))
            self.assertEqual(self.request(p)[0], 404)
            self.assertIsNone(child.poll())
            print(mode, "miss_ms", round(ms, 2))

    def test_demand(self):
        a, b = port(), port()
        self.launch("a", a)
        self.lease("a", "put", 4096)
        self.launch("b", b, "--prefetch", "0", "--model-fingerprint", MODEL,
                    "--peer-urls", f"http://127.0.0.1:{a}")
        def lengths():
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
                client.connect(str(self.root / "b/sock"))
                client.send(b"list " + MODEL.encode())
                return client.recv(128)
        until(lambda: lengths() == b"450000")
        self.assertEqual(self.request(b)[0], 404)
        self.lease("b", "get", 4096, 1)
        until(lambda: self.request(b)[0] == 200)
        self.lease("b", "get", 4096)

    def test_index_during_put(self):
        host = port()
        self.launch("host", host)
        path = f"/kv/{MODEL}/{1:064x}/450000"
        body = b"A" * (2 << 20)
        conn = http.client.HTTPConnection("127.0.0.1", host, timeout=5)
        self.addCleanup(conn.close)
        conn.putrequest("PUT", path)
        conn.putheader("Authorization", "Bearer " + self.token)
        conn.putheader("Content-Length", str(len(body)))
        conn.putheader("X-KV-Sha256", hashlib.sha256(body).hexdigest())
        conn.endheaders(body[:1 << 20])
        root = self.root / "host"
        until(lambda: any(root.glob(".part-*")))
        start = time.monotonic()
        self.assertEqual(self.request(host)[0], 404)  # no half-written entry
        self.assertEqual(self.request(host, path, data=b"winner")[0], 204)
        self.assertEqual(self.request(host)[0], 200)
        print("concurrent index/PUT/index ms", round((time.monotonic() - start) * 1000, 2))
        conn.send(body[1 << 20:])
        with conn.getresponse() as response:
            self.assertEqual(response.status, 204)
        self.assertEqual(self.request(host, path), (200, b"winner"))
        self.assertEqual(len(list(root.iterdir())), 1)

    def test_lru(self):
        host = port()
        self.launch("host", host, "--quota-mib", "1")
        paths = [f"/kv/{MODEL}/{i:064x}/450000" for i in range(3)]
        data = b"Z" * 524288
        for path in paths[:2]:
            self.assertEqual(self.request(host, path, data=data)[0], 204)
        self.assertEqual(self.request(host, paths[0]), (200, data))
        self.assertEqual(self.request(host, paths[2], data=data)[0], 204)
        self.assertEqual(self.request(host, paths[1])[0], 404)
        self.assertEqual(self.request(host, paths[0])[0], 200)
