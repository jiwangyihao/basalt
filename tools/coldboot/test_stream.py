import contextlib
import hashlib
import io
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pack_stream as ps


class Fragments:
    def __init__(self, raw):
        self.src = io.BytesIO(raw)

    def read(self, n):
        return self.src.read(min(n, 8191))


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.n = 2 * 65536 + 29
        rng = np.random.default_rng(506)
        self.rows = rng.bytes(self.n * 144)
        self.raw = b"GGUF" + bytes(316) + self.rows
        self.mask = rng.random(self.n) < 0.45
        self.bits = np.packbits(self.mask, bitorder="little").tobytes()

    def pack(self, src, hook=lambda _: None):
        with contextlib.ExitStack() as stack:
            _, _, fds = ps.assemble(stack, src, self.bits, self.root, 1,
                                    n=self.n, h=int(self.mask.sum()), cold_layout={"kind":"original"},expected=hashlib.sha256(self.raw).hexdigest(), fail=hook)
            return [hashlib.sha256(os.pread(fd, os.fstat(fd).st_size, 0)).digest()
                    for fd in (fds[0], fds[2], fds[3])]

    def expected(self):
        rows = np.frombuffer(self.rows, np.uint8).reshape(-1, 144)
        directory = np.zeros(self.n, "<u4")
        directory[self.mask] = np.arange(self.mask.sum(), dtype="<u4") | 0x80000000
        directory[~self.mask] = np.arange((~self.mask).sum())
        pad = lambda b: b.ljust(ps.up(len(b)), bytes(1))
        hot = pad(directory.tobytes()) + pad(rows[self.mask].tobytes())
        plain = rows[~self.mask].tobytes()
        cold = b"".join(plain[i:i+4032].ljust(4096, bytes(1)) for i in range(0, len(plain), 4032))
        return [hashlib.sha256(x).digest() for x in (hot, cold, pad(self.raw[:320]))]

    def test_short_reads_and_overlap(self):
        second = threading.Event()
        writing = threading.Event()
        class Source(Fragments):
            def read(inner, n):
                if inner.src.tell() == 320 + 65536 * 144:
                    second.set()
                    self.assertTrue(writing.wait(5))
                return super().read(n)
        def checkpoint(_):
            self.assertTrue(second.wait(5))
            writing.set()
        with patch.object(os, "fdatasync", side_effect=AssertionError):
            self.assertEqual(self.pack(Source(self.raw), checkpoint), self.expected())

    def test_pipe(self):
        reader, writer = os.pipe()
        def send():
            with os.fdopen(writer, "wb") as out:
                out.write(self.raw)
        thread = threading.Thread(target=send)
        thread.start()
        try:
            with os.fdopen(reader, "rb", buffering=0) as src:
                self.assertEqual(self.pack(src), self.expected())
        finally:
            thread.join(5)
        self.assertFalse(thread.is_alive())

    def test_disconnect_cleanup(self):
        for data in (b"GG", self.raw[:-1], self.raw + b"x"):
            with self.assertRaises(ValueError):
                self.pack(Fragments(data))
            self.assertFalse((self.root / "gen-1").exists())
        class Broken(Fragments):
            def read(inner, n):
                if inner.src.tell() > 10000000:
                    raise ConnectionResetError
                return super().read(n)
        with self.assertRaises(ConnectionResetError):
            self.pack(Broken(self.raw))
        self.assertFalse((self.root / "gen-1").exists())

    def test_corrupt_equal_length(self):
        corrupted = bytearray(self.raw)
        corrupted[-1] ^= 1
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.pack(Fragments(corrupted))
        self.assertFalse((self.root / "gen-1").exists())

    def test_budget(self):
        with patch("split.available", return_value=1), patch.object(os,"memfd_create") as alloc:
            with self.assertRaisesRegex(MemoryError, "available=1"):
                self.pack(Fragments(self.raw))
            alloc.assert_not_called()
        reserve = 8192 * ps.MIB
        size = ((self.n-int(self.mask.sum())+27)//28)*4096
        from types import SimpleNamespace
        free = SimpleNamespace(f_bavail=size + reserve + 8191, f_frsize=1)
        with patch.object(os, "statvfs", return_value=free):
            with self.assertRaisesRegex(ValueError, "disk safety floor"):
                self.pack(Fragments(self.raw))
        self.assertFalse((self.root / "gen-1").exists())
        with patch("pack_stream.room", wraps=ps.room) as room:
            self.pack(Fragments(self.raw))
        self.assertEqual(room.call_args_list[0].args[1], size + reserve + 8192)
        self.assertGreaterEqual(room.call_count, 2)

    def test_receipt_and_lease(self):
        import json, subprocess, sys, lease
        with contextlib.ExitStack() as stack:
            h = int(self.mask.sum())
            sha = hashlib.sha256(self.raw).hexdigest()
            rec, env, fds = ps.assemble(stack, io.BytesIO(self.raw), self.bits, self.root, 7,
                                        n=self.n, h=h, cold_layout={"kind":"original"},expected=sha)
            self.assertEqual(json.loads((self.root/"gen-7/verified.json").read_text()),rec)
            self.assertEqual(rec["sha256"], sha)
            self.assertEqual(rec["source_bytes"], len(self.raw))
            self.assertEqual(rec["resident_bytes"], ps.up(self.n*4)+ps.up(h*144))
            path = os.path.relpath(self.root/"lease")
            worker = subprocess.Popen([sys.executable,"-B",str(Path(lease.__file__).resolve()),"hold",path],
                                      pass_fds=fds,env=dict(os.environ,**env),stderr=subprocess.PIPE)
            try:
                self.assertEqual(worker.stderr.readline().strip(),b"SPLIT_READY 7")
                with patch.object(lease,"N",self.n), patch.object(lease,"H",h), patch.dict(os.environ):
                    with self.assertRaises(ValueError):
                        lease.receive(path,8)
                    lease.receive(path,7)
                    d,alias,c,_,_,_ = map(int,os.environ["BASALT_ENGRAM_SPLIT"].split(":"))
                    p = int(os.environ["BASALT_ENGRAM_PREFIX"])
                    for fd in (d,alias,c,p):stack.callback(os.close,fd)
                    self.assertTrue(os.path.samestat(os.fstat(d),os.fstat(alias)))
                    self.assertEqual(os.pread(p,320,0),self.raw[:320])
                    self.assertEqual(os.pread(c,4096,0),os.pread(fds[2],4096,0))
            finally:
                worker.terminate();worker.wait(timeout=5);worker.stderr.close()
