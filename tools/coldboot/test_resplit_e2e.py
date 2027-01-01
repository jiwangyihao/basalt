"""Real host Keeper, KV lease and Hot50 processes; small geometry, no GPU or network."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import coldboot_formal as formal
import cold_layout as cl
import direct_stream
import lease
import split

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
KEEP = ROOT / "ext/keeper"
N, H = 65565, 30000
GEN = 7
ABI = formal.direct.ABI
POOLS = {"cpu": 16, "shared": 32}


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
    proc.wait(timeout=10)


def ready(path, proc):
    end = time.monotonic() + 15
    while not path.is_socket():
        if proc.poll() is not None or time.monotonic() > end:
            raise RuntimeError(f"socket unavailable: {path.name} rc={proc.poll()}")
        time.sleep(.01)


class Resplit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/var/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("BASALT_")}
        (root / "keeper").mkdir(mode=0o700)
        self.sock = root / "keeper/s"
        self.hot = root / "hot.sock"
        self.kv = root / "kv-cache/lease.sock"
        self.kv.parent.mkdir(mode=0o700)
        self.env.update(BASALT_KV_SOCKET=str(self.kv), BASALT_KV_MIB="16")
        subprocess.run(["g++", "-x", "c++", "-std=c++17", "-O2", "-DKEEPER_DIRECT_TEST",
                        KEEP / "keeper.cu", "-o", root / "keeper-test"], check=True)
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", ROOT / "include", KEEP / "kv_probe.cpp",
                        "-Wl,--wrap=connect", "-o", root / "probe"], check=True)
        block = (1 << 20) + 13
        self.weight = self.spawn([root / "keeper-test", self.sock, ABI, str(GEN), "cuda",
                                  f"gpu:gpu:{8 * block}", "cpu:host:16", "shared:file:32"])
        ready(self.sock, self.weight)
        client = direct_stream.Keeper(str(self.sock), ABI, str(GEN))
        try:
            client.map_hosts(POOLS)
            client.write("cpu", 0, b"x" * 16)
            client.write("shared", 0, b"s" * 32)
            for i in range(8):
                client.write("gpu", i * block, bytearray([i + 1]) * block)
            client.seal()
        finally:
            client.close()
        self.cache = self.spawn([sys.executable, ROOT / "serve/kv_keeper.py", self.kv, self.sock])
        ready(self.kv, self.cache)
        self.raw = b"GGUF" + bytes(316) + np.random.default_rng(13206).bytes(N * 144)
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.probe("put")
        self.identity = self.pools()
        self.stack = stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(split, N=N, H=H, SHA=self.digest))
        stack.enter_context(patch.multiple(lease, N=N, H=H))
        stack.enter_context(patch.multiple(formal, POOLS=POOLS, SOURCE=len(self.raw),
            HOT=split.up(N * 4) + split.up(H * 144), COLD=((N-H+27)//28)*4096))

    def spawn(self, cmd, **kwargs):
        proc = subprocess.Popen(cmd, env=self.env, cwd=ROOT, **kwargs)
        self.addCleanup(stop, proc)
        return proc

    def probe(self, op):
        subprocess.run([self.root / "probe", op, "1", self.digest, "1048576"],
                       env=self.env, timeout=15, check=True)

    def pools(self):
        self.assertIsNone(self.weight.poll())
        self.assertIsNone(self.cache.poll())
        self.probe("get")
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(str(self.sock))
            client.sendall(f"MOUNT1 {ABI} {GEN} shared\n".encode())
            _, (fd,), _, _ = socket.recv_fds(client, 1024, 1)
            with os.fdopen(fd, "rb") as shared:
                self.assertEqual(os.pread(shared.fileno(), 32, 0), b"s" * 32)
                inode = os.fstat(fd).st_ino
        files = Path(f"/proc/{self.cache.pid}/fd")
        kv, = [p.stat().st_ino for p in files.iterdir() if os.readlink(p).startswith(str(self.kv.parent / "tmp"))]
        return self.weight.pid, inode, self.cache.pid, kv

    def layout(self, offset):
        mask = (np.arange(N) + offset) % N < H
        path = self.root / f"mask-{offset}"
        path.write_bytes(np.packbits(mask, bitorder="little").tobytes())
        slots = np.full(N, cl.HOT, "<u4")
        slots[~mask] = np.arange(N-H, dtype="<u4")[::-1]
        out = self.root / f"map-{offset}"
        slots.tofile(out)
        return dict(mask=path, mask_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    cold_layout=dict(kind="reordered", path=str(out), sha256=hashlib.sha256(slots).hexdigest()))


    def command(self, c, store, hot, snapshot):
        args = self.pack_cmd(c, store, hot, snapshot)
        # Import after binding the fixture geometry, including default arguments.
        script = (f"import sys; sys.path.insert(0, {str(HERE.parent)!r}); import split; "
                  f"split.N={N}; split.H={H}; split.SHA={self.digest!r}; import pack_stream; pack_stream.main()")
        return formal.PY + ["-c", script] + args[len(formal.PY)+1:]

    def check_rows(self, proc, layout):
        env = {}
        lease.receive(self.hot, GEN, owner=proc.pid, env=env)
        d, h, cold = map(int, env["BASALT_ENGRAM_SPLIT"].split(":")[:3])
        with contextlib.ExitStack() as stack:
            for fd in (d, h, cold, int(env["BASALT_ENGRAM_PREFIX"])):
                stack.callback(os.close, fd)
            idx = np.frombuffer(os.pread(d, N * 4, 0), "<u4")
            flags = idx >= (1 << 31)
            expected = np.fromfile(layout["cold_layout"]["path"], "<u4")
            np.testing.assert_array_equal(flags, expected == cl.HOT)
            np.testing.assert_array_equal(idx[~flags], expected[~flags])
            hot = np.frombuffer(os.pread(h, H * 144, split.up(N * 4)), "V144")
            pages = np.frombuffer(os.pread(cold, formal.COLD, 0), np.uint8).reshape(-1, 4096)
            rows = pages[:, :4032].copy().view("V144").ravel()
            logical = np.frombuffer(self.raw, "V144", offset=320)
            np.testing.assert_array_equal(hot[idx[flags] & 0x7fffffff], logical[flags])
            np.testing.assert_array_equal(rows[idx[~flags]], logical[~flags])
            return os.fstat(d).st_ino

    def initial(self):
        self.pack_cmd = formal.pack_command
        c = dict(root=self.root, gen=GEN, port=0, reserve_mib=1, engram_workers=1,
                 engram_url="fixture", **self.layout(0))
        store = self.root / "store"
        proc = self.spawn(self.command(c, store, self.hot, None), stdin=subprocess.PIPE)
        with proc.stdin:
            proc.stdin.write(self.raw)
        ready(self.hot, proc)
        inode = self.check_rows(proc, c)
        self.assertEqual(self.identity, self.pools())
        return c, proc, inode

    def test_empty_root(self):
        import signal
        root = self.root / "fresh"
        self.pack_cmd = formal.pack_command
        c = dict(root=root, gen=GEN, port=0, reserve_mib=1, workers=1, engram_workers=1,
                 trunk_url="fixture", engram_url="fixture", table="fixture", **self.layout(0))
        keeper = self.root / "keeper-standalone"
        keeper.symlink_to(self.root / "keeper-test")
        meta = dict(payload_bytes_total=48, hash_bytes_total=48, experts_s=0, shared_s=0,
                    coalesced_batches=0, elapsed_s=0)
        loader = self.root / "direct.py"
        loader.write_text("import pathlib,sys\npathlib.Path(sys.argv[2], 'stream_meta.json').write_text("
                          + repr(json.dumps(meta)) + ")\n")
        def prepare(config):
            plan = dict(keeper_args_shared_file=[f"gpu:gpu:{8*((1 << 20)+13)}", "cpu:host:16", "shared:file:32"])
            return plan, cl.preflight(c["cold_layout"], c["mask"].read_bytes(), N, H, mask_sha256=c["mask_sha256"])
        def pump(url, pipe, **kwargs):
            with pipe:
                pipe.write(self.raw)
                kwargs["progress"](len(self.raw))
        def healthy(port):
            signal.raise_signal(signal.SIGUSR1)
            return True
        real = subprocess.Popen
        owners = []
        def spawn(*args, **kwargs):
            proc = real(*args, **kwargs)
            self.addCleanup(stop, proc)
            owners.append(proc)
            return proc
        resources = dict(sm="12.0", gpu_free=1 << 38, gpu_used=0, ram_available=1 << 38, disk_free=1 << 38)
        prior = signal.getsignal(signal.SIGUSR1)
        self.addCleanup(signal.signal, signal.SIGUSR1, prior)
        with patch.dict(os.environ), patch.object(subprocess, "Popen", spawn), patch.multiple(
                formal, KEEP=self.root, POOLS=dict(POOLS, gpu=8*((1 << 20)+13)),
                preflight=prepare, validate_meta=lambda *a: None,
                resources=lambda _: resources, healthy=healthy, pump=pump, pack_command=self.command,
                service=lambda *a: [sys.executable, "-c", "import time; time.sleep(20)"]):
            formal.launch(c)
        report = json.loads((root / "receipt.json").read_text())
        self.assertTrue(report["detached"])
        self.assertEqual(report["engram"]["mask_sha256"], c["mask_sha256"])
        self.hot = root / "hot.sock"
        self.check_rows(next(p for p in owners if p.pid == report["pids"]["hot"]), c)

    def test_rebuild(self):
        import signal
        c, old, inode = self.initial()
        receipt = self.root / "receipt.json"
        meta = dict(abi=ABI, gen=str(GEN), payload_bytes_total=48, hash_bytes_total=48)
        (self.root / "keeper/stream_meta.json").write_text(json.dumps(meta))
        rec = json.loads((self.root / f"store/gen-{GEN}/verified.json").read_text())
        receipt.write_text(json.dumps(dict(generation=GEN, port=0, direct1=meta, engram=rec,
            pids=dict(keeper=self.weight.pid, hot=old.pid), loaded=False)))
        def preflight(config):
            return {}, cl.preflight(config["cold_layout"], config["mask"].read_bytes(), N, H,
                                    mask_sha256=config["mask_sha256"])
        def pump(url, pipe, **kwargs):
            with pipe:
                pipe.write(self.raw[:1000] if url == "broken" else self.raw)
                if url == "broken":
                    raise ConnectionResetError("test interruption")
        marker = self.root / "ready"
        def service(config, meta, path, env):
            marker.unlink(missing_ok=True)
            env["BASALT_KV_SOCKET"] = str(self.kv)
            script = ("import os, sys, subprocess, time, pathlib; "
                      "assert os.stat(sys.argv[1]).st_size > 0; "
                      "subprocess.run(sys.argv[3:], check=True); "
                      "pathlib.Path(sys.argv[2]).touch(); time.sleep(20)")
            return [sys.executable, "-c", script, path, marker, self.root / "probe", "get", "1", self.digest, "1048576"]
        def healthy(port):
            if not marker.exists():
                return False
            signal.raise_signal(signal.SIGUSR1)
            return True
        original_stream = formal.stream_hot
        def stream(*args):
            try:
                return original_stream(*args)
            finally:
                if "hot" in args[4]:
                    self.new = args[4]["hot"]
                    self.addCleanup(stop, self.new)
        self.stack.enter_context(patch.multiple(formal, preflight=preflight, validate_meta=lambda *a: None,
            pump=pump, pack_command=self.command, service=service, healthy=healthy, stream_hot=stream))
        with patch.object(formal, "pump", side_effect=AssertionError("unexpected download")):
            formal.launch(c)
        self.assertEqual(self.check_rows(old, c), inode)
        self.assertEqual(self.identity, self.pools())
        new = dict(c, **self.layout(1234))
        with self.assertRaises(ValueError):
            formal.launch(dict(new, mask_sha256="0" * 64))
        self.assertIsNone(old.poll())
        saved = receipt.read_bytes()
        with self.assertRaises(ConnectionResetError):
            formal.launch(dict(new, engram_url="broken"))
        old.wait(timeout=5)
        self.assertFalse(self.hot.exists())
        self.assertEqual(receipt.read_bytes(), saved)
        self.assertEqual(self.pools(), self.identity)
        formal.launch(new)
        updated = json.loads(receipt.read_bytes())
        self.assertEqual(updated["pids"]["hot"], self.new.pid)
        self.assertEqual(updated["engram"]["mask_sha256"], new["mask_sha256"])
        self.assertEqual(updated["engram"]["layout_sha256"], new["cold_layout"]["sha256"])
        self.assertEqual(updated["stage"], "ready")
        self.assertTrue(updated["detached"])
        new_inode = self.check_rows(self.new, new)
        self.assertNotEqual(inode, new_inode)
        self.assertEqual(self.pools(), self.identity)
        print("stable weight PID/inode, KV PID/inode", self.identity, "hot inodes", inode, new_inode)
