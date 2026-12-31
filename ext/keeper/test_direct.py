"""Offline: python3 -B ext/keeper/test_direct.py."""
import copy
import hashlib
import json
import sys
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import direct
import direct_stream as stream


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.reader = cls.root / "reader"
        here = Path(__file__).resolve().parent
        subprocess.run(["g++", "-std=c++20", "-O2", "-I", str(here.parents[1]/"include"),
                        str(here / "test_direct.cpp"), "-ldl", "-o", str(cls.reader)], check=True)
        cls.manifest, cls.layout, cls.sections = stream.source_records()
        cls.route, cls.fixed = stream.build_direct_route()
        cls.mapping = cls.route.mapping(direct.ABI, "test", stream.LOGICAL).encode()

    def test_offsets_and_ledger(self):
        hot = {int(line.split()[0]) for line in direct.TABLE.read_bytes().splitlines()}
        ends = dict(cpu=0, gpu=0)
        for i, (old, new) in enumerate(zip(self.manifest["records"], self.fixed["records"], strict=True)):
            self.assertEqual(old[:5], new[:5])
            self.assertEqual(new[5], "gpu" if i in hot else old[5])
            self.assertEqual(new[6], ends[new[5]])
            ends[new[5]] += new[4]
        self.assertEqual(ends, dict(cpu=120193402368, gpu=76716943872))
        self.assertEqual(self.route.pools["shared"], 19200646767)
        self.assertEqual(self.route.layout, self.layout)
        self.assertEqual(self.route.geom, self.manifest["geometry"])
        self.assertEqual(self.route.pin, "9eaccd8ef741efde69795214e90ef5594f4cb8770bd15bd1324ffd178066a659")

    def test_direct_plan(self):
        plan = json.loads(subprocess.check_output(
            [sys.executable, "-ISB", direct.__file__, "--plan-only"], cwd=self.root, env={}))
        self.assertEqual(plan["abi"], direct.ABI)
        self.assertEqual(plan["source_pin"], self.route.pin)
        self.assertEqual(plan["coalesced_batches"], 10319)
        self.assertEqual(plan["keeper_args_shared_file"], [
            "gpu:gpu:76716943872", "cpu:host:120193402368", "shared:file:19200646767"])
        with self.assertRaises(ValueError):
            self.route.mapping("invalid", "test", stream.LOGICAL)

    def test_stream_batches(self):
        batches = stream.build_expert_batches(self.fixed["records"])
        totals = {"cpu": 0, "gpu": 0}
        for batch in batches:
            self.assertEqual(batch["dst_off"], totals[batch["pool"]])
            totals[batch["pool"]] += batch["size"]
        self.assertEqual(totals, {k: self.route.pools[k] for k in totals})
        self.assertEqual(sum(b["count"] for b in batches), 15360)
        self.assertEqual(stream.ABI, "direct1-" + direct.TABLE_PIN)
        with self.assertRaises(ValueError):
            stream.Keeper("unused", "invalid", "test")
        client = stream.Keeper("unused", direct.ABI, "test")
        with patch.object(client, "request") as request:
            client.write("gpu", 16, b"data")
            client.seal()
            self.assertEqual([c.args for c in request.call_args_list], [
                (f"WRITE1 {direct.ABI} test gpu 16 4 {stream.sha(b'data')}", b"data"),
                (f"SEAL1 {direct.ABI} test",)])

    def test_bad_table(self):
        table = self.root / "wrong.tsv"
        table.write_bytes(direct.TABLE.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "table"):
            stream.build_direct_route(table)

    def test_wrong_source(self):
        for field in (0, 3, 4, 6):
            bad = copy.deepcopy(self.manifest)
            bad["records"][29][field] += 16
            with self.assertRaises(ValueError):
                stream.place(bad, self.layout, self.sections)

    def env(self, data):
        path = self.root / "map"
        path.write_bytes(data)
        return dict(BASALT_DIRECT_LAYOUT="1", BASALT_KEEPER_ABI=direct.ABI, BASALT_KEEPER_GEN="test",
                    BASALT_KEEPER_MAP=str(path), BASALT_KEEPER_MAP_SHA256=hashlib.sha256(data).hexdigest(),
                    BASALT_KEEPER_SOCKET=str(self.root / "socket"))

    def test_reject_before_mount(self):
        swapped = self.mapping.replace(b" gpu 0\n", b" gpu 16\n", 1)
        self.assertNotEqual(swapped, self.mapping)
        with socket.socket(socket.AF_UNIX) as srv:
            srv.bind(str(self.root / "reject")); srv.listen(); srv.setblocking(False)
            for data, changes in [(swapped, {}),
                                  (self.mapping, {"BASALT_KEEPER_MAP_SHA256":"0"*64}),
                                  (self.mapping, {"BASALT_KEEPER_GEN":"other"}),
                                  (self.mapping, {"BASALT_KEEPER_ABI": "invalid"})]:
                env = self.env(data) | changes | {"BASALT_KEEPER_SOCKET":str(self.root / "reject")}
                p = subprocess.run([self.reader, stream.LOGICAL, "read"], env=env, timeout=4)
                self.assertEqual(p.returncode, 2)
                with self.assertRaises(BlockingIOError): srv.accept()

    def test_missing_config_never_falls_back(self):
        for key in self.env(self.mapping):
            env = self.env(self.mapping)
            del env[key]
            with self.subTest(key=key):
                result = subprocess.run([self.reader, stream.LOGICAL, "read"], env=env, timeout=4)
                self.assertEqual(result.returncode, 2)
        result = subprocess.run([self.reader, stream.LOGICAL, "read"],
                                env={"BASALT_DIRECT_LAYOUT": "1"}, timeout=4)
        self.assertEqual(result.returncode, 2)

    def test_reuse_after_worker_exit(self):
        env = self.env(self.mapping)
        fds = {}
        for name, size in self.route.pools.items():
            fd = fds[name] = os.memfd_create(name)
            self.addCleanup(os.close, fd)
            os.ftruncate(fd, size)
        request = []
        for i, (logical, size, pool, pos) in enumerate(self.route.spans):
            os.pwrite(fds[pool], bytes([i%251+1]), pos)
            os.pwrite(fds[pool], bytes([i%241+1]), pos+size-1)
            request.append(f"{logical} {size}\n")
        with socket.socket(socket.AF_UNIX) as srv:
            srv.bind(env["BASALT_KEEPER_SOCKET"]); srv.listen(); srv.settimeout(4)
            for action in ("crash", "restart", "upgrade"):
                with subprocess.Popen([self.reader, stream.LOGICAL, action], env=env, stdin=subprocess.PIPE) as proc:
                    pools = set()
                    for _ in range(3):
                        with srv.accept()[0] as conn:
                            line = conn.makefile("rb").readline(1024).decode().strip()
                            verb, abi, generation, pool = line.split()
                            self.assertEqual((verb, abi, generation), ("MOUNT1", direct.ABI, "test"))
                            pools.add(pool)
                            n = self.route.pools[pool]
                            kind = "file" if pool == "shared" else "memfd"
                            socket.send_fds(conn, [f"OK {line} {kind} {n} {n}\n".encode()], [fds[pool]])
                    self.assertEqual(pools, set(fds))
                    proc.communicate("".join(request).encode(), timeout=5)
                    self.assertEqual(proc.returncode, 77 if action == "crash" else 0)


if __name__ == "__main__":
    unittest.main()
