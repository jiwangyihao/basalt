"""Offline: python3 -B ext/keeper/test_direct.py."""
import copy
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import direct
import direct_stream as legacy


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
        cls.base, cls.manifest = legacy.build_h2v2_route()
        cls.stream = direct.loader()
        cls.route, cls.fixed = cls.stream.build_h2v2_route()
        cls.mapping = cls.route.mapping(direct.ABI, "test", legacy.LOGICAL).encode()

    def test_offsets_and_ledger(self):
        hot = {int(line.split()[0]) for line in direct.TABLE.read_bytes().splitlines()}
        ends = dict(cpu=0, gpu=0)
        for i, (old, new) in enumerate(zip(self.manifest["records"], self.fixed["records"], strict=True)):
            self.assertEqual(old[:5], new[:5])
            self.assertEqual(new[5], "gpu" if i in hot else old[5])
            self.assertEqual(new[6], ends[new[5]])
            ends[new[5]] += new[4]
        self.assertEqual(ends, dict(cpu=120193402368, gpu=76716943872))
        self.assertEqual(sum(self.route.pools.values()), sum(self.base.pools.values()))
        self.assertEqual(self.route.layout, self.base.layout)
        self.assertEqual(self.route.starts, self.base.starts)
        self.assertEqual(self.route.shared, self.base.shared)
        self.assertEqual(self.route.zero, self.base.zero)

    def test_stream_batches(self):
        batches = self.stream.build_expert_batches(self.fixed["records"])
        totals = {"cpu": 0, "gpu": 0}
        for batch in batches:
            self.assertEqual(batch["dst_off"], totals[batch["pool"]])
            totals[batch["pool"]] += batch["size"]
        self.assertEqual(totals, {k: self.route.pools[k] for k in totals})
        self.assertEqual(sum(b["count"] for b in batches), 15360)
        self.assertEqual(legacy.ABI, "k1124")
        client = self.stream.Keeper("unused", direct.ABI, "test")
        with patch.object(client, "request") as request:
            client.write("gpu", 16, b"data")
            client.seal()
            self.assertEqual([c.args[0].split()[0] for c in request.call_args_list], ["WRITE1", "SEAL1"])

    def test_bad_table(self):
        table = self.root / "wrong.tsv"
        table.write_bytes(direct.TABLE.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "table"):
            direct.place(self.base, self.manifest, table)

    def test_wrong_source(self):
        for field in (0, 3, 4, 6):
            bad = copy.deepcopy(self.manifest)
            bad["records"][29][field] += 16
            with self.assertRaises(ValueError):
                direct.place(self.base, bad)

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
                                  (self.base.mapping(legacy.ABI, "test", legacy.LOGICAL).encode(),
                                   {"BASALT_KEEPER_ABI": legacy.ABI})]:
                env = self.env(data) | changes | {"BASALT_KEEPER_SOCKET":str(self.root / "reject")}
                p = subprocess.run([self.reader, legacy.LOGICAL, "read"], env=env, timeout=4)
                self.assertEqual(p.returncode, 2)
                with self.assertRaises(BlockingIOError): srv.accept()

    def test_missing_config_never_falls_back(self):
        for key in self.env(self.mapping):
            env = self.env(self.mapping)
            del env[key]
            with self.subTest(key=key):
                result = subprocess.run([self.reader, legacy.LOGICAL, "read"], env=env, timeout=4)
                self.assertEqual(result.returncode, 2)
        result = subprocess.run([self.reader, legacy.LOGICAL, "read"],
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
                with subprocess.Popen([self.reader, legacy.LOGICAL, action], env=env, stdin=subprocess.PIPE) as proc:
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
