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
        self.assertEqual(plan["coalesced_batches"], 7053)
        self.assertEqual(plan["keeper_args_shared_file"], [
            "gpu:gpu:76716943872", "cpu:host:120193402368", "shared:file:19200646767"])
        with self.assertRaises(ValueError):
            self.route.mapping("invalid", "test", stream.LOGICAL)

    def test_stream_batches(self):
        records = self.fixed["records"]
        batches = stream.build_expert_batches(records)
        self.assertEqual(len(batches), 7053)
        self.assertEqual(sum(len(b["slices"]) for b in batches), 8215)
        self.assertEqual(sum(b["size"] for b in batches), self.route.summary["experts"])
        totals = {"cpu": 0, "gpu": 0}
        index = 0
        for batch in batches:
            self.assertEqual(set(batch), {"q", "src_off", "size", "count", "slices"})
            self.assertLessEqual(batch["size"], 64 << 20)
            consumed = 0
            begin = index
            for pool, offset, length in batch["slices"]:
                self.assertEqual(offset, totals[pool])
                self.assertGreater(length, 0)
                left = length
                while left:
                    _, _, q, src, n, target, dst = records[index]
                    self.assertEqual((q, src), (batch["q"], batch["src_off"] + consumed))
                    self.assertEqual((target, dst), (pool, totals[pool]))
                    self.assertLessEqual(n, left)
                    left -= n
                    totals[pool] += n
                    consumed += n
                    index += 1
            self.assertEqual(index - begin, batch["count"])
            self.assertEqual(consumed, batch["size"])
        self.assertEqual(index, len(records))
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
                (f"WRITE1 {direct.ABI} test gpu 16 4", b"data"),
                (f"SEAL1 {direct.ABI} test",)])

    def test_batch_boundaries(self):
        # Equal offsets across pools do not merge. Source gaps and tier changes end a fetch.
        rows = [[0, i, *spec] for i, spec in enumerate([
            (275, 10, 4, "cpu", 0), (275, 14, 3, "gpu", 0), (275, 17, 3, "gpu", 3),
            (275, 20, 2, "gpu", 6), (275, 22, 2, "gpu", 12),
            (275, 26, 2, "gpu", 14), (325, 28, 2, "gpu", 16)])]
        batches = stream.build_expert_batches(rows, max_chunk=10)
        self.assertEqual([b["size"] for b in batches], [10, 4, 2, 2])
        self.assertEqual(batches[0]["slices"], [("cpu", 0, 4), ("gpu", 0, 6)])
        self.assertEqual(batches[1]["slices"], [("gpu", 6, 2), ("gpu", 12, 2)])
        self.assertEqual(stream.build_expert_batches([]), [])
        with self.assertRaises(ValueError):
            stream.build_expert_batches(rows, max_chunk=3)

    def test_mixed_pool_round_trip(self):
        from concurrent.futures import ThreadPoolExecutor
        from functools import partial
        from unittest.mock import Mock

        class Sink:
            def __init__(self):
                self.views = {"cpu": bytearray(7), "gpu": bytearray(5)}

            def write(self, name, offset, data):
                self.views[name][offset:offset+len(data)] = data

        source = b"abcdefghijkl"
        records = [[0, 0, 275, 0, 3, "cpu", 0], [0, 1, 275, 3, 2, "gpu", 0],
                   [0, 2, 275, 5, 4, "cpu", 3], [0, 3, 275, 9, 3, "gpu", 2]]
        jobs = [("fixture", b["src_off"], b["size"], len(source), b["slices"], "experts")
                for b in stream.build_expert_batches(records, max_chunk=9)]
        self.assertEqual([stream.charge(job) for job in jobs], [11, 3])
        sink, progress, content = Sink(), Mock(), Mock()
        content.update.side_effect = lambda digest, piece: digest.update(piece)
        digest = hashlib.sha256()
        def fetch(url, start, size, *, total):
            return bytearray(source[start:start+size])
        with patch.object(stream, "fetch_range", fetch), ThreadPoolExecutor(2) as pool:
            fn = partial(stream.transfer, sink, progress)
            for section, parts in stream.ordered(pool, fn, jobs, 2, budget=14, charge=stream.charge):
                self.assertEqual(section, "experts")
                stream.consume(content, digest, sink, parts)
        self.assertEqual(digest.digest(), hashlib.sha256(source).digest())
        self.assertEqual(sink.views, {"cpu": b"abcfghi", "gpu": b"dejkl"})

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
