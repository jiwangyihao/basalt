import hashlib
import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import coldboot_formal as formal

stream = formal.stream


class Sink(io.BytesIO):
    def close(self):
        self.result = self.getvalue()
        super().close()


class Parallel(unittest.TestCase):
    def test_ordered_digest_after_unordered_commit(self):
        first = threading.Event()
        later = threading.Event()
        hot = threading.Event()
        data = bytes(range(251))*199
        destination = bytearray(len(data))
        order = []
        block = 1024
        def fetch(url, start, size, total):
            if url == "hot":
                hot.set()
                self.assertTrue(first.wait(3))
            if url == "direct" and not start:
                first.set()
                self.assertTrue(hot.wait(3) and later.wait(3))
            return data[start:start+size]
        class Keeper:
            views = {"cpu":destination}
            def write(self, name, offset, chunk):
                destination[offset:offset+len(chunk)] = chunk
                order.append(offset)
                if offset:
                    later.set()
        jobs = [("direct", off, min(block,len(data)-off), len(data), [("cpu",off,min(block,len(data)-off))], "experts")
                for off in range(0,len(data),block)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(stream, "MAX", block), patch.object(stream, "fetch_range", fetch):
            status = stream.Progress(Path(tmp))
            sink = Sink()
            with ThreadPoolExecutor(5) as pool:
                pump = pool.submit(formal.pump,"hot",sink,len(data),4)
                calc = hashlib.sha256()
                keeper=Keeper()
                content=stream.PayloadHash()
                for _, parts in stream.ordered(pool,partial(stream.transfer,keeper,status),jobs,8,budget=8*block,charge=stream.charge):
                    self.assertIsNone(parts[0][3])
                    stream.consume(content,calc,keeper,parts)
                pump.result()
            self.assertNotEqual(order[0],0)
            self.assertEqual(destination,data)
            self.assertEqual(sink.result,data)
            self.assertEqual(calc.digest(),hashlib.sha256(data).digest())
            status.publish()
            result = formal.receipt_progress(Path(tmp),status.start,len(data))
            for item in result.values():
                self.assertEqual(item["bytes_done"],len(data))
                self.assertGreater(item["mb_s"],0)
                self.assertIn("retry_count",item)
                self.assertIn("redirect_refreshes",item)

    def test_concurrency_budget(self):
        base = formal.POOLS["cpu"]+formal.HOT+(5<<30)
        c = dict(workers=28,engram_workers=12,cold_layout={"kind":"original"},reserve_mib=8192)
        r = dict(sm="12.0",gpu_free=96<<30,ram_available=base+formal.buffer_budget(c),disk_free=100<<30)
        formal.admit(c,r)
        formal.admit(c,dict(r,ram_available=186_500_000_000))
        with self.assertRaisesRegex(RuntimeError,"RAM"):
            formal.admit(c,dict(r,ram_available=r["ram_available"]-1))

    def test_window_bytes_and_shared_rotation(self):
        from types import SimpleNamespace
        sections = {name:dict(offset=i*100,size_bytes=10) for i,name in enumerate(("a","b","c"))}
        route = SimpleNamespace(shared={name:i*100 for i,name in enumerate(sections)})
        with patch.object(stream,"MAX",4):
            jobs = list(stream.shared_jobs(route,sections,"tier",300))
        self.assertEqual([job[-1] for job in jobs],list("abcabcabc"))
        self.assertEqual([job[2] for job in jobs],[4]*6+[2]*3)
        submitted = []
        class Pool:
            def submit(self, fn, item):
                from concurrent.futures import Future
                submitted.append(item)
                future = Future(); future.set_result(fn(item)); return future
        results=stream.ordered(Pool(),int,[5,4,2,7],4,budget=9,charge=int)
        self.assertEqual(next(results),5)
        self.assertEqual(submitted,[5,4])
        self.assertEqual(list(results),[4,2,7])
        self.assertEqual(stream.charge(("tier",0,9,9,[("cpu",0,4),("gpu",0,5)],"experts")),14)
        with self.assertRaises(ValueError):
            list(stream.ordered(Pool(),int,[10],4,budget=9,charge=int))
