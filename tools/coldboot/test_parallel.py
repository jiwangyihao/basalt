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
            def write(self, name, offset, chunk):
                destination[offset:offset+len(chunk)] = chunk
                order.append(offset)
                if offset:
                    later.set()
        jobs = [("direct", off, min(block,len(data)-off), len(data), "cpu", off)
                for off in range(0,len(data),block)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(stream, "MAX", block), patch.object(stream, "fetch_range", fetch):
            status = stream.Progress(Path(tmp))
            sink = Sink()
            with ThreadPoolExecutor(5) as pool:
                pump = pool.submit(formal.pump,"hot",sink,len(data),4)
                calc = hashlib.sha256()
                for chunk in stream.ordered(pool,partial(stream.transfer,Keeper(),status),jobs,8):
                    calc.update(chunk)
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
        c = dict(workers=16,engram_workers=12,reserve_mib=8192)
        r = dict(sm="12.0",gpu_free=96<<30,ram_available=base+formal.buffer_budget(c),disk_free=100<<30)
        formal.admit(c,r)
        with self.assertRaisesRegex(RuntimeError,"RAM"):
            formal.admit(c,dict(r,ram_available=r["ram_available"]-1))
