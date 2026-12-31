import contextlib
import hashlib
import io
import json
import mmap
import random
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import coldboot_formal as formal
import pack_stream
from coldboot_formal import stream


def check_coverage(sources, updates):
    """Locate actual SHA inputs in independent fixtures, not in the loader's counters."""
    intervals = {name: [] for name in sources}
    for chunk in updates:
        hits = []
        for name, source in sources.items():
            start = source.find(chunk)
            if start >= 0:
                if source.find(chunk, start+1) >= 0:
                    raise AssertionError(f"ambiguous fixture interval in {name}")
                hits.append((name, start))
        if len(hits) != 1:
            raise AssertionError(f"unknown or ambiguous SHA input: {len(chunk)} bytes")
        name, start = hits[0]
        intervals[name].append((start, start + len(chunk)))
    for name, spans in intervals.items():
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                kind = "overlap" if start < cursor else "gap"
                raise AssertionError(f"{name}: {kind} at {start}, expected {cursor}")
            cursor = end
        if cursor != len(sources[name]):
            raise AssertionError(f"{name}: gap after {cursor}")
    return sum(map(len, updates))


class SinglePass(unittest.TestCase):
    def test_reject_retired_inputs(self):
        with self.assertRaises(ValueError):
            stream.Keeper("unused", "k"+str(1124), "1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"config"
            for key in ("HOT"+"_EXTRA", "hot_rows", "bundle"):
                path.write_text(json.dumps({key:"obsolete"}))
                with self.assertRaisesRegex(RuntimeError, "unsupported launch"):
                    formal.config(path)

    def test_reject_old_row_count(self):
        # A smaller legacy lease must fail before any descriptor is mounted.
        import lease
        old_rows = 276_927_630
        msg = f"{lease.N}:{old_rows}:1:0".encode()
        with patch.object(lease.socket, "socket"), patch.object(lease.socket, "recv_fds",
                return_value=(msg,[11,12,13,14],0,None)), patch.object(lease.os,"close") as close:
            with self.assertRaisesRegex(ValueError,"lease geometry"):
                lease.receive("unused",1)
            self.assertEqual(close.call_count,4)

    def test_content_budget(self):
        sha = hashlib.sha256
        seen = []
        def probe(initial=b""):
            digest = sha()
            class Observed:
                def update(self, data):
                    seen.append(bytes(data))  # snapshot before the read buffer is reused
                    digest.update(data)
                def hexdigest(self):return digest.hexdigest()
            result = Observed()
            if initial:result.update(initial)
            return result
        n=131072; h=n//2; mask=bytes([85])*(n//8)
        rng=random.Random(613)
        raw=b"GGUF"+rng.randbytes(316+n*144)
        expert=rng.randbytes(2<<20)
        half=len(expert)//2
        shared=rng.randbytes(7*12345)
        head=stream.HEADER_BYTES
        layout=b"fixture-layout"
        sections=[("experts.layout",head,layout),("tensor",head+len(layout),shared),
                  ("experts",head+len(layout)+len(shared),expert)]
        total=sum(len(d) for _,_,d in sections)+head
        header=stream.header([(k,o,len(d),sha(d).digest()) for k,o,d in sections],total)
        route=SimpleNamespace(geom={k:(o,len(d)) for k,o,d in sections},layout=layout,
            summary={"layout_sha256":sha(layout).hexdigest(),"trunk":total},pin="pin",
            pools=dict(cpu=half,gpu=half,shared=total-len(expert)),zero=(0,0),
            shared={k:o for k,o,d in sections},mapping=lambda *_:"fixture-map")
        sec={"tensor":dict(size_bytes=len(shared),offset=0,sha256=sha(shared).hexdigest())}
        jobs=[dict(q=275,src_off=0,size=len(expert),slices=[("cpu",0,half),("gpu",0,half)])]
        fetched=[]
        def fetch(url, start, length, total):
            fetched.append(url)
            return (expert if url=="tier" else shared)[start:start+length]
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root=Path(tmp)
            client=stream.Keeper("unused",stream.ABI,"1")
            for pool in ("cpu","shared"):
                client.views[pool]=stack.enter_context(mmap.mmap(-1,route.pools[pool]))
            def wire(line, data=b""):
                if line.startswith("WRITE1 "):
                    self.assertEqual(len(line.split()),6)
                    self.assertEqual(data,expert[half:])
                else:self.assertFalse(data)
            client.request=wire
            stack.enter_context(patch.object(stream,"fetch_range",fetch))
            stack.enter_context(patch.object(stream,"HEADER_SHA",sha(header).hexdigest()))
            stack.enter_context(patch.object(stream,"EXPERTS_SHA",sha(expert).hexdigest()))
            with patch.object(hashlib,"sha256",probe),ThreadPoolExecutor(4) as workers:
                meta=stream._load(workers,4,client,stream.Progress(root),route,jobs,sec,225,"base",
                    {275:"tier"},"1","s",root/"map",root/"view",root/"meta",time.monotonic())
                rec,_,_=pack_stream.assemble(stack,io.BytesIO(raw),mask,root,1,n=n,h=h,
                    cold_layout={"kind":"original"},expected=sha(raw).hexdigest(),reserve=0)
            self.assertEqual(fetched,["tier","base"])
            self.assertEqual(meta["coalesced_batches"],1)
            self.assertGreaterEqual(min(meta["experts_s"],meta["shared_s"]),0)
            # Match the complete control objects, not just their summed lengths.
            # A control view embeds the model header; only a full match is exempt.
            controls = [mask, (root/"map").read_bytes(), (root/"view").read_bytes()]
            for item in controls:
                self.assertEqual(seen.count(item), 1)
                seen.remove(item)
            control = sum(map(len, controls))
            sources = {"direct1": header + b"".join(data for _, _, data in sections),
                       "engram": raw}
            actual = check_coverage(sources, seen)
            # Replace one real interval by its same-size neighbour, both ways.
            # Byte totals are unchanged; a total-only gate cannot detect this.
            for name, pair in (("direct1", (expert[:half], expert[half:])),
                               ("engram", (raw[320:320+n*72], raw[320+n*72:]))):
                for i, error in enumerate(("gap", "overlap")):
                    with self.subTest(source=name, missing=i):
                        broken = seen.copy()
                        broken[broken.index(pair[i])] = pair[1-i]
                        self.assertEqual(sum(map(len, broken)), actual)
                        with self.assertRaisesRegex(AssertionError, f"{name}: {error}"):
                            check_coverage(sources, broken)
            budget=formal.hash_budget(meta,rec)
            self.assertEqual(actual,budget["hash_bytes_total"])
            self.assertEqual(actual,total+len(raw))
            self.assertLessEqual(actual,budget["payload_bytes_total"])
            print("payload_sha_bytes",actual,"payload_bytes",total+len(raw),"control_sha_bytes",control)
            with self.assertRaises(RuntimeError):
                formal.hash_budget(dict(meta,hash_bytes_total=total+1),rec)
            source=(formal.KEEP/"keeper.cu").read_text()
            self.assertNotRegex(source.lower(),r"evp_|sha256|libcrypto")
