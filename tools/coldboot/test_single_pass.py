import contextlib
import hashlib
import io
import json
import mmap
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
                    seen.append(memoryview(data).nbytes)
                    digest.update(data)
                def hexdigest(self):return digest.hexdigest()
            result = Observed()
            if initial:result.update(initial)
            return result
        n=131072; h=n//2; mask=bytes([85])*(n//8)
        raw=b"GGUF"+bytes(316)+bytes(range(256))*(n*144//256)
        expert=bytes(range(256))*8192
        half=len(expert)//2
        shared=b"content"*12345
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
        jobs=[dict(q=275,src_off=i*half,size=half,pool=k,dst_off=0) for i,k in enumerate(("cpu","gpu"))]
        def fetch(url, start, length, total):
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
                    expected=sha(raw).hexdigest(),reserve=0)
            # Count every SHA constructor and update independently. Only the three
            # separately published control objects are outside the payload budget.
            control=len(mask)+(root/"map").stat().st_size+(root/"view").stat().st_size
            actual=sum(seen)-control
            budget=formal.hash_budget(meta,rec)
            self.assertEqual(actual,budget["hash_bytes_total"])
            self.assertEqual(actual,total+len(raw))
            self.assertLessEqual(actual,budget["payload_bytes_total"])
            print("payload_sha_bytes",actual,"payload_bytes",total+len(raw),"control_sha_bytes",control)
            with self.assertRaises(RuntimeError):
                formal.hash_budget(dict(meta,hash_bytes_total=total+1),rec)
            source=(formal.KEEP/"keeper.cu").read_text()
            self.assertNotRegex(source.lower(),r"evp_|sha256|libcrypto")
