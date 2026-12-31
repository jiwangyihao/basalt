import contextlib
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import cold_layout as cl
import pack_stream as ps
import coldboot_formal as formal


class Reorder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "map"
        rng = np.random.default_rng(12631)
        self.n = 131101
        self.mask = rng.random(self.n) < .42
        self.bits = np.packbits(self.mask, bitorder="little").tobytes()
        self.h = int(self.mask.sum())
        self.slots = np.full(self.n, cl.HOT, "<u4")
        self.slots[~self.mask] = rng.permutation(self.n-self.h)
        self.slots.tofile(self.path)
        self.pin = hashlib.sha256(self.slots).hexdigest()
        self.layout = dict(kind="map50", path=str(self.path), sha256=self.pin)
        pins = patch.multiple(cl, MAP_PIN=self.pin, MASK_PIN=hashlib.sha256(self.bits).hexdigest())
        pins.start(); self.addCleanup(pins.stop)

    def check_map(self):
        cl.preflight(self.layout, self.bits, self.n, self.h)

    def test_invalid(self):
        self.check_map()
        for layout in (None, {}, {"kind":"original", "path":"x"}, dict(self.layout,sha256="0"*64)):
            with self.assertRaises(ValueError): cl.validate_config(layout)
        a,b = np.flatnonzero(~self.mask)[:2]
        for code, value in [("bijective", self.slots[b]), ("out of range", self.n-self.h), ("hot set",cl.HOT)]:
            slots = self.slots.copy(); slots[a] = value; slots.tofile(self.path)
            with self.assertRaisesRegex(ValueError, code): self.check_map()
        slots = self.slots.copy(); slots[a],slots[b] = slots[b],slots[a]; slots.tofile(self.path)
        with self.assertRaisesRegex(ValueError,"digest"): self.check_map()
        self.path.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError,"size"): self.check_map()

    def test_round_trip(self):
        raw = b"GGUF" + np.random.default_rng(9).bytes(316+self.n*144)
        source = np.frombuffer(raw,np.uint8,offset=320).reshape(-1,144)
        sha = hashlib.sha256
        for gen, layout in enumerate(({"kind":"original"}, self.layout), 1):
            with contextlib.ExitStack() as stack:
                logs = []
                def trace(data=b""):
                    chunks = []; logs.append(chunks); digest = sha()
                    class Hash:
                        def update(self,x): chunks.append(bytes(x)); digest.update(x)
                        def hexdigest(self): return digest.hexdigest()
                    obj = Hash()
                    if data: obj.update(data)
                    return obj
                with patch.object(hashlib,"sha256",trace):
                    rec,_,(d,h,c,_) = ps.assemble(stack,io.BytesIO(raw),self.bits,self.root,gen,n=self.n,h=self.h,
                                                   cold_layout=layout,expected=sha(raw).hexdigest(),reserve=0)
                self.assertCountEqual([b"".join(x) for x in logs], [raw,self.bits]+([self.slots.tobytes()] if gen==2 else []))
                self.assertEqual(rec["hash_bytes_total"],len(raw))
                self.assertEqual(rec["mapped_bytes"],rec["resident_bytes"])
                self.assertTrue(os.path.samestat(os.fstat(d),os.fstat(h)))
                directory=np.frombuffer(os.pread(d,self.n*4,0),"<u4")
                hot=np.frombuffer(os.pread(h,self.h*144,rec["directory_bytes"]),np.uint8).reshape(-1,144)
                pages=np.frombuffer(os.pread(c,rec["size"],0),np.uint8).reshape(-1,4096)
                cold=pages[:,:4032].reshape(-1,144)
                self.assertFalse(pages[:,4032:].any() or cold[self.n-self.h:].any())
                np.testing.assert_array_equal(directory[self.mask],np.arange(self.h,dtype="<u4")|0x80000000)
                np.testing.assert_array_equal(directory[~self.mask],self.slots[~self.mask] if gen==2 else np.arange(self.n-self.h))
                np.testing.assert_array_equal(hot,source[self.mask])
                np.testing.assert_array_equal(cold[directory[~self.mask]],source[~self.mask])
                self.assertEqual({f.name for f in (self.root/f"gen-{gen}").iterdir()}, {"verified.json","cold.bin"})

    def test_scatter_abort(self):
        raw=b"GGUF"+bytes(316+self.n*144)
        def fail(at):
            if at == ("scatter",1): raise RuntimeError("abort")
        with self.assertRaisesRegex(RuntimeError,"abort"), contextlib.ExitStack() as stack:
            ps.assemble(stack,io.BytesIO(raw),self.bits,self.root,1,n=self.n,h=self.h,cold_layout=self.layout,
                        expected=hashlib.sha256(raw).hexdigest(),reserve=0,fail=fail)
        self.assertFalse((self.root/"gen-1").exists())

    def test_changed_after_preflight(self):
        self.check_map()
        a,b = np.flatnonzero(~self.mask)[:2]
        self.slots[a], self.slots[b] = self.slots[b], self.slots[a]
        self.slots.tofile(self.path)
        raw = b"GGUF" + bytes(316+self.n*144)
        with self.assertRaisesRegex(ValueError,"changed after preflight"), contextlib.ExitStack() as stack:
            ps.assemble(stack,io.BytesIO(raw),self.bits,self.root,2,n=self.n,h=self.h,cold_layout=self.layout,
                        expected=hashlib.sha256(raw).hexdigest(),reserve=0)
        self.assertFalse((self.root/"gen-2").exists())

    def test_headroom(self):
        cfg=dict(cold_layout=self.layout,reserve_mib=8192)
        disk=formal.POOLS["shared"]+cl.disk_bytes(cl.N-cl.H)+(8192+128)*cl.MIB
        ram=formal.POOLS["cpu"]+formal.HOT+(5<<30)+formal.buffer_budget(cfg)
        r=dict(sm="12.0",gpu_free=96<<30,ram_available=ram,disk_free=disk)
        formal.admit(cfg,r)
        for key in ("ram_available","disk_free"):
            with self.assertRaises(RuntimeError): formal.admit(cfg,dict(r,**{key:r[key]-1}))
