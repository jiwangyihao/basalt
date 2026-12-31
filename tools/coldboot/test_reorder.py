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
        self.layout = dict(kind="reordered", path=str(self.path), sha256=self.pin)
        pins = patch.multiple(cl, MASK_PIN=hashlib.sha256(self.bits).hexdigest())
        pins.start(); self.addCleanup(pins.stop)

    def check_map(self):
        cl.preflight(self.layout, self.bits, self.n, self.h)

    def test_invalid(self):
        self.check_map()
        for layout in (None, {}, {"kind":"original", "path":"x"}, dict(self.layout,sha256="A"*64),
                       dict(self.layout,sha256="1"*63), dict(self.layout,path="../bad"),
                       {"kind":"reordered","path":"x"},dict(self.layout,sha256=None)):
            with self.assertRaises(ValueError): cl.validate_config(layout)
        a,b = np.flatnonzero(~self.mask)[:2]
        for code, value in [("bijective", self.slots[b]), ("out of range", self.n-self.h), ("hot set",cl.HOT)]:
            slots = self.slots.copy(); slots[a] = value; slots.tofile(self.path)
            with self.assertRaisesRegex(ValueError, code): self.check_map()
        slots = self.slots.copy(); slots[a],slots[b] = slots[b],slots[a]; slots.tofile(self.path)
        with self.assertRaisesRegex(ValueError,"digest"): self.check_map()
        cl.preflight(dict(self.layout,sha256=hashlib.sha256(slots).hexdigest()),self.bits,self.n,self.h)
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

    def test_reuse_roundtrip(self):
        import lease, reuse, sys, subprocess, json
        raw = b"GGUF" + np.random.default_rng(711).bytes(316+self.n*144)
        sha = hashlib.sha256(raw).hexdigest()
        source = np.frombuffer(raw,np.uint8,offset=320).reshape(-1,144)
        original = {"kind":"original"}
        with contextlib.ExitStack() as st:
            rec, env, fds = ps.assemble(st,io.BytesIO(raw),self.bits,self.root/"store",1,
                n=self.n,h=self.h,expected=sha,cold_layout=original,reserve=0)
            _,_,other = ps.assemble(st,io.BytesIO(raw),self.bits,self.root/"other",2,
                n=self.n,h=self.h,expected=sha,cold_layout=self.layout,reserve=0)
            alt = self.slots.copy()
            alt[~self.mask] = alt[~self.mask][::-1]
            alt.tofile(self.root/"alternate")
            layout2 = dict(self.layout, path=str(self.root/"alternate"), sha256=hashlib.sha256(alt).hexdigest())
            _,_,third = ps.assemble(st,io.BytesIO(raw),self.bits,self.root/"second",3,
                n=self.n,h=self.h,expected=sha,cold_layout=layout2,reserve=0)
            d=fds[0]; inode=os.fstat(d).st_ino
            payload=os.pread(d,self.h*144,rec["directory_bytes"])
            initial=os.pread(d,rec["directory_bytes"],0)
            sock=self.root/"hot.sock"
            worker=subprocess.Popen([sys.executable,"-B",lease.__file__,"hold",str(sock)],
                pass_fds=fds,env=dict(os.environ,**env),stderr=subprocess.PIPE)
            st.callback(worker.stderr.close);st.callback(worker.wait,5);st.callback(worker.terminate)
            self.assertEqual(worker.stderr.readline().strip(),b"SPLIT_READY 1")
            st.enter_context(patch.multiple(lease,N=self.n,H=self.h))
            import socket, threading
            keeper=self.root/"keeper"; keeper.mkdir()
            server=st.enter_context(socket.socket(socket.AF_UNIX))
            server.bind(str(keeper/"s")); server.listen(4); server.settimeout(10)
            def mounts():
                for _ in range(4):
                    with server.accept()[0] as conn:
                        line=conn.recv(512).strip()
                        socket.send_fds(conn,[b"OK "+line+b" memfd 4096 4096\n"],[fds[3]])
            thread=threading.Thread(target=mounts,daemon=True);thread.start()
            mask=self.root/"bits";mask.write_bytes(self.bits)
            with socket.socket() as port:
                port.bind(("127.0.0.1",0)); number=port.getsockname()[1]
            meta=dict(abi="fixture",gen="1",payload_bytes_total=1,hash_bytes_total=1)
            (keeper/"stream_meta.json").write_text(json.dumps(meta))
            old=json.dumps(dict(port=number,generation="1",direct1=meta,engram=rec,
                pids=dict(keeper=os.getpid(),hot=worker.pid)))
            (self.root/"receipt.json").write_text(old)
            st.enter_context(patch.multiple(formal.split,N=self.n,H=self.h,SHA=sha))
            st.enter_context(patch.multiple(formal,POOLS={"cpu":4096},COLD=rec["size"],HOT=rec["mapped_bytes"],SOURCE=len(raw)))
            st.enter_context(patch.object(formal,"preflight",side_effect=lambda cfg: cl.preflight(cfg["cold_layout"],self.bits,self.n,self.h)))
            st.enter_context(patch.object(formal,"validate_meta"))
            class Done(Exception): pass
            def stop_after_ready(_):
                if json.loads((self.root/"reload_receipt.json").read_text())["loaded"]: raise Done
            stub="""import os,sys,http.server
d,h,c=map(int,os.environ["BASALT_ENGRAM_SPLIT"].split(":")[:3])
assert os.fstat(c).st_ino==int(sys.argv[2]) and os.fstat(d).st_ino==os.fstat(h).st_ino
assert sys.argv[3]==f"/proc/self/fd/{c}"
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"loaded":true}')
http.server.HTTPServer(("127.0.0.1",int(sys.argv[1])),Health).serve_forever()
"""
            for layout,cold in ((original,fds[2]),(self.layout,other[2]),(layout2,third[2]),(original,fds[2])):
                cfg=dict(root=self.root,port=number,gen=1,mask=mask,cold_layout=layout)
                path=self.root/{fds[2]:"store/gen-1/cold.bin",other[2]:"other/gen-2/cold.bin",third[2]:"second/gen-3/cold.bin"}[cold]
                def command(c,m,target,env):
                    return [sys.executable,"-B","-c",stub,str(number),str(os.fstat(cold).st_ino),target]
                alive=formal.ensure_alive
                def watch(children):
                    alive(children);stop_after_ready(children)
                with patch.object(formal,"service",side_effect=command),patch.object(formal,"ensure_alive",side_effect=watch):
                    with self.assertRaises(Done):formal.reuse_pools(cfg,path)
                self.assertEqual((self.root/"receipt.json").read_text(),old)
                record=json.loads((self.root/"reload_receipt.json").read_text())
                self.assertFalse(record["loaded"])
                self.assertEqual(record["cold_inode"],os.fstat(cold).st_ino)
                with contextlib.ExitStack() as arm:
                    e={};lease.receive(sock,1,owner=worker.pid,env=e)
                    a,b,c=map(int,e["BASALT_ENGRAM_SPLIT"].split(":")[:3])
                    for fd in (a,b,c,int(e["BASALT_ENGRAM_PREFIX"])):arm.callback(os.close,fd)
                    cl.preflight(layout,self.bits,self.n,self.h)
                    receipt=record
                    self.assertEqual(receipt["hot_inode"],inode)
                    self.assertEqual(os.pread(b,len(payload),rec["directory_bytes"]),payload)
                    directory=np.frombuffer(os.pread(a,self.n*4,0),"<u4")
                    np.testing.assert_array_equal(directory[self.mask],np.frombuffer(initial,"<u4",self.n)[self.mask])
                    rows=np.frombuffer(os.pread(cold,rec["size"],0),np.uint8).reshape(-1,4096)[:,:4032].reshape(-1,144)
                    np.testing.assert_array_equal(rows[directory[~self.mask]],source[~self.mask])
                    self.assertIsNone(worker.poll())
            self.assertEqual(os.pread(d,len(initial),0),initial)
            os.pwrite(d,bytes(4),int(np.flatnonzero(self.mask)[0])*4)
            with self.assertRaisesRegex(ValueError,"hot slot"):
                reuse.rewrite(d,fds[1],self.bits,self.layout,self.n,self.h)

    def test_headroom(self):
        cfg=dict(cold_layout=self.layout,reserve_mib=8192)
        disk=formal.POOLS["shared"]+cl.disk_bytes(cl.N-cl.H)+(8192+128)*cl.MIB
        ram=formal.POOLS["cpu"]+formal.HOT+(5<<30)+formal.buffer_budget(cfg)
        r=dict(sm="12.0",gpu_free=96<<30,ram_available=ram,disk_free=disk)
        formal.admit(cfg,r)
        for key in ("ram_available","disk_free"):
            with self.assertRaises(RuntimeError): formal.admit(cfg,dict(r,**{key:r[key]-1}))
