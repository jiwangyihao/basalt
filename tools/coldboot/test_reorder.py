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
        key=self.root/"cold-proof.key"
        key.write_bytes(os.urandom(32)); key.chmod(0o600)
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
        cl.preflight(self.layout, self.bits, self.n, self.h).close()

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
        cl.preflight(dict(self.layout,sha256=hashlib.sha256(slots).hexdigest()),self.bits,self.n,self.h).close()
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
                expected_logs = [raw, self.bits]
                if gen == 2:
                    output = os.pread(c,rec["size"],0)
                    expected_logs.extend([self.slots.tobytes(),output])
                    self.assertEqual(sha(output).hexdigest(),rec["cold_sha256"])
                self.assertCountEqual([b"".join(x) for x in logs], expected_logs)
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

    def test_shared_external_builder(self):
        import build_reordered as builder
        raw = b"GGUF" + np.random.default_rng(88).bytes(316+self.n*144)
        bits = self.root/"bits"; bits.write_bytes(self.bits)
        target = self.root/"target"
        with contextlib.ExitStack() as stack:
            for i, layout in enumerate(({"kind":"original"},self.layout),1):
                ps.assemble(stack,io.BytesIO(raw),self.bits,self.root/str(i),i,n=self.n,h=self.h,
                            cold_layout=layout,expected=hashlib.sha256(raw).hexdigest(),reserve=0)
        source = self.root/"1/gen-1/cold.bin"
        reference = (self.root/"2/gen-2/cold.bin").read_bytes()
        before = set(self.root.iterdir())
        def run():
            with patch.multiple(cl,N=self.n,H=self.h):
                return builder.build(cl,target,self.layout,bits,source,runtime=self.root,block=4096)
        with patch.object(os,"fdatasync",side_effect=OSError("sync")):
            with self.assertRaisesRegex(OSError,"sync"): run()
        self.assertEqual(set(self.root.iterdir()),before)
        pread = os.pread
        def snapshot_only(fd,n,offset):
            self.assertTrue(os.readlink(f"/proc/self/fd/{fd}").startswith("/memfd:verified-cold-slots"))
            return pread(fd,n,offset)
        with patch.object(os,"pread",side_effect=snapshot_only), \
             patch.object(os,"fdatasync",wraps=os.fdatasync) as sync:
            self.assertEqual(run(),hashlib.sha256(reference).hexdigest())
            sync.assert_called_once()
        self.assertEqual(target.read_bytes(),reference)
        with self.assertRaisesRegex(ValueError,"already exists"):run()
        self.assertEqual(target.read_bytes(),reference)

    def test_aggregate_pacing(self):
        clock = [0.]
        def sleep(seconds):
            self.assertLessEqual(seconds, .051)
            clock[0] += seconds
        with patch.object(cl.time, "monotonic", side_effect=lambda: clock[0]), patch.object(cl.time, "sleep", sleep):
            pace = cl.ReorderIO(4)
            raw = bytes(2*cl.MIB)
            block = pace.read(io.BytesIO(raw), np.uint8, len(raw))
            pace.write(io.BytesIO(), block)
            self.assertAlmostEqual(clock[0], 1.)
            self.assertEqual(pace.total, 4*cl.MIB)
            clock[0] += 60
            pace.write(io.BytesIO(), block)
            self.assertGreaterEqual(clock[0], 61.44)  # no unbounded catch-up after idle
            cl.ReorderIO(0).write(io.BytesIO(), block)
            with self.assertRaisesRegex(ValueError, "short paced read"):
                pace.read(io.BytesIO(b""), np.uint8, 1)
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError): cl.ReorderIO(bad)

    def test_idle_priority_fallback(self):
        import build_reordered as builder
        import subprocess
        for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "ionice"),
                      subprocess.TimeoutExpired("ionice", 5)):
            with patch.object(builder.subprocess, "run", side_effect=error):
                self.assertFalse(builder.ionice_idle())
        with patch.object(builder.subprocess, "run") as run:
            self.assertTrue(builder.ionice_idle())
            self.assertEqual(run.call_args.args[0], ["ionice", "-c", "3", "-p", str(os.getpid())])

    def test_full_reorder_admission(self):
        import build_reordered as builder
        import split
        self.assertEqual((cl.N, cl.H), (768022850, 349376260))
        required = (5120 + 896)*cl.MIB + split.WORK
        self.assertLessEqual(required, 6.2*(1<<30))
        with patch.object(split, "available", return_value=required):
            self.assertEqual(builder.admit_build(cl), required)
        with patch.object(split, "available", return_value=required-1):
            with self.assertRaisesRegex(MemoryError, f"required={required} bytes"):
                builder.admit_build(cl)

    def test_reordered_source(self):
        import build_reordered as builder
        import json, reuse
        bits = self.root/"bits"
        bits.write_bytes(self.bits)
        (self.root/"cold-proof.key").unlink()
        raw = b"GGUF" + np.random.default_rng(14).bytes(316+self.n*144)
        with contextlib.ExitStack() as stack:
            ps.assemble(stack,io.BytesIO(raw),self.bits,self.root/"store",1,n=self.n,h=self.h,
                        cold_layout={"kind":"original"},expected=hashlib.sha256(raw).hexdigest(),reserve=0)
        original = self.root/"store/gen-1/cold.bin"
        a, b = self.root/"a", self.root/"b"
        new = self.slots.copy()
        new[~self.mask] = new[~self.mask][::-1]
        new.tofile(self.root/"new")
        layout = dict(self.layout,path=str(self.root/"new"),sha256=hashlib.sha256(new).hexdigest())
        with patch.multiple(cl,N=self.n,H=self.h):
            first = builder.build(cl,a,self.layout,bits,original,runtime=self.root,block=4096)
            def second(path, target=layout):
                return builder.build(cl,b,target,bits,a,runtime=self.root,block=4096,source_map=path)
            with self.assertRaises(ValueError): second(None)
            with self.assertRaisesRegex(ValueError,"digest"): second(self.root/"new")
            with self.assertRaisesRegex(ValueError,"digest"): second(self.path,dict(layout,sha256="0"*64))
            pace = cl.ReorderIO(64)
            with patch.object(cl, "ReorderIO", return_value=pace) as init:
                digest = builder.build(cl,b,layout,bits,a,runtime=self.root,block=4096,source_map=self.path,
                                       io_mib_per_sec=64)
                init.assert_called_once_with(64)
            count = self.n-self.h
            # Two maps, old slots and permutation (write + read), pairs (write + read),
            # source + target, temporary bucket records (write + read), mask and receipt.
            expected_io = (self.n*8 + count*(32+2*cl.RECORD.itemsize) + 2*a.stat().st_size +
                           len(self.bits) + (self.root/"b.receipt.json").stat().st_size)
            self.assertEqual(pace.total, expected_io)
            (self.root/"a.receipt.json").unlink()
            rec = dict(cold_layout="reordered",layout_sha256=self.pin,mask_sha256=cl.MASK_PIN,cold_sha256=first)
            (self.root/"verified.json").write_text(json.dumps(rec))
            self.assertEqual(builder.build(cl,self.root/"legacy",layout,bits,a,runtime=self.root,source_map=self.path),digest)
            with self.assertRaisesRegex(ValueError,"source cold digest"):
                (self.root/"verified.json").write_text(json.dumps(dict(rec,cold_sha256="0"*64)))
                builder.build(cl,self.root/"bad",layout,bits,a,runtime=self.root,source_map=self.path)
        expected=np.frombuffer(raw,np.uint8,offset=320).reshape(-1,144)[~self.mask]
        for path, slots in ((a,self.slots),(b,new)):
            rows=np.fromfile(path,np.uint8).reshape(-1,4096)[:,:4032].reshape(-1,144)
            np.testing.assert_array_equal(rows[slots[~self.mask]],expected)
        with a.open("rb") as src, b.open("rb") as dst:
            def verify(spec=layout):
                return reuse.verify_pair(self.root,rec,src.fileno(),dst.fileno(),spec)
            self.assertEqual(verify()["target_cold_sha256"],digest)
            with self.assertRaisesRegex(ValueError,"layout mismatch"): verify(self.layout)
            b.chmod(0o600)
            with b.open("r+b") as out: out.write(bytes([rows[0,0]^1]))
            b.chmod(0o400)
            with self.assertRaisesRegex(ValueError,"content"): verify()

    def test_bucket_payload_corruption(self):
        with contextlib.ExitStack() as stack:
            snapshot = cl.preflight(self.layout,self.bits,self.n,self.h)
            buckets = cl.Buckets(stack,self.root,self.layout,self.n,self.h,snapshot)
            rows = np.zeros((self.n,144), np.uint8)
            buckets.stage(rows,np.flatnonzero(~self.mask),None)
            f = buckets.files[0]
            f.flush()
            # Change one payload byte, leaving every slot ID intact.
            self.assertEqual(os.pwrite(f.fileno(),b"x",4),1)
            with self.assertRaisesRegex(ValueError,"corrupt bucket"):
                buckets.finish(io.BytesIO(),lambda _: None)

    def test_crash_before_publish(self):
        import subprocess, sys
        target = self.root/"unpublished"
        code = "\n".join(["import os,cold_layout as c,sys,tempfile", "from pathlib import Path",
            "p=Path(sys.argv[1])", "with c.atomic_output(p,4096) as dst, tempfile.TemporaryFile(dir=p.parent) as bucket:",
            "    dst.write(bytes(4096)); bucket.write(bytes(4096)); os._exit(77)"])
        before=set(self.root.iterdir())
        proc=subprocess.run([sys.executable,"-B","-c",code,str(target)],cwd=Path(cl.__file__).parent)
        self.assertEqual(proc.returncode,77)
        self.assertEqual(set(self.root.iterdir()),before)

    def test_scatter_abort(self):
        raw=b"GGUF"+bytes(316+self.n*144)
        def fail(at):
            if at == ("scatter",1): raise RuntimeError("abort")
        with self.assertRaisesRegex(RuntimeError,"abort"), contextlib.ExitStack() as stack:
            ps.assemble(stack,io.BytesIO(raw),self.bits,self.root,1,n=self.n,h=self.h,cold_layout=self.layout,
                        expected=hashlib.sha256(raw).hexdigest(),reserve=0,fail=fail)
        self.assertFalse((self.root/"gen-1").exists())

    def test_single_pass_sealed_snapshot(self):
        import subprocess, sys
        actual = np.fromfile
        reads = []
        def count(f, *args, **kwargs):
            block = actual(f,*args,**kwargs)
            if os.path.samestat(os.fstat(f.fileno()),self.path.stat()): reads.append(block.nbytes)
            return block
        with patch.object(np,"fromfile",count), contextlib.ExitStack() as stack:
            snap = stack.enter_context(cl.preflight(self.layout,self.bits,self.n,self.h))
            fd = snap.fileno()
            with self.assertRaises(PermissionError): os.pwrite(fd,b"x",cl.HEADER.size)
            with self.assertRaises(PermissionError): os.ftruncate(fd,0)
            code = "import os,sys;f=int(sys.argv[1]);assert len(os.pread(f,4,int(sys.argv[2])))==4"
            subprocess.run([sys.executable,"-B","-c",code,str(fd),str(cl.HEADER.size)],pass_fds=(fd,),check=True)
            buckets = cl.Buckets(stack,self.root,self.layout,self.n,self.h,snap)
            buckets.stage(np.zeros((self.n,144),np.uint8),np.flatnonzero(~self.mask),None)
            with tempfile.TemporaryFile() as dst: buckets.finish(dst,lambda _:None)
            self.assertTrue(snap.closed)
        self.assertEqual(sum(reads),self.n*4)

    def test_changed_after_preflight(self):
        snapshot = cl.preflight(self.layout,self.bits,self.n,self.h)
        self.addCleanup(snapshot.close)
        a,b = np.flatnonzero(~self.mask)[:2]
        self.slots[a], self.slots[b] = self.slots[b], self.slots[a]
        self.slots.tofile(self.path)
        raw = b"GGUF" + bytes(316+self.n*144)
        with self.assertRaisesRegex(ValueError,"changed after preflight"), contextlib.ExitStack() as stack:
            ps.assemble(stack,io.BytesIO(raw),self.bits,self.root,2,n=self.n,h=self.h,cold_layout=self.layout,snapshot=snapshot,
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
            import build_reordered as builder
            mask=self.root/"bits"; mask.write_bytes(self.bits)
            alt = self.slots.copy()
            alt[~self.mask] = alt[~self.mask][::-1]
            alt.tofile(self.root/"alternate")
            layout2 = dict(self.layout, path=str(self.root/"alternate"), sha256=hashlib.sha256(alt).hexdigest())
            def external(name,layout):
                path=self.root/name
                path.parent.mkdir(parents=True)
                with patch.multiple(cl,N=self.n,H=self.h):
                    builder.build(cl,path,layout,mask,self.root/"store/gen-1/cold.bin",runtime=self.root)
                return (None,None,st.enter_context(path.open("rb")).fileno())
            other=external("other/gen-2/cold.bin",self.layout)
            third=external("second/gen-3/cold.bin",layout2)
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
                for _ in range(6):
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
            st.enter_context(patch.object(formal,"preflight",side_effect=lambda cfg: ({},cl.preflight(cfg["cold_layout"],self.bits,self.n,self.h))))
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
            interrupted=False
            for layout,cold in ((original,fds[2]),(self.layout,other[2]),(layout2,third[2]),
                                (layout2,third[2]),(original,fds[2])):
                cfg=dict(root=self.root,port=number,gen=1,mask=mask,cold_layout=layout)
                path=self.root/{fds[2]:"store/gen-1/cold.bin",other[2]:"other/gen-2/cold.bin",third[2]:"second/gen-3/cold.bin"}[cold]
                def command(c,m,target,env):
                    return [sys.executable,"-B","-c",stub,str(number),str(os.fstat(cold).st_ino),target]
                alive=formal.ensure_alive
                def watch(children):
                    alive(children);stop_after_ready(children)
                with patch.object(formal,"service",side_effect=command),patch.object(formal,"ensure_alive",side_effect=watch):
                    if cold==third[2] and not interrupted:
                        interrupted=True
                        def interrupt(fd,*args, **kwargs):
                            row=int(np.flatnonzero(~self.mask)[0])
                            os.pwrite(fd,bytes(4),4*row)
                            raise InterruptedError
                        with patch.object(reuse,"rewrite",side_effect=interrupt):
                            with self.assertRaises(InterruptedError): formal.reuse_pools(cfg,path)
                        self.assertFalse(json.loads((self.root/"reload_receipt.json").read_text())["loaded"])
                        cfg=dict(cfg,cold_layout=self.layout)
                        path=self.root/"other/gen-2/cold.bin"
                        cold=other[2]
                    with self.assertRaises(Done):formal.reuse_pools(cfg,path)
                self.assertEqual((self.root/"receipt.json").read_text(),old)
                record=json.loads((self.root/"reload_receipt.json").read_text())
                self.assertFalse(record["loaded"])
                self.assertEqual(record["cold_inode"],os.fstat(cold).st_ino)
                with contextlib.ExitStack() as arm:
                    e={};lease.receive(sock,1,owner=worker.pid,env=e)
                    a,b,c=map(int,e["BASALT_ENGRAM_SPLIT"].split(":")[:3])
                    for fd in (a,b,c,int(e["BASALT_ENGRAM_PREFIX"])):arm.callback(os.close,fd)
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
