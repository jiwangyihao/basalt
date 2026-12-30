from pack_stream import *
import unittest,socket
class Tests(unittest.TestCase):
 def setUp(self):
  tmp=tempfile.TemporaryDirectory(dir=".");self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)/"private";n=self.n=150013;h=self.h=49000;r=np.random.default_rng(107)
  self.raw=b"GGUF"+bytes(316)+r.bytes(n*144);ids=r.permutation(n);mask=np.zeros(n,np.uint8);mask[ids[:h]]=1;self.bits=np.packbits(mask,bitorder="little").tobytes();self.groups=ids[h:h+35003].astype("<u4").tobytes()
 def build(self,gen=1,resume=False,fail=lambda r:None,sparse=True,lease=False):
  groups=self.groups if sparse else b""
  with contextlib.ExitStack() as st:
   rec,env,fds=assemble(st,io.BytesIO(self.raw),self.bits,groups,self.root,gen,dig(self.bits),dig(groups),n=self.n,h=self.h,expected=dig(self.raw),reserve=0,mode="compact",resume=resume,fail=fail)
   d,h,c,p=fds;v=np.frombuffer(os.pread(d,4*self.n,0),"<u4");a=np.empty((self.n,144),np.uint8);hot=v>=2**31;rows=np.frombuffer(os.pread(h,144*self.h,0),np.uint8).reshape(-1,144);a[hot]=rows[v[hot]&0x7fffffff]
   pages=np.frombuffer(os.pread(c,rec["size"],0),np.uint8).reshape(-1,4096);self.assertFalse(pages[:,4032:].any());z=pages[:,:4032].reshape(-1,144);self.assertFalse(z[self.n-self.h:].any());a[~hot]=z[v[~hot]]
   self.assertTrue(os.pread(p,320,0)+a.tobytes()==self.raw);self.assertEqual(len(np.unique(v)),self.n)
   if lease:
    switch(self.root,gen,None,rec);sock=os.path.relpath(self.root/"s");server=subprocess.Popen([sys.executable,"-B","lease.py","hold",sock],env=dict(os.environ,**env),pass_fds=fds)
    try:
     for _ in range(200):
      if Path(sock).exists():break
      time.sleep(.01)
     for i in range(2):
      with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as s:
       s.settimeout(3);s.connect(sock);msg,got,_,_=socket.recv_fds(s,128,4);self.assertEqual(len(got),4)
       for x,y in zip(got,fds):
        try:
         original=os.pread(x,1,0);changed=bytes([original[0]^1])
         self.assertEqual(os.pwrite(x,changed,0),1)
         self.assertEqual(os.pread(y,1,0),changed)
         os.pwrite(x,original,0)
        finally:os.close(x)
    finally:server.terminate();server.wait()
    with self.assertRaises(ValueError):switch(self.root,gen,None,rec)
 def test_layouts(self):self.build(lease=True);self.build(resume=True);self.build(2,sparse=False)
 def test_interrupt(self):
  def fail(r):raise InterruptedError()
  with self.assertRaises(InterruptedError):self.build(fail=fail)
  self.assertFalse((self.root/"gen-1/verified.json").exists());self.build(resume=True)
  with self.assertRaises(InterruptedError):self.build(2,fail=fail)
  with (self.root/"gen-2/cold.bin").open("r+b") as f:b=f.read(1);f.seek(0);f.write(bytes([b[0]^1]))
  with self.assertRaises(ValueError):self.build(2,resume=True)
 def test_reject(self):
  self.groups*=2
  with self.assertRaises(ValueError):self.build()
if __name__=="__main__":unittest.main()
