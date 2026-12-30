import os,sys,io,contextlib,subprocess,socket,tempfile,unittest,threading,types,runpy,signal
from pathlib import Path
from unittest.mock import patch
base=Path(__file__).resolve().parent
import pack_stream as ps, ranges, multi as bootstrap
import numpy as np
class Tests(unittest.TestCase):
 def test_original_lease_delta(self):
  n=150013;mask=np.arange(n)%8==0;h=int(mask.sum());bits=np.packbits(mask,bitorder="little").tobytes();raw=b"GGUF"+bytes(316)+np.random.default_rng(481).bytes(n*144);pin=ps.dig(raw)
  with tempfile.TemporaryDirectory(dir=".") as td,contextlib.ExitStack() as st:
   root=Path(td);rec,env,fds=ps.assemble(st,io.BytesIO(raw),bits,b"",root,4002,ps.dig(bits),ps.dig(b""),n=n,h=h,expected=pin,reserve=0)
   cold=root/"gen-4002/cold.bin";self.assertEqual(cold.read_bytes(),raw);self.assertEqual(rec["mode"],1);self.assertEqual(env["BASALT_ENGRAM_INPLACE"],"1")
   self.assertEqual(os.pread(fds[1],h*144,0),np.frombuffer(raw[320:],np.uint8).reshape(n,144)[mask].tobytes())
   directory=np.frombuffer(os.pread(fds[0],4*n,0),"<u4");np.testing.assert_array_equal(directory[~mask],np.arange(n-h));np.testing.assert_array_equal(directory[mask],np.arange(h)+2**31)
   path=str(root/"s");worker=subprocess.Popen([sys.executable,"-B",base/"lease.py","hold",path],env=dict(os.environ,**env),pass_fds=fds,stderr=subprocess.PIPE)
   try:
    self.assertIn(b"SPLIT_READY",worker.stderr.readline());ps.probe_holder(path,worker,fds,rec)
    os.kill(worker.pid,signal.SIGSTOP);os.waitpid(worker.pid,os.WUNTRACED)
    for _ in range(4):
     with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as c:c.connect(path)
    os.kill(worker.pid,signal.SIGCONT);ps.probe_holder(path,worker,fds,rec)
    for _ in range(30):
     with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as c:c.connect(path)
     ps.probe_holder(path,worker,fds,rec)
    original=socket.recv_fds;errors=[ConnectionResetError(),BrokenPipeError()]
    def glitch(*args):
     if errors:raise errors.pop()
     return original(*args)
    with patch.object(socket,"recv_fds",glitch):ps.probe_holder(path,worker,fds,rec)
    with patch.object(socket,"recv_fds",side_effect=ConnectionResetError()):
     with self.assertRaises(ps.ProbeUnavailable):ps.probe_holder(path,worker,fds,rec,attempts=2)
    ps.probe_holder(path,worker,fds,rec);self.assertIsNone(worker.poll());self.assertFalse((root/"current").exists())
   finally:
    if worker.poll() is None:os.kill(worker.pid,signal.SIGCONT);worker.terminate()
    worker.wait(timeout=5);warnings=worker.stderr.read();worker.stderr.close()
   self.assertIn(b"WARN lease connection",warnings)
 def test_h2_striping(self):
  used=[]
  class Client:
   @contextlib.contextmanager
   def stream(self,*args,**kwargs):
    used.append(self);yield types.SimpleNamespace(status_code=206,headers={},iter_raw=lambda n:(),http_version="HTTP/2")
  tr=ranges.Transport.__new__(ranges.Transport);tr.clients=[Client() for _ in range(4)];tr.mode="h2";tr.cursor=0;tr.lock=threading.Lock()
  for i in range(8):
   with tr.open("mock",i<<24,((i+1)<<24)-1):pass
  self.assertEqual(used,tr.clients*2)
 def test_window(self):
  class Client:
   def __init__(self,*a):self.stats={"retries":0}
   def fetch(self,q,o,k):return b"X"
  with contextlib.ExitStack() as st:
   fast=types.SimpleNamespace(Transport=lambda *a:types.SimpleNamespace(close=lambda:None,mode="h2"),Ranges=Client)
   m=bootstrap.Multi(fast,"mock",80<<24,st,{},threading.Event());m.stats["retries"]=2;m.read(1);self.assertEqual(m.window,2);m.read(32);self.assertEqual(m.window,3)
   with self.assertRaises(RuntimeError):bootstrap.Multi(fast,"mock",1,st,{},threading.Event(),workers=9)
if __name__=="__main__":unittest.main()
