import os,sys,io,contextlib,subprocess,socket,tempfile,unittest,threading,types,runpy,signal
from pathlib import Path
from unittest.mock import patch
base=Path(__file__).resolve().parent
import ranges, multi as bootstrap
import numpy as np
class Tests(unittest.TestCase):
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