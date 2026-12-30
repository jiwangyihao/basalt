#!/usr/bin/env python3
import os,sys,socket,struct
from pathlib import Path
def check(x):
 if not x:raise RuntimeError("split lease mismatch")
def hold(path):
 mode=os.environ.get("BASALT_ENGRAM_INPLACE","0");check(mode in ("0","1"))
 d,h,c,n,k,g=map(int,os.environ["BASALT_ENGRAM_SPLIT"].split(":"));p=int(os.environ["BASALT_ENGRAM_PREFIX"])
 with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as s:
  os.umask(0o077);s.bind(path);s.listen(4);print("SPLIT_READY",g,file=sys.stderr,flush=True)
  while True:
   conn,_=s.accept()
   try:
    with conn:
     conn.settimeout(2)
     if struct.unpack("3i",conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]!=os.geteuid():continue
     socket.send_fds(conn,[f"{n}:{k}:{g}:{mode}".encode()],[d,h,c,p])
   except OSError as exc:
    try:print("WARN lease connection",type(exc).__name__,exc.errno,file=sys.stderr,flush=True)
    except OSError:pass
    continue
def receive(path,gen):
 with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as s:
  s.connect(path);check(struct.unpack("3i",s.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]==os.geteuid());msg,fds,flags,_=socket.recv_fds(s,128,4);check(len(fds)==4 and not flags&socket.MSG_CTRUNC)
 d,h,c,p=fds;n,k,g,mode=map(int,msg.decode().split(":"));check(g==gen and g>0 and mode in (0,1));os.environ["BASALT_ENGRAM_INPLACE"]=str(mode)
 for fd in fds:os.set_inheritable(fd,True)
 os.environ.update(BASALT_ENGRAM_SPLIT=f"{d}:{h}:{c}:{n}:{k}:{g}",BASALT_ENGRAM_PREFIX=str(p));return f"/proc/self/fd/{c}"
if __name__=="__main__":
 if sys.argv[1:2]==["hold"]:hold(sys.argv[2])

 else:raise SystemExit("usage: lease.py hold SOCKET")
