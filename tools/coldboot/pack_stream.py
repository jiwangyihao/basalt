#!/usr/bin/env python3
"""Single source stream; no buckets, full permutation or intermediate weight copy."""
import sys,os,hashlib,contextlib,time,json,stat,fcntl,argparse,subprocess
from pathlib import Path
import numpy as np
import tempfile,io
from split import N,SHA,up,dig,check,segment,sealed
H=276927630;G=1<<30
def syncdir(p):
    fd=os.open(p,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def publish(p,data):
    raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode();check(len(raw)<=256<<10,"checkpoint too large")
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(f.name,p);syncdir(p.parent)
def regular(p):
    s=p.lstat();check(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.geteuid(),"not private regular file")
def room(path,needed):
    fs=os.statvfs(path);check(fs.f_bavail*fs.f_frsize>=needed,"disk safety floor")

def switch(root,gen,expected,record):
    # Called with the publisher lock held and the new holder live.
    cur=root/"current";new=root/f"gen-{gen}"
    check((os.readlink(cur) if cur.is_symlink() else None)==expected and (not cur.exists() or cur.is_symlink()),"stale parent")
    check(json.loads((new/"verified.json").read_bytes())==record and record["gen"]==gen,"unverified generation")
    tmp=root/f".switch-{gen}-{os.getpid()}";tmp.symlink_to(new.name);os.replace(tmp,cur);syncdir(root)

MAX=1<<20
class ProbeUnavailable(RuntimeError):pass

def probe_holder(path,worker,fds,rec,attempts=20):
    import socket,struct
    for attempt in range(attempts):
        check(worker.poll() is None,"holder exited")
        try:
            with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as s:
                s.settimeout(2);s.connect(str(path))
                pid,uid,_=struct.unpack("3i",s.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                check(pid==worker.pid and uid==os.geteuid(),"wrong holder")
                msg,got,flags,_=socket.recv_fds(s,128,4)
                try:
                    if not msg:raise ConnectionResetError("empty lease")
                    expected=("%d:%d:%d:%d"%(rec["n"],rec["h"],rec["gen"],rec["mode"])).encode()
                    check(msg==expected and not flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC) and len(got)==4 and all(os.path.samestat(os.fstat(x),os.fstat(y)) and fcntl.fcntl(x,fcntl.F_GETFL)&3==0 for x,y in zip(got,fds)),"holder receipt")
                finally:
                    for fd in got:os.close(fd)
                return
        except OSError as e:
            if attempt:print("WARN probe retry",attempt,e.errno,file=sys.stderr,flush=True)
            time.sleep(min(.5,.025*(attempt+1)))
    check(worker.poll() is None,"holder exited")
    raise ProbeUnavailable(f"unconfirmed holder retained PID={worker.pid}")

def assemble(stack,src,bits,groups,root,gen,pin,gpin,*,mode="inplace",n=N,h=H,expected=SHA,reserve=8*G,resume=False,fail=lambda _:None):
    check(mode in ("compact","inplace"),"unknown mode");original=mode=="inplace"
    start=time.monotonic();check(0<h<n<2**31 and 0<gen<2**63 and reserve>=0,"geometry")
    check(len(bits)==(n+7)//8 and dig(bits)==pin and (not n%8 or bits[-1]>>(n%8)==0),"mask")
    check(len(groups)<=4*MAX and len(groups)%4==0 and dig(groups)==gpin,"groups digest")
    ids=np.frombuffer(groups,"<u4");order=np.argsort(ids);keys=ids[order];k=len(ids);mask=np.frombuffer(bits,np.uint8)
    check(k<=n-h and np.all(keys<n) and np.all(keys[1:]>keys[:-1]) and not ((mask[keys//8]>>(keys%8))&1).any(),"duplicate, hot or out-of-range group")
    if original:k=0;keys=keys[:0];order=order[:0]
    size=320+n*144 if original else ((n-h+27)//28)*4096;boundary=n if original else ((n-h-k)//28)*28
    ident=dict(schema="original481.1" if original else "direct107.1",mode=int(original),gen=gen,source=expected,mask=pin,groups=gpin,n=n,h=h,k=k,size=size)
    root.mkdir(mode=0o700,exist_ok=True);st=root.lstat();check(stat.S_ISDIR(st.st_mode) and st.st_uid==os.geteuid() and not st.st_mode&0o077,"private root")
    lock=os.open(root,os.O_DIRECTORY|os.O_RDONLY);stack.callback(os.close,lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=root/f"gen-{gen}";cold=out/"cold.bin";mark=out/"building.json";ok=out/"verified.json"
    reopen=resume and ok.exists()
    if resume:
        check(not out.is_symlink(),"unsafe generation");regular(mark);regular(cold)
        check(json.loads(mark.read_bytes())==ident and cold.stat().st_size<=size,"resume identity")
        if hasattr(src,"fileno") and not isinstance(src,io.BytesIO):check(not os.path.samestat(os.fstat(src.fileno()),cold.stat()),"source alias")
        room(root,size-cold.stat().st_size+reserve+8192)
    else:
        room(root,size+reserve+8192);out.mkdir(mode=0o700);syncdir(root);publish(mark,ident)
    df,dm=segment(stack,"directory",up(n*4));hf,hm=segment(stack,"hot",up(h*144));pf,pm=segment(stack,"prefix",4096)
    d=np.ndarray((n,),"<u4",buffer=dm);hot=np.ndarray((h,144),np.uint8,buffer=hm);sparse=np.empty((k,144),np.uint8)
    read_seconds=0.0
    def take(count):
        nonlocal read_seconds
        t=time.monotonic();v=src.read(count);read_seconds+=time.monotonic()-t;check(len(v)==count,"truncated source");return v
    head=take(320);check(head[:4]==b"GGUF","magic");pm[:320]=head;source_hash=hashlib.sha256(head);disk_hash=hashlib.sha256();tail=b"";i=j=0
    readonly=resume and cold.stat().st_size==size
    check(not reopen or readonly,"truncated verified generation")
    with cold.open("rb" if readonly else "r+b" if resume else "x+b") as dst:
        remaining=os.fstat(dst.fileno()).st_size
        def emit(data):
            nonlocal remaining,tail
            if original:
                disk_hash.update(data);keep=min(remaining,len(data));remaining-=keep
                if keep:check(dst.read(keep)==data[:keep],"existing prefix mismatch")
                if keep<len(data):check(dst.write(data[keep:])==len(data)-keep,"short write")
                return
            buf=tail+data;count=len(buf)//4032;tail=buf[count*4032:]
            if not count:return
            pages=np.zeros((count,4096),np.uint8);pages[:,:4032]=np.frombuffer(buf,np.uint8,count=count*4032).reshape(count,4032);v=pages.tobytes();disk_hash.update(v)
            keep=min(remaining,len(v));remaining-=keep
            if keep:check(dst.read(keep)==v[:keep],"existing prefix mismatch")
            if keep<len(v):check(dst.write(v[keep:])==len(v)-keep,"short write")
        if original:emit(head)
        for r in range(0,n,65536):
            e=min(r+65536,n);raw=take((e-r)*144);source_hash.update(raw);rows=np.frombuffer(raw,np.uint8).reshape(-1,144)
            a=np.unpackbits(mask[r//8:(e+7)//8],bitorder="little")[:e-r].astype(bool);x=int(a.sum());check(i+x<=h,"hot overflow")
            lo,hi=np.searchsorted(keys,[r,e]);local=keys[lo:hi]-r;slots=order[lo:hi];plain=~a;plain[local]=False;y=int(plain.sum())
            v=d[r:e];v[a]=np.arange(i,i+x,dtype="<u4")|0x80000000;hot[i:i+x]=rows[a];check(np.array_equal(hot[i:i+x],rows[a]),"hot mismatch")
            v[local]=boundary+slots;sparse[slots]=rows[local];check(np.array_equal(sparse[slots],rows[local]),"sparse mismatch")
            seq=np.arange(j,j+y,dtype="<u4");seq[seq>=boundary]+=k;v[plain]=seq;emit(raw if original else rows[plain].tobytes());i+=x;j+=y
            if r%(65536*64)==0:dst.flush();os.fdatasync(dst.fileno());room(root,reserve);fail(r)
        check(i==h and j+k==n-h and not src.read(1) and source_hash.hexdigest()==expected,"source SHA/count")
        leftover=tail;tail=b""
        for r in range(0,k,65536):emit(sparse[r:r+65536].tobytes())
        emit(leftover)
        if tail:emit(bytes(4032-len(tail)))
        check(not remaining and dst.tell()==size,"length");dst.flush();os.fsync(dst.fileno())
    del sparse,v,d,hot;write_done=time.monotonic();check(not any(dm[n*4:]) and not any(hm[h*144:]),"padding")
    opened=stack.enter_context(cold.open("rb"));C=opened.fileno();check(hashlib.file_digest(opened,"sha256").digest()==disk_hash.digest(),"readback failed");os.fchmod(C,0o400)
    record=dict(**ident,cold_sha=disk_hash.hexdigest(),dir_sha=dig(dm),hot_sha=dig(hm),read_block_s=read_seconds,stream_s=write_done-start)
    D=sealed(stack,df,dm);B=sealed(stack,hf,hm);P=sealed(stack,pf,pm);record["total_s"]=time.monotonic()-start
    if reopen:
        saved=json.loads(ok.read_bytes());check(all(saved[key]==record[key] for key in record if not key.endswith("_s")),"receipt mismatch");record=saved
    else:publish(ok,record)
    return record,dict(BASALT_ENGRAM_INPLACE=str(int(original)),BASALT_ENGRAM_SPLIT=f"{D}:{B}:{C}:{n}:{h}:{gen}",BASALT_ENGRAM_PREFIX=str(P)),(D,B,C,P)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("source");a.add_argument("mask",type=Path);a.add_argument("root",type=Path);a.add_argument("--groups",type=Path);a.add_argument("--groups-sha");a.add_argument("--mask-sha",required=True);a.add_argument("--gen",required=True,type=int);a.add_argument("--resume",action="store_true");a.add_argument("--hold",type=Path);a.add_argument("--switch-from")
    a.add_argument("--mode",choices=("inplace","compact"),default="inplace")
    v=a.parse_args();check(not v.switch_from or v.hold,"switch requires holder");check(bool(v.groups)==bool(v.groups_sha),"pin required")
    with contextlib.ExitStack() as st:
        src=sys.stdin.buffer if v.source=="-" else st.enter_context(open(v.source,"rb"))
        rec,env,fds=assemble(st,src,v.mask.read_bytes(),v.groups.read_bytes() if v.groups else b"",v.root,v.gen,v.mask_sha,v.groups_sha or dig(b""),mode=v.mode,resume=v.resume);print(json.dumps(rec),flush=True)
        if v.hold:
            import socket,time
            check(not os.path.lexists(v.hold),"fresh socket required")
            worker=subprocess.Popen([sys.executable,"-B",str(Path(__file__).with_name("lease.py")),"hold",str(v.hold)],env=dict(os.environ,**env),pass_fds=fds)
            switched=False;preserve=False
            try:
                try:probe_holder(v.hold,worker,fds,rec)
                except ProbeUnavailable:
                    preserve=True;raise
                if v.switch_from:
                    switch(v.root,v.gen,None if v.switch_from=="none" else v.switch_from,rec);switched=True
                st.close()
                check(worker.wait()==0,"holder failed")
            finally:
                if not preserve and worker.poll() is None:worker.terminate();worker.wait()
                if switched:
                    lock=os.open(v.root,os.O_RDONLY|os.O_DIRECTORY)
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX);cur=v.root/"current"
                        if cur.is_symlink() and os.readlink(cur)==f"gen-{v.gen}":
                            if v.switch_from=="none":cur.unlink()
                            else:
                                link=v.root/f".rollback-{os.getpid()}";link.symlink_to(v.switch_from);os.replace(link,cur)
                            syncdir(v.root)
                    finally:os.close(lock)
