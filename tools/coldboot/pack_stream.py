#!/usr/bin/env python3
"""Pack a verified Engram stream into one Hot50 memfd and a compact cold table."""
import argparse, contextlib, fcntl, hashlib, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from split import N, H, SHA, MIB, check, up, admit, segment, residency
from lease import hold
import cold_layout as cl


def syncdir(p):
    fd=os.open(p,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def publish(p,data):
    raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode();check(len(raw)<=256<<10,"checkpoint too large")
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(f.name,p);syncdir(p.parent)
def room(path,needed):
    fs=os.statvfs(path);check(fs.f_bavail*fs.f_frsize>=needed,"disk safety floor")


def assemble(stack, src, bits, root, gen, *, cold_layout, snapshot=None, n=N, h=H, expected=SHA, reserve=8192*MIB,
             warm_floor=4096, fail=lambda _:None, mask_sha256=None):
    start=time.monotonic()
    check(0<h<n<2**31 and 0<gen<2**63 and reserve>=0,"geometry")
    check(len(bits)==(n+7)//8 and (not n%8 or bits[-1]>>(n%8)==0),"mask")
    mask=np.frombuffer(bits,np.uint8)
    counts=np.array([i.bit_count() for i in range(256)],np.uint8)
    check(sum(int(counts[mask[p:p+MIB]].sum()) for p in range(0,len(mask),MIB))==h,"mask population")
    ds,hs=up(n*4),up(h*144)
    size=((n-h+27)//28)*4096
    cl.validate_config(cold_layout)
    reorder = cold_layout["kind"] == "reordered"
    extra = cl.EXTRA if reorder else 0
    budget = max(size, cl.disk_bytes(n-h)) if reorder else size
    before=admit(ds+hs+extra,warm_floor)
    pin = cl.MASK_PIN if mask_sha256 is None else mask_sha256
    if reorder and snapshot is None:
        snapshot = stack.enter_context(cl.preflight(cold_layout,bits,n,h,mask_sha256=pin))
        admit(ds+hs+extra,warm_floor)
        mask_pin = pin
    else:
        mask_pin = hashlib.sha256(bits).hexdigest()
        if reorder or mask_sha256 is not None: check(mask_pin == pin, "Hot50 mask changed")
    root.mkdir(exist_ok=True)
    lock=os.open(root,os.O_DIRECTORY|os.O_RDONLY)
    stack.callback(os.close,lock)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    room(root,budget+reserve+8192)
    out=root/f"gen-{gen}"; cold=out/"cold.bin"; ok=out/"verified.json"
    out.mkdir()
    def discard_partial():
        if not ok.exists():
            cold.unlink(missing_ok=True)
            out.rmdir()
            syncdir(root)
    stack.callback(discard_partial)
    buckets = cl.Buckets(stack, out, cold_layout, n, h, snapshot) if reorder else None
    df,dm=segment(stack,"native-hot50",ds+hs)
    hf=os.dup(df);stack.callback(os.close,hf)
    pf,pm=segment(stack,"prefix",4096)
    d=np.ndarray((n,),"<u4",buffer=dm)
    hot=np.ndarray((h,144),np.uint8,buffer=dm,offset=ds)
    digest=hashlib.sha256()
    hash_bytes=0
    read_seconds=0.0
    def take(buf):
        nonlocal read_seconds,hash_bytes
        start=time.monotonic()
        view=memoryview(buf)
        readinto=getattr(src,"readinto",None)
        while view:
            if readinto is not None:
                count=readinto(view)
            else:
                part=src.read(len(view))
                count=len(part)
                view[:count]=part
            check(count and 0<count<=len(view),"truncated source")
            view=view[count:]
        read_seconds+=time.monotonic()-start
        digest.update(buf)
        hash_bytes+=memoryview(buf).nbytes

    block=65536
    buffers=[bytearray(min(n,block)*144) for _ in range(2)]
    pages=np.zeros(((min(n,block)+27)//28,4096),np.uint8)
    staging=np.empty((min(n,block)+28,144),np.uint8)
    i=j=tail=0
    output_sha = None
    with cl.atomic_output(cold, size, reordered=reorder) as dst:
        def write(data):
            cl.write_all(dst, data)

        def emit(rows, indices=None):
            nonlocal tail
            count=len(rows) if indices is None else len(indices)
            if not count:return
            end=tail+count
            if indices is None:
                staging[tail:end]=rows
            else:
                np.take(rows,indices,axis=0,out=staging[tail:end],mode="clip")
            full,tail=divmod(end,28)
            if full:
                pages[:full,:4032]=staging[:full*28].reshape(full,4032)
                write(pages[:full])
                if tail:staging[:tail]=staging[full*28:end]

        def split_block(r,e,raw):
            nonlocal i,j
            rows=np.frombuffer(raw,np.uint8).reshape(-1,144)
            flags=np.unpackbits(mask[r//8:(e+7)//8],bitorder="little")[:e-r]
            hot_ids=np.flatnonzero(flags)
            x=len(hot_ids);check(i+x<=h,"hot overflow")
            directory=d[r:e]
            directory[hot_ids]=np.arange(i,i+x,dtype="<u4")|0x80000000
            if x:np.take(rows,hot_ids,axis=0,out=hot[i:i+x],mode="clip")
            plain=np.flatnonzero(flags==0)
            y=len(plain)
            if buckets:
                buckets.stage(rows,plain,directory)
            else:
                directory[plain]=np.arange(j,j+y,dtype="<u4")
                emit(rows,plain)
            i+=x;j+=y
            if r%(block*64)==0:
                dst.flush()
                admit(ds+hs+extra-(e*4+i*144),warm_floor)
                room(root,max(0,budget-(buckets.written if buckets else dst.tell()))+reserve);fail(r)

        head=bytearray(320);take(head);check(head[:4]==b"GGUF","magic");pm[:320]=head
        # Only the producer touches src. A single ordered consumer owns the output
        # and its partial page; join before the producer reuses either buffer.
        with ThreadPoolExecutor(max_workers=1) as writer:
            pending=None
            for index,r in enumerate(range(0,n,block)):
                e=min(n,r+block)
                raw=memoryview(buffers[index%2])[:(e-r)*144]
                take(raw)
                if pending is not None:pending.result()
                pending=writer.submit(split_block,r,e,raw)
            pending.result()
        check(i==h and j==n-h and src.read(1)==b"","source length or row count")
        check(hash_bytes==320+n*144,"Engram content hash coverage")
        check(digest.hexdigest()==expected,"source SHA256 mismatch")
        if buckets:
            admit(extra,warm_floor)
            output_sha = buckets.finish(dst,fail)
        elif tail:emit(np.zeros((28-tail,144),np.uint8))
        C=os.dup(dst.fileno());stack.callback(os.close,C)

    del d,hot
    write_done=time.monotonic()
    resident=residency(dm)
    check(resident==ds+hs,"memfd is not fully resident")
    after=admit(0,warm_floor)
    dm.close();pm.close()
    record=dict(schema="native-hot50",gen=gen,n=n,h=h,mode=0,size=size,cold_bytes=size,
                cold_identity=list(cl.identity(os.fstat(C))),cold_sha256=output_sha,cold_layout=cold_layout["kind"],layout_sha256=cold_layout.get("sha256"),
                bucket_bytes=buckets.written if buckets else 0,hot_backing="memfd",mapped_bytes=ds+hs,resident_bytes=resident,
                directory_bytes=ds,hot_bytes=hs,source_bytes=320+n*144,
                hash_bytes_total=hash_bytes,payload_bytes_total=320+n*144,
                available_before=before,available_after=after,source=digest.hexdigest(),
                sha256=digest.hexdigest(),mask_sha256=mask_pin,
                read_block_s=read_seconds,stream_s=write_done-start,total_s=time.monotonic()-start)
    publish(ok,record);syncdir(root)
    return record,dict(BASALT_ENGRAM_SPLIT=f"{df}:{hf}:{C}:{n}:{h}:{gen}",
                       BASALT_ENGRAM_PREFIX=str(pf)),(df,hf,C,pf)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",choices=["-"])
    parser.add_argument("mask",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--gen",type=int,required=True)
    parser.add_argument("--hold",type=Path,required=True)
    parser.add_argument("--reserve-mib",type=int,default=8192)
    parser.add_argument("--warm-floor-mib",type=int,default=4096)
    parser.add_argument("--cold-layout",type=json.loads,required=True)
    parser.add_argument("--verified-slots-fd",type=int)
    parser.add_argument("--mask-sha256", default=cl.MASK_PIN)
    args=parser.parse_args()
    check(not os.path.lexists(args.hold),"fresh socket required")
    with contextlib.ExitStack() as st:
        snapshot = None
        if args.verified_slots_fd is not None:
            check(args.cold_layout["kind"] == "reordered", "unexpected map fd")
            snapshot = st.enter_context(os.fdopen(args.verified_slots_fd,"rb",buffering=0))
        record,env,_=assemble(st,sys.stdin.buffer,args.mask.read_bytes(),args.root,args.gen,
                              cold_layout=args.cold_layout,mask_sha256=args.mask_sha256,snapshot=snapshot,reserve=args.reserve_mib*MIB,warm_floor=args.warm_floor_mib)
        print(json.dumps(record),flush=True)
        os.environ.update(env)
        hold(args.hold)


if __name__=="__main__":
    main()
