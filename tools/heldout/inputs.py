import os, json, subprocess, struct, random, re, hashlib, collections
from pathlib import Path
w=Path(os.environ["WORK"]); p=Path(os.environ["DATA"])
rng=random.Random(11982)
tok=subprocess.Popen(["./token"],cwd=p.resolve(),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def encode(s):
    b=s.encode();tok.stdin.write(struct.pack("<I",len(b))+b);tok.stdin.flush()
    n,=struct.unpack("<I",tok.stdout.read(4));v=tok.stdout.read(4*n);assert len(v)==4*n;return v
def frames(path):
    with path.open("rb") as f:
        while x:=f.read(4):
            n,=struct.unpack("<I",x);b=f.read(n*4);assert len(b)==4*n;yield b
def key(b):return hashlib.blake2b(b,digest_size=16).digest()
old=list(frames(p/"train.ids")); stats=json.loads((p/"training.json").read_text())
assert len(old)==sum(x["files"] for x in stats) and sum(map(len,old))==4*sum(x["tokens"] for x in stats)
seen=set(map(key,old));del old
def docs():
    files=sorted(Path(os.environ["PDF_ROOT"]).rglob("*.pdf"));rng.shuffle(files)
    for f in files:
        if f.is_symlink() or not re.search("zh|cn|ctex|cjk|thesis|hanz|chinese|gb77|pinyin|lshort",str(f),re.I):continue
        s=subprocess.run(["pdftotext",str(f),"-"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL).stdout.decode(errors="ignore")
        if len(re.findall("[一-鿿]",s))>=max(300,len(s)*.07):yield f.name,s
def py():
    files=[]
    for root in [Path(os.environ["PYTHON_ROOT"])]:
        for d,dirs,names in os.walk(root):
            dirs[:]=[x for x in dirs if not x.startswith(".") and x not in ("vendor","_vendor","third_party")]
            for name in names:
                if name.endswith(".py"):files.append(Path(d)/name)
    files.sort();rng.shuffle(files)
    for f in files:
        if f.is_symlink() or not 1500<f.stat().st_size<200000:continue
        s=f.read_text(errors="ignore")
        if "def " in s and "\x00" not in s:yield f.parent.name,s
counts={};train=[[],[]];tests=[]
for domain,items in enumerate((py(),docs())):
    test=[];n=m=0;uniq=set();files=0
    for name,s in items:
        sig=key("".join(s.split()).encode())
        if sig in uniq:continue
        uniq.add(sig);b=encode(s)
        if key(b) in seen:continue
        seen.add(key(b));files+=1
        if n<262144 and (domain or files%9==0):
            test.append(b);n+=len(b)//4
        else:train[domain].append(b);m+=len(b)//4
        if m>=52000000 and n>=262144:break
    assert n>=262144,(domain,n);tests.append(b"".join(test)[:262144*4])
    counts[domain]=dict(files=files,held_files=len(test),train_tokens=m); print(counts,flush=True)
assert tok.stdin and not tok.stdin.close() and tok.wait()==0
for j,t in enumerate(tests): (w/f"test{j}").write_bytes(t)
assert not any(t in b for t in tests for b in train[0]+train[1])
with (w/"train").open("wb") as out:
    seq=[(j,b) for j,l in enumerate(train) for b in l];rng.shuffle(seq)
    for j,b in seq:out.write(struct.pack("<II",j,len(b)//4)+b)
(w/"samples.json").write_text(json.dumps(dict(old=stats,new=counts),indent=2))
