import os, concurrent.futures as cf

def need(ok,reason):
 if not ok:raise RuntimeError(reason)

class Multi:
 def __init__(self,fast,url,n,stack,log,cancel,workers=4,timeout=120):
  need(1<=workers<=8 and 10<=timeout<=300,"range settings")
  self.workers=workers;self.window=workers;self.last=0;self.stable=0
  tr=fast.Transport(os.getenv("ENGRAM_HTTP",os.getenv("STREAM_HTTP","auto")),workers,timeout);stack.callback(tr.close)
  self.pool=stack.enter_context(cf.ThreadPoolExecutor(workers));self.pending=[];self.off=0;self.n=n;self.buf=memoryview(b"");self.cancel=cancel
  self.client=fast.Ranges(tr,{0:(url,n)});self.tr=tr;log["hot_network"]=self.client.stats;self.stats=self.client.stats
  self.stats.update(window=workers,min_window=workers,timeout_s=timeout,transport=tr.mode)
  self.fill()
 def fill(self):
  while len(self.pending)<self.window and self.off<self.n and not self.cancel.is_set():
   k=min(16<<20,self.n-self.off);self.pending.append(self.pool.submit(self.client.fetch,0,self.off,k));self.off+=k
 def read(self,n):
  out=bytearray()
  while len(out)<n:
   if not self.buf:
    if not self.pending:break
    self.buf=memoryview(self.pending.pop(0).result())
    retries=self.stats["retries"]
    if retries>self.last:self.window=max(1,self.window//2);self.stable=0
    else:
     self.stable+=1
     if self.stable>=32:self.window=min(self.workers,self.window+1);self.stable=0
    self.last=retries;self.stats.update(window=self.window,min_window=min(self.stats["min_window"],self.window));self.fill()
   size=min(n-len(out),len(self.buf));out.extend(self.buf[:size]);self.buf=self.buf[size:]
  return out
