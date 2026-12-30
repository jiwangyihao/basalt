#!/usr/bin/env python3
import os,hashlib,mmap
from pathlib import Path
import numpy as np
N=768022850; SHA="ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"
def check(ok,msg):
 if not ok:raise ValueError(msg)
def up(n):return (n+4095)//4096*4096
def dig(x):return hashlib.sha256(x).hexdigest()
def segment(stack,name,size):
 fd=os.memfd_create(name,os.MFD_CLOEXEC);stack.callback(os.close,fd);os.ftruncate(fd,size);m=mmap.mmap(fd,size);stack.callback(m.close);return fd,m
