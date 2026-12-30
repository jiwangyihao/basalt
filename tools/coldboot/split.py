#!/usr/bin/env python3
import argparse,os,sys,hashlib,mmap,fcntl,json,subprocess,struct,contextlib
from pathlib import Path
import numpy as np
N=768022850; SHA="ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"
def check(ok,msg):
 if not ok:raise ValueError(msg)
def up(n):return (n+4095)//4096*4096
def dig(x):return hashlib.sha256(x).hexdigest()
def ro(fd):return os.open(f"/proc/self/fd/{fd}",os.O_RDONLY)
def segment(stack,name,size):
 fd=os.memfd_create(name,os.MFD_ALLOW_SEALING);stack.callback(os.close,fd);os.ftruncate(fd,size);m=mmap.mmap(fd,size);stack.callback(m.close);return fd,m
def sealed(stack,fd,m):
 m.close();fcntl.fcntl(fd,fcntl.F_ADD_SEALS,15);r=ro(fd);stack.callback(os.close,r);return r
