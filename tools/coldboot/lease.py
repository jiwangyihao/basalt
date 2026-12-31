"""Unix socket lease for a single shared Engram directory and payload."""
import os
import socket
import sys
from split import N, H, check, up


def hold(path):
    d, h, c, n, k, g = map(int, os.environ["BASALT_ENGRAM_SPLIT"].split(":"))
    p = int(os.environ["BASALT_ENGRAM_PREFIX"])
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
        os.umask(0o077)
        server.bind(os.fspath(path))
        server.listen(4)
        print("SPLIT_READY", g, file=sys.stderr, flush=True)
        while True:
            conn, _ = server.accept()
            try:
                with conn:
                    conn.settimeout(2)
                    socket.send_fds(conn, [f"{n}:{k}:{g}:0".encode()], [d,h,c,p])
            except OSError:
                continue


def receive(path, gen, *, owner=None, env=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
        sock.settimeout(5)
        sock.connect(os.fspath(path))
        if owner is not None:
            from reuse import peer
            peer(sock, owner)
        msg, fds, flags, _ = socket.recv_fds(sock, 128, 4)
    try:
        check(len(fds)==4 and not flags & (socket.MSG_CTRUNC|socket.MSG_TRUNC), "lease descriptors")
        check(gen>0 and msg==f"{N}:{H}:{gen}:0".encode(), "lease geometry")
        d,h,c,p = fds
        info = os.fstat(d)
        check(os.path.samestat(info,os.fstat(h)) and info.st_size==up(N*4)+up(H*144), "shared hot size")
        check(os.fstat(c).st_size==((N-H+27)//28)*4096 and os.fstat(p).st_size==4096, "cold size")
        for fd in fds:
            os.set_inheritable(fd, True)
        if env is None: env = os.environ
        env.update(BASALT_ENGRAM_SPLIT=f"{d}:{h}:{c}:{N}:{H}:{gen}", BASALT_ENGRAM_PREFIX=str(p))
        return f"/proc/self/fd/{c}"
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1]!="hold":
        raise SystemExit("usage: lease.py hold SOCKET")
    hold(sys.argv[2])
