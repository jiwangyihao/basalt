"""CR11 only. A daemon drains the engine socket; no queue, disk spool or request text."""
import http.client
import json
import os
import socket
import ssl
import stat
import struct
import threading
import time
from urllib.parse import urlsplit
import uuid


class IngestTokens:
    """One bounded nonblocking pipe reader; only complete LF records take effect."""
    def __init__(self, fd):
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            raise ValueError("expected ingest pipe")
        os.set_blocking(fd, False)
        self.fd = fd
        self.lock = threading.Lock()
        self.pending = bytearray()
        self.token = None

    def latest(self):
        with self.lock:
            return self._drain()

    def _drain(self):
        for _ in range(8):
            try:
                chunk = os.read(self.fd, 4096)
            except BlockingIOError:
                break
            if not chunk:
                break
            for c in chunk:
                if c == 10:
                    if self.pending is not None and self.pending:
                        self.token = self.pending.decode("ascii")
                    self.pending = bytearray()
                elif self.pending is not None:
                    if 33 <= c <= 126 and len(self.pending) < 4096:
                        self.pending.append(c)
                    else:
                        self.pending = None
        return self.token


def panel_host(origin):
    if not origin.isascii() or any(ord(c) <= 32 or ord(c) >= 127 for c in origin):
        raise ValueError("invalid panel origin")
    url = urlsplit(origin)
    if (url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None
            or url.path not in ("", "/") or url.query or url.fragment or "?" in origin or "#" in origin
            or "%" in url.netloc or chr(92) in url.netloc or url.port == 0):
        raise ValueError("expected an authenticated HTTPS origin")
    return url.hostname, url.port or 443


def valid(body):
    off = frames = 0
    while off < len(body):
        if len(body)-off < 28 or frames >= 1024:
            return False
        magic, _, _, domain, _, n, words = struct.unpack_from("<7I", body, off)
        off += 28
        if magic != 0x43523131 or domain > 1 or not 1 <= n <= 256 or words > n*48 or off+4*words > len(body):
            return False
        groups = width = 0
        for (word,) in struct.iter_unpack("<I", memoryview(body)[off:off+4*words]):
            if word >> 31:
                groups += 1
                width = 0
            width += 1
            if not 1 <= groups <= n*6 or width > 8 or (word & 0x7fffffff) >= 768022850:
                return False
        off += words*4
        frames += 1
    return frames > 0


class Sender:
    def __init__(self, origin, tokens):
        self.host, self.port = panel_host(origin)
        self.tokens = tokens
        self.rejected = None
        self.stream = str(uuid.uuid4())
        self.seq = 0
        self.conn = None
        self.earliest = 0.0

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def deliver(self, body):
        if not valid(body):
            return False
        seq = str(self.seq)
        self.seq += 1
        deadline = time.monotonic()+1.25
        for attempt in range(3):
            delay = self.earliest-time.monotonic()
            if delay > 0:
                if self.earliest >= deadline:
                    break
                time.sleep(delay)
            token = self.tokens.latest()
            if not token or token == self.rejected:
                break
            if time.monotonic() >= deadline:
                break
            self.earliest = time.monotonic()+0.035
            status = 0
            retry = 0.05*(2**attempt)
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(self.host, self.port, timeout=.32,
                                                            context=ssl.create_default_context())
                headers = {"Content-Type": "application/octet-stream", "X-CR11-Stream": self.stream,
                           "X-CR11-Seq": seq, "Authorization": "Bearer "+token}
                self.conn.request("POST", "/api/telemetry/engram_cooccur", body, headers)
                response = self.conn.getresponse()
                status = response.status
                reply = response.read(4097)
                if status == 200 and len(reply) <= 4096 and json.loads(reply).get("ok") is True:
                    return True
                if status == 401:
                    self.rejected = token
                elif status in (429, 503):
                    hint = response.getheader("Retry-After", "")
                    if hint.isdigit():
                        retry = max(retry, int(hint[:6]))
            except (OSError, http.client.HTTPException, ValueError, AttributeError):
                pass
            self.close()
            if status not in (0, 401, 429, 503):
                break
            self.earliest = max(self.earliest, time.monotonic()+retry)
        return False

    def pump(self, sock):
        # The C++ producer waits at most 1.5s on its own sender thread. Never join from inference.
        with sock:
            try:
                while packet := sock.recv(8+128*1024+1):
                    if len(packet) < 8:
                        continue
                    ok = len(packet) <= 8+128*1024 and self.deliver(packet[8:])
                    sock.sendall(packet[:8]+bytes([ok]))
            except Exception:
                # Fail closed for data, open for inference. No raw responses or credentials in logs.
                pass
            finally:
                self.close()


def channel(env, reader, leases):
    """Return a child endpoint plus the sealed mask. Only the server retains the grant pipe."""
    import fcntl
    token = int(env["BASALT_TELEMETRY_TOKEN_FD"])
    mask = int(env["BASALT_TELEMETRY_MASK_FD"])
    if token == mask or min(token, mask)<3 or token in leases or mask in leases:
        raise ValueError("bad telemetry descriptors")
    if fcntl.fcntl(mask, getattr(fcntl, "F_GET_SEALS", 1034)) & 15 != 15:
        raise ValueError("unsealed mask")
    os.set_inheritable(token, False)
    os.set_inheritable(mask, False)
    if reader is None or reader.fd != token:
        reader = IngestTokens(token)
    sender = Sender(env["BASALT_TELEMETRY_URL"], reader)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        threading.Thread(target=sender.pump, args=(parent,), name="cr11", daemon=True).start()
    except BaseException:
        child.close()
        parent.close()
        raise
    return child, mask, reader
