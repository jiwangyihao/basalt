# SPDX-License-Identifier: MPL-2.0
"""Bounded streaming Range client. No response bodies or signed URLs logged."""
import email.utils
import random
import threading
import time
from contextlib import contextmanager
from urllib.parse import urlsplit


def retry_delay(value, attempt):
    try:
        if value and value.isdecimal():
            return max(1, int(value))
        if value:
            return max(1, email.utils.parsedate_to_datetime(value).timestamp()-time.time())
    except (TypeError, ValueError, OverflowError):
        pass
    return min(60, 2**attempt)+random.random()


class Transport:
    def __init__(self, mode, workers, timeout=90):
        self.timeout = timeout
        self.cursor = 0
        self.local = threading.local()
        self.clients = []
        self.lock = threading.Lock()
        if mode != "h1":
            try:
                import httpx, h2
            except ImportError:
                if mode == "h2":
                    raise RuntimeError("install httpx[http2] for h2") from None
            else:
                self.clients = [httpx.Client(http2=True, follow_redirects=False, timeout=httpx.Timeout(timeout, connect=10),
                    limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers))
                    for _ in range(min(4, workers))]
                self.errors = (httpx.TransportError, OSError)
                self.mode = "h2"
                return
        import requests
        self.errors = (requests.RequestException, OSError)
        self.mode = "h1"

    @contextmanager
    def open(self, url, start, end):
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.mode == "h2":
            with self.lock:
                client = self.clients[self.cursor % len(self.clients)]
                self.cursor += 1
            with client.stream("GET", url, headers=headers) as r:
                yield r.status_code, r.headers, r.iter_raw(256*1024), r.http_version
        else:
            import requests
            if not hasattr(self.local, "session"):
                self.local.session = requests.Session()
                with self.lock:
                    self.clients.append(self.local.session)
            with self.local.session.get(url, headers=headers, stream=True, timeout=(10,self.timeout),
                                        allow_redirects=False) as r:
                yield r.status_code, r.headers, r.iter_content(256*1024), "HTTP/1.1"

    def close(self):
        for c in self.clients:
            c.close()


class Ranges:
    def __init__(self, transport, sources, attempts=8, sleep=time.sleep, clock=time.monotonic):
        self.transport, self.sources, self.attempts = transport, sources, attempts
        self.sleep, self.clock = sleep, clock
        self.sign = threading.Lock()
        self.lock = threading.Lock()
        self.cache = {}
        self.until = 0
        self.stats = dict(retries=0, throttled=0, received=0, requests=0, h2=0, resolves=0, causes={}, resumed=0)

    def wait(self):
        while True:
            with self.lock:
                delay = self.until-self.clock()
            if delay <= 0:
                return
            self.sleep(delay)

    def throttle(self, headers, attempt):
        delay = retry_delay(headers.get("Retry-After"), attempt)
        with self.lock:
            self.until = max(self.until, self.clock()+delay)
            self.stats["throttled"] += 1

    def target(self, q, attempt):
        with self.sign:
            cached = self.cache.get(q)
            if cached and cached[1] > self.clock():
                return cached[0]
            self.wait()
            origin = self.sources[q][0]
            self.stats["resolves"] += 1
            with self.transport.open(origin, 0, 0) as (status, headers, _, version):
                if status == 429:
                    self.throttle(headers, attempt)
                    return None
                if 500 <= status < 600:
                    raise OSError("resolve unavailable")
                if status in (301,302,303,307,308):
                    url = headers.get("Location", "")
                    if urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
                        raise ValueError("bad CDN redirect")
                elif status == 206:
                    url = origin
                else:
                    raise ValueError(f"resolve status {status}")
                self.cache[q] = (url, self.clock()+1200)
                return url

    def fetch(self, q, start, size):
        total = self.sources[q][1]
        if not (0 <= start < start+size <= total):
            raise ValueError("range outside source")
        buf = bytearray(size)
        done, end = 0, start+size-1
        for attempt in range(self.attempts):
            if attempt:
                with self.lock:
                    causes = self.stats["causes"]
                    causes[cause] = causes.get(cause,0)+1
                    self.stats["resumed"] += int(done>0)
            cause = "transport"
            try:
                url = self.target(q, attempt)
                if url is None:
                    cause = "resolve_throttle"
                    continue
                self.wait()
                pos = start+done
                with self.transport.open(url, pos, end) as (status, headers, chunks, version):
                    with self.lock:
                        self.stats["requests"] += 1
                        self.stats["h2"] += int(version == "HTTP/2")
                    if status == 429:
                        cause = "429"
                        self.throttle(headers, attempt)
                        continue
                    if status in (401,403,410):
                        with self.sign:
                            if self.cache.get(q, (None,))[0] == url:
                                self.cache.pop(q)
                        cause = str(status)
                        raise OSError("expired")
                    if status in (408,425) or 500 <= status < 600:
                        cause = str(status)
                        raise OSError("transient status")
                    if (status != 206 or headers.get("Content-Range") != f"bytes {pos}-{end}/{total}"
                            or headers.get("Content-Encoding", "identity") != "identity"
                            or int(headers.get("Content-Length", size-done)) != size-done):
                        raise ValueError(f"invalid Range response: tier={q} offset={pos} status={status}")
                    for chunk in chunks:
                        if done+len(chunk) > size:
                            raise ValueError("oversize range")
                        buf[done:done+len(chunk)] = chunk
                        done += len(chunk)
                    if done != size:
                        cause = "short"
                        raise OSError("short response")
                with self.lock:
                    self.stats["received"] += size
                return buf
            except self.transport.errors as exc:
                if cause == "transport":cause = type(exc).__name__
                if done == size:
                    done = 0
                if attempt+1 < self.attempts:
                    self.sleep(retry_delay(None, attempt))
            finally:
                if attempt:
                    with self.lock:
                        self.stats["retries"] += 1
        raise RuntimeError(f"range exhausted tier={q} offset={start+done}")
