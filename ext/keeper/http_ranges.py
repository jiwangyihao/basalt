# SPDX-License-Identifier: MPL-2.0
"""HTTP/1.1 range reads with single-flight redirect discovery and bounded idle sockets."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import http.client
import os
import re
import threading
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

MAX = 64 << 20
_lock = threading.Lock()
_counters = dict(retry_count=0, redirect_refreshes=0)
_idle = OrderedDict()
_routes = OrderedDict()


def stats():
    with _lock:
        return _counters.copy()


def _count(key):
    with _lock:
        _counters[key] += 1


def _origin(url):
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.username is not None or u.password is not None:
        raise ValueError("invalid download address")
    return u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80)


def _connect(origin):
    scheme, host, port = origin
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    return cls(host, port, timeout=45)


@contextmanager
def _connection(origin):
    with _lock:
        pool = _idle.get(origin)
        conn = pool.pop() if pool else None
    if conn is None:
        conn = _connect(origin)
    try:
        yield conn
        if conn.sock is not None:
            with _lock:
                pool = _idle.setdefault(origin, [])
                _idle.move_to_end(origin)
                if len(pool) < 32:
                    pool.append(conn)
                    conn = None
                if len(_idle) > 32:
                    for stale in _idle.popitem(last=False)[1]:
                        stale.close()
    finally:
        if conn is not None:
            conn.close()


class _Route:
    def __init__(self):
        self.resolve = threading.Lock()
        self.entry = None
        self.refresh = False


def _route(url, token):
    # Never share a signed capability across credential changes.
    key = (url, hashlib.sha256(token.encode()).digest())
    with _lock:
        if key not in _routes:
            _routes[key] = _Route()
            if len(_routes) > 64:
                _routes.popitem(last=False)
        _routes.move_to_end(key)
        return _routes[key]


def _drain(response, conn):
    # Keep short, framed redirect responses reusable; never ingest a large error body.
    if response.length is not None and response.length <= 65536:
        return response.read()
    conn.close()
    return b""


class _Expired(Exception):
    pass


def _validate(response, start, end, total):
    if response.status != 206:
        raise ValueError(f"expected HTTP 206, got {response.status}")
    span = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", response.getheader("Content-Range", ""))
    if not span or (int(span[1]), int(span[2])) != (start, end) or int(span[3]) <= end or (
            total is not None and int(span[3]) != total):
        raise ValueError("wrong Content-Range")
    if response.getheader("Content-Encoding", "identity") != "identity":
        raise ValueError("encoded download")
    if response.getheader("Content-Length") not in (None, str(end-start+1)):
        raise ValueError("wrong Content-Length")


def fetch_range(url, start, length, retries=12, *, total=None):
    """Read exactly one interval. Reconnect only for the still missing suffix."""
    if start < 0 or not 0 < length <= MAX or retries < 0:
        raise ValueError("invalid range")
    source = _origin(url)
    token = os.environ.get("BASALT_DOWNLOAD_TOKEN", "")
    if token and (source[0] != "https" or any(c.isspace() for c in token)):
        raise ValueError("token requires HTTPS and no whitespace")
    route = _route(url, token)
    data = bytearray(length)
    end = start + length - 1
    done = 0
    refusals = 0
    for attempt in range(retries+1):
        if attempt:
            _count("retry_count")
        # Serialize discovery only until a valid response header, not the payload.
        route.resolve.acquire()
        resolving = True
        try:
            # Two refused capabilities may indicate an HF signature bound to
            # an exact Range. Resolve this suffix privately instead of racing
            # other threads through repeated invalidations of their URLs.
            private = refusals >= 2
            entry = None if private else route.entry
            if entry is not None:
                route.resolve.release()
                resolving = False
            elif private:
                route.resolve.release()
                resolving = False
                _count("redirect_refreshes")
            elif route.refresh:
                _count("redirect_refreshes")
            target = entry[0] if entry else url
            interval = f"bytes={start+done}-{end}"
            for _ in range(6):
                origin = _origin(target)
                u = urlsplit(target)
                headers = {"Range": interval, "Accept-Encoding": "identity"}
                if token and origin == source:
                    headers["Authorization"] = "Bearer " + token
                with _connection(origin) as conn:
                    conn.request("GET", urlunsplit(("", "", u.path or "/", u.query, "")), headers=headers)
                    with conn.getresponse() as response:
                        status = response.status
                        if status in (301, 302, 303, 307, 308):
                            location = response.getheader("Location")
                            if not location:
                                raise ValueError("missing redirect location")
                            _drain(response, conn)
                            target = urljoin(target, location)
                            if origin[0] == "https" and _origin(target)[0] != "https":
                                raise ValueError("insecure redirect")
                            continue
                        if status in (401, 403, 410) or (target != url and status in (400, 416)):
                            # A stale peer must not invalidate a newer peer’s URL, even
                            # when the replacement has exactly the same spelling.
                            refusals += 1
                            if resolving:
                                route.refresh = True
                            elif not private:
                                with route.resolve:
                                    if route.entry is entry:
                                        route.entry = None
                                        route.refresh = True
                            if target == url:
                                raise OSError("origin authorization failed")
                            raise _Expired
                        if status in (408, 429) or status >= 500:
                            raise OSError("temporary download failure")
                        _validate(response, start+done, end, total)
                        if resolving:
                            route.entry = (target,)
                            route.refresh = False
                            route.resolve.release()
                            resolving = False
                        while done < length:
                            chunk = response.read1(min(1 << 20, length-done))
                            if not chunk:
                                raise EOFError
                            data[done:done+len(chunk)] = chunk
                            done += len(chunk)
                        if response.length is None:
                            conn.close()
                        return data
            raise ValueError("too many redirects")
        except (_Expired, http.client.HTTPException, OSError, EOFError) as exc:
            if attempt == retries:
                raise RuntimeError(f"download failed at byte {start+done}") from None
            expired = isinstance(exc, _Expired)
        finally:
            if resolving:
                route.resolve.release()
        if not expired:
            time.sleep(min(8, 0.25 * 2**attempt))
