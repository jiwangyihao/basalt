"""KV exchange over the deployment tunnel. Only the disk mirror accepts PUT."""
import argparse
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import secrets
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.kv_keeper import Pool, memory_fs, run

HEX = r"[0-9a-f]{64}"
KEY = rf"({HEX})/({HEX})/([1-9][0-9]{{0,8}})"
BLOCK = 1 << 20
ERRORS = (OSError, ValueError, TypeError, KeyError, http.client.HTTPException)


def path_of(key):
    model, length, prefix = key
    return "/kv/" + b"/".join((model, prefix, length)).decode()


def key_of(path):
    match = re.fullmatch(KEY, path)
    if not match:
        raise ValueError
    model, prefix, length = match.groups()
    return model.encode(), length.encode(), prefix.encode()


def chunks(source, size, rate, *, disk=False):
    started = time.monotonic()
    sent = 0
    while sent < size:
        count = min(BLOCK, size - sent)
        data = os.pread(source.fileno(), count, sent) if disk else source.read(count)
        if not data:
            raise ValueError
        sent += len(data)
        if rate:
            time.sleep(max(0, started + sent / rate - time.monotonic()))
        yield data


def receive(pool, key, stream, headers, mirror, rate, expected=None):
    size = int(headers["Content-Length"])
    digest = headers["X-KV-Sha256"]
    if not digest or not re.fullmatch(HEX, digest) or (expected and expected != digest):
        raise ValueError
    with pool.lock:
        if key in pool.items:
            return
        if not pool.reserve(size, remote=not mirror):
            raise ValueError
    committed = False
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=pool.root, prefix=".part-", delete=False) as file:
            tmp = Path(file.name)
            if not mirror:
                tmp.unlink()  # anonymous staging survives only while a lease holds the FD
                tmp = None
            check = hashlib.sha256()
            for data in chunks(stream, size, rate):
                file.write(data)
                check.update(data)
            if file.tell() != size or check.hexdigest() != digest:
                raise ValueError
            file.flush()
            os.fsync(file.fileno())
            with pool.lock:
                if key in pool.items:
                    return
                name = None
                if mirror:
                    name = pool.root / (path_of(key)[4:].replace("/", "-") + "-" + digest)
                    tmp.replace(name)
                committed = pool.publish(key, file, size, digest.encode(), name)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
        if not committed:
            with pool.lock:
                pool.used -= size


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        self.request.settimeout(self.server.stream_timeout)
        super().setup()

    def reply(self, status, body=b"", digest=None, size=None):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body) if size is None else size))
        if digest:
            self.send_header("X-KV-Sha256", digest.decode())
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        server = self.server
        if not secrets.compare_digest(self.headers.get("Authorization", "").encode(), server.auth):
            return self.reply(401)
        pool = server.pool
        index = re.fullmatch(rf"/kv/index[?]model_fingerprint=({HEX})", self.path)
        if index and self.command == "GET":
            with pool.lock:
                rows = [dict(prefix_hash=k[2].decode(), length=int(k[1]), sha256=v[2].decode())
                        for k, v in reversed(pool.items.items()) if k[0] == index[1].encode()]
            return self.reply(200, json.dumps(rows).encode()) if rows else self.reply(404)
        if not self.path.startswith("/kv/"):
            return self.reply(404)
        try:
            key = key_of(self.path[4:])
            if self.command == "PUT":
                if not server.mirror:
                    return self.reply(405)
                receive(pool, key, self.rfile, self.headers, True, server.rate)
                return self.reply(204)
            file, size, digest = pool.snapshot(key)
        except ERRORS:
            return self.reply(404 if self.command == "GET" else 400)
        with file:
            self.reply(200, digest=digest, size=size)
            for data in chunks(file, size, server.rate, disk=True):
                self.wfile.write(data)

    do_PUT = do_GET


def endpoint(args, pool, auth):
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    server.stream_timeout = args.stream_timeout
    server.pool, server.auth, server.mirror, server.rate = pool, auth, bool(args.mirror_dir), args.rate
    server.handle_error = lambda *_: None
    return server


class Sync:
    # One bounded worker per Keeper; no remote I/O on the local lease loop.
    def __init__(self, pool, args, auth):
        self.pool, self.args, self.auth = pool, args, auth
        self.jobs = queue.Queue(64)
        self.pending = set()
        self.models = {}
        self.digests = {}
        self.updated = {}
        self.lock = threading.Lock()
        threading.Thread(target=self.work, daemon=True).start()

    def enqueue(self, op, key):
        if not (self.args.mirror_url if op == "mirror" else self.args.peer_urls):
            return
        job = op, key
        with self.lock:
            if job not in self.pending and not self.jobs.full():
                self.pending.add(job)
                self.jobs.put_nowait(job)

    def hint(self, model):
        if time.monotonic() - self.updated.get(model, -30) >= 30:
            self.enqueue("index", model)
        return self.models.get(model, ())

    def request(self, url, path, key=None, expected=None, upload=False):
        u = urlsplit(url)
        if u.scheme == "https":
            cls = http.client.HTTPSConnection
        elif u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1"):
            cls = http.client.HTTPConnection
        else:
            raise ValueError
        conn = cls(u.hostname, u.port, timeout=self.args.timeout)
        headers = {"Authorization": self.auth}
        path = u.path.rstrip("/") + path
        try:
            if key is not None:
                conn.connect()  # short connect, longer body and mirror fsync wait
                conn.sock.settimeout(self.args.stream_timeout)
            if upload:
                file, size, digest = self.pool.snapshot(key)
                with file:
                    headers.update({"Content-Length": str(size), "X-KV-Sha256": digest.decode()})
                    conn.request("PUT", path, chunks(file, size, self.args.rate, disk=True), headers)
            else:
                conn.request("GET", path, headers=headers)
            with conn.getresponse() as response:
                if response.status != (204 if upload else 200):
                    raise ValueError
                if not key:
                    return json.loads(response.read(128 << 10))
                if not upload:
                    receive(self.pool, key, response, response.headers, False, self.args.rate, expected)
        finally:
            conn.close()

    def index(self, model):
        keys = {}
        for url in self.args.peer_urls:
            try:
                rows = self.request(url, "/kv/index?model_fingerprint=" + model.decode())
                for row in rows[:512]:
                    key = key_of(f"{model.decode()}/{row['prefix_hash']}/{row['length']}")
                    if re.fullmatch(HEX, row["sha256"]):
                        keys.setdefault(key, row["sha256"])
            except ERRORS:
                continue
        self.digests[model] = keys
        self.models[model] = {k[1] for k in keys}
        self.updated[model] = time.monotonic()
        for key in list(keys)[:self.args.prefetch]:
            self.enqueue("fetch", key)

    def work(self):
        while True:
            op, key = self.jobs.get()
            try:
                if op == "index":
                    self.index(key)
                elif op == "mirror":
                    self.request(self.args.mirror_url, path_of(key), key, upload=True)
                else:
                    with self.pool.lock:
                        if key in self.pool.items:
                            continue
                    for url in self.args.peer_urls:
                        try:
                            self.request(url, path_of(key), key, self.digests.get(key[0], {}).get(key))
                            break
                        except ERRORS:
                            continue
            except ERRORS:
                pass
            finally:
                with self.lock:
                    self.pending.discard((op, key))


def restore(pool):
    for path in sorted(pool.root.iterdir(), key=lambda p: p.stat().st_mtime_ns):
        if path.name.startswith(".part-"):
            path.unlink(missing_ok=True)
            continue
        if not re.fullmatch(KEY.replace("/", "-") + "-" + HEX, path.name) or path.is_symlink():
            continue
        name, digest = path.name.rsplit("-", 1)
        key = key_of(name.replace("-", "/"))
        size = path.stat().st_size
        if not pool.reserve(size):
            path.unlink()
            continue
        with path.open("rb") as file:
            pool.publish(key, file, size, digest.encode(), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?")
    parser.add_argument("weight", nargs="?")
    parser.add_argument("--mirror-dir", type=Path)
    parser.add_argument("--quota-mib", type=int, default=8192)
    parser.add_argument("--port", type=int, default=os.getenv("BASALT_KV_PORT", "18781"))
    parser.add_argument("--peer-urls", nargs="*", default=os.getenv("BASALT_KV_PEER_URLS", "").split())
    parser.add_argument("--mirror-url", default=os.getenv("BASALT_KV_MIRROR_URL"))
    parser.add_argument("--bearer-token-file", type=Path, default=os.getenv("BASALT_KV_BEARER_TOKEN_FILE"))
    parser.add_argument("--model-fingerprint")
    parser.add_argument("--prefetch", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=3)
    parser.add_argument("--stream-timeout", type=float, default=30)
    parser.add_argument("--mib-per-second", type=int, default=os.getenv("BASALT_KV_RATE_MIB", "256"))
    args = parser.parse_args()
    args.rate = max(1, args.mib_per_second) << 20
    os.umask(0o077)
    try:
        token = args.bearer_token_file.read_bytes().strip() if args.bearer_token_file else b""
    except OSError:
        token = b""
    auth = b"Bearer " + token
    if args.mirror_dir:
        args.mirror_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not token or memory_fs(args.mirror_dir):
            parser.error("mirror requires a bearer file and disk storage")
        pool = Pool(args.mirror_dir, args.quota_mib << 20)
        restore(pool)
        endpoint(args, pool, auth).serve_forever()
        return

    def configure(pool):
        if not token:
            return
        pool.sync = Sync(pool, args, auth)
        if args.model_fingerprint:
            pool.sync.hint(args.model_fingerprint.encode())
        try:
            server = endpoint(args, pool, auth)
            threading.Thread(target=server.serve_forever, daemon=True).start()
        except OSError:
            pass

    if not args.path or not args.weight or memory_fs(Path(args.path).parent):
        parser.error("local lease requires a disk directory and weight socket")
    run(args.path, args.weight, configure)


if __name__ == "__main__":
    main()
