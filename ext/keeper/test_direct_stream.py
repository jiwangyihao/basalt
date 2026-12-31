"""Loopback-only regression for interrupted HTTP/1.1 downloads."""
import http.server
import socket
import threading
import unittest
from unittest.mock import patch

from concurrent.futures import ThreadPoolExecutor

import http_ranges as stream


class RangeTransfer(unittest.TestCase):
    def test_resume_and_reject_wrong_offset(self):
        blob = bytes(range(256)) * 8192
        seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
                seen.append((self.request_version, first, last))
                start = first + int(self.path == "/wrong")
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{last}/{len(blob)}")
                self.send_header("Content-Length", str(last-first+1))
                self.end_headers()
                if len(seen) == 1:
                    self.wfile.write(blob[first:first+12345])
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_WR)
                else:
                    self.wfile.write(blob[first:last+1])

        with http.server.ThreadingHTTPServer(("localhost", 0), Server) as server, patch.dict(
                stream.os.environ, BASALT_DOWNLOAD_TOKEN=""):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://localhost:{server.server_port}/"
                before = stream.stats()
                data = stream.fetch_range(url, 27, 1500000, retries=2, total=len(blob))
                self.assertEqual(stream.stats()["retry_count"] - before["retry_count"], 1)
                self.assertEqual(data, blob[27:1500027])
                self.assertEqual(seen, [("HTTP/1.1", 27, 1500026), ("HTTP/1.1", 12372, 1500026)])
                with self.assertRaisesRegex(ValueError, "Content-Range"):
                    stream.fetch_range(url + "wrong", 2, 10, total=len(blob))
            finally:
                close_idle()
                server.shutdown()
                thread.join()


class Loopback(http.server.ThreadingHTTPServer):
    request_queue_size = 64


class RedirectTests(unittest.TestCase):
    def setUp(self):
        self.before = stream.stats()
        self.origins = []
        self.targets = []
        self.version = 0
        self.status = 403
        self.bound = False
        self.blob = bytes(range(256)) * 16384
        self.scheme = "http"
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, *args):
                pass

            def do_GET(self):
                first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
                note = (self.client_address, self.headers.get("Authorization"))
                if self.server is owner.origin:
                    owner.origins.append(note)
                    signature = first if owner.bound else owner.version
                    self.send_response(302)
                    self.send_header("Location", f"{owner.scheme}://localhost:{owner.cdn.server_port}/{signature}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                owner.targets.append(note)
                if int(self.path[1:]) != (first if owner.bound else owner.version):
                    self.send_response(owner.status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(owner.blob)}")
                self.send_header("Content-Length", str(last-first+1))
                self.end_headers()
                self.wfile.write(owner.blob[first:last+1])

        self.origin = Loopback(("localhost", 0), Handler)
        self.cdn = Loopback(("localhost", 0), Handler)
        for srv in (self.origin, self.cdn):
            thread = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            self.addCleanup(srv.server_close)
            self.addCleanup(thread.join)
            self.addCleanup(srv.shutdown)
        self.addCleanup(close_idle)
        self.url = f"http://localhost:{self.origin.server_port}/weights"
        env = patch.dict(stream.os.environ, BASALT_DOWNLOAD_TOKEN="")
        env.start()
        self.addCleanup(env.stop)

    def read(self, i):
        start = i * 4096
        self.assertEqual(stream.fetch_range(self.url, start, 4096, total=len(self.blob)), self.blob[start:start+4096])

    def test_pool_and_single_flight_revalidation(self):
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(self.read, range(96)))
            self.assertEqual(len(self.origins), 1)
            for status in (401, 403, 410):
                self.status = status
                self.version += 1
                list(pool.map(self.read, range(64)))
                self.assertEqual(len(self.origins), self.version+1)
        self.assertEqual(len({x[0] for x in self.origins}), 1)
        self.assertLess(len({x[0] for x in self.targets}), 96)
        self.assertEqual(stream.stats()["redirect_refreshes"]-self.before["redirect_refreshes"], 3)
        self.assertEqual(stream.stats()["retry_count"]-self.before["retry_count"], len(self.targets)-288)

    def test_retry_limit(self):
        with patch.object(stream, "_connect", side_effect=OSError), patch.object(stream.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "byte 13"):
                stream.fetch_range(self.url, 13, 32, retries=2)
        self.assertEqual(stream.stats()["retry_count"]-self.before["retry_count"], 2)
        self.assertEqual(stream.stats()["redirect_refreshes"], self.before["redirect_refreshes"])

    def test_range_signature(self):
        self.bound = True
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(self.read, range(48)))
        self.assertEqual(len(self.origins), 48)
        self.assertEqual(stream.stats()["retry_count"]-self.before["retry_count"], len(self.targets)-48)

    def test_bearer_stays_at_origin(self):
        # Transport stub only: keep HTTPS policy active without certificates.
        self.scheme = "https"
        self.url = self.url.replace("http:", "https:")
        with patch.object(stream.http.client, "HTTPSConnection", stream.http.client.HTTPConnection), patch.dict(
                stream.os.environ, BASALT_DOWNLOAD_TOKEN="fixture"):
            self.read(1)
            self.read(2)
        self.assertEqual([item[1] for item in self.origins], ["Bearer fixture"])
        self.assertTrue(all(token is None for _,token in self.targets))


def close_idle():
    with stream._lock:
        for pool in stream._idle.values():
            for conn in pool:
                conn.close()
        stream._idle.clear()
        stream._routes.clear()


if __name__ == "__main__":
    unittest.main()
