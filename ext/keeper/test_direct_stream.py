"""Loopback-only regression for interrupted HTTP/1.1 downloads."""
import http.server
import socket
import threading
import unittest
from unittest.mock import patch

import direct_stream as stream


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
                data = stream.fetch_range(url, 27, 1500000, retries=2, total=len(blob))
                self.assertEqual(data, blob[27:1500027])
                self.assertEqual(seen, [("HTTP/1.1", 27, 1500026), ("HTTP/1.1", 12372, 1500026)])
                with self.assertRaisesRegex(ValueError, "Content-Range"):
                    stream.fetch_range(url + "wrong", 2, 10, total=len(blob))
            finally:
                if getattr(stream._sessions, "conn", None):
                    stream._sessions.conn.close()
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
