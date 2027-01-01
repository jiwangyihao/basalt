import contextlib
import io
import json
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from serve.engine.mock import MockEngine
from serve.engine.request_trace import bind, new_id, service_done, trace_keys
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


class RequestTrace(unittest.TestCase):
    def test_filter(self):
        for value in (None, "", "abc", "x" * 16, "a" * 17, "f" * 16 + chr(10), "123456789abcdef/"):
            self.assertRegex(new_id(value), "^[0-9a-f]{16}$")
        self.assertEqual(new_id("AB"*8), "ab"*8)

    def test_timing(self):
        event = threading.Event()
        bind(event,"aa"*8,100)
        with patch("time.monotonic", return_value=101):
            self.assertEqual(trace_keys(event), " req_id="+"aa"*8+" queued_us=1000000")
        event.set()
        line = service_done(event,1,2,3,6,dict(prompt_ms=100,decode_ms=200,text="private"))
        self.assertEqual(line,"[server] DONE req_id="+"aa"*8+" queue_ms=1000.000 admit_ms=1000.000 "
                         "prompt_ms=100.000 decode_ms=200.000 wall_ms=5000.000 cancelled=1")

    def test_http(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok,["ok","ok"],max_context=4096),tok,
                      ChatTemplate.from_file(Path(__file__).resolve().parents[1]/"chat_template.jinja"))
        httpd = serve(svc,port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        for value in ("a1"*8, "untrusted-id"):
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/completions",
                data=json.dumps(dict(prompt="private-fixture",max_tokens=4)).encode(),
                headers={"Content-Type":"application/json", "X-Request-Id":value})
            with contextlib.redirect_stdout(io.StringIO()) as logs, urllib.request.urlopen(req, timeout=5) as response:
                body = json.load(response)
                self.assertEqual(response.headers["X-Request-Id"],body["id"])
                rid = response.headers["X-Basalt-Request-Id"]
                self.assertRegex(rid,"^[0-9a-f]{16}$")
                if value != "untrusted-id": self.assertEqual(rid,value)
            lines = [x for x in logs.getvalue().splitlines() if "DONE req_id=" in x]
            self.assertEqual(len(lines),1)
            self.assertIn("req_id="+rid, lines[0])
            self.assertNotIn("untrusted-id",lines[0])
            self.assertNotIn("private-fixture",lines[0])
