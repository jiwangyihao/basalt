"""Non-empty staged KV survives a generation switch and a cold mirror restart."""
import hashlib
import json
import os
import subprocess
import unittest
from unittest.mock import patch

from ext.keeper import test_cross as cross


class ResplitLeases(unittest.TestCase):
    def test_staged_remount(self):
        # Keep the fixture local even if the parent has production peer settings.
        with patch.dict(os.environ):
            for name in tuple(os.environ):
                if name.startswith("BASALT_KV_"):
                    del os.environ[name]
            fixture = cross.Exchange()
            self.addCleanup(fixture.doCleanups)
            fixture.setUp()
            mirror = cross.port()
            host = fixture.launch("host", mirror)
            address = f"http://127.0.0.1:{mirror}"
            source = fixture.launch("old", cross.port(), "--mirror-url", address)
            lengths = (65536, 131072, 163840)
            expected = {n: hashlib.sha256(n.to_bytes(4, "little") + bytes(4092)).hexdigest()
                        for n in lengths}

            def probe(instance, op, model="a", token=1, result=0):
                env = dict(os.environ, BASALT_KEEPER_GEN=instance,
                           BASALT_KV_SOCKET=str(fixture.root / instance / "sock"))
                completed = subprocess.run([fixture.probe, op, str(token), model, "4096"],
                                           env=env, timeout=15)
                self.assertEqual(completed.returncode, result)

            def ready(port):
                status, data = fixture.request(port)
                if status != 200:
                    return False
                rows = json.loads(data)
                return len(rows) == len(expected) and {row["length"]: row["sha256"] for row in rows} == expected

            probe("old", "progress")
            cross.until(lambda: ready(mirror))
            source.terminate()
            source.wait(5)
            host.terminate()
            host.wait(5)
            # A fresh local daemon has no named KV files to reopen.
            cold = fixture.launch("empty", cross.port())
            probe("empty", "resume", result=7)
            cold.terminate()
            cold.wait(5)
            restored = fixture.launch("host", mirror)
            self.assertTrue(ready(mirror))
            destination = cross.port()
            fixture.launch("new", destination, "--model-fingerprint", cross.MODEL, "--peer-urls", address)
            cross.until(lambda: ready(destination))
            restored.terminate()
            restored.wait(5)
            # Now no source or mirror can answer. Require local FD leases for every prefix.
            probe("new", "resume", model="b", result=7)
            probe("new", "resume", token=2, result=7)
            probe("new", "resume")
            self.assertTrue(ready(destination))
            print("remounted lengths", lengths, "payload_bytes", len(lengths) * 4096)
