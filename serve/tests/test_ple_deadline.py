import contextlib
import io
import unittest
from serve.engine.process_control import ProgressDeadline, ple_generation


class PleDeadline(unittest.TestCase):
    def setUp(self):
        self.t = 0
        self.gen = ple_generation({"ple_progress": 1})
        self.clock = ProgressDeadline(300, now=lambda: self.t, ple_gen=self.gen)
        self.clock.pp(65536, 1000)

    def report(self, n, start=65536):
        return self.clock.ple(f"PLEPROG {self.gen} {start} {n}")

    def test_long_live_read_then_stall(self):
        for i in range(1, 10):
            self.t += 120
            self.assertFalse(self.clock.expired(self.t))
            self.assertTrue(self.report(i))
        for i in range(300):
            self.t += 1
            self.assertFalse(self.report(9))
        self.assertTrue(self.clock.expired(self.t))

    def test_order_and_generation(self):
        self.assertIsNone(ple_generation({}))
        self.assertTrue(self.report(10))
        self.t = 270
        for bad in (0, 1, 10): self.assertFalse(self.report(bad))
        self.assertFalse(self.report(20, 0))
        self.assertFalse(self.clock.ple("PLEPROG 0000000000000000 65536 99"))
        self.assertFalse(self.clock.ple("PLEPROG invalid payload"))
        self.assertEqual(self.clock.progress_at, 0)
        self.assertTrue(self.report(1, 131072))
        self.assertFalse(self.report(99, 65536))
        self.assertTrue(self.clock.expired(570))
        log = io.StringIO()
        with contextlib.redirect_stderr(log): self.clock.report_timeout()
        self.assertIn("ple_start=131072 ple_completed=1", log.getvalue())
        self.assertNotIn(self.gen, log.getvalue())
