"""Exercise real HTTP, control ownership and SRPT against a delayed batch reader."""
from concurrent.futures import ThreadPoolExecutor
import time
from serve.tests.test_parallel import ParallelCase


class AsyncAdmission(ParallelCase):
    def test_schedule_fields(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from serve.engine.process_slots import schedule_event
        for reason in ("waiting_ctl", "runnable_overtaken", "yielded_short", "refused_slot_full", "refused_kv_room"):
            with redirect_stderr(StringIO()) as log:
                schedule_event(reason, 2, 3.5)
            self.assertEqual(log.getvalue().strip(), f"[schedule] {reason}=2 wait_ms=3.500")

    def test_age_before_shortest(self):
        from serve.engine.process_slots import control_first, AGE_SECONDS
        old = [449079, 0, None, 449079, 0.]
        for i in range(1, 12):
            short = [i, 0, None, i, float(i)]
            self.assertIs(control_first([old, short], AGE_SECONDS - .001), short)
            self.assertIs(control_first([short, old], AGE_SECONDS), old)

    def test_long_read_progress(self):
        self.start(6, ready=500000, multi=1, continuous=True, prefix=True, reuse=True, left=True)
        self.engine.info["batch_yield"] = 1
        from unittest.mock import patch
        from serve.engine.process_slots import schedule_event
        with patch("serve.engine.process_batch.schedule_event", wraps=schedule_event) as events_seen, ThreadPoolExecutor(4) as pool:
            active = [pool.submit(self.chat, f"{i} LONGREPLY") for i in range(2)]
            limit = time.monotonic() + 10
            while sum(self.engine.slot_busy) < 2 and time.monotonic() < limit:
                time.sleep(.005)
            long = pool.submit(self.chat, "z" * 449079, 4)
            while not any(x.startswith("BGEN ") and int(x.split()[2]) >= 449079 and int(x.split()[3]) >= 2
                          for x in self.log.read_text().splitlines()):
                self.assertLess(time.monotonic(), limit)
                time.sleep(.005)
            for i in range(11):
                self.assertTrue(self.chat(str(i) + "s" * 512, 1)["choices"])
            self.assertTrue(long.result(timeout=25)["choices"])
            for task in active:
                task.result(timeout=10)
        events = self.log.read_text().splitlines()
        cuts = [int(x.split()[2]) for x in events if x.startswith("YIELD ")]
        self.assertTrue(cuts)
        events_seen.assert_any_call("yielded_short")
        self.assertEqual(cuts, sorted(set(cuts)))
        self.assertGreater(cuts[0], 0)
        print("long=449079 short=11 active=2 cuts", cuts)

    def test_cached_request_passes_reader(self):
        self.start(5, ready=100000, multi=1, continuous=True, prefix=True, reuse=True, left=True, nopp=True)
        cached = "warm " * 500
        self.chat(cached, 1)
        self.engine.info["batch_yield"] = 1

        def wait_for(predicate):
            deadline = time.monotonic() + 5
            while not predicate() and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertTrue(predicate())

        with ThreadPoolExecutor(3) as executor:
            active = [executor.submit(self.chat, f"{i} LONGREPLY") for i in range(2)]
            wait_for(lambda: sum(self.engine.slot_busy) >= 2)
            long_read = executor.submit(self.chat, "z" * 65536, 4)
            wait_for(lambda: any(line.startswith("BGEN ") and int(line.split()[2]) >= 65536 and
                                 int(line.split()[3]) >= 2 for line in self.log.read_text().splitlines()))
            start = time.monotonic()
            self.chat(cached, 1)
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 1)
            self.assertFalse(long_read.done())
            for task in [*active, long_read]:
                task.result(timeout=10)
        events = self.log.read_text().splitlines()
        self.assertTrue(any(line.startswith("YIELD ") for line in events))
        self.assertTrue(any(line.startswith("READ ") and 2048 < int(line.split()[3]) < 4096 for line in events))
        print("cached_http_ms", round(elapsed * 1000, 2))
