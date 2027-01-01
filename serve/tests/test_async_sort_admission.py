"""Exercise real HTTP, control ownership and SRPT against a delayed batch reader."""
from concurrent.futures import ThreadPoolExecutor
import time
from serve.tests.test_parallel import ParallelCase


class AsyncAdmission(ParallelCase):
    def test_late_short_passes_pending_sort(self):
        self.start(4, ready=100000, continuous=True, prefix=True, reuse=True, left=True)
        self.engine.info["batch_yield"] = 1
        with ThreadPoolExecutor(1) as pool:
            long = pool.submit(self.chat, "SORTWAIT" + "z" * 65536, 4)
            deadline = time.monotonic() + 10
            times = []
            for i in range(4):
                while not self.log.exists() or self.log.read_text().count("SORT ") < i + 1:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.005)
                start = time.monotonic()
                self.assertTrue(self.chat(f"short {i}", 1)["choices"])
                times.append(time.monotonic() - start)
                self.assertLess(times[-1], 1)
                self.assertNotIn("SORT_READY", self.log.read_text())
            self.assertTrue(long.result(timeout=10)["choices"])
        log = self.log.read_text().splitlines()
        self.assertEqual(len(set(x for x in log if x.startswith("SORT "))), 1)
        self.assertEqual(log.count("SORT_READY"), 1)
        print("pending_sort_short_ms", [round(x * 1000, 2) for x in times])

    def test_schedule_fields(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from serve.engine.process_slots import oldest_wait_ms, schedule_event
        with patch("serve.engine.process_slots.time.monotonic", return_value=40.):
            oldest = oldest_wait_ms([[1, 0, None, 1, 39.], [449079, 0, None, 449079, 1.]])
            self.assertEqual(oldest_wait_ms([]), 0)
        for reason in ("waiting_ctl", "runnable_overtaken", "yielded_short", "refused_slot_full", "refused_kv_room"):
            with redirect_stderr(StringIO()) as log:
                schedule_event(reason, 2, 3.5, oldest=oldest)
            self.assertEqual(log.getvalue().strip(), f"[schedule] {reason}=2 wait_ms=3.500 oldest_wait_ms=39000.000")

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
        self.assertTrue(any(c.args == ("yielded_short",) and c.kwargs["oldest"] >= 0 for c in events_seen.call_args_list))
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
