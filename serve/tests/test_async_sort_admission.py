"""Exercise real HTTP, control ownership and SRPT against a delayed batch reader."""
from concurrent.futures import ThreadPoolExecutor
import time
from serve.tests.test_parallel import ParallelCase


class AsyncAdmission(ParallelCase):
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
