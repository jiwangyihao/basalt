import threading
import time
from concurrent.futures import ThreadPoolExecutor

from serve.tests import test_parallel as parallel


class AdmissionSRPT(parallel.ParallelCase):
    def setUp(self):
        from unittest.mock import patch
        fake = parallel.FAKE_BATCH.replace("timeout=STEP if active", "timeout=1.0 if active")
        with patch.object(parallel, "FAKE_BATCH", fake):
            self.start(3, continuous=True, ready=131072, prefix=True, reuse=True)
        self.engine.info["batch_yield"] = 1

    def test_seven_long_and_hit(self):
        e = self.engine
        sizes = [664000, 448000, 413000, 279000, 46000, 450000, 279000, 516420]
        order = []
        def run(i):
            waiter = e._take_control(threading.Event(), sizes[i], asked=(e.gen, i))
            for _ in waiter: pass
            try:
                order.append(i)
                self.assertFalse(e._shorter_waiting(sizes[i], None))
            finally:
                e._release_control()
        with ThreadPoolExecutor(8) as pool:
            with e.ctl:
                with e.slot_cv:
                    e.held_tokens = {(e.gen, i): 0 for i in range(8)}
                    e.slot_busy[0] = True  # an active decode slot
                requests = []
                for i in range(8):
                    requests.append(pool.submit(run, i))
                    with e.slot_cv:
                        self.assertTrue(e.slot_cv.wait_for(lambda: len(e.wait_lens) == i+1, timeout=.3))
                self.assertFalse(e._shorter_waiting(664000, None))
                e._note_left(e.gen, "LEFT 7 483652")
                self.assertEqual(e._shorter_waiting(46000, None), 32768)
            for request in requests: request.result(4)
        self.assertEqual(order, [7, 4, 3, 6, 2, 1, 5, 0])
        with e.slot_cv:
            e.slot_busy[0] = False
            e.held_tokens.clear()

    def test_long_owner_only_yields_to_short(self):
        with ThreadPoolExecutor(3) as pool:
            first = pool.submit(self.chat, "a" * 65536)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if self.log.exists() and "BGEN " in self.log.read_text(): break
                threading.Event().wait(.01)
            second = pool.submit(self.chat, "b" * 48000)
            short = pool.submit(self.chat, "short")
            for f in (short, first, second):
                self.assertEqual(f.result(10)["choices"][0]["message"]["content"], "ok, done.")
        events = [line.split() for line in self.log.read_text().splitlines()]
        self.assertEqual(sum(x[0] == "YIELD" for x in events), 1)
        self.assertFalse(any(self.engine.slot_busy))

    def test_active_cancel_wakes_silent_slot(self):
        from serve.engine.process_control import WakeEvent
        from unittest.mock import patch
        e = self.engine
        cancel = WakeEvent()
        waiting = threading.Event()
        sent = threading.Event()
        original = e._send
        def send(line, *args, **kwargs):
            result = original(line, *args, **kwargs)
            if line.startswith("BSTOP "):
                sent.set()
            return result
        def run():
            return list(e.generate_batched(list(b"LONGREPLY"), 128, {}, cancel))
        with patch.object(e, "_send", send), ThreadPoolExecutor(1) as pool:
            get = e.slot_q[0].get
            def notify(*args, **kwargs):
                if kwargs.get("timeout", 0): waiting.set()
                return get(*args, **kwargs)
            with patch.object(e.slot_q[0], "get", notify):
                result = pool.submit(run)
                self.assertTrue(waiting.wait(3))
                start = time.monotonic()
                cancel.set()
                self.assertTrue(sent.wait(.25))
                print("cancel_to_bstop_ms", round((time.monotonic()-start)*1000, 3))
                result.result(4)
        self.assertFalse(any(e.slot_busy))

    def test_cancel_waiting_owner(self):
        cancel = threading.Event()
        def take():
            yield from self.engine._take_control(cancel, 65536)
        with self.engine.ctl:
            thread = threading.Thread(target=lambda: list(take()))
            thread.start()
            with self.engine.slot_cv:
                self.engine.slot_cv.wait_for(lambda: self.engine.waiting, timeout=.5)
            cancel.set()
            thread.join(.3)
            self.assertFalse(thread.is_alive())
        self.assertFalse(self.engine.wait_lens)

    def test_parked_resumes_at_capacity(self):
        e = self.engine
        with e.slot_cv:
            e.slot_busy[:] = [True] * 3
            e.wait_lens[:] = [[20000, 0]]
            self.assertFalse(e._shorter_waiting(40000, None))
            e.wait_lens.append([30000, 1])
            self.assertEqual(e._shorter_waiting(40000, None), 30000)
            e.slot_busy[:] = [False] * 3
            e.wait_lens.clear()
