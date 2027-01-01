// Linux CPU regression: real sorted direct reads, simulated decode windows and control lines.
#include "basalt/ngram/async_sort.hpp"
#include "basalt/ngram/coalesced.hpp"
#include "program/serve/prompt_window.hpp"
#include "program/serve/decode_continuity.hpp"
#include <cassert>
#include <thread>
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using namespace basalt::program::serve;
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* buf, size_t n, off_t off) {
    std::this_thread::sleep_for(2ms);
    return __real_pread(fd, buf, n, off);
}

int main() {
    char path[] = "./async-sort-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    unlink(path);
    constexpr size_t bytes = 4096 * ((65536 + 27) / 28);
    assert(ftruncate(fd, bytes) == 0);
    const auto owner = std::this_thread::get_id();
    DecodeContinuity stats;
    uint64_t total = 0;
    stats.last = Clock::now();
    stats.emit(stats.last + 10ms, 3, total);
    stats.emit(stats.last + 15ms, 0, total);
    stats.emit(stats.last + 40ms, 2, total);
    assert(total == 5 && stats.maximum == 40 && stats.zero_fraction() == 1.0 / 3);
    std::printf("max_decode_gap_ms=%.3f zero_window_fraction=%.6f card_gen_total=%llu\n",
                stats.maximum, stats.zero_fraction(), (unsigned long long) total);
    double baseline = 0;
    for (int mode : {0, 1, 2, 3}) {
        basalt::ngram::Coalesced win;
        assert(win.acquire());
        win.tokens = 65536;
        for (int i = win.tokens; i > 0; --i) win.slots.push_back(i - 1);
        std::deque<std::string> commands;
        int slots[2]{}, yields = 0;
        uint64_t progress = 0;
        const auto start = Clock::now();
        auto last = start, requested = start;
        double gap = 0;
        double max_short_ms = 0;
        auto pump = [&] {
            assert(std::this_thread::get_id() == owner);
            std::this_thread::sleep_for(10ms);
            for (auto& slot : slots) ++slot;
            auto now = Clock::now();
            gap = std::max(gap, std::chrono::duration<double, std::milli>(now - last).count());
            last = now;
            if ((mode == 2 && slots[0] % 5 == 0 && yields < 11) || (mode == 3 && slots[0] == 15)) {
                commands.push_back(mode == 2 ? "BYIELD 2" : "BSTOP 2");
                requested = now;
            }
            return true;
        };
        if (mode == 0) {
            while (Clock::now() - start < 1s) pump();
        } else {
            auto task = std::make_shared<basalt::ngram::SortJob>();
            assert(task->launch([&](auto stop, auto report) {
                assert(std::this_thread::get_id() != owner);
                bool ok = win.fill(fd, bytes, 0, 4, 4, stop, report);
                assert(ok == (mode != 3));
            }));
            for (;;) {
                bool ready = task->resume([&] { return admission_stop(commands, 2); },
                    [&] { return prompt_yield_queue(commands, 2); }, [&](uint64_t n) {
                        assert(owner == std::this_thread::get_id() && n >= progress);
                        progress = n;
                    }, pump);
                if (ready || task->cancel) break;
                auto parked = std::move(task);
                ++yields;
                pump();  // short slot runs while the same read continues
                const double short_ms = std::chrono::duration<double, std::milli>(Clock::now() - requested).count();
                max_short_ms = std::max(max_short_ms, short_ms);
                if (yields >= 3) {
                    assert(short_ms < 100);
                    assert(parked->task.wait_for(0ms) == std::future_status::timeout);
                }
                task = std::move(parked);
            }
            assert(progress && progress <= win.reads);
            if (mode == 2) assert(yields == 11 && win.reads == bytes / 4096 && win.valid);
            if (mode == 2) std::printf("max_short_ms=%.3f late_short_before_ready=9\n", max_short_ms);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        double rate = (slots[0] + slots[1]) / seconds;
        if (!mode) baseline = rate;
        assert(slots[0] == slots[1] && (mode == 3 || rate >= baseline * .95));
        if (mode == 1) assert(win.valid && win.reads == bytes / 4096 && win.lookup(65535));
        if (mode == 3) {
            assert(win.cancelled && !win.valid && win.data.empty());
            assert(commands.empty());
            assert(Clock::now() - requested < 1s);
        }
        std::printf("mode=%d yields=%d rounds=%d rate=%.2f max_gap_ms=%.2f ranges=%llu handoff_ms=%.2f\n",
                    mode, yields, slots[0], rate, gap, (unsigned long long) win.reads,
                    mode != 3 ? 0 : std::chrono::duration<double, std::milli>(Clock::now() - requested).count());
    }
    assert(!basalt::ngram::Coalesced::busy);
    close(fd);
}
