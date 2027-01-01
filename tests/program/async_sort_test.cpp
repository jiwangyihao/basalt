// Linux CPU regression: real sorted direct reads, simulated decode windows and control lines.
#include "basalt/ngram/async_sort.hpp"
#include "basalt/ngram/coalesced.hpp"
#include "program/serve/prompt_window.hpp"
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
    double baseline = 0;
    for (int mode : {0, 1, 2, 3}) {
        basalt::ngram::Coalesced win;
        assert(win.acquire());
        win.tokens = 65536;
        for (int i = win.tokens; i > 0; --i) win.slots.push_back(i - 1);
        std::deque<std::string> commands;
        int slots[2]{};
        uint64_t progress = 0;
        const auto start = Clock::now();
        auto last = start, requested = start;
        double gap = 0;
        auto pump = [&] {
            assert(std::this_thread::get_id() == owner);
            std::this_thread::sleep_for(10ms);
            for (auto& slot : slots) ++slot;
            auto now = Clock::now();
            gap = std::max(gap, std::chrono::duration<double, std::milli>(now - last).count());
            last = now;
            if (mode >= 2 && slots[0] == 15) {
                commands.push_back(mode == 2 ? "BYIELD 2" : "BSTOP 2");
                requested = now;
            }
            return true;
        };
        if (mode == 0) {
            while (Clock::now() - start < 1s) pump();
        } else {
            basalt::ngram::async_sort([&](auto stop, auto report) {
                assert(std::this_thread::get_id() != owner);
                bool ok = win.fill(fd, bytes, 0, 4, 4, stop, report);
                assert(ok == (mode == 1));
            }, [&] { return !commands.empty(); }, [&](uint64_t n) {
                assert(owner == std::this_thread::get_id() && n > progress);
                progress = n;
            }, pump);
            assert(progress && progress <= win.reads);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        double rate = (slots[0] + slots[1]) / seconds;
        if (!mode) baseline = rate;
        assert(slots[0] == slots[1] && rate > baseline * .85);
        if (mode == 1) assert(win.valid && win.reads == bytes / 4096 && win.lookup(65535));
        if (mode >= 2) {
            assert(win.cancelled && !win.valid && win.data.empty());
            assert(mode == 2 ? prompt_yield_queue(commands, 2) : admission_stop(commands, 2));
            assert(Clock::now() - requested < 1s);
        }
        std::printf("mode=%d rounds=%d rate=%.2f max_gap_ms=%.2f ranges=%llu handoff_ms=%.2f\n",
                    mode, slots[0], rate, gap, (unsigned long long) win.reads,
                    mode < 2 ? 0 : std::chrono::duration<double, std::milli>(Clock::now() - requested).count());
    }
    assert(!basalt::ngram::Coalesced::busy);
    close(fd);
}
