#pragma once
#include <atomic>
#include <chrono>
#include <future>
#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::ngram {
struct Coalesced;
// The held prompt owns this job while parked. No worker references a request or its callbacks.
struct SortJob {
    std::shared_ptr<Coalesced> window;
    std::vector<int32_t> input;
    int64_t start = 0;
    std::atomic<bool> cancel{false};
    std::atomic<uint64_t> complete{0};
    std::future<void> task;

    ~SortJob() {
        cancel = true;
        if (task.valid()) task.wait();
    }

    template<class Read>
    bool launch(Read read) {
        try {
            task = std::async(std::launch::async, [this, read = std::move(read)] {
                read([this] { return cancel.load(); }, [this](uint64_t n) { complete.store(n); });
            });
            return true;
        } catch (const std::system_error&) { return false; }
    }

    template<class Stop, class Yield, class Progress, class Pump>
    bool resume(Stop stop, Yield yield, Progress progress, Pump pump) {
        using namespace std::chrono_literals;
        uint64_t reported = 0;
        while (task.valid()) {
            if (stop()) { cancel = true; task.get(); return false; }
            auto n = complete.load();
            if (n > reported) progress(reported = n);
            if (task.wait_for(0ms) == std::future_status::ready) { task.get(); break; }
            if (yield()) return false;
            if (!pump()) task.wait_for(1ms);
        }
        return !cancel;
    }
};
}  // namespace basalt::ngram
