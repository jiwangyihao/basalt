#pragma once
#include <atomic>
#include <chrono>
#include <future>
#include <cstdint>

namespace basalt::ngram {
// Only the owner touches scheduler state. Join before yielding the slot or destroying its request.
template<class Read, class Stop, class Progress, class Pump>
void async_sort(Read read, Stop stop, Progress progress, Pump pump) {
    using namespace std::chrono_literals;
    std::atomic<bool> cancel{false};
    std::atomic<uint64_t> complete{0};
    std::future<void> task;
    try {
        task = std::async(std::launch::async, [&] {
            read([&] { return cancel.load(); }, [&](uint64_t n) { complete.store(n); });
        });
    } catch (const std::system_error&) {
        return;  // optional read; ordinary tickets cover the chunk
    }
    uint64_t reported = 0;
    auto poll = [&] {
        const auto n = complete.load();
        if (n > reported) progress(reported = n);
    };
    try {
        while (task.wait_for(0ms) != std::future_status::ready) {
            poll();
            if (stop()) { cancel = true; break; }
            if (!pump()) task.wait_for(1ms);
        }
    } catch (...) {
        cancel = true;
        throw;
    }
    task.get();
    poll();
}
}  // namespace basalt::ngram
