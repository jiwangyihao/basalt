#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>

namespace basalt::program::serve {
struct DecodeContinuity {
    using Timer = std::chrono::steady_clock;
    Timer::time_point last{};
    double maximum = 0;
    uint64_t windows = 0, empty = 0;
    double gap(Timer::time_point now) const {
        return std::max(maximum, std::chrono::duration<double, std::milli>(now - last).count());
    }
    void emit(Timer::time_point now, int64_t tokens, uint64_t& total) {
        ++windows;
        if (!tokens) { ++empty; return; }
        maximum = gap(now);
        last = now;
        total += tokens;
    }
    double zero_fraction() const { return windows ? double(empty) / windows : 0; }
};
}  // namespace basalt::program::serve
