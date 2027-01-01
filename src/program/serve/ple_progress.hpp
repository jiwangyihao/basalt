#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace basalt::program::serve {

// One control command, potentially several sorted windows. Never report tokens here.
struct PleProgress {
    using Clock = std::chrono::steady_clock;
    std::string generation;
    int64_t window = -1;
    uint64_t ranges = 0;
    Clock::time_point next{};

    bool bind(const std::string& value) {
        if (!generation.empty() || value.size() != 16 ||
            value.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
        generation = value;
        return true;
    }

    bool due(int64_t at, uint64_t done, Clock::time_point now) {
        if (generation.empty() || at < 0 || at < window || !done ||
            (at == window && done <= ranges) || now < next) return false;
        window = at;
        ranges = done;
        next = now + std::chrono::seconds(1);
        return true;
    }
};

}  // namespace basalt::program::serve
