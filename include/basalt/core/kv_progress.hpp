#pragma once
#include <cstdint>

namespace basalt::core {
struct KvProgress {
    static constexpr int64_t cancel_step = 32768;
    static constexpr int64_t step = 2 * cancel_step;
    int64_t last = 0;
    int64_t complete = 0;

    bool due(bool cancelled) const {
        return complete - last >= (cancelled ? cancel_step : step);
    }
};
}  // namespace basalt::core
