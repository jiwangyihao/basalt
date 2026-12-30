#pragma once
#include <cstddef>
#include <cstdint>

namespace basalt::core {
// Fill bank zero first. Never revisit it after its ready marker.
struct KeeperWaves {
    size_t capacity;
    int quota;
    int wave = 0, sent = 0;
    size_t used[2]{};
    int count[2]{};
    bool add(size_t bytes, size_t& offset) {
        if (sent >= quota || !bytes || bytes > SIZE_MAX - 255) return false;
        const size_t span = (bytes + 255) & ~size_t(255);
        if (span > capacity) return false;
        if (span > capacity - used[wave]) {
            if (wave) return false;
            wave = 1;
        }
        offset = used[wave];
        used[wave] += span;
        ++count[wave];
        ++sent;
        return true;
    }
};
}  // namespace basalt::core
