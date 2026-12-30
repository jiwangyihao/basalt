#pragma once
#include <cstdint>
#include <vector>

namespace basalt::core {
class KeeperLfu {
    struct Slot { int key = -1; uint64_t epoch = 0, stamp = 0; };
    std::vector<Slot> slots_;
    std::vector<int> index_;
    std::vector<uint64_t> freq_;
    uint64_t clock_ = 0;
public:
    void reset(int keys, int slots) {
        index_.assign(keys, -1); freq_.assign(keys, 0); slots_.assign(slots, Slot{});
    }
    int touch(int key, uint64_t epoch) {
        ++freq_[key];
        const int i = index_[key];
        if (i >= 0) slots_[i] = {key, epoch, ++clock_};
        return i;
    }
    // Call touch for the entire plan before any admissions. Never replace a current reader.
    int admit(int key, uint64_t epoch) {
        int best = -1;
        for (int i = 0; i < int(slots_.size()); ++i) {
            const auto& x = slots_[i];
            if (x.key < 0) { best = i; break; }
            if (x.epoch == epoch || freq_[x.key] >= freq_[key]) continue;
            if (best < 0 || freq_[x.key] < freq_[slots_[best].key] ||
                (freq_[x.key] == freq_[slots_[best].key] && x.stamp < slots_[best].stamp)) best = i;
        }
        if (best < 0) return -1;
        if (slots_[best].key >= 0) index_[slots_[best].key] = -1;
        slots_[best] = {key, epoch, ++clock_};
        return index_[key] = best;
    }
};
}  // namespace basalt::core
