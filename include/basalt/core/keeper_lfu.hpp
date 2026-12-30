#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core {
class KeeperLfu {
    struct Slot { int key = -1; uint64_t stamp = 0; };
    std::vector<Slot> slots_;
    std::vector<int> index_, tree_, held_, spare_;
    bool elastic_ = false;
    std::vector<uint64_t> freq_;
    uint64_t clock_ = 0, epoch_ = 0;
    int base_ = 1, used_ = 0;
    int lower(int a, int b) const {
        if (a < 0) return b;
        if (b < 0) return a;
        const auto& x = slots_[a]; const auto& y = slots_[b];
        if (freq_[x.key] != freq_[y.key]) return freq_[x.key] < freq_[y.key] ? a : b;
        return x.stamp < y.stamp ? a : b;
    }
    void update(int i, int value) {
        int node = base_ + i;
        tree_[node] = value;
        while ((node /= 2) != 0) tree_[node] = lower(tree_[node*2], tree_[node*2+1]);
    }
    // Only restore the previous plan’s readers, not every cache slot.
    void begin(uint64_t epoch) {
        if (epoch_ == epoch) return;
        for (int i : held_) update(i, i);
        held_.clear(); epoch_ = epoch;
    }
public:
    void activate(int i) { spare_.push_back(i); }
    void retire(int i) {
        if (slots_[i].key >= 0) index_[slots_[i].key] = -1;
        slots_[i] = Slot{}; update(i,-1);
        held_.erase(std::remove(held_.begin(),held_.end(),i),held_.end());
        spare_.erase(std::remove(spare_.begin(),spare_.end(),i),spare_.end());
    }
    uint64_t heat(int i) const { return slots_[i].key < 0 ? 0 : freq_[slots_[i].key]; }
    void reset(int keys, int slots, bool elastic=false) {
        elastic_ = elastic; spare_.clear(); spare_.reserve(slots);
        index_.assign(keys, -1); freq_.assign(keys, 0); slots_.assign(slots, Slot{});
        base_ = 1; while (base_ < slots) base_ *= 2;
        tree_.assign(base_*2, -1); held_.clear(); held_.reserve(slots);
        used_ = 0; clock_ = epoch_ = 0;
    }
    int touch(int key, uint64_t epoch) {
        begin(epoch);
        ++freq_[key];
        const int i = index_[key];
        if (i >= 0) {
            if (tree_[base_+i] >= 0) { update(i, -1); held_.push_back(i); }
            slots_[i].stamp = ++clock_;
        }
        return i;
    }
    int admit(int key, uint64_t epoch) {
        begin(epoch);
        int best;
        if (!spare_.empty()) { best=spare_.back(); spare_.pop_back(); }
        else if (!elastic_ && used_ < int(slots_.size())) best = used_++;
        else {
            best = tree_[1];
            if (best < 0 || freq_[slots_[best].key] >= freq_[key]) return -1;
            update(best, -1); index_[slots_[best].key] = -1;
        }
        held_.push_back(best);
        slots_[best] = {key, ++clock_};
        return index_[key] = best;
    }
};
}  // namespace basalt::core
