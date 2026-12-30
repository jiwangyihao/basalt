#pragma once
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>
namespace basalt::models::deepseek41 {
template<class Layers, class Emit>
void issue_later_layers(const Layers& layers, size_t first, int count, Emit emit) {
    if (layers.size() < 2) return;
    std::vector<size_t> order(layers.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layers[a] < layers[b]; });
    for (size_t k : order) if (k != first)
        for (int i = 0; i < count; ++i) emit(k, i);
}
}
