#include "program/serve/keeper_admission.hpp"
#include <cstdio>

int main() {
    using namespace basalt::program::serve;
    constexpr int64_t base = 73;
    int64_t saved = -1;
    for (int i = 0; i < 8; ++i) {
        auto progress = keeper_resume(base + i * 8192, saved);
        if (progress.last != base) return 1;
        progress.complete += 8192;
        if (keeper_due(progress, false, true, true) != (i == 7)) return 2;
        if (keeper_due(progress, false, true, false) != (i >= 3)) return 3;
        saved = progress.last;
    }
    auto progress = keeper_resume(base + 65536, saved);
    if (!keeper_due(progress, false, false, false)) return 4;
    progress.last = progress.complete;
    if (keeper_due(progress, true, false, false)) return 5;
    ++progress.complete;
    if (!keeper_due(progress, true, false, false)) return 6;
    if (keeper_due(progress, true, true, false)) return 7;
    if (keeper_resume(100, 101).last != 100) return 8;
    progress.complete = progress.last + 40000;
    if (keeper_rewind_due(progress, progress.last + 32767)) return 9;
    if (!keeper_rewind_due(progress, progress.last + 32768)) return 10;
    if (keeper_rewind_due(progress, progress.complete + 1)) return 11;
    std::puts("PASS Keeper: 8 yields, 64K stage, 32K cancel, final tail, validated rewind");
}
