#include "program/serve/ple_progress.hpp"
#include <cstdio>

int main() {
    using namespace std::chrono_literals;
    using basalt::program::serve::PleProgress;
    PleProgress progress;
    const auto t = PleProgress::Clock::time_point{};
    if (progress.due(0, 10, t)) return 1;
    for (const char* invalid : {"", "123", "0123456789abcdeG", "0123456789ABCDEF", "0123456789abcdef0",
                                "0123456789abcde ", "0123456789abcde-"})
        if (progress.bind(invalid)) return 2;
    if (!progress.bind("0123456789abcdef") || progress.bind("fedcba9876543210")) return 3;
    if (progress.due(-1, 1, t) || progress.due(0, 0, t) || !progress.due(0, 1, t)) return 4;
    if (progress.due(0, 5, t + 999ms) || !progress.due(0, 6, t + 1s)) return 5;
    if (progress.due(0, 6, t + 2s) || progress.due(0, 5, t + 2s)) return 6;
    if (!progress.due(65536, 1, t + 2s) || progress.due(0, 100, t + 300s)) return 7;
    if (progress.due(65536, 1, t + 301s)) return 8;
    progress = {};
    if (progress.due(65536, 10, t + 302s) || !progress.bind("fedcba9876543210") || !progress.due(0, 1, t)) return 9;
    std::puts("PASS ple_gen strict/duplicate/absent, throttle 999/1000ms, no stalled or stale reports, new window and generation");
}
