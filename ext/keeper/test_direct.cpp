// Exercise the real reader against sparse host stand-ins for the three exported handles.
#include <iostream>
#define KEEPER_CPU_PROBE
#include "../../src/platform/keeper.cpp"

int main(int argc, char** argv) {
    using namespace basalt::platform::keeper;
    if (!enabled()) return 7;
    if (argc != 3 || !ready()) return 2;
    const int fd = basalt::platform::keeper::open(argv[1]);
    if (fd < 0) return 3;
    uint64_t off, len, id = 0;
    while (std::cin >> off >> len) {
        bool device = false;
        auto* p = span(fd, off, len, device, true);
        if (!p || p[0] != (id % 251) + 1 || p[len-1] != (id % 241) + 1) return 4;
        if (span(fd, off, len+1, device, true)) return 5;
        ++id;
    }
    if (id != 15360) return 6;
    if (std::string(argv[2]) == "crash") std::_Exit(77);
    return 0;
}
