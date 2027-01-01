#include "basalt/platform/kv_lease.hpp"
#include <csignal>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    using namespace basalt::platform::keeper;
    if (digest("abc", 3) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") return 4;
    if (argc != 5) return 2;
    std::string op = argv[1];
    std::vector<int32_t> ids(450000, atoi(argv[2]));
    const auto identity = digest(argv[3], strlen(argv[3]));
    const size_t size = std::stoull(argv[4]);
    bool write = op != "get";
    Lease lease;
    if (!write && Lease().lengths(identity) != "450000") return 1;
    auto* p = lease.map(write, identity, ids.data(), ids.size(), size);
    if (!p) return 1;
    if (write) memset(p, 0x5a, op == "partial" ? size / 2 : size);
    if (op == "partial") raise(SIGKILL);
    if (p[0] != 0x5a || p[size-1] != 0x5a || !lease.finish(write)) return 3;
    if (op == "kill") raise(SIGKILL);
    return 0;
}
