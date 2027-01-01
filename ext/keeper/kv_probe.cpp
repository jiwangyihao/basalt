#include "basalt/platform/kv_lease.hpp"
#include "basalt/core/kv_progress.hpp"
#include <csignal>
#include <cstdio>
#include <vector>

extern "C" int __real_connect(int, const sockaddr*, socklen_t);
extern "C" int __wrap_connect(int fd, const sockaddr* addr, socklen_t len) {
    for (int option : {SO_RCVTIMEO, SO_SNDTIMEO}) {
        timeval value{};
        socklen_t size = sizeof(value);
        if (getsockopt(fd, SOL_SOCKET, option, &value, &size) || value.tv_sec != 10 || value.tv_usec) std::exit(5);
    }
    return __real_connect(fd, addr, len);
}

int main(int argc, char** argv) {
    using namespace basalt::platform::keeper;
    if (digest("abc", 3) != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") return 4;
    if (argc != 5) return 2;
    std::string op = argv[1];
    std::vector<int32_t> ids(450000, atoi(argv[2]));
    const auto identity = digest(argv[3], strlen(argv[3]));
    const size_t size = std::stoull(argv[4]);
    if (op == "progress" || op == "resume") {
        basalt::core::KvProgress progress;
        const bool publish = op == "progress";
        for (int count : {32767, 32768, 65535, 65536, 98303, 98304, 131071, 131072, 163839, 163840}) {
            progress.complete = count;
            const bool cancel = count >= 163839;
            if (progress.due(cancel) != (count == 65536 || count == 131072 || count == 163840)) return 6;
            if (!progress.due(cancel)) continue;
            Lease stage;
            auto* page = stage.map(publish, identity, ids.data(), count, 4096);
            if (!page) return 7;
            if (publish) memcpy(page, &count, sizeof(count));
            if (memcmp(page, &count, sizeof(count)) || !stage.finish(publish)) return 8;
            progress.last = count;
        }
        return 0;
    }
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
