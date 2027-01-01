#pragma once
#ifdef __linux__
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include "basalt/platform/sha256.hpp"

namespace basalt::platform::keeper {
inline bool sha256(const void* data, size_t length, std::string& digest) {
    digest = sha256_hex(data, length);
    return true;
}

inline std::string digest(const void* data, size_t n) {
    std::string result;
    sha256(data, n, result);
    return result;
}

class Lease {
    int sock_ = -1;
    int fd_ = -1;
    void* data_ = MAP_FAILED;
    size_t bytes_ = 0;

    bool request(const std::string& msg, int flags = 0) {
        const char* path = std::getenv("BASALT_KV_SOCKET");
        sockaddr_un addr{};
        if (!path || strlen(path) >= sizeof(addr.sun_path)) return false;
        addr.sun_family = AF_UNIX;
        strcpy(addr.sun_path, path);
        sock_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | flags, 0);
        timeval timeout{10, 0};
        if (sock_ < 0 || setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(sock_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            connect(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr))) return false;
        return send(sock_, msg.data(), msg.size(), MSG_NOSIGNAL) == ssize_t(msg.size());
    }

public:
    Lease() = default;
    void warm(const std::string& identity) { request("warm " + identity, SOCK_NONBLOCK); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
        if (data_ != MAP_FAILED) munmap(data_, bytes_);
        if (fd_ >= 0) close(fd_);
        if (sock_ >= 0) close(sock_);
    }

    std::string lengths(const std::string& identity) {
        char reply[8192];
        if (!request("list " + identity)) return {};
        auto n = recv(sock_, reply, sizeof(reply), 0);
        return n > 0 ? std::string(reply, n) : std::string();
    }

    uint8_t* map(bool write, const std::string& identity, const int32_t* ids, int64_t count, size_t size) {
        auto key = digest(ids, size_t(count) * sizeof(*ids));
        if (key.empty() || !request((write ? "put " : "get ") + identity + " " + std::to_string(count) +
                                    " " + key + " " + std::to_string(size))) return nullptr;
        char reply[64];
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
        iovec io{reply, sizeof(reply)};
        msghdr msg{};
        msg.msg_iov = &io;
        msg.msg_iovlen = 1;
        msg.msg_control = control;
        msg.msg_controllen = sizeof(control);
        auto n = recvmsg(sock_, &msg, MSG_CMSG_CLOEXEC);
        auto* h = CMSG_FIRSTHDR(&msg);
        if (n <= 0 || !h || h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS ||
            h->cmsg_len != CMSG_LEN(sizeof(int))) return nullptr;
        memcpy(&fd_, CMSG_DATA(h), sizeof(int));
        struct stat st{};
        if (fstat(fd_, &st) || st.st_size != off_t(size)) return nullptr;
        bytes_ = size;
        data_ = mmap(nullptr, size, write ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd_, 0);
        if (data_ == MAP_FAILED) return nullptr;
        if (!write && (n != 64 || digest(data_, size) != std::string(reply, n))) {
            send(sock_, "bad", 3, MSG_NOSIGNAL);
            return nullptr;
        }
        return static_cast<uint8_t*>(data_);
    }

    bool finish(bool write) {
        if (!write) return send(sock_, "ok", 2, MSG_NOSIGNAL) == 2;
        auto hash = digest(data_, bytes_);
        char ack[2];
        return hash.size() == 64 && send(sock_, hash.data(), 64, MSG_NOSIGNAL) == 64 &&
            recv(sock_, ack, 2, 0) == 2 && !memcmp(ack, "ok", 2);
    }
};
}  // namespace basalt::platform::keeper
#endif
