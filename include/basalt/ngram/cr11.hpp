#pragma once
#ifdef __linux__
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <poll.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace basalt::ngram::cr11 {
using U = uint32_t;
constexpr U rows = 768022850;
constexpr size_t mask_size = (rows + 7) / 8;
struct Frame { U magic = 0x43523131, session, batch, domain, pos, n, words; };
static_assert(sizeof(Frame) == 28);
using Mask = std::shared_ptr<const unsigned char>;

// Bounded multi-producer try-push. Only the consumer touches the bitmap or the socket.
class Recorder {
    struct Slot { Frame header; std::array<U, 256 * 48> ids; };
    std::vector<Slot> ring;
    Mask hot;

    std::atomic_flag producer = ATOMIC_FLAG_INIT;
    alignas(64) std::atomic<uint64_t> head{0}, tail{0};
    std::atomic<bool> stop{false};
    using Batch = std::vector<unsigned char>;
    using Sink = std::function<bool(const Batch&)>;
    Sink send;
    std::thread worker;

    bool emit(Slot& slot, Batch& batch) {
        auto& h = slot.header;
        h.words = 0;
        for (U i = 0; i < h.n * 48; i += 8) {
            U bit = 1u << 31;
            for (U j = i; j < i + 8; ++j) {
                U row = slot.ids[j];
                if (row >= rows) return false;
                if (!(hot.get()[row / 8] & (1u << (row % 8)))) {
                    slot.ids[h.words++] = row | bit;
                    bit = 0;
                }
            }
        }
        auto size = batch.size();
        batch.resize(size + sizeof h + 4 * h.words);
        memcpy(batch.data() + size, &h, sizeof h);
        memcpy(batch.data() + size + sizeof h, slot.ids.data(), 4 * h.words);
        return true;
    }

    void drain(Batch batch) {
        using namespace std::chrono;
        auto until = steady_clock::now() + milliseconds(50);
        auto shutdown = steady_clock::time_point::max();
        auto retry = steady_clock::time_point::min();
        uint64_t i = 0, frames = 0;
        for (;;) {
            bool ending = stop.load();
            if (ending && shutdown == steady_clock::time_point::max()) shutdown = steady_clock::now() + milliseconds(1500);
            bool empty = i == head.load(std::memory_order_acquire);
            if (!empty) {
                if (emit(ring[i % ring.size()], batch)) ++frames;
                else ++dropped;
                tail.store(++i, std::memory_order_release);
            }
            auto now = steady_clock::now();
            if (frames && (batch.size() + sizeof(Slot) > batch_limit || frames == 128 || now >= until || (ending && empty))) {
                bool ok = false;
                if (now >= retry && now < shutdown) {
                    try { ok = send(batch); } catch (...) {}
                    if (!ok) retry = steady_clock::now() + seconds(1);
                }
                if (ok) delivered += frames;
                else dropped += frames;
                batch.clear();
                frames = 0;
                until = steady_clock::now() + milliseconds(50);
            }
            if (ending && empty) break;
            if (empty) std::this_thread::sleep_for(milliseconds(1));
        }
    }

public:
    static constexpr size_t batch_limit = 128 * 1024;
    std::atomic<uint64_t> dropped{0}, delivered{0};
    Recorder(Sink sink, Mask bits, size_t capacity = 128)
        : ring(capacity), hot(std::move(bits)), send(std::move(sink)) {
        if (!capacity || !hot) throw std::invalid_argument("empty CR11 queue");
        Batch batch;
        batch.reserve(batch_limit);
        worker = std::thread(&Recorder::drain, this, std::move(batch));
    }
    bool append(Frame h, const U* a, const U* b) {
        if (producer.test_and_set(std::memory_order_acquire)) { ++dropped; return false; }
        struct Release { std::atomic_flag& flag; ~Release() { flag.clear(std::memory_order_release); } } guard{producer};
        auto i = head.load(std::memory_order_relaxed);
        if (stop || h.magic != 0x43523131 || !a || !b || !h.n || h.n > 256 || h.domain > 1 ||
            i - tail.load(std::memory_order_acquire) == ring.size()) {
            ++dropped;
            return false;
        }
        Slot& slot = ring[i % ring.size()];
        slot.header = h;
        for (U i = 0; i < h.n; ++i) {
            std::memcpy(slot.ids.data() + i*48, a + i*24, 24*sizeof(U));
            std::memcpy(slot.ids.data() + i*48 + 24, b + i*24, 24*sizeof(U));
        }
        head.store(i + 1, std::memory_order_release);
        return true;
    }
    // The owner stops producers before shutdown.
    void finish() {
        stop = true;
        if (worker.joinable()) worker.join();
    }
    ~Recorder() { finish(); }
};


struct Channel {
    int fd;
    explicit Channel(int socket) : fd(socket) {}
    ~Channel() { if (fd >= 0) close(fd); }
    uint64_t serial = 0;
    bool post(const std::vector<unsigned char>& data) {
        using namespace std::chrono;
        ++serial;
        iovec parts[] = {{&serial, sizeof serial}, {const_cast<unsigned char*>(data.data()), data.size()}};
        msghdr msg{};
        msg.msg_iov = parts; msg.msg_iovlen = 2;
        if (sendmsg(fd, &msg, MSG_DONTWAIT | MSG_NOSIGNAL) != ssize_t(sizeof serial + data.size())) return false;
        const auto deadline = steady_clock::now() + milliseconds(1500);
        pollfd p{fd, POLLIN, 0};
        // Keep the socket after timeout. A delayed acknowledgement belongs only to its original packet.
        for (;;) {
            auto left = ceil<milliseconds>(deadline - steady_clock::now()).count();
            if (left <= 0 || poll(&p, 1, int(left)) <= 0) return false;
            unsigned char ack[9];
            if (recv(fd, ack, sizeof ack, MSG_DONTWAIT | MSG_TRUNC) != sizeof ack) return false;
            if (!memcmp(ack, &serial, sizeof serial)) return ack[8] == 1;
        }
    }
};


inline int descriptor(const char* key) {
    const auto* text = std::getenv(key);
    if (!text) return -1;
    int fd = -1;
    const auto end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, fd);
    return result.ec == std::errc{} && result.ptr == end && fd >= 3 ? fd : -1;
}

inline Mask sealed_mask(int fd) {
    constexpr int seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;
    struct stat st{};
    const int flags = fcntl(fd, F_GET_SEALS);
    if (flags < 0 || (flags & seals) != seals || fstat(fd, &st) || st.st_size != off_t(mask_size)) return {};
    void* p = mmap(nullptr, mask_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return {};
    return Mask(static_cast<const unsigned char*>(p), [](const unsigned char* ptr) {
        munmap(const_cast<unsigned char*>(ptr), mask_size);
    });
}

inline std::unique_ptr<Recorder> start() noexcept {
    try {
        const int socket = descriptor("BASALT_CR11_FD"), mask = descriptor("BASALT_TELEMETRY_MASK_FD");
        if (socket < 0 || mask < 0 || socket == mask) return {};
        int type = 0, domain = 0;
        socklen_t len = sizeof(type);
        if (getsockopt(socket, SOL_SOCKET, SO_TYPE, &type, &len) || type != SOCK_SEQPACKET ||
            getsockopt(socket, SOL_SOCKET, SO_DOMAIN, &domain, &len) || domain != AF_UNIX) return {};
        auto bitmap = sealed_mask(mask);
        if (!bitmap) return {};
        auto channel = std::make_shared<Channel>(socket);
        close(mask);
        return std::make_unique<Recorder>([channel](const auto& data) { return channel->post(data); }, std::move(bitmap));
    } catch (...) { return {}; }
}

inline Recorder* recorder() {
    static auto active = start();
    return active.get();
}

// The caller transfers only both logical row sets of a successfully committed text chunk.
inline void committed(Recorder& sink, const U* a, const U* b, U n, U pos, uint64_t& consumed) noexcept {
    static std::atomic<U> serial{0};
    const uint64_t end = uint64_t(pos) + n;
    if (end <= consumed) return;
    const U skip = consumed > pos ? U(consumed - pos) : 0;
    consumed = end;  // retries must not bias the sample, even if the ring was full
    const U id = serial.fetch_add(1, std::memory_order_relaxed);
    for (U i = skip; i < n; i += 256) {
        const U count = std::min(256u, n - i);
        sink.append({0x43523131, id, id, 0, pos+i, count, 0}, a+i*24, b+i*24);
    }
}
} // namespace basalt::ngram::cr11
#endif
