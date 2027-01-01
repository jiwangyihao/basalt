// Real DirectFile reads: one bounded slab, contiguous reads, shared in-flight pages.
#include "basalt/ngram/ple_reader.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace basalt::ngram;
    using Clock = std::chrono::steady_clock;
    constexpr uint32_t slots = 8, n = 64;
    const auto path = std::filesystem::temp_directory_path() / ("ple-prefetch-" + std::to_string(Clock::now().time_since_epoch().count()));
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove(path); } } cleanup{path};
    std::vector<uint8_t> ref(n * PAGE), data(ref.size()), peer(3 * PAGE);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = uint8_t((i * 7 + i / PAGE) % 251);
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(ref.data()), ref.size());
        REQUIRE(out.good());
    }
    PleReader rd;
    std::string err;
    REQUIRE(rd.open(path.string(), 0, n, slots, 0, err, PAGE));
    rd.set_injected_delay_us(50000);
    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0u);
    const auto first = rd.issue(ids.data(), ids.size(), data.data());
    const auto until = Clock::now() + std::chrono::seconds(2);
    while (!rd.snapshot().reads && Clock::now() < until) std::this_thread::yield();
    REQUIRE(rd.snapshot().reads == 1 && !rd.ready(first));
    const uint32_t shared[] = {3, 0, 3};
    const auto second = rd.issue(shared, 3, peer.data());
    REQUIRE(!rd.ready(second));
    PleReader::Cost a, b;
    REQUIRE(rd.collect(second, err, false, &b));
    REQUIRE(b.dedup_hits == 3 && b.io_us == 0 && b.coalesced_reads == 0);
    REQUIRE(!rd.ready(first));  // the lookahead saw the first block before the whole ticket completed
    for (size_t i = 0; i < 3; ++i)
        REQUIRE(std::equal(peer.data()+i*PAGE, peer.data()+(i+1)*PAGE, ref.data()+shared[i]*PAGE));
    // Simulate independent compute while the rest of the first slab sequence drains.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto exposed_start = Clock::now();
    REQUIRE(rd.collect(first, err, false, &a) && data == ref);
    const double exposed_us = std::chrono::duration<double, std::micro>(Clock::now()-exposed_start).count();
    REQUIRE(exposed_us < a.io_us);
    std::printf("owner_exposed_us=%.0f follower_dedup=%llu\n", exposed_us, (unsigned long long)b.dedup_hits);
    const auto stats = rd.snapshot();
    REQUIRE(stats.reads == n / slots && stats.bytes == ref.size());
    REQUIRE(a.coalesced_reads == stats.reads && a.io_us >= 50000 * stats.reads);
    REQUIRE(stats.read_us_sum == a.io_us && rd.cache_size() == 0);
    // Cancelling the owner must not invalidate the in-flight follower or queued survivor.
    std::fill(data.begin(), data.end(), 0);
    const auto owner = rd.issue(ids.data(), n, data.data());
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    while (rd.snapshot().reads == stats.reads && Clock::now() < deadline) std::this_thread::yield();
    const uint32_t keep[] = {1, 48, 49};
    const auto survivor = rd.issue(keep, 3, peer.data());
    rd.cancel(owner);
    REQUIRE(!rd.collect(owner, err, false));
    REQUIRE(rd.collect(survivor, err, false, &b));
    for (size_t i = 0; i < 3; ++i)
        REQUIRE(std::equal(peer.data()+i*PAGE, peer.data()+(i+1)*PAGE, ref.data()+keep[i]*PAGE));
    REQUIRE(rd.snapshot().bytes == stats.bytes + (slots + 2) * PAGE);
    std::printf("PASS pages=%u reads=%llu slab_bytes=%u owner_io_us=%.0f cancel_pages=%u\n",
                n, (unsigned long long)stats.reads, slots*PAGE, a.io_us, slots+2);
}
