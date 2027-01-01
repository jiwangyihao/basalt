// Cancellation leaves submitted buffers live until collect and never poisons another ticket.
#include "basalt/ngram/ple_reader.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    constexpr uint32_t n = 2048, page = 4096;
    const auto uid = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("ple-cancel-" + std::to_string(uid));
    struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove(p); } } cleanup{path};
    std::array<uint8_t,page> row{}, a{}, b{}, c{}, d{}, e{};
    {
        std::ofstream f(path, std::ios::binary);
        for (uint32_t i = 0; i < n; ++i) {
            row.fill(uint8_t(i));
            f.write(reinterpret_cast<const char*>(row.data()), page);
        }
        REQUIRE(f.good());
    }
    basalt::ngram::PleReader reader;
    std::string err;
    REQUIRE(reader.open(path.string(), 0, n, 1, 0, err, page));
    reader.set_injected_delay_us(30000);
    const uint32_t one = 1, two = 2, three = 3;
    const auto active = reader.issue(&one, 1, a.data());
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (reader.snapshot().reads == 0 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    REQUIRE(reader.snapshot().reads == 1);
    const auto owner = reader.issue(&two, 1, b.data());
    const auto survivor = reader.issue(&two, 1, c.data());
    const auto follower = reader.issue(&two, 1, d.data());
    const auto withdrawn = reader.issue(&three, 1, e.data());
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(!reader.wait_ready(active, [&] { return reader.snapshot().reads == 1; }));
    reader.cancel(follower);
    reader.cancel(owner);
    reader.cancel(withdrawn);
    reader.cancel(active);
    REQUIRE(!reader.collect(withdrawn, err));
    REQUIRE(!reader.collect(owner, err));
    REQUIRE(!reader.collect(follower, err));
    REQUIRE(!reader.collect(active, err));
    const double drain_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    a.fill(99);
    const auto again = reader.issue(&three, 1, e.data());
    REQUIRE(reader.collect(survivor, err));
    REQUIRE(reader.collect(again, err));
    REQUIRE(!reader.collect(owner, err));
    for (uint32_t i = 0; i < page; ++i) REQUIRE(a[i] == 99 && b[i] == 0 && c[i] == 2 && d[i] == 0 && e[i] == 3);
    REQUIRE(reader.snapshot().reads == 3);
    std::vector<uint32_t> rows(n);
    for (uint32_t i = 0; i < n; ++i) rows[i] = i;
    std::vector<uint8_t> out(size_t(n)*page);
    int checks = 0;
    const auto caller = std::this_thread::get_id();
    bool wrong_thread = false;
    const auto t1 = std::chrono::steady_clock::now();
    const auto ticket = reader.issue(rows.data(), rows.size(), out.data(), nullptr, [&] {
        wrong_thread |= std::this_thread::get_id() != caller;
        return ++checks == 2;
    });
    REQUIRE(!reader.collect(ticket, err));
    REQUIRE(checks == 2 && !wrong_thread && reader.snapshot().reads <= 4);
    const double batch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("qd=1 delay_ms=30 drain_ms=%.3f shared_reads=3 batch_pages=%u batch_reads=%llu batch_ms=%.3f\n",
                drain_ms, n, (unsigned long long) (reader.snapshot().reads - 3), batch_ms);
    reader.set_injected_delay_us(0);
    REQUIRE(reader.collect(reader.issue(&one, 1, a.data()), err) && a[0] == 1);
    std::puts("PASS cancel: active drain, shared owner/follower, requeue, stop before second batch, reader reuse");
}
