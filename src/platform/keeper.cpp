#include "basalt/platform/keeper.hpp"
#include "basalt/platform/direct_layout.hpp"
#include "basalt/platform/keeper_check.hpp"
#include "basalt/platform/finished.hpp"
#include <charconv>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>
#include <climits>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <dlfcn.h>
#ifndef KEEPER_CPU_PROBE
#include <cuda.h>
#endif

namespace basalt::platform::keeper {
namespace {
struct FD { int n = -1; ~FD() { if (n >= 0) ::close(n); } };
struct Pool {
    const uint8_t* base = nullptr;
    uint64_t bytes = 0;
    bool device = false;
};
struct Row { uint64_t at, len, pos; std::string name; };
using File = std::vector<Row>;
constexpr int first = INT_MAX / 2;
const char* env(const char* k) { const char* v = std::getenv(k); return v ? v : ""; }

// One immutable generation per worker. Mappings live through CUDA and host teardown, until process exit.
bool gpu_map(int fd, uint64_t length, Pool& p) {
#ifdef KEEPER_CPU_PROBE
    (void) fd; (void) length; (void) p; return false;
#else
    static void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
#define LOAD(fn) auto fn = reinterpret_cast<decltype(&::fn)>(dlsym(lib, #fn)); if (!fn) return false
    LOAD(cuInit); LOAD(cuDevicePrimaryCtxRetain); LOAD(cuCtxPushCurrent_v2); LOAD(cuCtxPopCurrent_v2);
    LOAD(cuMemImportFromShareableHandle); LOAD(cuMemAddressReserve); LOAD(cuMemMap);
    LOAD(cuMemSetAccess); LOAD(cuMemRelease); LOAD(cuMemGetAllocationPropertiesFromHandle);
#undef LOAD
    CUcontext ctx{};
    if (cuInit(0) || cuDevicePrimaryCtxRetain(&ctx, 0) || cuCtxPushCurrent_v2(ctx)) return false;
    CUmemGenericAllocationHandle h{}; CUdeviceptr ptr{};
    CUmemAccessDesc access{}; access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = 0; access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUmemAllocationProp prop{};
    bool ok = cuMemImportFromShareableHandle(&h, reinterpret_cast<void*>(intptr_t(fd)),
                                             CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) == CUDA_SUCCESS;
    if (ok) {
        ok = !cuMemGetAllocationPropertiesFromHandle(&prop, h) && prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
             prop.location.id == 0 && !cuMemAddressReserve(&ptr, length, 0, 0, 0) &&
             !cuMemMap(ptr, length, 0, h, 0) && !cuMemSetAccess(ptr, length, &access, 1);
        cuMemRelease(h);
    }
    if (cuCtxPopCurrent_v2(&ctx) || !ok) return false;
    p.base = reinterpret_cast<const uint8_t*>(ptr); p.device = true; return true;
#endif
}

bool mount_pool(const std::string& key, const std::string& name, Pool& p, bool offline) {
    sockaddr_un addr{}; addr.sun_family = AF_UNIX;
    const std::string path = env("BASALT_KEEPER_SOCKET");
    if (path.empty() || path.size() >= sizeof(addr.sun_path)) return false;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    FD sock{socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0)};
    if (sock.n < 0 || connect(sock.n, reinterpret_cast<sockaddr*>(&addr), sizeof(addr))) return false;
    timeval timeout{10, 0};
    if (setsockopt(sock.n, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout))) return false;
    const bool direct = key.substr(0, key.find(' ')) == direct_layout::abi;
    std::string req = (direct ? "MOUNT1 " : "MOUNT ") + key + " " + name + "\n";
    if (send(sock.n, req.data(), req.size(), MSG_NOSIGNAL) != ssize_t(req.size())) return false;
    char buf[1024]; alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof(int))]{};
    iovec io{buf, sizeof(buf)}; msghdr m{}; m.msg_iov = &io; m.msg_iovlen = 1;
    m.msg_control = ctl; m.msg_controllen = sizeof(ctl);
    ssize_t n = recvmsg(sock.n, &m, MSG_CMSG_CLOEXEC);
    auto* c = CMSG_FIRSTHDR(&m);
    if (n <= 0 || !c || c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) return false;
    FD fd; std::memcpy(&fd.n, CMSG_DATA(c), sizeof(int));
    if (c->cmsg_len != CMSG_LEN(sizeof(int)) || (m.msg_flags & MSG_CTRUNC)) return false;
    std::string reply(buf, n);
    while (reply.back() != 10 && reply.size() < sizeof(buf)) {
        n = recv(sock.n, buf, sizeof(buf) - reply.size(), 0);
        if (n <= 0) return false;
        reply.append(buf, n);
    }
    const auto prefix = "OK " + req.substr(0, req.size() - 1) + " ";
    if (!reply.starts_with(prefix) || reply.back() != 10) return false;
    std::istringstream in(reply.substr(prefix.size())); std::string kind, extra; uint64_t mapped;
    if (!(in >> kind >> p.bytes >> mapped) || (in >> extra) || !p.bytes || mapped < p.bytes || mapped > INT64_MAX) return false;
    if (direct) {
        if (name == "gpu") { if (p.bytes != direct_layout::gpu) return false; }
        else if (name == "cpu") { if (p.bytes != direct_layout::cpu || kind != "memfd") return false; }
        else if (name != "shared" || p.bytes != direct_layout::shared || kind != "file") return false;
    }
    const bool on_device = name == "gpu" || name == "finished";
    if (kind == "cuda") return !offline && on_device && gpu_map(fd.n, mapped, p);
#ifndef KEEPER_CPU_PROBE
    if (on_device && !offline) return false;
#endif
    struct stat st{};
    if (mapped != p.bytes || fstat(fd.n, &st) || !S_ISREG(st.st_mode) || st.st_size != int64_t(mapped)) return false;
    if (kind != "file" && kind != "memfd") return false;
    auto* view = mmap(nullptr, mapped, PROT_READ, MAP_SHARED, fd.n, 0);
    if (view == MAP_FAILED) return false;
    p.base = static_cast<const uint8_t*>(view); return true;
}

bool sha256(const void* data, size_t length, std::string& digest) {
    static void* lib = dlopen("libcrypto.so.3", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    using Digest = unsigned char* (*)(const unsigned char*, size_t, unsigned char*);
    const auto hash = reinterpret_cast<Digest>(dlsym(lib, "SHA256"));
    unsigned char result[32];
    if (!hash || !hash(reinterpret_cast<const unsigned char*>(data), length, result)) return false;
    constexpr char hex[] = "0123456789abcdef";
    digest.resize(64);
    for (size_t i = 0; i < sizeof(result); ++i) {
        digest[2*i] = hex[result[i] >> 4];
        digest[2*i+1] = hex[result[i] & 15];
    }
    return true;
}


struct Generation {
    std::map<std::string, Pool> pools;
    std::map<std::string, int> ids;
    std::vector<File> files;
    bool valid = false;
    explicit Generation(bool offline = false) {
        std::string line, path, extra;
        std::ifstream file(env("BASALT_KEEPER_MAP"));
        if (!file || file.seekg(0, std::ios::end).tellg() > (16 << 20)) return;
        file.seekg(0);
        std::string raw((std::istreambuf_iterator<char>(file)), {});
        std::istringstream input(raw);
        const std::string abi = env("BASALT_KEEPER_ABI");
        const bool direct = abi == direct_layout::abi;
        if (abi.starts_with("direct") && !direct) return;
        if (direct != (std::getenv("BASALT_DIRECT_LAYOUT") != nullptr)) return;
        if (direct && std::string(env("BASALT_DIRECT_LAYOUT")) != "1") return;
        if (direct) {
            std::string digest;
            const auto body = raw.find(10);
            if (body == std::string::npos ||
                !sha256(raw.data(), raw.size(), digest) || digest != env("BASALT_KEEPER_MAP_SHA256") ||
                !sha256(raw.data()+body+1, raw.size()-body-1, digest) || digest != direct_layout::map_body) return;
        }
        std::map<std::string, std::vector<std::pair<uint64_t, uint64_t>>> spans;
        const std::string key = std::string(env("BASALT_KEEPER_ABI")) + " " + env("BASALT_KEEPER_GEN");
        if (!std::getline(input, line) || line != key || key.front() == 32 || key.back() == 32 ||
            std::count(key.begin(), key.end(), char(32)) != 1 ||
            !std::all_of(key.begin(), key.end(), [](unsigned char c) { return c >= 32 && c <= 126; })) return;
        while (std::getline(input, line)) {
            std::istringstream in(line); Row row{};
            if (!(in >> path >> row.at >> row.len >> row.name >> row.pos) || (in >> extra) || path.front() != 47 ||
                !row.len || row.at > INT64_MAX || row.len > INT64_MAX - row.at ||
                (row.name != "cpu" && row.name != "gpu" && row.name != "shared")) return;
            auto& p = pools[row.name];
            if (!p.base && !mount_pool(key, row.name, p, offline)) return;
            if (row.pos >= p.bytes || row.len > p.bytes - row.pos || (p.device && row.pos % 16)) return;
            spans[row.name].emplace_back(row.pos, row.pos + row.len);
            auto [it, fresh] = ids.emplace(path, int(files.size()));
            if (fresh) files.emplace_back();
            files[it->second].push_back(row);
        }
        if (!input.eof() || files.empty()) return;
        for (auto& [name, ranges] : spans) {
            const auto& p = pools.at(name);
            std::sort(ranges.begin(), ranges.end());
            uint64_t end = 0;
            for (size_t i = 0; i < ranges.size();) {
                const auto start = ranges[i].first;
                if (start != end) return;
                size_t next = i + 1;
                while (next < ranges.size() && ranges[next].first == start) ++next;
                end = ranges[next - 1].second;
                if (next > i + 1) {
                    // Only the repeated alignment padding at the end of shared may alias.
                    if (name != "shared" || end != p.bytes || end - start > (2ull << 20) ||
                        !std::all_of(p.base + start, p.base + end, [](uint8_t x) { return x == 0; })) return;
                }
                i = next;
            }
            if (end != p.bytes) return;
        }
        for (auto& f : files) {
            std::sort(f.begin(), f.end(), [](const Row& a, const Row& b) { return a.at < b.at; });
            uint64_t end = 0;
            for (auto& row : f) { if (row.at != end) return; end += row.len; }
        }
        valid = true;
    }
};
const Generation& gen() { static const Generation g; return g; }
const Row* find(int fd, uint64_t off) {
    if (!logical(fd) || !gen().valid || size_t(fd - first) >= gen().files.size()) return nullptr;
    const auto& f = gen().files[fd - first];
    auto i = std::lower_bound(f.begin(), f.end(), off, [](const Row& r, uint64_t a) { return r.at + r.len <= a; });
    return i == f.end() ? nullptr : &*i;
}
}

int check(const std::string& path, uint64_t off, uint64_t bytes, bool hold) {
    if (!bytes || bytes > (64u << 20)) return 2;
    const Generation snapshot(true);
    auto id = snapshot.ids.find(path);
    if (!snapshot.valid || id == snapshot.ids.end()) return 3;
    const auto& rows = snapshot.files[id->second];
    const auto size = rows.back().at + rows.back().len;
    if (off > size || bytes > size - off) return 3;
    std::vector<uint8_t> out(bytes);
    uint64_t done = 0;
    for (const auto& row : rows) {
        if (off >= row.at + row.len) continue;
        const auto& pool = snapshot.pools.at(row.name);
        if (pool.device) return 4;
        const auto n = std::min(bytes - done, row.at + row.len - off);
        std::memcpy(out.data() + done, pool.base + row.pos + (off - row.at), n);
        off += n; done += n;
        if (done == bytes) break;
    }
    if (done != bytes) return 4;
    if (!hold) return std::fwrite(out.data(), 1, bytes, stdout) == bytes && !std::fflush(stdout) ? 0 : 4;
    std::string digest;
    if (!sha256(out.data(), out.size(), digest)) return 4;
    std::vector<uint8_t>().swap(out);
    if (std::printf("READY %s\n", digest.c_str()) < 0 || std::fflush(stdout)) return 4;
    while (std::getchar() != EOF) {}
    return std::ferror(stdin) ? 4 : 0;
}

namespace {
template<class T> bool numbers(const std::string& text, std::vector<T>& out) {
    size_t begin = 0;
    while (begin < text.size()) {
        size_t end = text.find(char(44), begin);
        if (end == std::string::npos) end = text.size();
        T value{};
        const auto res = std::from_chars(text.data()+begin, text.data()+end, value);
        if (res.ec != std::errc{} || res.ptr != text.data()+end) return false;
        out.push_back(value);
        if (end == text.size()) return true;
        begin = end+1;
    }
    return false;
}

bool geometry(const Weight& w) {
    if (w.shape.empty() || w.shape.size() > 4 || !w.bytes || !w.source_bytes || w.source_offset > INT64_MAX ||
        w.source_bytes > INT64_MAX - w.source_offset || w.source_type < 0 || w.source_type > 255) return false;
    uint64_t elements = 1;
    for (auto v : w.shape) {
        if (!v || v > INT64_MAX / elements) return false;
        elements *= v;
    }
    if (w.source_type == 0 && (w.source_bytes % 4 || elements != w.source_bytes/4)) return false;
    if (w.source_type == 30 && (w.source_bytes % 2 || elements != w.source_bytes/2)) return false;
    if (w.source_type == 39 && (w.shape[0] % 32 || w.source_bytes != elements/32*17)) return false;
    if (w.kind == "dense") {
        if (!w.rows.empty() || w.pad || w.name == "token_embd.weight" || w.name == "per_layer_token_embd.weight") return false;
        if (w.source_type == w.type) return w.source_bytes == w.bytes;
        return w.name.ends_with(".ffn_gate_inp.weight") && w.source_type == 0 && w.type == 30 && w.source_bytes/2 == w.bytes;
    }
    if (w.kind != "dspark" || w.source_type != w.type || w.pad != (w.type == 39 ? 16u : 0u)) return false;
    if (w.rows.empty()) return w.source_bytes == w.bytes;
    if (w.shape.back() != 128 || w.source_bytes % 128 || w.rows.size() > 128) return false;
    int last = -1;
    for (int i : w.rows) { if (i <= last || i >= 128) return false; last = i; }
    return w.bytes == w.source_bytes / 128 * w.rows.size();
}

struct Finished {
    struct Entry { Weight spec; uint64_t offset; bool used = false; };
    Pool pool;
    std::map<std::pair<std::string,std::string>, Entry> weights;
    std::string digest;
    bool valid = false;
    explicit Finished(bool offline) {
        std::ifstream input(env("BASALT_KEEPER_FINISHED"));
        std::string line, version, abi, generation, map_sha, extra; uint64_t bytes;
        if (!std::getline(input, line)) return;
        std::istringstream header(line);
        if (!(header >> version >> abi >> generation >> map_sha >> bytes >> digest) || header >> extra ||
            version != "F1" || abi != env("BASALT_KEEPER_ABI") || generation != env("BASALT_KEEPER_GEN") ||
            !bytes || bytes > INT64_MAX || (offline && bytes > (64ull << 20))) return;
        uint64_t cursor = 0;
        while (std::getline(input, line)) {
            std::istringstream row(line); Weight w{}; uint64_t off; std::string shape, rows;
            if (!(row >> w.kind >> w.name >> w.source_type >> w.type >> w.source_offset >> w.source_bytes
                      >> shape >> rows >> off >> w.bytes >> w.pad) || row >> extra ||
                !numbers(shape, w.shape) || (rows != "-" && !numbers(rows, w.rows)) || !geometry(w) ||
                off != (cursor + 255) / 256 * 256 || off >= bytes || w.bytes > bytes-off || w.pad > bytes-off-w.bytes) return;
            if (!weights.emplace(std::make_pair(w.kind,w.name), Entry{w,off}).second) return;
            cursor = off + w.bytes + w.pad;
        }
        if (!input.eof() || weights.empty() || cursor != bytes ||
            !mount_pool(abi+" "+generation, "finished", pool, offline) || pool.bytes != bytes || pool.device == offline) return;
        if (offline) {
            for (const auto& [id, e] : weights) {
                const uint64_t end = e.offset + e.spec.bytes;
                const uint64_t next = std::min(bytes, (end + e.spec.pad + 255) / 256 * 256);
                if (!std::all_of(pool.base + end, pool.base + next, [](uint8_t b) { return b == 0; })) return;
            }
        }
        valid = true;
    }
    const uint8_t* bind(const Weight& expected, int device) {
        auto it = weights.find({expected.kind,expected.name});
        if (!valid || device != 0 || it == weights.end() || it->second.used || !(it->second.spec == expected)) return nullptr;
        it->second.used = true;
        return pool.base + it->second.offset;
    }
};
Finished& imported() { static Finished f(false); return f; }
}

bool finished_requested() {
    static const bool on = std::getenv("BASALT_KEEPER_FINISHED");
    return on;
}
bool finished_open(std::string& err) {
    if (gen().valid && imported().valid) return true;
    err = "Keeper: invalid finished layout or device mount"; return false;
}
const uint8_t* finished_span(const Weight& expected, int device, std::string& err) {
    const auto* ptr = imported().bind(expected,device);
    if (!ptr) err = "Keeper: missing, duplicate or incompatible finished tensor " + expected.name;
    return ptr;
}
bool finished_complete(std::string& err) {
    for (const auto& [id,entry] : imported().weights) {
        if (!entry.used) { err = "Keeper: unclaimed finished tensor " + id.second; return false; }
    }
    return imported().valid;
}
int finished_check(bool hold) {
    Finished offline(true);
    if (!offline.valid) return 3;
    if (std::printf("READY %s\n",offline.digest.c_str()) < 0 || std::fflush(stdout)) return 4;
    if (hold) while (std::getchar() != EOF) {}
    return std::ferror(stdin) ? 4 : 0;
}

bool enabled() {
    static const bool on = std::getenv("BASALT_DIRECT_LAYOUT") || std::getenv("BASALT_KEEPER_MAP") ||
                           std::getenv("BASALT_KEEPER_SOCKET") ||
                           std::getenv("BASALT_KEEPER_ABI") || std::getenv("BASALT_KEEPER_GEN") ||
                           finished_requested();
    return on;
}
bool logical(int fd) { return fd >= first; }
bool ready() { return gen().valid; }
bool mapped(const std::string& path) { return gen().ids.contains(path); }
int open(const std::string& path) {
    const auto& g = gen(); auto it = g.ids.find(path);
    return g.valid && it != g.ids.end() ? first + it->second : -1;
}
uint64_t size(int fd) {
    if (!find(fd, 0)) return 0;
    const auto& r = gen().files[fd - first].back(); return r.at + r.len;
}
const uint8_t* span(int fd, uint64_t off, uint64_t len, bool& device, bool expert) {
    auto* r = find(fd, off);
    if (!r || !len || len > r->at + r->len - off || (expert && r->name == "shared")) return nullptr;
    const auto& p = gen().pools.at(r->name); device = p.device;
    auto* ptr = p.base + r->pos + (off - r->at);
    return device && uintptr_t(ptr) % 16 ? nullptr : ptr;
}
bool read(int fd, void* dst, uint64_t len, uint64_t off) {
    auto* out = static_cast<uint8_t*>(dst);
    while (len) {
        const auto* r = find(fd, off); if (!r) return false;
        uint64_t n = std::min(len, r->at + r->len - off); bool device;
        auto* src = span(fd, off, n, device, false);
        if (!src || device) return false;
        std::memcpy(out, src, n); off += n; len -= n; out += n;
    }
    return true;
}
}
