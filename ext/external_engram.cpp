// SPDX-License-Identifier: MPL-2.0
#include "external_engram.hpp"
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace shardsprint {
namespace {
struct File {
    int fd;
    explicit File(const std::string& path) : fd(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC)) {}
    ~File() { if (fd >= 0) close(fd); }
    bool check_direct(std::string& err) const {
        struct statfs fs{};
        if (fstatfs(fd, &fs)) err = "cannot identify filesystem for O_DIRECT";
        else if (fs.f_type == TMPFS_MAGIC) err = "O_DIRECT forbidden on tmpfs";
        else return true;
        return false;
    }
};
uint64_t le(const uint8_t* p, int n = 4) {
    uint64_t x = 0;
    while (n) x = (x << 8) | p[--n];
    return x;
}
// Bounded cursor over the mapping; never materialize tokenizer arrays.
struct Cursor {
    const uint8_t* p;
    uint64_t size, pos = 0;
    bool ok = true;
    bool skip(uint64_t n) {
        if (!ok || n > size - pos) return ok = false;
        pos += n;
        return true;
    }
    uint64_t num(int n = 4) { return skip(n) ? le(p + pos - n, n) : 0; }
    bool text(const char* expected) {
        auto n = num(8);
        return skip(n) && n == strlen(expected) && !memcmp(p + pos - n, expected, n);
    }
    bool value(uint64_t type) {
        uint64_t count = 1;
        if (type == 9) { type = num(); count = num(8); }
        if (type == 8) {
            if (count > (size-pos)/8) return false;
            while (count--) if (!skip(num(8))) return false;
            return ok;
        }
        constexpr unsigned widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        return type < 13 && widths[type] && count <= (size-pos)/widths[type] && skip(count*widths[type]);
    }
    bool parse(uint64_t& offset, uint64_t& rows, uint64_t file_size) {
        if (num() != 0x46554747 || num() != 3 || num(8) != 1) return false;
        auto pairs = num(8);
        uint64_t align = 32;
        bool seen = false;
        if (pairs > size/13) return false;
        while (pairs--) {
            bool alignment = text("general.alignment");
            auto type = num();
            if (alignment) {
                if (seen || type != 4) return false;
                seen = true;
                align = num();
                if (align < 8 || (align & (align-1))) return false;
            } else if (!value(type)) return false;
        }
        if (!text("per_layer_token_embd.weight") || num() != 2 || num(8) != 256) return false;
        auto n = num(8);
        if (!n || num() != 20 || num(8) != 0 || !ok) return false;
        auto start = (pos + align - 1) & ~(align - 1);
        if (start > file_size || n > (file_size-start)/144) return false;
        auto end = start + n*144;
        if (file_size != end && file_size != ((end + align - 1) & ~(align - 1))) return false;
        rows = n; offset = start;
        return true;
    }
};
}
bool allow_direct(const std::string& path, std::string& err) {
    return File(path).check_direct(err);
}
ExternalEngram::~ExternalEngram() {
    if (mapping_) munmap(const_cast<uint8_t*>(mapping_), size_);
}
bool ExternalEngram::open(const std::string& path, const std::string& mode, std::string& err) {
    static_assert(sizeof(size_t) >= 8 && sizeof(off_t) >= 8);
    if (rows_) { err = "Engram already mapped"; return false; }
    if (mode == "ram") { err = "--ple-file conflicts with --ple-io ram"; return false; }
    if (mode != "mmap" && mode != "direct") { err = "invalid Engram mode"; return false; }
    File f(path);
    if (mode == "direct" && !f.check_direct(err)) return false;
    struct stat st{};
    if (fstat(f.fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 32) {
        err = "missing or short Engram file: " + path; return false;
    }
    if(std::getenv("BASALT_ENGRAM_SPLIT")){
        int pf=-1;char extra;unsigned char prefix[320];struct stat ps{};
        auto v=std::getenv("BASALT_ENGRAM_PREFIX");
        if(mode!="direct"||!v||sscanf(v,"%d%c",&pf,&extra)!=1||pf<3||fstat(pf,&ps)||ps.st_size!=4096||
           fcntl(pf,F_GET_SEALS)!=15||(fcntl(pf,F_GETFL)&O_ACCMODE)!=O_RDONLY||pread(pf,prefix,320,0)!=320){
            err="invalid sealed Engram prefix";return false;}
        Cursor cur{prefix,320};size_=110595290720ULL;
        if(!cur.parse(offset_,rows_,size_)||offset_!=320||rows_!=768022850){err="invalid split GGUF";return false;}
        return true;
    }
    const uint64_t bytes = st.st_size;
    if (mode == "direct") {
        // Only map the GGUF header. File-length checks still cover the entire tensor.
        for (uint64_t cap = 65536; cap <= (64ull << 20); cap *= 2) {
            const size_t len = bytes < cap ? bytes : cap;
            void* head = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, f.fd, 0);
            if (head == MAP_FAILED) { err = "Engram header mmap failed"; return false; }
            Cursor c{static_cast<const uint8_t*>(head), len};
            uint64_t off = 0, rows = 0;
            const bool valid = c.parse(off, rows, bytes);
            if (munmap(head, len)) { err = "Engram header munmap failed"; return false; }
            if (valid) { offset_ = off; rows_ = rows; return true; }
            if (len == bytes) break;
        }
        err = "invalid GGUF IQ4_NL Engram or header exceeds 64 MiB";
        return false;
    }
    void* ptr = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, f.fd, 0);
    if (ptr == MAP_FAILED) { err = "Engram mmap failed"; return false; }
    Cursor cursor{static_cast<const uint8_t*>(ptr), uint64_t(st.st_size)};
    if (!cursor.parse(offset_, rows_, bytes)) {
        munmap(ptr, st.st_size);
        err = "invalid GGUF v3 IQ4_NL Engram tensor or length"; return false;
    }
    mapping_ = cursor.p;
    size_ = st.st_size;
    return true;
}
}
