#pragma once
#include "basalt/core/progress.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <memory>
#include <functional>
#include <thread>
#include <unistd.h>
#include <vector>
namespace basalt::ngram {
inline int ple_setting(const char* key,int fallback,int lo,int hi) {
    const char* s=std::getenv(key); if (!s || !*s) return fallback;
    char* end=nullptr; long v=std::strtol(s,&end,10);
    return !*end && v>=lo && v<=hi ? (int)v : fallback;
}
struct Coalesced {
    static constexpr size_t limit=524288ull*48;
    static int window(){return ple_setting("BASALT_PLE_COALESCE_WINDOW_TOKENS",65536,1,524288);}
    static bool fits(size_t unique,uint64_t avail){
        return unique<=(2ull<<30)/144 && avail>=(5ull<<30)+(160ull<<20)+unique*160ull;
    }
    std::vector<uint64_t> rows_seen,pages_seen;
    uint64_t unique_rows=0,unique_pages=0,table_rows=0,table_pages=0;
    mutable uint64_t probes=0,hits=0;
    bool cancelled=false, halve=false; int tokens=0;
    void record(uint64_t rows,uint64_t pages_total){
        table_rows=rows;table_pages=pages_total;
        rows_seen.resize((rows+63)/64);pages_seen.resize((pages_total+63)/64);
        auto add=[](auto& v,uint32_t x){auto& word=v[x/64];auto mask=1ull<<(x%64);bool fresh=!(word&mask);word|=mask;return fresh;};
        for(auto x:slots){unique_rows+=add(rows_seen,x); unique_pages+=add(pages_seen,x/28);}
    }
    inline static std::atomic<bool> busy{false};
    bool leased=false,valid=false;
    std::vector<uint32_t> slots;
    std::vector<uint8_t> data;
    uint64_t pages=0,bytes=0,reads=0,access=0,merged_reads=0;
    double io_us=0;
    int64_t end=0;
    ~Coalesced(){ if (leased) {
        if(table_rows) std::fprintf(stderr,"PLE_TOTAL unique_rows=%llu unique_pages=%llu table_rows=%llu table_pages=%llu probes=%llu hits=%llu\n",
            (unsigned long long)unique_rows,(unsigned long long)unique_pages,(unsigned long long)table_rows,(unsigned long long)table_pages,(unsigned long long)probes,(unsigned long long)hits);
        std::vector<uint8_t>().swap(data); std::vector<uint32_t>().swap(slots); busy=false; } }
    bool acquire(){ if (leased || busy.exchange(true)) return false; return leased=true; }
    static uint64_t available(){
        FILE* f=std::fopen("/proc/meminfo","r"); if (!f) return 0;
        char line[256]; unsigned long long n=0;
        while (std::fgets(line,sizeof line,f)) if (std::sscanf(line,"MemAvailable: %llu",&n)==1) break;
        std::fclose(f); return n*1024;
    }
    const uint8_t* lookup(uint32_t slot) const {
        if (!valid) return nullptr;
        auto it=std::lower_bound(slots.begin(),slots.end(),slot);
        return it==slots.end() || *it!=slot ? nullptr : data.data()+144*(it-slots.begin());
    }
    // Input is the packed physical slot, never the logical model row.
    bool fill(int source, uint64_t file_bytes,int gap_kib,int max_kib,int qd, const std::function<bool()>& stop = {},
              const std::function<void(uint64_t)>& progress = {}) {
        io_us=0; merged_reads=0;
        valid=false; cancelled=false; halve=false; pages=bytes=reads=0; access=slots.size();
        if (!leased || slots.size()>limit || gap_kib<0 || gap_kib>1024 || max_kib<4 || max_kib>1024 || max_kib%4 || qd<1 || qd>32) return false;
        auto stopped = [&] {
            if (stop && stop()) cancelled = true;
            return cancelled;
        };
        if (stopped()) return false;
        std::sort(slots.begin(),slots.end()); slots.erase(std::unique(slots.begin(),slots.end()),slots.end());
        if (stopped()) return false;
        if (!fits(slots.size(),available())) {halve=true;return false;}
        if (slots.empty()) { valid=true; return true; }
        if ((uint64_t(slots.back()/28)+1)*4096>file_bytes) return false;
        struct Span {uint32_t first,last,begin,end;};
        std::vector<Span> ranges; ranges.reserve(slots.size());
        for (uint32_t i=0;i<slots.size();++i) {
            if ((i & 16383) == 0 && stopped()) return false;
            const uint32_t p=slots[i]/28;
            if (!i || slots[i-1]/28!=p) ++pages;
            if (ranges.empty() || p>ranges.back().last+1+uint32_t(gap_kib/4) || p-ranges.back().first>=uint32_t(max_kib/4))
                ranges.push_back({p,p,i,i+1});
            else { ranges.back().last=p; ranges.back().end=i+1; }
        }
        qd = std::min(qd, int(ranges.size()));
        char path[64]; std::snprintf(path,sizeof path,"/proc/self/fd/%d",source);
        struct FD { int n; ~FD(){if(n>=0) ::close(n);} } fd{::open(path,O_RDONLY|O_DIRECT|O_CLOEXEC)};
        if (fd.n<0) return false;
        data.resize(slots.size()*144);
        std::atomic<size_t> next{0}; std::atomic<bool> failed{false}; std::atomic<uint64_t> actual{0};
        std::atomic<size_t> completed{0};
        std::atomic<uint64_t> io_ns{0}, merged{0};
        std::atomic<bool> abort_io{false};
        auto worker=[&]{
            std::unique_ptr<void,decltype(&std::free)> buf(std::aligned_alloc(4096,size_t(max_kib)*1024),&std::free);
            if (!buf) {failed=true;return;}
            while (!failed && !abort_io) {
                size_t j=next.fetch_add(1); if (j>=ranges.size()) break;
                const Span r=ranges[j]; const size_t n=4096ull*(r.last-r.first+1);
                ssize_t got;
                const auto issued = std::chrono::steady_clock::now();
                do {
                    if (abort_io || failed) return;
                    got=::pread(fd.n,buf.get(),n,off_t(r.first)*4096);
                } while(got<0 && errno==EINTR);
                if(got>0) actual+=uint64_t(got);
                if (got!=(ssize_t)n) {failed=true;break;}
                // Only completed, nonempty direct reads count; never beat on submission or retry.
                io_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-issued).count();
                if (r.last > r.first) ++merged;
                ++completed;
                basalt::core::progress_beat();
                for(size_t k=r.begin;k<r.end;++k){
                    const size_t off=(slots[k]/28-r.first)*4096ull+(slots[k]%28)*144;
                    std::memcpy(data.data()+144*k,static_cast<uint8_t*>(buf.get())+off,144);
                }
            }
        };
        std::vector<std::thread> workers; workers.reserve(qd);
        // Only the request thread invokes stop (it may inspect scheduler state).
        // Each worker has at most one synchronous direct read in flight.
        try {
            for(int i=0;i<qd && !failed && !stopped();++i) workers.emplace_back(worker);
            size_t reported = 0;
            while (!cancelled && !failed) {
                const size_t done = completed.load();
                if (done >= ranges.size()) break;
                if (stopped()) break;
                if (progress && done > reported) {
                    progress(done);
                    reported = done;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        catch (...) { failed=true; }
        abort_io = cancelled || failed.load();
        for(auto& th:workers) th.join();
        bytes=actual.load(); reads=completed.load();
        io_us=double(io_ns.load())/1000; merged_reads=merged.load();
        if (cancelled || stopped()) {
            std::vector<uint8_t>().swap(data);
            return false;
        }
        valid=!failed && reads==ranges.size(); return valid;
    }
};
}
