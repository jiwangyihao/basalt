#pragma once
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <set>
#include <map>
#include <string>
#include <string_view>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace basalt::evidence {
using std::string; using std::to_string;
inline bool enabled() { static const bool on = std::getenv("BASALT_EVIDENCE_PATH") != nullptr; return on; }
inline bool safe(std::string_view s) {
    return !s.empty() && s.size() <= 96 && s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-") == s.npos;
}
inline uint64_t now() {
    timespec t{}; if (clock_gettime(CLOCK_MONOTONIC, &t)) std::abort();
    return uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}
struct Sink {
    std::mutex lock; std::set<string> seen; int fd = -1; string prefix;
    struct Wait { uint64_t attempt; bool dispatched; };
    std::map<string, Wait> waiting;
    Sink() {
        auto run = std::getenv("BASALT_EVIDENCE_RUN_ID"), gen = std::getenv("BASALT_KEEPER_GEN");
        if (!run || !gen || !safe(run) || !safe(gen)) return;
        fd = ::open(std::getenv("BASALT_EVIDENCE_PATH"), O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        prefix = string(R"({"version":1,"clock":"CLOCK_MONOTONIC","run_id":")") + run +
                 R"(","GEN":")" + gen + R"(","worker_pid":)" + to_string(getpid());
    }
    ~Sink(){if(fd>=0) ::close(fd);}
};
inline Sink& sink(){static Sink s;return s;}
inline bool claim(const string& id){
    if (!enabled() || !safe(id)) return false;
    auto& s=sink(); std::lock_guard guard(s.lock);
    return s.fd>=0 && s.seen.emplace(id).second;
}
struct Request {
    string id; int slot=-1; int64_t reused=0, recomputed=0, restored=0; string source="none";
    uint64_t swaps_out=0,swaps_in=0,swap_tokens=0;
    uint64_t attempt=0;
    bool dispatched=false;
};
// The original claim stays consumed, including on cancellation. Only an explicit
// BWAIT opens one continuation, consumed before any retry can enter the model.
inline bool admit_command(Request& r) {
    if (!r.attempt) return claim(r.id);
    auto& s=sink(); std::lock_guard guard(s.lock);
    auto it=s.waiting.find(r.id);
    if (it==s.waiting.end() || it->second.attempt!=r.attempt) return false;
    r.dispatched=it->second.dispatched;
    s.waiting.erase(it);
    return true;
}
inline void wait_again(const Request& r) {
    if (r.id.empty()) return;
    auto& s=sink(); std::lock_guard guard(s.lock);
    s.waiting[r.id]={r.attempt+1,r.dispatched};
}
inline void emit(const Request& r,const char* event,uint64_t ts,const string& fields){
    if(r.id.empty()) return;
    auto& s=sink(); std::lock_guard guard(s.lock);
    const auto line=s.prefix+R"(,"event":")"+event+R"(","ts_ns":)"+to_string(ts)+R"(,"request_id":")"+r.id+
                    R"(","slot":)"+to_string(r.slot)+fields+"}"+char(10);
    if (::write(s.fd,line.data(),line.size()) != ssize_t(line.size())) std::abort();
}
inline void dispatch(const Request& r,int64_t n,int64_t context){
    if(!r.id.empty()) emit(r,"dispatch",now(),R"(,"input_tokens":)"+to_string(n)+R"(,"context":)"+to_string(context)+R"(,"shared_prefix":null)");
}
struct Batch {
    std::vector<const Request*> requests; uint64_t begin=0;
    void add(const Request& r,bool reading){ if(!reading && !r.id.empty()) requests.push_back(&r); }
    void start(){ if(!requests.empty()) begin=now(); }
    void complete(){
        if(!begin) return;
        const auto end=now(); static std::atomic<uint64_t> next{0};
        const auto fields=R"(,"scope":"host_call","decode_scope":"host_call","batch_id":)"+to_string(++next);
        for(auto* r:requests) emit(*r,"decode_begin",begin,fields);
        for(auto* r:requests) emit(*r,"decode_end",end,fields);
    }
};
struct Snapshot { int64_t active=-1,idle=-1,unmapped=-1,spill=-1; };
inline string count(int64_t x){ return x<0?"null":to_string(x); }
inline void finish(const Request& r,const Snapshot& kv){
    emit(r,"finish",now(),R"(,"kv_scope":"pool","reused_tokens":)"+count(r.reused)+
         R"(,"recomputed_tokens":)"+count(r.recomputed)+R"(,"active_kv_bytes":)"+count(kv.active)+
         R"(,"idle_kv_bytes":)"+count(kv.idle)+R"(,"kv_unmapped_bytes":)"+count(kv.unmapped)+
         R"(,"expert_spill_bytes":)"+count(kv.spill)+R"(,"restore_source":")"+r.source+
         R"(","restored_tokens":)"+count(r.restored)+R"(,"swap_out_count":)"+to_string(r.swaps_out)+
         R"(,"swap_in_count":)"+to_string(r.swaps_in)+R"(,"swap_in_tokens":)"+to_string(r.swap_tokens));
}
}
