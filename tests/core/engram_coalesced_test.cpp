#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/coalesced.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include <cassert>
#include <sys/mman.h>
#include <random>
#include "ngram/split_engram.hpp"
using namespace basalt::ngram;
using namespace basalt::models::deepseek41;
static int segment(const void* b,size_t n){int f=memfd_create("fixture",MFD_CLOEXEC);assert(f>=0 && write(f,b,n)==(ssize_t)n);return f;}
int main(){
    constexpr int H=8192,N=65536,T=262144; std::mt19937 gen(11796);
    std::vector<uint32_t> dir(N); std::vector<uint8_t> hot(H*144), cold(((N-H+27)/28)*4096);
    for(int i=0;i<N;++i) dir[i]=i<H?(0x80000000u+i):i-H;
    std::shuffle(dir.begin(),dir.end(),gen); for(auto& x:hot)x=gen(); for(auto& x:cold)x=gen();
    int d=segment(dir.data(),N*4),h=dup(d);
    assert(h>=0 && write(h,hot.data(),hot.size())==(ssize_t)hot.size());
    FILE* file=tmpfile();assert(file && fwrite(cold.data(),1,cold.size(),file)==cold.size() && !fflush(file));
    int c=dup(fileno(file)); char spec[128]; snprintf(spec,sizeof spec,"%d:%d:%d:%d:%d:4002",d,h,c,N,H);
    setenv("BASALT_ENGRAM_SPLIT",spec,1);setenv("BASALT_ENGRAM_INPLACE","0",1);
    setenv("BASALT_PLE_COALESCE_WINDOW_TOKENS","262144",1);assert(Coalesced::window()==262144);
    assert(Coalesced::fits((2ull<<30)/144,10ull<<30));
    assert(!Coalesced::fits((2ull<<30)/144+1,10ull<<30));
    assert(!Coalesced::fits(5000000,11ull<<29));
    split_engram::View view;std::string error;
    assert(view.bind("/proc/self/fd/"+std::to_string(c),N,320,144,error));
    assert(view.unified && view.mapped_bytes()==N*4+H*144);
    assert(view.hot==reinterpret_cast<const uint8_t*>(view.dir)+N*4);
    view.clear();assert(view.mapped_bytes()==0 && view.fd==-1);
    PleReader r; std::string err; if(!r.open("/proc/self/fd/"+std::to_string(c),320,N,8,0,err,144)){fprintf(stderr,"%s\n",err.c_str());return 2;}
    EngramHashParams p; for(int i=0;i<8192;++i)p.token_map.push_back(i);
    for(int i=0;i<8;++i)p.mult.push_back(gen()|1);
    for(int i=0;i<48;++i){p.primes.push_back(1361);p.offsets.push_back(i*1361);}
    std::vector<int32_t> tokens(T);for(auto& x:tokens)x=gen()%8192;
    std::vector<int32_t> ids(T*48); for(int e=0;e<2;++e)engram_hash(p,e,tokens.data(),T,0,nullptr,ids.data()+e*T*24);
    auto beats=[](){return basalt::core::progress().beats.load();};
    auto initial=beats();
    {Coalesced w,other;w.tokens=T;assert(w.acquire()&&!other.acquire());assert(r.gather(w,ids.data(),ids.size()) && r.coalesce(w));
    assert(w.reads>0 && beats()-initial==w.reads);
    printf("PASS beat: %llu complete ranges, %llu beats\n",(unsigned long long)w.reads,(unsigned long long)(beats()-initial));
     for(int e=0;e<2;++e)for(int at=0;at<T;at+=8192){
        std::vector<int32_t> part(8192*24);engram_hash(p,e,tokens.data()+at,8192,at,at?tokens.data()+at-3:nullptr,part.data());
        assert(std::equal(part.begin(),part.end(),ids.begin()+(e*T+at)*24));
        std::vector<uint32_t> rows(part.begin(),part.end());std::vector<uint8_t> a(rows.size()*144),b(a.size());
        assert(r.collect(r.issue(rows.data(),rows.size(),a.data()),err));
        assert(r.collect(r.issue(rows.data(),rows.size(),b.data(),&w),err));assert(a==b);
        for(size_t i=0;i<rows.size();++i){uint32_t x=dir[rows[i]],s=x&0x7fffffff;auto src=x>>31?hot.data()+144*s:cold.data()+4096*(s/28)+144*(s%28);assert(!memcmp(src,b.data()+144*i,144));}
     }
     assert(!w.lookup(N+1));auto nr=w.unique_rows,np=w.unique_pages;w.record(N-H,cold.size()/4096);assert(nr==w.unique_rows&&np==w.unique_pages&&w.probes==w.hits&&w.hits==w.access);
    }
    assert(!Coalesced::busy);r.close();
    initial=beats();
    {Coalesced w;assert(w.acquire());w.slots={0,27,28,28,29,28*100};assert(w.fill(c,cold.size(),0,1024,4));assert(w.pages==3&&w.reads==2&&w.slots.size()==5);
     assert(beats()-initial==2);initial=beats();
     assert(!w.fill(c,4096,0,1024,4)&&!w.lookup(0));assert(!w.fill(c,cold.size(),128,3,4));
     assert(beats()==initial); w.slots.clear(); assert(w.fill(c,cold.size(),0,1024,1)); assert(beats()==initial);
     assert(!ftruncate(fileno(file),4096)); w.slots={0,28};
     assert(!w.fill(c,cold.size(),0,1024,1)&&!w.lookup(0)); assert(w.bytes==4096 && beats()==initial);
     w.slots={28};assert(!w.fill(c,cold.size(),0,1024,1));assert(w.bytes==0 && beats()==initial);
     puts("PASS beat: short read, EOF, empty plan and rejected inputs produce zero beats");}
    assert(!Coalesced::busy);close(d);close(h);close(c);fclose(file);
    puts("PASS 262144 tokens 12582912 rows 1811939328 bytes; original == sorted == reference; bounds, truncation, release OK");
}
