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
static void sparse_reads(){
    constexpr uint64_t size=14951664ull*4096;
    constexpr unsigned count=8192;
    FILE* f=tmpfile(); assert(f);
    const int fd=fileno(f); assert(!ftruncate(fd,size));
    std::vector<uint8_t> expected(count*144);
    Coalesced w; assert(w.acquire());
    for(unsigned i=0;i<count;++i){
        const uint32_t page=14951664-1-(count-1-i)*25;
        const uint32_t row=i%28;
        w.slots.push_back(page*28+row);
        auto p=expected.data()+144*i;
        for(unsigned j=0;j<144;++j)p[j]=uint8_t(i*37+j+i/256);
        assert(pwrite(fd,p,144,off_t(page)*4096+row*144)==144);
    }
    assert(!fdatasync(fd));
    const auto owner=std::this_thread::get_id();
    const auto initial=basalt::core::progress().beats.load();
    uint64_t observed=0;
    assert(!w.fill(fd,size,0,1024,32,[&]{
        assert(std::this_thread::get_id()==owner);
        observed=basalt::core::progress().beats.load()-initial;
        return observed>0;
    }));
    assert(w.cancelled && !w.valid && w.data.empty() && !w.lookup(w.slots.front()));
    assert(w.reads>=observed && w.reads<count && w.bytes==4096*w.reads);
    assert(basalt::core::progress().beats.load()-initial==w.reads);
    printf("PASS cancelled after %llu reads; drained %llu total of %u\n",
        (unsigned long long)observed,(unsigned long long)w.reads,count);
    assert(w.fill(fd,size,0,1024,32));
    assert(!w.cancelled && w.pages==count && w.reads==count && w.bytes==count*4096ull);
    assert(w.data==expected);
    assert(!w.fill(fd,size,0,1024,32,[]{return true;}) && w.cancelled && !w.bytes && !w.reads);
    assert(!w.io_us && !w.merged_reads);
    fclose(f);
    puts("PASS 61242015744 B sparse file, 8192 pages, 33554432 B, 100 KiB spacing, exact rows");
}
int main(){
    unsetenv("BASALT_PLE_COALESCE_WINDOW_TOKENS");
    assert(Coalesced::window()==65536);
    for (int n : {16384,65536,262144,524288}) {
        setenv("BASALT_PLE_COALESCE_WINDOW_TOKENS",std::to_string(n).c_str(),1);
        assert(Coalesced::window()==n);
    }
    setenv("BASALT_PLE_COALESCE_WINDOW_TOKENS","524289",1);
    assert(Coalesced::window()==65536);
    unsetenv("BASALT_PLE_COALESCE_WINDOW_TOKENS");
    sparse_reads();
    assert(!Coalesced::busy);
    constexpr int H=8192,N=65536,T=262144; std::mt19937 gen(11796);
    std::vector<uint32_t> dir(N); std::vector<uint8_t> hot(H*144), cold(((N-H+27)/28)*4096);
    for(int i=0;i<N;++i) dir[i]=i<H?(0x80000000u+i):i-H;
    std::shuffle(dir.begin(),dir.end(),gen); for(auto& x:hot)x=gen(); for(auto& x:cold)x=gen();
    int d=segment(dir.data(),N*4),h=dup(d);
    assert(h>=0 && write(h,hot.data(),hot.size())==(ssize_t)hot.size());
    FILE* file=tmpfile();assert(file && fwrite(cold.data(),1,cold.size(),file)==cold.size() && !fflush(file));
    int c=dup(fileno(file)); char spec[128]; snprintf(spec,sizeof spec,"%d:%d:%d:%d:%d:4002",d,h,c,N,H);
    setenv("BASALT_ENGRAM_SPLIT",spec,1);
    setenv("BASALT_PLE_COALESCE_WINDOW_TOKENS","262144",1);assert(Coalesced::window()==262144);
    assert(Coalesced::fits((2ull<<30)/144,10ull<<30));
    assert(!Coalesced::fits((2ull<<30)/144+1,10ull<<30));
    assert(!Coalesced::fits(5000000,11ull<<29));
    split_engram::View view;std::string error;
    assert(view.bind("/proc/self/fd/"+std::to_string(c),N,320,144,error));
    assert(view.mapped_bytes()==N*4+H*144);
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
     assert(w.merged_reads==1 && w.io_us>0);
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
