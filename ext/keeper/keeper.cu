#ifndef KEEPER_DIRECT_TEST
#include <cuda.h>
#endif
#include "../../include/basalt/platform/direct_layout.hpp"
#include <sys/random.h>
#include <cerrno>
#include <chrono>
#include <poll.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <charconv>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <stdexcept>
#include <algorithm>
using namespace std;

// OpenSSL 3 opaque EVP API (runtime library in CUDA devel image).
extern "C" {
struct evp_md_ctx_st; struct evp_md_st; struct engine_st;
evp_md_ctx_st* EVP_MD_CTX_new();
void EVP_MD_CTX_free(evp_md_ctx_st*);
const evp_md_st* EVP_sha256();
int EVP_DigestInit_ex(evp_md_ctx_st*,const evp_md_st*,engine_st*);
int EVP_DigestUpdate(evp_md_ctx_st*,const void*,size_t);
int EVP_DigestFinal_ex(evp_md_ctx_st*,unsigned char*,unsigned*);
}
void need(bool ok,const string& why){ if(!ok) throw runtime_error(why); }
struct FD {
    int n=-1;
    explicit FD(int i=-1):n(i){}
    FD(const FD&)=delete;
    ~FD(){ if(n>=0) close(n); }
};
// Same-UID private directory. Never retry permission, quota or space failures.
int anonymous_file(int dir){
    int fd=openat(dir,".",O_TMPFILE|O_EXCL|O_RDWR|O_CLOEXEC,0600);
    if(fd>=0) return fd;
    if(errno!=EOPNOTSUPP) throw runtime_error("file-tmpfile-"+to_string(errno));
    for(int attempt=0;attempt<8;++attempt){
        unsigned char random[16];
        ssize_t count;
        do { count=getrandom(random,sizeof random,0); } while(count<0 && errno==EINTR);
        need(count==sizeof random,"file-random");
        char name[48]=".keeper-";
        for(int i=0;i<16;++i) snprintf(name+8+2*i,3,"%02x",unsigned(random[i]));
        FD tmp(openat(dir,name,O_CREAT|O_EXCL|O_NOFOLLOW|O_RDWR|O_CLOEXEC,0600));
        if(tmp.n<0 && errno==EEXIST) continue;
        if(tmp.n<0) throw runtime_error("file-exclusive-"+to_string(errno));
        int rc;
        do { rc=unlinkat(dir,name,0); } while(rc<0 && errno==EINTR);
        if(rc<0){
            int err=errno;
            struct stat a{},b{};
            if(fstat(tmp.n,&a)==0 && fstatat(dir,name,&b,AT_SYMLINK_NOFOLLOW)==0 &&
               a.st_dev==b.st_dev && a.st_ino==b.st_ino) unlinkat(dir,name,0);
            throw runtime_error("file-unlink-"+to_string(err));
        }
        fd=tmp.n; tmp.n=-1;
        return fd;
    }
    throw runtime_error("file-collisions");
}
size_t number(const string& s){
    size_t v=0; auto end=s.data()+s.size(); auto r=from_chars(s.data(),end,v);
    need(r.ec==errc{} && r.ptr==end && v<=INT64_MAX,"number"); return v;
}
vector<string> split(const string& s,char sep){
    vector<string> out; size_t i=0;
    for(;;){
        size_t j=s.find(sep,i); string t=s.substr(i,j-i);
        need(!t.empty() && all_of(t.begin(),t.end(),[](unsigned char c){return c>32 && c<127;}),"token");
        out.push_back(t); if(j==string::npos) return out; i=j+1;
    }
}

// Load the driver only when a real GPU pool is requested.
#ifdef KEEPER_DIRECT_TEST
struct Context {};
#else
void* driver=nullptr;
#define STR1(x) #x
#define STR(x) STR1(x)
template<class T> T symbol(const char* name){
    auto p=reinterpret_cast<T>(dlsym(driver,name)); need(p!=nullptr,string("missing-")+name); return p;
}
void gpu(CUresult r,const char* name){need(r==CUDA_SUCCESS,string(name)+"-"+to_string(int(r)));}
#define CU(f,...) gpu(symbol<decltype(&f)>(STR(f))(__VA_ARGS__),STR(f))
struct Context {
    CUdevice dev=0; CUcontext ctx=nullptr;
    void init(){
        if(ctx) return;
        driver=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL); need(driver,"no-driver");
        CU(cuInit,0); CU(cuDeviceGet,&dev,0);
        CU(cuDevicePrimaryCtxRetain,&ctx,dev); CU(cuCtxSetCurrent,ctx);
    }
    ~Context(){
        try { if(ctx) CU(cuDevicePrimaryCtxRelease,dev); } catch(...) {}
        if(driver) dlclose(driver);
    }
};
#endif
struct Pool {
    size_t size=0, mapped=0, filled=0;
    map<size_t,size_t> ranges; // disjoint half-open intervals
    FD fd;
    bool allocated=false,sealed=false;
#ifndef KEEPER_DIRECT_TEST
    CUdeviceptr ptr=0; CUmemGenericAllocationHandle handle{};
    bool reserved=false,attached=false;
    CUmemLocation location{};
    ~Pool(){
        try {if(attached) CU(cuMemUnmap,ptr,mapped);} catch(...) {}
        try {if(reserved) CU(cuMemAddressFree,ptr,mapped);} catch(...) {}
        try {if(allocated) CU(cuMemRelease,handle);} catch(...) {}
    }
    void access(CUmemAccess_flags flags){
        CUmemAccessDesc a{}; a.location=location; a.flags=flags;
        CU(cuMemSetAccess,ptr,mapped,&a,1); unsigned long long actual=0;
        CU(cuMemGetAccess,&actual,&location,ptr); need(actual==flags,"gpu-access");
    }
#endif
    bool file=false;
    void init(Context& ctx,size_t n,bool device,const string& disk){
        need(n>0,"size"); size=mapped=n;
        if(!disk.empty()){
            file=true;
            FD d(open(disk.c_str(),O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC|O_RDONLY));
            struct statfs fs{}; struct stat st{};
            need(d.n>=0 && fstat(d.n,&st)==0 && st.st_uid==geteuid() && (st.st_mode&0777)==0700,"file-dir");
            need(fstatfs(d.n,&fs)==0 && fs.f_type!=TMPFS_MAGIC && fs.f_type!=RAMFS_MAGIC,"file-fs");
            fd.n=anonymous_file(d.n);
            need(fstat(fd.n,&st)==0 && S_ISREG(st.st_mode) && st.st_uid==geteuid() &&
                 st.st_nlink==0 && (st.st_mode&0077)==0,"file-identity");
            need(fd.n>=0 && ftruncate(fd.n,n)==0,"file-create"); return;
        }
        if(!device){
            fd.n=memfd_create("keeper-direct1",MFD_CLOEXEC);
            need(fd.n>=0 && ftruncate(fd.n,n)==0,"memfd"); return;
        }
#ifdef KEEPER_DIRECT_TEST
        (void)ctx;
        throw runtime_error("test-device");
#else
        ctx.init(); location={CU_MEM_LOCATION_TYPE_DEVICE,ctx.dev};
        CUmemAllocationProp p{}; p.location=location; p.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        p.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        size_t g=0; CU(cuMemGetAllocationGranularity,&g,&p,CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        need(g && g<=INT64_MAX,"granularity"); mapped=((size+g-1)/g)*g;
        CU(cuMemCreate,&handle,mapped,&p,0); allocated=true;
        CU(cuMemAddressReserve,&ptr,mapped,0,0,0); reserved=true;
        CU(cuMemMap,ptr,mapped,0,handle,0); attached=true;
        access(CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
        if(mapped>size) CU(cuMemsetD8,ptr+size,0,mapped-size);
        CU(cuMemExportToShareableHandle,&fd.n,handle,p.requestedHandleTypes,0);
        need(fd.n>=0,"gpu-export");
#endif
    }
    void seal(){
        if(sealed) return;
#ifndef KEEPER_DIRECT_TEST
        if(allocated){ CU(cuCtxSynchronize); }
#endif
        if(file){
            need(fdatasync(fd.n)==0,"file-sync");
            need(posix_fadvise(fd.n,0,0,POSIX_FADV_DONTNEED)==0,"file-cache");
        }
        sealed=true;
    }
    // Reserve before receiving any payload. Pending intervals also exclude overlaps.
    void reserve_range(size_t off,size_t len){
        need(!sealed && len && off<size && len<=size-off,"bounds");
        auto next=ranges.lower_bound(off);
        need((next==ranges.end() || off+len<=next->first) &&
             (next==ranges.begin() || prev(next)->second<=off),"overlap");
        need(ranges.size() < 262144,"range-limit");
        ranges.emplace_hint(next,off,off+len);
    }
    void write_and_read(size_t pos,unsigned char* buf,size_t n){
#ifndef KEEPER_DIRECT_TEST
        if(allocated){
            CU(cuMemcpyHtoD,ptr+pos,buf,n); CU(cuMemcpyDtoH,buf,ptr+pos,n);
            return;
        }
#endif
        {
            need(pwrite(fd.n,buf,n,pos)==ssize_t(n),"pwrite");
            need(pread(fd.n,buf,n,pos)==ssize_t(n),"pread");
        }
    }
    void commit(size_t off,size_t len){
        if(file){
            need(fdatasync(fd.n)==0,"file-flush");
            need(posix_fadvise(fd.n,off,len,POSIX_FADV_DONTNEED)==0,"file-drop");
        }
        filled+=len;
    }
};

struct Client {
    FD fd;
    string line,hash;
    Pool* pool=nullptr;
    size_t offset=0,length=0,done=0,used=0;
    unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> md{nullptr,EVP_MD_CTX_free};
    vector<unsigned char> buffer;
    chrono::steady_clock::time_point last=chrono::steady_clock::now();
    explicit Client(int s):fd(s){}
    ~Client(){ if(pool) pool->ranges.erase(offset); }
    void begin(Pool& dest,size_t off,size_t len,const string& digest){
        need(digest.size()==64 && digest.find_first_not_of("0123456789abcdef")==string::npos,"digest");
        if(!md) md.reset(EVP_MD_CTX_new());
        need(md && EVP_DigestInit_ex(md.get(),EVP_sha256(),nullptr)==1,"sha-init");
        dest.reserve_range(off,len);
        offset=off; length=len; done=used=0; pool=&dest; hash=digest;
        if(buffer.empty()) buffer.resize(1<<20);
    }
    bool receive(){
        const size_t chunk=min(buffer.size(),length-done);
        const ssize_t n=recv(fd.n,buffer.data()+used,chunk-used,MSG_DONTWAIT);
        if(n<0 && (errno==EINTR || errno==EAGAIN)) return false;
        need(n>0,"short");
        used+=size_t(n);
        if(used<chunk) return false;
        pool->write_and_read(offset+done,buffer.data(),chunk);
        need(EVP_DigestUpdate(md.get(),buffer.data(),chunk)==1,"sha-update");
        done+=chunk; used=0;
        if(done<length) return false;
        unsigned char digest[32]; unsigned count=0;
        need(EVP_DigestFinal_ex(md.get(),digest,&count)==1 && count==32,"sha-final");
        char hex[65]; for(int i=0;i<32;++i) snprintf(hex+2*i,3,"%02x",digest[i]);
        need(hash==hex,"checksum");
        pool->commit(offset,length); pool=nullptr;
        return true;
    }
};

bool reply(int s,const string& text,int fd=-1){
    string data=text+char(10); iovec io{data.data(),data.size()};
    msghdr m{}; m.msg_iov=&io; m.msg_iovlen=1;
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    if(fd>=0){
        m.msg_control=control; m.msg_controllen=sizeof(control);
        auto h=CMSG_FIRSTHDR(&m); h->cmsg_level=SOL_SOCKET; h->cmsg_type=SCM_RIGHTS;
        h->cmsg_len=CMSG_LEN(sizeof fd); memcpy(CMSG_DATA(h),&fd,sizeof fd);
    }
    ssize_t n=sendmsg(s,&m,MSG_NOSIGNAL);
    while(n>0 && size_t(n)<data.size()){
        data.erase(0,n); n=send(s,data.data(),data.size(),MSG_NOSIGNAL);
    }
    return n==ssize_t(data.size());
}
struct Server {
    Context ctx; map<string,Pool> pools; string abi,gen; bool ready=false;
    // All GPU operations stay on the thread owning the primary CUDA context.
    bool handle(Client& client){
        const int s=client.fd.n;
        auto& line=client.line;
        client.last=chrono::steady_clock::now();
        if(client.pool){
            if(client.receive()){
                if(!reply(s,"OK "+line)) return false;
                line.clear();
            }
            return true;
        }
        char header[1024];
        const ssize_t n=recv(s,header,sizeof header-line.size(),MSG_PEEK|MSG_DONTWAIT);
        if(n<0 && (errno==EINTR || errno==EAGAIN)) return true;
        if(!n && line.empty()) return false;
        need(n>0,"header");
        const char* nl=static_cast<const char*>(memchr(header,10,n));
        const size_t take=nl ? size_t(nl-header)+1 : size_t(n);
        need(recv(s,header,take,MSG_DONTWAIT)==ssize_t(take),"header");
        line.append(header,take-(nl!=nullptr));
        if(!nl){need(line.size()<sizeof header,"header");return true;}
        auto w=split(line,32);
        need(w.size()>=3 && w[1]==abi && w[2]==gen,"identity");
        if(w[0]=="SEAL1" && w.size()==3){
            for(auto& e:pools) need(e.second.filled==e.second.size,"incomplete");
            for(auto& e:pools) e.second.seal();
            ready=true; reply(s,"OK "+line); return false;
        }
        need(w.size()>=4 && pools.count(w[3]),"pool"); auto& p=pools.at(w[3]);
        if(w[0]=="WRITE1" && w.size()==7){
            need(!ready,"sealed"); client.begin(p,number(w[4]),number(w[5]),w[6]);
            return true;
        }
        need(w[0]=="MOUNT1" && w.size()==4,"operation"); need(ready,"unsealed");
        reply(s,"OK "+line+(p.allocated?" cuda ":p.file?" file ":" memfd ")+to_string(p.size)+" "+to_string(p.mapped),p.fd.n);
        return false;
    }
};
static volatile sig_atomic_t stopping=0;
void stop(int){stopping=1;}
int main(int argc,char** argv) try {
    need(argc==8,"usage: keeper SOCKET ABI GEN cuda gpu:gpu:BYTES cpu:host:BYTES shared:file:BYTES");
    string path=argv[1], mode=argv[4]; Server server; server.abi=argv[2]; server.gen=argv[3];
    need(server.abi==basalt::direct_layout::abi && mode=="cuda","direct1-layout");
    for(auto& token:{server.abi,server.gen}) need(token.size()<=128 && split(token,32).size()==1,"identity");
    sockaddr_un addr{}; addr.sun_family=AF_UNIX;
    need(!path.empty() && path.size()<sizeof addr.sun_path,"socket-path");
    auto slash=path.rfind(47); string parent=slash==string::npos?".":path.substr(0,slash);
    struct stat st{}; need(stat(parent.c_str(),&st)==0 && st.st_uid==geteuid() && (st.st_mode&0777)==0700,"private-directory");
#ifdef KEEPER_DIRECT_TEST
    constexpr size_t gpu_bytes=16,cpu_bytes=8*((1<<20)+13),shared_bytes=32;
    constexpr bool device=false;
#else
    namespace layout=basalt::direct_layout;
    constexpr size_t gpu_bytes=layout::gpu,cpu_bytes=layout::cpu,shared_bytes=layout::shared;
    constexpr bool device=true;
#endif
    need(argv[5]=="gpu:gpu:"+to_string(gpu_bytes) && argv[6]=="cpu:host:"+to_string(cpu_bytes) &&
         argv[7]=="shared:file:"+to_string(shared_bytes),"direct1-layout");
    server.pools["gpu"].init(server.ctx,gpu_bytes,device,"");
    server.pools["cpu"].init(server.ctx,cpu_bytes,false,"");
    server.pools["shared"].init(server.ctx,shared_bytes,false,parent);
    umask(0077); FD listener(socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0));
    memcpy(addr.sun_path,path.c_str(),path.size()+1);
    need(listener.n>=0 && bind(listener.n,(sockaddr*)&addr,sizeof addr)==0,"bind");
    struct Cleanup {const char* p; ~Cleanup(){ unlink(p); }} cleanup{path.c_str()};
    struct sigaction act{}; act.sa_handler=stop; sigemptyset(&act.sa_mask);
    need(sigaction(SIGTERM,&act,nullptr)==0 && sigaction(SIGINT,&act,nullptr)==0,"signal");
    need(listen(listener.n,64)==0,"listen");
    cout<<"READY "<<server.abi<<" "<<server.gen<<endl;
    constexpr size_t max_clients=64;
    map<int,unique_ptr<Client>> clients;
    while(!stopping){
        pollfd events[max_clients+1]{};
        events[0]={listener.n,POLLIN,0};
        size_t count=1;
        for(auto& entry:clients) events[count++]={entry.first,POLLIN,0};
        int rc=poll(events,count,1000);
        if(rc<0 && errno==EINTR) continue;
        need(rc>=0,"poll");
        for(size_t i=1;i<count && !stopping;i++){
            int s=events[i].fd;
            auto& c=*clients.at(s);
            if(!events[i].revents){
                if((c.pool || !c.line.empty()) && chrono::steady_clock::now()-c.last>chrono::seconds(30))
                    clients.erase(s);
                continue;
            }
            try {
                if(!server.handle(c)) clients.erase(s);
            } catch(const exception& e){
                reply(s,string("ERR ")+e.what()); clients.erase(s);
            }
        }
        if(!stopping && (events[0].revents & POLLIN)){
            int s=accept4(listener.n,nullptr,nullptr,SOCK_CLOEXEC|SOCK_NONBLOCK);
            if(s<0 && (errno==EINTR || errno==EAGAIN)) continue;
            need(s>=0,"accept");
            auto client=make_unique<Client>(s);
            ucred u{}; socklen_t len=sizeof u;
            if(getsockopt(s,SOL_SOCKET,SO_PEERCRED,&u,&len)!=0 || u.uid!=geteuid()) continue;
            if(clients.size()>=max_clients){reply(s,"ERR busy");continue;}
            clients.emplace(s,std::move(client));
        }
    }
    return 0;
} catch(const exception& e){cerr<<"keeper: "<<e.what()<<endl; return 1;}
