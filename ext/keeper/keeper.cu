#include <cuda.h>
#include "../../include/basalt/platform/direct_layout.hpp"
#include <sys/random.h>
#include <cerrno>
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
struct Pool {
    size_t size=0, mapped=0, filled=0;
    map<size_t,size_t> ranges; // disjoint half-open intervals
    FD fd; CUdeviceptr ptr=0; CUmemGenericAllocationHandle handle{};
    bool allocated=false,reserved=false,attached=false,sealed=false;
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
            fd.n=memfd_create("keeper1124",MFD_CLOEXEC);
            need(fd.n>=0 && ftruncate(fd.n,n)==0,"memfd"); return;
        }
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
    }
    void seal(){
        if(sealed) return;
        if(allocated){ CU(cuCtxSynchronize); }
        else if(file){
            need(fdatasync(fd.n)==0,"file-sync");
            need(posix_fadvise(fd.n,0,0,POSIX_FADV_DONTNEED)==0,"file-cache");
        }
        sealed=true;
    }
    void ingest(int sock,size_t off,size_t len,const string& hash){
        need(!sealed && len && off<size && len<=size-off,"bounds");
        auto next=ranges.lower_bound(off);
        need((next==ranges.end() || off+len<=next->first) &&
             (next==ranges.begin() || prev(next)->second<=off),"overlap");
        need(hash.size()==64 && hash.find_first_not_of("0123456789abcdef")==string::npos,"digest");
        unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(),EVP_MD_CTX_free);
        need(md && EVP_DigestInit_ex(md.get(),EVP_sha256(),nullptr)==1,"sha-init");
        vector<unsigned char> b(min<size_t>(len,4<<20));
        for(size_t pos=off;pos<off+len;){
            size_t n=min(b.size(),off+len-pos);
            need(recv(sock,b.data(),n,MSG_WAITALL)==ssize_t(n),"short");
            if(allocated){
                CU(cuMemcpyHtoD,ptr+pos,b.data(),n); CU(cuMemcpyDtoH,b.data(),ptr+pos,n);
            } else {
                need(pwrite(fd.n,b.data(),n,pos)==ssize_t(n),"pwrite");
                need(pread(fd.n,b.data(),n,pos)==ssize_t(n),"pread");
            }
            need(EVP_DigestUpdate(md.get(),b.data(),n)==1,"sha-update"); pos+=n;
        }
        unsigned char digest[32]; unsigned count=0;
        need(EVP_DigestFinal_ex(md.get(),digest,&count)==1 && count==32,"sha-final");
        char hex[65]; for(int i=0;i<32;++i) snprintf(hex+2*i,3,"%02x",digest[i]);
        need(hash==hex,"checksum");
        if(file){
            need(fdatasync(fd.n)==0,"file-flush");
            need(posix_fadvise(fd.n,off,len,POSIX_FADV_DONTNEED)==0,"file-drop");
        }
        ranges.emplace(off,off+len); filled+=len;
    }
};

void reply(int s,const string& text,int fd=-1){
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
}
struct Server {
    Context ctx; map<string,Pool> pools; string abi,gen; bool ready=false;
    void handle(int s){
        ucred u{}; socklen_t len=sizeof u; timeval timeout{30,0};
        need(getsockopt(s,SOL_SOCKET,SO_PEERCRED,&u,&len)==0 && u.uid==geteuid(),"peer");
        need(setsockopt(s,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof timeout)==0,"timeout");
        string line; char c;
        for(;;){
            need(line.size()<1024 && recv(s,&c,1,0)==1,"header");
            if(c==10) break; line+=c;
        }
        auto w=split(line,32);
        need(w.size()>=3 && w[1]==abi && w[2]==gen,"identity");
        const bool direct = abi == basalt::direct_layout::abi;
        if(w[0]==(direct ? "SEAL1" : "SEAL") && w.size()==3){
            for(auto& e:pools) need(e.second.filled==e.second.size,"incomplete");
            for(auto& e:pools) e.second.seal();
            ready=true; reply(s,"OK "+line); return;
        }
        need(w.size()>=4 && pools.count(w[3]),"pool"); auto& p=pools.at(w[3]);
        if(w[0]==(direct ? "WRITE1" : "WRITE") && w.size()==7){
            need(!ready,"sealed"); p.ingest(s,number(w[4]),number(w[5]),w[6]);
            reply(s,"OK "+line); return;
        }
        need(w[0]==(direct ? "MOUNT1" : "MOUNT") && w.size()==4,"operation"); need(ready,"unsealed");
        reply(s,"OK "+line+(p.allocated?" cuda ":p.file?" file ":" memfd ")+to_string(p.size)+" "+to_string(p.mapped),p.fd.n);
    }
};
static volatile sig_atomic_t stopping=0;
void stop(int){stopping=1;}
int main(int argc,char** argv) try {
    need(argc>=6,"usage: keeper SOCKET ABI GEN cpu|cuda POOL:host|gpu:BYTES [shared:file:BYTES] ...");
    string path=argv[1], mode=argv[4]; Server server; server.abi=argv[2]; server.gen=argv[3];
    need(mode=="cpu" || mode=="cuda","mode");
    for(auto& token:{server.abi,server.gen}) need(token.size()<=128 && split(token,32).size()==1,"identity");
    sockaddr_un addr{}; addr.sun_family=AF_UNIX;
    need(!path.empty() && path.size()<sizeof addr.sun_path,"socket-path");
    auto slash=path.rfind(47); string parent=slash==string::npos?".":path.substr(0,slash);
    struct stat st{}; need(stat(parent.c_str(),&st)==0 && st.st_uid==geteuid() && (st.st_mode&0777)==0700,"private-directory");
    if (server.abi.rfind("direct",0)==0) {
        namespace layout = basalt::direct_layout;
        need(server.abi==layout::abi && mode=="cuda" && argc==8 &&
             argv[5]=="gpu:gpu:"+to_string(layout::gpu) && argv[6]=="cpu:host:"+to_string(layout::cpu) &&
             argv[7]=="shared:file:"+to_string(layout::shared), "direct1-layout");
    }
    for(int i=5;i<argc;++i){
        auto a=split(argv[i],58);
        need(a.size()==3 && a[0].size()<=128 && !server.pools.count(a[0]) && (a[1]=="host" || a[1]=="gpu" || (a[0]=="shared" && a[1]=="file")),"pool-spec");
        server.pools[a[0]].init(server.ctx,number(a[2]),mode=="cuda" && a[1]=="gpu",a[1]=="file"?parent:"");
    }
    umask(0077); FD listener(socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0));
    memcpy(addr.sun_path,path.c_str(),path.size()+1);
    need(listener.n>=0 && bind(listener.n,(sockaddr*)&addr,sizeof addr)==0,"bind");
    struct Cleanup {const char* p; ~Cleanup(){ unlink(p); }} cleanup{path.c_str()};
    struct sigaction act{}; act.sa_handler=stop; sigemptyset(&act.sa_mask);
    need(sigaction(SIGTERM,&act,nullptr)==0 && sigaction(SIGINT,&act,nullptr)==0,"signal");
    need(listen(listener.n,64)==0,"listen");
    cout<<"READY "<<server.abi<<" "<<server.gen<<endl;
    while(!stopping){
        FD client(accept4(listener.n,nullptr,nullptr,SOCK_CLOEXEC));
        if(client.n<0 && errno==EINTR) continue;
        need(client.n>=0,"accept");
        try {server.handle(client.n);} catch(const exception& e){reply(client.n,string("ERR ")+e.what());}
    }
    return 0;
} catch(const exception& e){cerr<<"keeper: "<<e.what()<<endl; return 1;}
