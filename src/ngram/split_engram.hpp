#pragma once
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
namespace split_engram {
struct View {
 static constexpr uint64_t native_rows=349376260;
 const uint32_t* dir=nullptr; const unsigned char* hot=nullptr; size_t ds=0,hs=0,cs=0; uint64_t H=0,N=0,gen=0; int fd=-1;
 ~View(){clear();}
 View()=default;
 View(const View&)=delete;
 View& operator=(const View&)=delete;
 size_t mapped_bytes() const { return (dir?ds:0)+(hot?hs:0); }
 void clear(){
  if(dir)munmap((void*)dir,ds+hs);
  dir=nullptr;hot=nullptr;
  if(fd>=0)::close(fd);
  fd=-1;
 }
 static bool sized(int f,size_t size){struct stat st{};return f>=3 && !fstat(f,&st) && size_t(st.st_size)==size;}
 bool bind(const std::string& path,uint64_t n,uint64_t offset,uint32_t width,std::string& err){
  clear();const char* spec=getenv("BASALT_ENGRAM_SPLIT");const bool required=getenv("BASALT_NATIVE_HOT50")!=nullptr;
  if(!spec){if(required)err="Native Hot50 requires a unified lease";return !required;}
  int d=-1,h=-1,c=-1;unsigned long long rows,hotrows,g;char extra;
  auto bad=[&](){clear();err="invalid Engram split lease";return false;};
  if(sscanf(spec,"%d:%d:%d:%llu:%llu:%llu%c",&d,&h,&c,&rows,&hotrows,&g,&extra)!=6||!g||n!=rows||width!=144||offset!=320||!hotrows||hotrows>=n||d==h||h==c||c==d||path!="/proc/self/fd/"+std::to_string(c))return bad();
#ifndef BASALT_SPLIT_TEST
  if(n!=768022850||hotrows!=native_rows)return bad();
#endif
  H=hotrows;N=n;gen=g;ds=(4*N+4095)&~size_t(4095);hs=(144*H+4095)&~size_t(4095);
  cs=((N-H+27)/28)*4096;
  struct stat a_stat{},b_stat{};
  if(fstat(d,&a_stat)||fstat(h,&b_stat)||!sized(c,cs))return bad();
  if(a_stat.st_dev!=b_stat.st_dev||a_stat.st_ino!=b_stat.st_ino||!sized(d,ds+hs))return bad();
  fd=fcntl(c,F_DUPFD_CLOEXEC,3);if(fd<0)return bad();
  auto a=mmap(nullptr,ds+hs,PROT_READ,MAP_SHARED,d,0);if(a==MAP_FAILED)return bad();dir=(const uint32_t*)a;
  hot=static_cast<const unsigned char*>(a)+ds;
  return true;
 }
};
}
