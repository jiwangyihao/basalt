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
 bool original=false, unified=false;
 static constexpr uint64_t native_rows=349376260;
 const uint32_t* dir=nullptr; const unsigned char* hot=nullptr; size_t ds=0,hs=0,cs=0; uint64_t H=0,N=0,gen=0; int fd=-1;
 ~View(){clear();}
 View()=default;
 View(const View&)=delete;
 View& operator=(const View&)=delete;
 size_t mapped_bytes() const { return (dir?ds:0)+(hot?hs:0); }
 void clear(){
  if(dir)munmap((void*)dir,unified?ds+hs:ds);
  if(hot && !unified)munmap((void*)hot,hs);
  dir=nullptr;hot=nullptr;unified=false;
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
  if(n!=768022850||(hotrows!=157622983&&hotrows!=217275306&&hotrows!=247101468&&hotrows!=276927630&&hotrows!=native_rows))return bad();
#endif
  H=hotrows;N=n;gen=g;ds=(4*N+4095)&~size_t(4095);hs=(144*H+4095)&~size_t(4095);const char* mode=getenv("BASALT_ENGRAM_INPLACE");
  if(mode && strcmp(mode,"0") && strcmp(mode,"1"))return bad();
  original=mode && !strcmp(mode,"1");
  cs=original ? 320+144*N : ((N-H+27)/28)*4096;
  struct stat a_stat{},b_stat{};
  if(fstat(d,&a_stat)||fstat(h,&b_stat)||!sized(c,cs))return bad();
  unified=a_stat.st_dev==b_stat.st_dev && a_stat.st_ino==b_stat.st_ino;
  if((required || H==native_rows) && (!unified || H!=native_rows || original))return bad();
  if(unified ? !sized(d,ds+hs) : (!sized(d,ds)||!sized(h,hs)))return bad();
  fd=fcntl(c,F_DUPFD_CLOEXEC,3);if(fd<0)return bad();
  auto a=mmap(nullptr,unified?ds+hs:ds,PROT_READ,MAP_SHARED,d,0);if(a==MAP_FAILED)return bad();dir=(const uint32_t*)a;
  if(unified){hot=static_cast<const unsigned char*>(a)+ds;return true;}
  auto b=mmap(nullptr,hs,PROT_READ,MAP_SHARED,h,0);if(b==MAP_FAILED)return bad();hot=(const unsigned char*)b;
  return true;
 }
};
}
