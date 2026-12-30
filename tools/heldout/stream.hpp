#pragma once
#include <bits/stdc++.h>
#include <unistd.h>
using namespace std;using U=uint32_t;using Clock=chrono::steady_clock;
inline double now(){return chrono::duration<double>(Clock::now().time_since_epoch()).count();}
constexpr U N=768022850;
inline void need(bool ok){if(!ok)throw runtime_error("bad stream or IO");}
struct Frame{U magic=0x43523131,session,batch,domain,pos,n,words;};
static_assert(sizeof(Frame)==28);
// A killed writer may leave one partial header or payload. Never count it.
inline bool next_frame(istream& in,Frame& h,vector<U>& buf){
 if(!in.read(reinterpret_cast<char*>(&h),sizeof h)){need(in.eof()&&!in.bad());return false;}
 need(h.magic==0x43523131&&h.domain<2&&h.n>0&&h.n<=256&&h.words<=h.n*48&&h.words<=buf.size());
 if(!in.read(reinterpret_cast<char*>(buf.data()),4*h.words)){need(in.eof()&&!in.bad());return false;}
 return true;
}
// Only integer row IDs. Bit 31 starts an eight-head group (hot heads omitted).
struct Recorder{
 FILE* f;double last=now();vector<U> buf;
 Recorder(const string& path):f(fopen(path.c_str(),"ab")){need(f);buf.reserve(256*48);}
 void tick(double t){if(t-last>=300){need(!fflush(f)&&!fdatasync(fileno(f)));last=t;}}
 template<class Hot> void append(Frame h,const int* ids,Hot hot){
  need(h.n<=256);buf.clear();
  for(U i=0;i<h.n*48;i+=8){U bit=1u<<31;for(int j=0;j<8;j++){U r=ids[i+j];if(!hot(r)){buf.push_back(r|bit);bit=0;}}}
  h.words=buf.size();need(fwrite(&h,sizeof h,1,f)==1&&fwrite(buf.data(),4,h.words,f)==h.words);tick(now());
 }
 ~Recorder(){fclose(f);}
};
inline vector<unsigned char> mask(string data,int cap){
 vector<unsigned char> m((N+7)/8);ifstream f(data+"/hot40.bits",ios::binary);need(bool(f.read((char*)m.data(),m.size())));
 if(cap==50)for(int k=1;k<=5;k++){ifstream d(data+"/delta0"+to_string(k)+".ids",ios::binary);U x;size_t n=0;while(d.read((char*)&x,4)){need(x<N&&!(m[x/8]>>(x%8)&1));m[x/8]|=1<<(x%8);n++;}need(n==14489726);}return m;
}
inline auto params(string data){
 basalt::models::deepseek41::EngramHashParams p;ifstream f(data+"/params",ios::binary|ios::ate);int len=f.tellg();need(len>832);f.seekg(0);
 auto load=[&](auto& v,int n){v.resize(n);need(bool(f.read((char*)v.data(),sizeof(v[0])*n)));};load(p.mult,8);load(p.primes,48);load(p.offsets,48);load(p.token_map,(len-832)/4);return p;
}
