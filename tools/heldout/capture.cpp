#include "basalt/models/deepseek41/kernels.hpp"
#include "stream.hpp"
int main(){
 need(getenv("WORK") && getenv("DATA"));string w=getenv("WORK"),d=getenv("DATA");auto p=params(d);auto bits=mask(d,40);
 string path=w+"/rows";need(!filesystem::exists(path));Recorder rec(path);ifstream f(w+"/train",ios::binary);
 vector<double> us;double elapsed=0,cpu=0;U domain,n,s=0;uint64_t tokens=0;
 while(f.read((char*)&domain,4)){need(bool(f.read((char*)&n,4))&&domain<2&&n>0);vector<int> ids(n),a(n*24),b(n*24),flat(256*48);need(bool(f.read((char*)ids.data(),n*4)));
  engram_hash(p,0,ids.data(),n,0,nullptr,a.data());engram_hash(p,1,ids.data(),n,0,nullptr,b.data());
  for(U i=0;i<n;i+=256){U z=min(256u,n-i);for(U j=0;j<z;j++){memcpy(&flat[j*48],&a[(i+j)*24],96);memcpy(&flat[j*48+24],&b[(i+j)*24],96);}
   double t=now();auto c=clock();rec.append({0x43523131,s,s/16,domain,i,z,0},flat.data(),[&](U r){return bits[r/8]>>(r%8)&1;});cpu+=double(clock()-c)/CLOCKS_PER_SEC;double dt=now()-t;elapsed+=dt;us.push_back(dt*1e6);tokens+=z;
  }s++;
 }
 double t=now();rec.tick(t+301);double sync=now()-t;sort(us.begin(),us.end());
 cout<<"sessions,tokens,frames,bytes,append_cpu_s,append_wall_s,p50_us,p95_us,p99_us,max_us,sync_s\n"<<s<<","<<tokens<<","<<us.size()<<","<<filesystem::file_size(path)<<","<<cpu<<","<<elapsed<<","<<us[us.size()/2]<<","<<us[us.size()*95/100]<<","<<us[us.size()*99/100]<<","<<us.back()<<","<<sync<<endl;
}
