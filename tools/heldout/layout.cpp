#include "basalt/models/deepseek41/kernels.hpp"
#include "stream.hpp"
constexpr U marker=1u<<31;
int main(int argc,char** argv){
 need(argc==4);int cap=stoi(argv[1]),scale=stoi(argv[2]),only=stoi(argv[3]);need(getenv("WORK") && getenv("DATA"));string w=getenv("WORK"),d=getenv("DATA");auto bits=mask(d,cap);auto p=params(d);
 auto hot=[&](U x){return bits[x/8]>>(x%8)&1;};
 vector<U> test[2];uint64_t cold[2]={},tokens[2]={};
 for(int j:{0,1}){vector<int> ids(262144),r(ids.size()*24);ifstream f(w+"/test"+to_string(j),ios::binary);need(bool(f.read((char*)ids.data(),ids.size()*4)));
 for(int e:{0,1}){engram_hash(p,e,ids.data(),ids.size(),0,nullptr,r.data());for(U x:r)if(!hot(x))test[j].push_back(x);}auto& v=test[j];cold[j]=v.size();sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());}
 vector<U> freq(N),label(N),first;vector<U> sizes{0},votes{0},domains{0};U last[2]={};double t=now();
 ifstream in(w+"/rows",ios::binary);Frame h;vector<U> buf(256*48),touched;
 need(in.good());
 while(tokens[0]+tokens[1]<U(scale)&&next_frame(in,h,buf)){
  if(only>=0&&only!=int(h.domain))continue;
  tokens[h.domain]+=h.n;
  U best=last[h.domain],score=0; touched.clear();
  for(U i=0;i<h.words;i++){U x=buf[i]&~marker;need(x<N);if(hot(x))continue;U k=label[x];if(!k||domains[k]!=h.domain||sizes[k]>=3584)continue;if(!votes[k]++)touched.push_back(k);if(votes[k]>score){score=votes[k];best=k;}}
  for(U k:touched)votes[k]=0;
  U start=marker;
  for(U i=0;i<h.words;i++){start|=buf[i]&marker;U x=buf[i]&~marker;if(hot(x))continue;if(freq[x]++)continue;
   if(!best||sizes[best]>=3584){best=sizes.size();sizes.push_back(0);votes.push_back(0);domains.push_back(h.domain);last[h.domain]=best;}
   label[x]=best;sizes[best]++;first.push_back(x|start);start=0;
  }
 }
 double learn=now()-t;vector<U> addr(N);U unseen[2]={};for(int j:{0,1})for(U x:test[j])unseen[j]+=!freq[x];
 // Append all unseen cold rows in ascending ID order; no test-dependent placement.
 t=now();U count=0;for(U x=0;x<N;x++)if(!hot(x))addr[x]=count++;need(count==(cap==40?491095220:418646590));
 auto report=[&](string method,double cost){
 for(int j:{0,1}){vector<U> pg;for(U x:test[j])pg.push_back(addr[x]/28);sort(pg.begin(),pg.end());pg.erase(unique(pg.begin(),pg.end()),pg.end());
 for(int gap:{64,128,512}){uint64_t bytes=0,ops=0;for(size_t i=0;i<pg.size();){U start=pg[i++],end=start;while(i<pg.size()&&pg[i]-end<=U(gap/4+1)&&pg[i]-start<256)end=pg[i++];bytes+=4096ull*(end-start+1);ops++;}
 double rate=gap==64?111:gap==128?183:264;cout<<only<<","<<cap<<","<<scale<<","<<tokens[0]<<","<<tokens[1]<<","<<method<<","<<j<<","<<cold[j]<<","<<test[j].size()<<","<<unseen[j]<<","<<pg.size()<<","<<gap<<","<<bytes<<","<<ops<<","<<double(bytes)/4096/pg.size()<<","<<bytes/1048576./rate<<","<<bytes/1048576./(gap==512?295:rate)<<","<<learn<<","<<cost<<","<<first.size()<<endl;}}};
 report("original",now()-t);t=now();U tail=first.size();for(U x=0;x<N;x++)if(!hot(x)&&!freq[x])addr[x]=tail++;need(tail==count);double suffix=now()-t;
 for(string method:{"frequency","heads","community","joint"}){
  t=now();vector<U> order;order.reserve(first.size());
  if(method=="heads"){
   // Greedy page fill: keep first-seen co-head groups intact, spill at most one group per page.
   array<vector<U>,9> pending;U left=28;
   for(size_t i=0;i<first.size();){size_t j=i+1;while(j<first.size()&&j-i<8&&!(first[j]&marker))++j;U len=j-i;
    if(len>left){for(int k=left;k>0;k--)if(!pending[k].empty()){for(int q=0;q<k;q++){order.push_back(pending[k].back());pending[k].pop_back();}left-=k;if(!left)left=28;break;}}
    if(len>left){for(;i<j;i++)pending[len].push_back(first[i]&~marker);continue;}
    for(;i<j;i++)order.push_back(first[i]&~marker);left-=len;if(!left)left=28;
   }for(auto& v:pending)order.insert(order.end(),v.begin(),v.end());
  }else{
   // Counting sort by frequency or by domain/window community; heat buckets subdivide each community.
   auto key=[&](U x)->U{if(method=="frequency")return 262144-min(262144u,freq[x]);U k=label[x];return method=="joint"?(k*20+19- min(19,31-__builtin_clz(freq[x]))):k;};
   vector<U> off(method=="frequency"?262146:sizes.size()*20+1);for(U x:first)++off[key(x&~marker)+1];partial_sum(off.begin(),off.end(),off.begin());order.resize(first.size());for(U a:first){U x=a&~marker;order[off[key(x)]++]=x;}
  }
  need(order.size()==first.size());for(U i=0;i<order.size();++i)addr[order[i]]=i;report(method,now()-t+suffix);
 }
}
