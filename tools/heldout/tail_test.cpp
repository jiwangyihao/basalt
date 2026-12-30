#include "basalt/models/deepseek41/kernels.hpp"
#include "stream.hpp"
int main(){
 Frame h{0x43523131,7,0,1,0,1,2};U a[]={0x80000001,42};
 string frame(reinterpret_cast<char*>(&h),sizeof h);frame.append(reinterpret_cast<char*>(a),sizeof a);
 vector<U> v(48);
 for(size_t n=0;n<=frame.size();n++){
  istringstream in(frame+frame.substr(0,n));Frame got{};
  need(next_frame(in,got,v)&&got.session==7&&v[1]==42);
  need(next_frame(in,got,v)==(n==frame.size()));
 }
}
