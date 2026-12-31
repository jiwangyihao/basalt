#include "basalt/ngram/cr11.hpp"
#include <future>
#include <string>
using namespace basalt::ngram::cr11;
using Bytes = std::vector<unsigned char>;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #c); std::abort(); } } while (0)

static int bitmap() {
    int fd = memfd_create("test-cr11", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    CHECK(fd >= 0 && ftruncate(fd, mask_size) == 0);
    CHECK(!sealed_mask(fd));
    unsigned char bits = 5;  // logical rows 0 and 2 hot
    CHECK(pwrite(fd, &bits, 1, 0) == 1);
    CHECK(fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) == 0);
    return fd;
}

static U word(const Bytes& v, size_t offset) {
    U x; CHECK(offset+4 <= v.size()); std::memcpy(&x, v.data()+offset, 4); return x;
}

int main(int argc, char** argv) {
    int fd = bitmap();
    Mask mask = sealed_mask(fd); CHECK(mask); close(fd);
    Frame one{0x43523131, 1, 1, 0, 0, 1, 0};
    std::array<U,48> ids{};
    for (U i=0;i<48;++i) ids[i]=i;
    Bytes out;
    auto save=[&](const Bytes& bytes){out.insert(out.end(),bytes.begin(),bytes.end()); return true;};
    Recorder sink(save,mask,2);
    uint64_t watermark=0;
    committed(sink,ids.data(),ids.data()+24,1,42,watermark);
    committed(sink,ids.data(),ids.data()+24,1,42,watermark);
    sink.finish();
    CHECK(sink.delivered==1 && !sink.dropped);
    CHECK(out.size()==28+46*4 && word(out,0)==one.magic && word(out,16)==42 && word(out,24)==46);
    size_t offset=28;
    for (U i=1;i<48;++i) if (i!=2) {
        CHECK(word(out,offset)==(i | (i==1 || i%8==0 ? 1u<<31 : 0u))); offset+=4;
    }
    if (argc==2 && std::string(argv[1])=="--sample") {
        CHECK(fwrite(out.data(),1,out.size(),stdout)==out.size()); return 0;
    }
    out.clear();
    Recorder multi(save,mask,4);
    std::vector<U> all_hot(257*24,2);
    watermark=99;
    committed(multi,all_hot.data(),all_hot.data(),257,99,watermark);
    committed(multi,all_hot.data(),all_hot.data(),257,100,watermark);
    multi.finish();
    CHECK(multi.delivered==3 && out.size()==84 && word(out,56+16)==356 && word(out,56+20)==1 && word(out,20)==256 && word(out,24)==0);
    CHECK(word(out,28+16)==355 && word(out,28+20)==1 && word(out,28+24)==0);
    std::promise<void> entered, release; auto go=release.get_future();
    Recorder full([&](const Bytes&){entered.set_value();go.wait();return false;},mask,1);
    CHECK(full.append(one,ids.data(),ids.data()+24));
    CHECK(entered.get_future().wait_for(std::chrono::seconds(2))==std::future_status::ready);
    CHECK(full.append(one,ids.data(),ids.data()+24)); CHECK(!full.append(one,ids.data(),ids.data()+24));
    release.set_value(); full.finish(); CHECK(full.dropped==3 && !full.delivered);
    Recorder invalid(save,mask,4);
    ids[7]=rows; CHECK(invalid.append(one,ids.data(),ids.data()+24)); invalid.finish();
    CHECK(invalid.dropped==1 && !invalid.delivered); ids[7]=7;
    int pair[2]; CHECK(socketpair(AF_UNIX,SOCK_SEQPACKET,0,pair)==0);
    CHECK(setenv("BASALT_CR11_FD",std::to_string(pair[0]).c_str(),1)==0);
    unsetenv("BASALT_TELEMETRY_MASK_FD"); CHECK(!start());
    fd=bitmap(); CHECK(setenv("BASALT_TELEMETRY_MASK_FD",std::to_string(fd).c_str(),1)==0);
    auto transport=start(); CHECK(transport && transport->append(one,ids.data(),ids.data()+24));
    pollfd poller{pair[1],POLLIN,0}; CHECK(poll(&poller,1,2000)==1);
    unsigned char pkt[512]{}; CHECK(recv(pair[1],pkt,sizeof pkt,0)==8+28+46*4);
    unsigned char ack[9]{}; CHECK(send(pair[1],ack,9,0)==9);  // stale ACK
    std::memcpy(ack,pkt,8); ack[8]=1; CHECK(send(pair[1],ack,9,0)==9);
    transport->finish(); CHECK(transport->delivered==1 && !transport->dropped);
    transport.reset(); close(pair[1]);
    CHECK(socketpair(AF_UNIX,SOCK_SEQPACKET,0,pair)==0); close(pair[1]);
    Channel channel(pair[0]); CHECK(!channel.post(out));
    std::puts("CR11 PASS mask, grouping, split, bounded queue, send failure, invalid row, inherited FD, stale ACK, peer close");
}
