#include "store/ReadStream.hpp"
#include <fstream>
#include <iostream>
#include <unistd.h>
using namespace splash::prefetch;

int main() {
    char path[] = "build/read-test-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 2;
    close(fd);
    std::vector<uint8_t> data(47731);
    for (size_t i=0; i<data.size(); ++i) data[i] = uint8_t(i*7 + i/71);
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<char *>(data.data()), data.size());
    auto file = std::make_shared<splash::model::WeightSource>(path);
    unlink(path);
    for (bool direct : {false,true}) for (size_t readers : {0,2}) {
        ReadStream stream(6, data.size(), {.readers=readers, .piece=4096, .cap=8192,
                                           .keep=1,.directMiss=direct});
        for (uint64_t i=0; i<100; ++i) {
            Record a{i*2,file,65,31111}, b{i*2+1,file,16384,data.size()-16384};
            stream.pause(true);
            stream.guess(a,i,1);
            stream.guess(b,i,2,true);
            stream.pause(false);
            auto check = [&](const Record &r) {
                std::vector<uint8_t> out(r.bytes);
                stream.take(r,out);
                if (!std::equal(out.begin(),out.end(),data.begin()+r.offset))
                    throw std::runtime_error("wrong expert data");
            };
            check(a);
            stream.finishLayer(i);
            check(b);
            check({i*2+1000,file,141,17717});
            stream.retire();
        }
        Record all{1,file,41,28888},cancelled{2,file,101,129};
        auto prior=stream.used.load();
        if (!stream.reserve(all,9) || !stream.reserve(cancelled,9)) return 3;
        stream.fill(0);
        stream.landed();
        for (auto r:{all,cancelled}) {
            std::vector<uint8_t> out(r.bytes);
            stream.take(r,out,nullptr,true);
            if (!std::equal(out.begin(),out.end(),data.begin()+r.offset)) return 4;
        }
        if (stream.used!=prior+all.bytes || stream.used>stream.speculative) return 5;
        if (direct && stream.direct<1771700) throw std::runtime_error("missing direct reads");
        if (!readers && (stream.speculative!=32768 || stream.ready!=all.bytes)) throw std::runtime_error("unexpected prediction");
    }
    for (size_t block:{4096,16384}) {
        ReadStream stream(4,data.size(),{.readers=0,.block=block});
        for (bool guess:{false,true}) for (size_t off:{65,16384,29183,47000}) {
            Record r{1,file,off,data.size()-off};
            auto n=r.slotBytes(block);
            if (guess) {
                if (!stream.reserve(r,1)) return 6;
                stream.fill(0);
                stream.landed();
            }
            std::vector<uint8_t> out(n+2,0x7f);
            stream.take(r,std::span(out).subspan(1,n),nullptr,false,block);
            if (out.front()!=0x7f || out.back()!=0x7f ||
                !std::equal(data.begin()+off,data.end(),out.begin()+1+r.lead(block))) return 7;
        }
        if (!stream.direct || !stream.used) return 8;
    }
    std::cout << "PASS demand, guesses, partial records, EOF, staging retirement, padded slots\n";
}
