#include <bit>
#include "hy4/Activation.hpp"
// Capture a reference from a known build with --capture, then pass that
// file to the candidate. Compare each width with the same width. The
// serial comparison is diagnostic because products can round differently.
#include <algorithm>
#include <fstream>
#include "hy4/Target.hpp"
#include "metal/BackendInstrumentation.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
using namespace splash;
namespace w=splash::hy4;
using Clock=std::chrono::steady_clock;

int main(int argc,char **argv) try {
    if (argc!=4) throw std::invalid_argument("usage: words-test ROOT words|wide --capture|REFERENCE");
    std::string mode=argv[2];
    if (mode!="words" && mode!="wide") return 2;
    const bool wide=mode=="wide";
    const bool capture=std::string_view(argv[3])=="--capture";
    std::ifstream reference;
    if (!capture) {
        reference.open(argv[3]);
        if (!reference) throw std::runtime_error("missing baseline");
    }
    uint32_t largest=1024;
    auto m=format::Manifest::load(argv[1]);
    if (m.name!=w::Descriptor::weight) throw std::runtime_error("expected Hy4");
    auto &d=m.descriptor;
    std::fprintf(stderr,"MEASURED model theta %.9g %.9g scale %.9g clamp %.9g norm %.9g hyper %.9g %.9g pad %u\n",
        d.sparseTheta,d.windowTheta,d.expertScale,d.clamp,d.normEps,d.hyperEps,d.hyperMagnitude,d.pad);
    metal::MetalBackend gpu;
    auto policy=metal::WeightPolicy::select(gpu.capabilities());
    auto tile=w::tileCapacity(policy);
    std::vector<metal::ExpertProgram> programs;
    for (auto &[layer,l]:m.experts) programs.push_back({layer,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs);
    model::SsdReaders readers(16);
    w::Products products(gpu,m,tile);
    w::Weights weights(gpu,m,products,tile,65536);
    auto plan=prefetch::StorePlan::make(m,25ull<<30,gpu.capabilities().maxBufferLengthBytes);
    prefetch::ExpertStore store(gpu,readers,m,plan);
    while (store.state().growUnitBytes && store.grow(metal::admittedWithin)) {}
    w::Target target(gpu,weights,products,store,argv[1],tile);
    auto layout=w::pagesFor(m);
    auto extent=layout.minimumExtentPages();
    auto n=((largest+kv::kPageTokens-1)/kv::kPageTokens+extent-1)/extent*extent;
    kv::PageStorage kv(gpu,metal::admittedWithin,layout,n,extent);
    for (uint32_t j=0;j<n/extent;++j) if (!kv.allocateExtent(j)) return 2;
    std::vector<uint32_t> pages(n);
    std::iota(pages.begin(),pages.end(),0);
    auto buf=[&](size_t size){return gpu.allocateBuffer(size,metal::BufferStorage::Shared,"pass");};
    auto pt=buf(n*sizeof(SplashKvPage)),it=buf(pt.sizeBytes());
    kv.writeEntries(pages,0,pt);
    kv.writeIndexEntries(pages,0,it);
    auto pending=buf(weights.layout.indexPendingBytes()*8),next=buf(pending.sizeBytes());
    auto hidden=buf(512*d.hidden*w::activationBytes()),logits=buf(512*d.vocabulary*4);

    using Vec=std::vector<uint32_t>;
    const uint32_t v=d.vocabulary;
    uint64_t checked=0,different=0,vsSerial=0,serialWords=0,changed=0;
    for (uint32_t code:Vec{1000,0,7,73,16,24,64,256,512}) {
        if (wide && code!=1000) continue;
        uint32_t h=code%1000, length=wide?512:8;
        Vec tokens(h+length);
        for (uint32_t j=0;j<tokens.size();++j) tokens[j]=1+(j*761+h*137)%119997;
        auto step=[&](uint32_t pos,uint32_t rows,bool all) {
            w::Sequence seq{{tokens.data(),pos+rows},pos,0,rows,pt,it,pending,next};
            metal::CommandGraph graph;
            target.forward(graph,{{&seq,1},rows,all && rows<=8,pos==0,false},kv,hidden,logits,all);
            (void)gpu.submitCommandAsync(graph.command()).wait();
            store.commit(rows);
            std::swap(pending,next);
        };
        Vec gold(v*length);
        for (uint32_t width:{0,1,2,3,4,5,6,7,8,16,32,64,128,256,512}) {
            if ((code==1000 && width==1) || (width>0 && (wide!=(width>8)))) continue;
            std::memset(pending.contents(),0,pending.sizeBytes());
            if (h) step(0,h,false);
            uint32_t r=width<=1?length:width;
            Vec result(v*r);
            for (uint32_t j=0;j<r;) {
                uint32_t block=std::max(1u,width);
                step(h+j,block,true);
                std::memcpy(result.data()+v*j,logits.contents(),4*v*block);
                j+=block;
            }
            uint64_t ds=0;
            auto n=result.size();
            if (!width) gold=result;
            else {
                serialWords+=n;
                for (size_t i=0;i<n;++i) ds+=gold[i]!=result[i];
                vsSerial+=ds;
                auto top=[&](const Vec &a,size_t i){
                    auto first=a.begin()+v*i;
                    return std::max_element(first,first+v,[](uint32_t a,uint32_t b){
                        return std::bit_cast<float>(a)<std::bit_cast<float>(b);
                    })-first;
                };
                for (size_t j=0;j<r;++j) changed+=top(gold,j)!=top(result,j);
            }
            if (width) checked+=n;
            uint8_t hash[32];
            CC_SHA256(result.data(),n*4,hash);
            char hex[65];
            for (unsigned i=0;i<32;++i) std::snprintf(hex+2*i,3,"%02x",hash[i]);
            if (capture) {
                std::cout<<h<<" "<<width<<" "<<n<<" "<<hex<<"\n";
            } else {
                size_t eh,ew,en;
                std::string expected;
                if (!(reference>>eh>>ew>>en>>expected) || h!=eh || width!=ew || n!=en)
                    throw std::runtime_error("baseline fixture mismatch");
                different+=expected!=hex;
            }
            std::fprintf(stderr,"MEASURED h %u width %u words %zu serial_diff %llu sha256 %s\n",h,width,n,ds,hex);
            std::fflush(stdout);
        }
    }
    std::string extra;
    if (!capture && (reference>>extra)) return 3;
    std::fprintf(stderr,"MEASURED %s words %llu changed_hashes %llu serialWords %llu serialDiff %llu changedTop %llu\n",
        mode.c_str(),checked,different,serialWords,vsSerial,changed);
    if (different || !std::cout) return 4;
} catch(const std::exception &e) {std::cerr<<e.what()<<"\n";return 1;}
