// Restore the *same* page images for each binary. Prefix pages are read-only
// during an experiment. Every query starts on fresh, zeroed pages. No sampling.
#include "hy4/Activation.hpp"
#include "hy4/Target.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unistd.h>
using namespace splash;
namespace w=splash::hy4;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Hash=std::array<uint8_t,32>;
constexpr unsigned chunk=SPLASH_PREFILL_TOKEN_BUDGET;
static_assert(chunk%kv::kPageTokens==0 && chunk%16==0);

static void check(bool ok,const char *why) {
    if (!ok) throw std::runtime_error(why);
}
struct Digest {
    CC_SHA256_CTX c{};
    Digest() { CC_SHA256_Init(&c); }
    void add(const void *data,size_t n) {
        check(n<=UINT32_MAX,"digest span overflow");
        CC_SHA256_Update(&c,data,n);
    }
    Hash finish() { Hash h; CC_SHA256_Final(h.data(),&c); return h; }
};
static void hex(const Hash &h) {
    for (auto b:h) std::printf("%02x",b);
    std::puts(""); std::fflush(stdout);
}
struct Images {
    kv::PageStorage &kv;
    fs::path state;
    template<typename F>
    void visit(unsigned start,unsigned rows,F f) {
        for (unsigned p=start/kv::kPageTokens;p<(start+rows+kv::kPageTokens-1)/kv::kPageTokens;++p)
            for (auto span:kv.spans(p)) f(span.data(),span.size());
    }
    Hash image(unsigned start,bool save) {
        auto name=state/std::to_string(start+chunk);
        auto file=save?fs::path(name.string()+".part."+std::to_string(getpid())):name;
        std::fstream io(file,std::ios::binary|(save?std::ios::out:std::ios::in));
        check(io.is_open(),"missing KV image or cannot create it");
        Digest d;
        auto key=name.string();
        d.add(key.data(),key.size());
        visit(start,chunk,[&](std::byte *p,size_t n) {
            if (save) io.write(reinterpret_cast<char *>(p),n);
            else io.read(reinterpret_cast<char *>(p),n);
            d.add(p,n);
        });
        auto h=d.finish();
        if (save) {
            io.write(reinterpret_cast<char *>(h.data()),h.size());
            io.close();
            check(io.good(),"short KV write");
            fs::create_hard_link(file,name); // publish only complete files, never replace
            fs::remove(file);
        } else {
            Hash saved{};
            io.read(reinterpret_cast<char *>(saved.data()),saved.size());
            check(io.good() && h==saved && io.peek()==EOF,"invalid KV image");
        }
        return h;
    }
    Hash prefix(unsigned n) {
        Digest d;
        visit(0,n,[&](std::byte *p,size_t s){d.add(p,s);});
        return d.finish();
    }
};

int main(int argc,char **argv) try {
    check(argc>=5 && argc<=7,"expected root state mode history [selection] [trials]");
    fs::path root=argv[1],state=argv[2];
    std::string mode=argv[3],selection=argc>=6?argv[5]:"all";
    const unsigned history=std::stoul(argv[4]),trials=argc>=7?std::stoul(argv[6]):1;
    const bool prep=mode=="prepare",profile=mode=="profile",autoStore=mode=="auto";
    check(prep || profile || autoStore || mode=="resident","invalid mode");
    check(history<=131072 && history%chunk==0 && trials && trials<=100,"invalid length");
    auto m=format::Manifest::load(root);
    auto &d=m.descriptor;
    metal::MetalBackend gpu;
    auto policy=metal::WeightPolicy::select(gpu.capabilities(),false);
    auto tile=w::tileCapacity(policy);
    std::vector<metal::ExpertProgram> programs;
    for (auto &[layer,l]:m.experts) programs.push_back({layer,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs);
    model::SsdReaders readers(16);
    w::Products products(gpu,m,tile);
    w::Weights weights(gpu,m,products,tile,131072+chunk);
    constexpr uint64_t limit=35ull<<30;
    auto plan=prefetch::StorePlan::make(m,limit,gpu.capabilities().maxBufferLengthBytes,128);
    prefetch::ExpertStore store(gpu,readers,m,plan);
    w::Target target(gpu,weights,products,store,root,tile);
    auto layout=w::pagesFor(m);
    auto extent=layout.minimumExtentPages();
    auto n=((history+chunk)/kv::kPageTokens+extent-1)/extent*extent;
    kv::PageStorage kv(gpu,metal::admittedWithin,layout,n,extent);
    for (uint32_t j=0;j<n/extent;++j) check(bool(kv.allocateExtent(j)),"KV allocation");
    std::vector<uint32_t> pages(n);
    std::iota(pages.begin(),pages.end(),0);
    auto buf=[&](size_t size){return gpu.allocateBuffer(size,metal::BufferStorage::Shared,"history pass");};
    auto pt=buf(n*sizeof(SplashKvPage)),it=buf(pt.sizeBytes());
    kv.writeEntries(pages,0,pt);
    kv.writeIndexEntries(pages,0,it);
    auto pending=buf(weights.layout.indexPendingBytes()),next=buf(16*pending.sizeBytes());
    auto hidden=buf(16*d.hidden*w::activationBytes()),logits=buf(16*d.vocabulary*4);
    std::memset(pending.contents(),0,pending.sizeBytes());
    auto allocated=[&]{auto s=gpu.memoryStats();return std::max(s.allocatedBytes,s.deviceCurrentAllocatedBytes);};
    while (auto unit=store.state().growUnitBytes) {
        if (allocated()+unit>limit || !store.grow(metal::admittedWithin)) break;
    }
    check(allocated()<=limit,"exceeded Metal limit");
    std::cout<<"MEASURED fixture "<<m.name<<" manifest "<<state.filename().string()<<" mode "<<mode
        <<" history "<<history<<" chunk "<<chunk<<" tile "<<tile<<" store "<<store.state().currentBytes
        <<" allocated "<<allocated()<<" cap "<<limit<<" page "<<layout.bytesPerModelPage()<<std::endl;
    std::vector<uint32_t> tokens(history+chunk);
    for (size_t j=0;j<tokens.size();++j) tokens[j]=1+j%16;
    Images images{kv,state};
    unsigned restored=0;
    while (restored<history && fs::exists(state/std::to_string(restored+chunk))) {
        images.image(restored,false);
        restored+=chunk;
    }
    check(prep || restored==history,"prepare this history first");
    if (autoStore) store.prime("install/prime.txt");
    using Instrument=metal::BackendInstrumentation;
    auto run=[&](unsigned start,unsigned rows,int trial,bool isolate) {
        bool decode=rows<=16;
        kv.clearPages(std::span(pages).subspan(start/kv::kPageTokens,(rows+kv::kPageTokens-1)/kv::kPageTokens));
        std::memset(next.contents(),0,next.sizeBytes());
        w::Sequence seq{std::span(tokens).first(start+rows),start,0,rows,pt,it,pending,next};
        auto before=store.counters();
        if (isolate) Instrument::setDispatchProfiling(gpu,true);
        auto t0=Clock::now();
        metal::CommandGraph graph;
        target.forward(graph,{{&seq,1},rows,decode,!start,false},kv,hidden,logits,decode);
        auto t1=Clock::now();
        auto ticket=gpu.submitCommandAsync(graph.command());
        auto t2=Clock::now();
        auto timing=ticket.wait();
        store.commit(prep?rows:0);
        auto t3=Clock::now();
        auto c=store.counters();
        if (isolate) {
            auto prof=Instrument::takeDispatchProfile(gpu);
            Instrument::setDispatchProfiling(gpu,false);
            check(!prof.empty(),"empty dispatch profile");
            std::map<std::string,std::pair<double,unsigned>> groups;
            for (auto &r:prof) {
                auto key=r.pipelineName;
                if (key.starts_with("experts/")) key="experts/"+key.substr(key.rfind('/')+1);
                groups[key].first+=r.gpuSeconds*1000;
                ++groups[key].second;
            }
            for (auto &[key,entry]:groups)
                std::printf("MEASURED isolated %u %u %s %u %.6f\n",start,rows,key.c_str(),entry.second,entry.first);
        }
        auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
        auto *values=static_cast<const float *>(logits.contents());
        size_t count=size_t(decode?rows:1)*d.vocabulary;
        for (size_t j=0;j<count;++j) check(std::isfinite(values[j]),"invalid logit");
        Digest digest;
        digest.add(values,count*sizeof(float));
        digest.add(hidden.contents(),(decode?rows:1)*d.hidden*w::activationBytes());
        digest.add(next.contents(),next.sizeBytes());
        images.visit(start,rows,[&](std::byte *p,size_t s){digest.add(p,s);});
        auto hash=digest.finish();
        std::printf("MEASURED history %u rows %u trial %d graphs %zu graph_ms %.4f submit_ms %.4f gpu_ms %.4f wall_ms %.4f demand %llu hits %llu reads %llu macs %llu busy_ms %.6f SHA256 ",
            start,rows,trial,graph.command().dispatches.size(),ms(t0,t1),ms(t1,t2),timing.gpuSeconds*1000,ms(t0,t3),
            c.demand-before.demand,c.hit-before.hit,c.read-before.read,c.routedMacs-before.routedMacs,timing.busySeconds*1000);
        hex(hash);
        return std::pair(hash,c.read==before.read);
    };
    if (prep) {
        for (;restored<history;restored+=chunk) {
            run(restored,chunk,0,false);
            auto h=images.image(restored,true);
            std::printf("MEASURED prepared %u SHA256 ",restored+chunk); hex(h);
        }
        return 0;
    }
    auto original=images.prefix(history);
    std::printf("MEASURED prefix %u SHA256 ",history);hex(original);
    unsigned done=0;
    for (unsigned rows:{1u,2u,4u,8u,16u,512u,chunk}) {
        if (selection!="all" && selection!=(rows<=16?"decode":"prefill") && selection!=std::to_string(rows)) continue;
        Hash reference{};
        bool ready=autoStore;
        for (int j=-1;!ready && j>=-5;--j) {
            auto [hash,resident]=run(history,rows,j,false);
            if (j==-1) reference=hash;
            check(hash==reference,"unstable warm pass");
            ready=resident;
        }
        check(ready,"working set did not stay resident");
        if (profile && rows==1) {
            for (int j=0;j<3;++j) {
                auto [hash,resident]=run(history,rows,-10-j,false);
                check(hash==reference && resident,"profiling control did not stay resident");
            }
        }
        for (unsigned j=0;j<trials;++j) {
            auto [hash,resident]=run(history,rows,j,profile);
            if (autoStore && !j) reference=hash;
            check(hash==reference,"unstable timed pass");
            check(autoStore || resident,"resident pass missed");
        }
        ++done;
    }
    check(done && images.prefix(history)==original,"empty selection or changed prefix");
    std::cout<<"MEASURED complete "<<done<<std::endl;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<std::endl;return 1;
}
