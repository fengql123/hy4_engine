#include "hy4/Activation.hpp"
// Whole-target pass with empty KV, one sequence and the actual route union.
// Report cold passes as well as repeats, never subtract critical-path reads.
#include "hy4/Target.hpp"
#include "metal/BackendInstrumentation.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <algorithm>
#include <fstream>
#include <cmath>
#include <iostream>
#include <numeric>
using namespace splash;
namespace w=splash::hy4;
using Clock=std::chrono::steady_clock;

int main(int argc,char **argv) try {
    uint32_t repeat=argc>1?std::stoul(argv[1]):3;
    bool probe=argc>2 && std::string_view(argv[2])=="probe";
    uint32_t largest=argc>3?std::stoul(argv[3]):512;
    const char *path=std::getenv("HY4_TEST_ROOT");
    std::filesystem::path root=path?path:"build/candidates/f4s";
    auto m=format::Manifest::load(root);
    auto &d=m.descriptor;
    std::printf("MEASURED model theta %.9g %.9g scale %.9g clamp %.9g norm %.9g hyper %.9g %.9g pad %u\n",
        d.sparseTheta,d.windowTheta,d.expertScale,d.clamp,d.normEps,d.hyperEps,d.hyperMagnitude,d.pad);
    metal::MetalBackend gpu;
    auto policy=metal::WeightPolicy::select(gpu.capabilities(),false);
    auto tile=w::tileCapacity(policy);
    std::vector<metal::ExpertProgram> programs;
    for (auto &[layer,l]:m.experts) programs.push_back({layer,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs);
    model::SsdReaders readers(16);
    w::Products products(gpu,m,tile);
    w::Weights weights(gpu,m,products,tile,65536);
    auto plan=prefetch::StorePlan::make(m,26ull<<30,gpu.capabilities().maxBufferLengthBytes,32);
    prefetch::ExpertStore store(gpu,readers,m,plan);
    while (store.state().growUnitBytes && store.grow(metal::admittedWithin)) {}
    std::cout<<"MEASURED cache name "<<m.name<<" bytes "<<m.bytes<<" sizes "<<plan.sizes.size()
             <<" floor "<<plan.floorBytes<<" cap "<<plan.capBytes<<std::endl;
    w::Target target(gpu,weights,products,store,probe?"build/wide":root,tile,probe);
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
    auto pending=buf(weights.layout.indexPendingBytes()),next=buf(pending.sizeBytes());
    auto hidden=buf(d.hidden*w::activationBytes()),logits=buf(d.vocabulary*4);
    const auto reference=std::getenv("HY4_PASS_REFERENCE");
    const bool meter=reference || std::getenv("HY4_METER_IDS");
    std::ifstream stream;
    if (reference) {
        stream.open(reference,std::ios::binary);
        if (!stream) throw std::runtime_error("missing P1i pass capture");
    }
    std::printf("MEASURED fixture %s reference %u\n",meter?"P1-meter":"strided",unsigned(reference!=nullptr));
    uint32_t i=0;
    std::cout<<"MEASURED pass tile "<<tile<<" store "<<store.state().currentBytes<<" probe "<<probe<<std::endl;
    std::vector<uint32_t> widths{1,2,4,6,8,16,64,256,512,1024,2048};
    if (std::getenv("HY4_TAIL_CHECK")) widths={129,192,257,320,417,511,513,768};
    for (uint32_t rows:widths) {
        if (rows>largest) break;
        if (std::getenv("HY4_TILE_HASH") && rows!=largest) {++i; continue;}
        std::vector<uint32_t> tokens;
        for (uint32_t j=0;j<rows;++j) tokens.push_back(meter?1+j%997:1000+(i*101+j*31)%50000);
        ++i;
        std::vector<float> original;
        if (reference) {
            uint32_t header[2]{};
            stream.read(reinterpret_cast<char *>(header),sizeof(header));
            if (!stream || header[0]!=rows || header[1]!=d.vocabulary)
                throw std::runtime_error("unexpected P1i pass width");
            original.resize(d.vocabulary);
            stream.read(reinterpret_cast<char *>(original.data()),4*d.vocabulary);
            if (!stream) throw std::runtime_error("incomplete P1i scores");
        }
        w::Sequence seq{tokens,0,0,rows,pt,it,pending,next};
        std::array<uint8_t,32> baseline{};
        for (uint32_t rep=0;rep<=repeat;++rep) {
            auto before=store.counters();
            auto t0=Clock::now();
            metal::CommandGraph graph;
            target.forward(graph,{{&seq,1},rows,false,true,!rep},kv,hidden,logits,false);
            auto t1=Clock::now();
            auto ticket=gpu.submitCommandAsync(graph.command());
            auto t2=Clock::now();
            auto timing=ticket.wait();
            store.commit(0);
            auto t3=Clock::now();
            auto c=store.counters();
            auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
            auto *values=static_cast<const float *>(logits.contents());
            for (uint32_t j=0;j<d.vocabulary;++j)
                if (!std::isfinite(values[j])) throw std::runtime_error("invalid logits");
            std::array<uint8_t,32> hash{};
            CC_SHA256(values,logits.sizeBytes(),hash.data());
            if (!rep) baseline=hash;
            if (reference && rep==repeat) {
                uint32_t changed=0;
                double maxAbs=0,rms=0;
                for (uint32_t j=0;j<d.vocabulary;++j) {
                    const auto dx=double(values[j])-original[j];
                    if (!std::isfinite(dx)) throw std::runtime_error("invalid reference logits");
                    maxAbs=std::max(maxAbs,std::abs(dx)); rms+=dx*dx;
                    changed+=std::memcmp(values+j,original.data()+j,4)!=0;
                }
                auto u=std::max_element(values,values+d.vocabulary)-values;
                auto v=std::max_element(original.begin(),original.end())-original.begin();
                std::printf("MEASURED matched pass %u top1 %u different %u max_abs %.9g rms %.9g\n",
                            rows,unsigned(u==v),changed,maxAbs,std::sqrt(rms/d.vocabulary));
            }
            std::printf("MEASURED pass rows %u trial %u dispatches %zu graph_ms %.4f submit_ms %.4f gpu_ms %.4f wall_ms %.4f demand %llu hits %llu reads %llu retries %llu busy_ms %.6f SHA256 ",
                rows,rep,graph.command().dispatches.size(),ms(t0,t1),ms(t1,t2),timing.gpuSeconds*1000,ms(t0,t3),
                c.demand-before.demand,c.hit-before.hit,c.read-before.read,c.retries-before.retries,timing.busySeconds*1000);
            for (auto b:hash) std::printf("%02x",b);
            std::puts(""); std::fflush(stdout);
            if (hash!=baseline) throw std::runtime_error("nondeterministic logits");
        }
#ifdef SPLASH_BACKEND_INSTRUMENTATION
        if (std::getenv("HY4_DISPATCH_PROFILE")) {
            auto before=store.counters();
            using Instrument=metal::BackendInstrumentation;
            Instrument::setDispatchProfiling(gpu,true);
            metal::CommandGraph g;
            target.forward(g,{{&seq,1},rows,false,true,false},kv,hidden,logits,false);
            (void)gpu.submitCommandAsync(g.command()).wait();
            store.commit(0);
            auto prof=Instrument::takeDispatchProfile(gpu);
            Instrument::setDispatchProfiling(gpu,false);
            auto after=store.counters();
            std::printf("MEASURED work %u bytes %llu macs %llu\n",rows,after.demand-before.demand,
                        after.routedMacs-before.routedMacs);
            // A last-logit forward ends with a single LM head product.
            if (prof.empty() || !prof.back().pipelineName.starts_with("trunk/t_gemvc_1"))
                throw std::runtime_error("unclassified head dispatch");
            prof.back().pipelineName="head";
            std::map<std::string,std::pair<double,unsigned>> groups;
            for (auto &r:prof) {
                auto key=r.pipelineName;
                if (key.starts_with("experts/")) key="experts/"+key.substr(key.rfind('/')+1);
                groups[key].first+=r.gpuSeconds*1000;
                ++groups[key].second;
            }
            for (auto &[key,entry]:groups)
                std::printf("MEASURED isolated %u %s %u %.6f\n",rows,key.c_str(),entry.second,entry.first);
            std::fflush(stdout);
        }
#endif
    }
    if (reference && stream.peek()!=EOF) throw std::runtime_error("unused pass capture");
} catch(const std::exception &e) {
    std::cerr<<e.what()<<"\n";return 1;
}
