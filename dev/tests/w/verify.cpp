#include "hy4/Activation.hpp"
#include "hy4/Runtime.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <numeric>
#include <iostream>

namespace w=splash::hy4;
using namespace splash;

int main(int argc,char **argv) try {
    uint32_t prompts=argc>1?std::stoul(argv[1]):16;
    uint32_t count=argc>2?std::stoul(argv[2]):64;
    bool streamed=argc>3 && std::string_view(argv[3])=="probe";
    if (!prompts || prompts>1024 || !count || count>1024) throw std::invalid_argument("verification length");
    const char *root=std::getenv("HY4_TEST_ROOT");
    if (!root) root="build/candidates/f4s";
    auto m=format::Manifest::load(root);
    metal::MetalBackend gpu;
    auto &d=m.descriptor;
    std::vector<metal::ExpertProgram> programs;
    for (auto &[i,l]:m.experts) programs.push_back({i,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs);
    model::SsdReaders readers(16);
    auto tile=w::tileCapacity(metal::WeightPolicy::select(gpu.capabilities(),false));
    w::Products products(gpu,m,tile);
    w::Weights weights(gpu,m,products,tile,65536);
    auto plan=prefetch::StorePlan::make(m,22ull<<30,gpu.capabilities().maxBufferLengthBytes,32);
    prefetch::ExpertStore store(gpu,readers,m,plan);
    while (store.state().growUnitBytes && store.grow(metal::admittedWithin)) {}
    w::Target target(gpu,weights,products,store,streamed?"build/probe":root,tile,streamed);
    if (streamed) target.readMissing([](uint32_t layer,std::span<const uint32_t> ids,std::span<uint16_t> out) {
        std::printf("ENG_ROWS %u",layer);
        for (auto i:ids) std::printf(" %u",i);
        std::puts(""); std::fflush(stdout);
        if (std::fread(out.data(),1,out.size_bytes(),stdin)!=out.size_bytes()) throw std::runtime_error("row pipe");
    });
    auto layout=w::pagesFor(m);
    auto extent=layout.minimumExtentPages();
    auto n=((count+64)/kv::kPageTokens+extent-1)/extent*extent;
    kv::PageStorage kv(gpu,metal::admittedWithin,layout,n,extent);
    for (uint32_t j=0;j<n/extent;++j) if (!kv.allocateExtent(j)) return 2;
    std::vector<uint32_t> pages(n);
    std::iota(pages.begin(),pages.end(),0);
    auto f=std::fopen("build/greedy.routes","wb");
    ::hy4::RouteRecorder trace{f};
    if (!f || !trace.header(1,d.layers-1,d.experts)) return 3;
    w::Runtime serial(gpu,weights,target,store,kv,{1,d.eos,&trace});
    w::Runtime drafted(gpu,weights,target,store,kv,{1,d.eos,nullptr,true,true});
    std::vector<uint32_t> serialTokens,draftTokens;
    uint32_t proposed=0,accepted=0,agree=0;
    for (uint32_t i=0;i<prompts;++i) {
        std::vector<uint32_t> prompt;
        for (uint32_t j=0;j<8;++j) prompt.push_back(1000+(i*101+j*31)%50000);
        auto run=[&](w::Runtime &runtime) {
            ModelRequest r{.id=i+1,.prompt=prompt,.images={},.imagePixels={},.maxNewTokens=count,
                           .flags=RequestIgnoreEndOfSequence};
            if (!runtime.begin(r).granted()) throw std::runtime_error("no lane");
            std::vector<uint32_t> tokens;
            for (uint32_t step=0;tokens.size()<count;++step) {
                if (step>count) throw std::runtime_error("missing output");
                BatchPlan plan;
                plan.kind=step?WorkKind::Decode:WorkKind::Prefill;
                ModelBatchItem item;
                item.requestId=r.id;
                item.logicalPosition=step?prompt.size()+tokens.size():0;
                item.pageTable=pages;
                if (!step) {item.inputTokens=prompt;item.tokenCount=prompt.size();}
                plan.items.push_back({r.id,item.tokenCount,0});
                auto result=runtime.submit(plan,{&item,1},{})->wait().at(0);
                if (!result.failure.empty()) throw std::runtime_error(result.failure);
                proposed+=result.draftedTokens;
                accepted+=result.acceptedDraftTokens;
                tokens.insert(tokens.end(),result.outputTokens.begin(),result.outputTokens.end());
            }
            if (tokens.size()!=count) throw std::runtime_error("wrong token count");
            runtime.end(r.id);
            return tokens;
        };
        auto a=run(serial),b=run(drafted);
        serialTokens.insert(serialTokens.end(),a.begin(),a.end());
        draftTokens.insert(draftTokens.end(),b.begin(),b.end());
        auto first=std::mismatch(a.begin(),a.end(),b.begin()).first-a.begin();
        if (first<count) std::printf("MEASURED first differing position %td\n",first);
        uint32_t same=0;
        for (size_t j=0;j<a.size();++j) same+=a[j]==b[j];
        agree+=same;
        uint8_t hash[32];
        CC_SHA256(a.data(),a.size()*4,hash);
        std::printf("MEASURED prompt %u same %u total %u accepted %u proposed %u SHA256 ",i,same,count,accepted,proposed);
        for (auto byte:hash) std::printf("%02x",byte);
        std::puts("");std::fflush(stdout);
    }
    if (std::fclose(f)) return 4;
    std::printf("MEASURED serial draft agree %u total %u\n",agree,prompts*count);
    auto digest=[](const char *name,const std::vector<uint32_t> &ids) {
        uint8_t hash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(ids.data(),CC_LONG(ids.size()*sizeof(uint32_t)),hash);
        char text[2*CC_SHA256_DIGEST_LENGTH+1];
        for (size_t j=0;j<sizeof(hash);++j) std::snprintf(text+2*j,3,"%02x",hash[j]);
        std::printf("MEASURED %s continuation SHA256 %s\n",name,text);
        return std::string(text);
    };
    const auto serialHash=digest("serial",serialTokens);
    const auto draftHash=digest("draft",draftTokens);
    if (agree!=prompts*count || serialHash!=draftHash) return 5;
    // Strict comparison of both free runs with the independently captured
    // P1i transitions. This digest never enters the model or the server.
    if (const char *reference=std::getenv("HY4_GREEDY_SHA256"); reference && serialHash!=reference) {
        std::fprintf(stderr,"greedy digest differs from P1i\n");
        return 6;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<"\n"; return 1;
}
