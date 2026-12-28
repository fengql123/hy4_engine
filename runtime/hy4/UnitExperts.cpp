#include "hy4/UnitExperts.hpp"
#include <algorithm>
#include <cstdio>
#include <mutex>

namespace splash::hy4 {
namespace {
constexpr double kStart=.15e-3;   // what they need to start
constexpr double kFull=.95;       // their time for each second of the GPU's own products, after which it still has the outputs to put together
}

struct UnitExperts::State {
    struct Job {std::vector<cpu::MatrixUnits::Piece> pieces; std::vector<uint32_t> picks; const float *latents=nullptr; _Float16 *out=nullptr; Point done;};
    State(metal::MetalBackend &backend,std::shared_ptr<cpu::MatrixUnits> units) : ready(backend.newSharedEvent()),done(backend.newSharedEvent()),units(std::move(units)) {}
    metal::SharedEvent ready,done;
    uint64_t last=0;
    std::mutex mutex;
    Job job;          // of the layer whose latents come next, or under way
    const std::shared_ptr<cpu::MatrixUnits> units;
    void start() {
        const std::lock_guard guard(mutex);
        const Point then=job.done;
        try {units->start(job.pieces,job.latents,job.out,[then] {then.event.signal(then.value);});}
        catch (const std::exception &e) {
            std::fprintf(stderr,"The processor's matrix units: %s\n",e.what());
            std::abort();   // the outputs are missing, and nothing else would compute them
        }
    }
};

UnitExperts::UnitExperts(metal::MetalBackend &backend,const format::Manifest &m,std::shared_ptr<cpu::MatrixUnits> units)
    :state_(std::make_shared<State>(backend,std::move(units))) {
    for (const auto &[layer,l]:m.experts) for (const auto &d:l.desc)
        kinds_[layer].push_back(d[1] ? Kind{d[1],l.cases.at(l.items.at(d[3])[0])[1]} : Kind{});
}
UnitExperts::~UnitExperts()=default;

bool UnitExperts::wake() {return state_->units->wake();}

UnitExperts::Points UnitExperts::points() {
    ++state_->last;
    return {{state_->ready,state_->last},{state_->done,state_->last}};
}

void UnitExperts::plan(const Points &at,const prefetch::ExpertStore &store,uint32_t layer,std::span<const uint32_t> counts,std::span<const uint32_t> first,
                       std::span<const uint32_t> sorted,std::array<uint32_t,HY4_EXPERTS> &taken,double gpu,
                       const std::function<double(uint32_t,uint32_t)> &alone,const float *latents,_Float16 *out) {
    // Whole experts, those first that save the GPU most for the units' time.
    struct Choice {uint32_t expert=0,picks=0; double saves=0,takes=0;};
    std::vector<Choice> all;
    const auto &kinds=kinds_.at(layer);
    for (uint32_t e=0;e<counts.size();++e) if (const uint32_t n=counts[e]-taken[e])
        all.push_back({e,n,alone(e,n),cpu::MatrixUnits::milliseconds(n,kinds[e].channels,kinds[e].code)*1e-3});
    std::ranges::stable_sort(all,std::greater{},[](const Choice &c) {return c.saves/c.takes;});
    double busy=kStart;
    const std::lock_guard guard(state_->mutex);
    State::Job &job=state_->job;
    job.pieces.clear();
    job.picks.clear();
    job.picks.reserve(sorted.size());
    for (const Choice &c:all) {
        if (busy+c.takes>(gpu-c.saves)*kFull) continue;
        busy+=c.takes;
        gpu-=c.saves;
        const auto from=sorted.subspan(first[c.expert]+taken[c.expert],c.picks);
        job.pieces.push_back({store.bytes(layer,c.expert),job.picks.data()+job.picks.size(),c.picks});
        job.picks.insert(job.picks.end(),from.begin(),from.end());
        taken[c.expert]=counts[c.expert];
    }
    job.latents=latents;
    job.out=out;
    job.done=at.done;
    if (job.pieces.empty()) return at.done.event.signal(at.done.value);
    at.ready.event.notify(at.ready.value,[state=state_] {state->start();});
}

} // namespace splash::hy4
