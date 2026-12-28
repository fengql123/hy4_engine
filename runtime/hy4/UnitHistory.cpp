#include "hy4/UnitHistory.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace splash::hy4 {
namespace {
using History=cpu::MatrixUnits::History;
static_assert(History::kHeads==HY4_TOKEN_HISTORY_HEADS && History::kHead==HY4_TOKEN_HISTORY_DIM);
static_assert(History::kOutputs==HY4_HIDDEN && History::kKeys==HY4_STREAMS);

template<class T> T *host(const metal::MetalBuffer &b) {
    if (!b.contents()) throw std::invalid_argument("the token history's weights are not CPU-visible");
    return static_cast<T *>(b.contents());
}
}

struct UnitHistory::State {
    std::mutex mutex;
    std::condition_variable ended;
    cpu::MatrixUnits *units;             // none: nothing may start any more
    metal::SharedEvent made,used;        // the results of the command's jth job: base + j + 1
    std::vector<History> layers;         // as their jobs take them, but for the rows
    struct Job {uint32_t layer=0,rows=0; const uint16_t *x=nullptr; bool read=false;};
    std::vector<Job> jobs;               // in the order in which the GPU uses their results
    uint32_t blocks=1;
    uint64_t base=0;
    uint32_t next=0;                     // the job that comes next
    uint32_t running=0;                  // jobs: the next one may start before the end of one is noted
    bool free=true;                      // the results' place

    // Under `mutex`: starts the next job if it can.
    static void go(const std::shared_ptr<State> &self) {
        State &s=*self;
        if (!s.units || !s.free || s.next==s.jobs.size() || !s.jobs[s.next].read) return;
        const Job &job=s.jobs[s.next++];
        History work=s.layers[job.layer];
        work.rows=job.rows;
        work.x=job.x;
        const uint64_t value=s.base+s.next;
        s.free=false;
        ++s.running;
        try {
            s.units->start(work,[self,value] {
                self->made.signal(value);
                const std::lock_guard guard(self->mutex);
                --self->running;
                self->ended.notify_all();
            });
        } catch (const std::exception &e) {
            std::fprintf(stderr,"The processor's matrix units: %s\n",e.what());
            std::abort();   // the pass would wait for the results
        }
        s.used.notify(value,[self,value] {
            const std::lock_guard guard(self->mutex);
            if (value!=self->base+self->next) return;   // of a pass given up
            self->free=true;
            go(self);
        });
    }
};

UnitHistory::UnitHistory(metal::MetalBackend &backend,const Weights &weights,std::shared_ptr<cpu::MatrixUnits> units,uint32_t capacity)
    :units_(std::move(units)),state_(std::make_shared<State>()),capacity_(capacity) {
    const auto room=[&](uint64_t bytes,const char *label) {return backend.allocateBuffer(bytes,metal::BufferStorage::Shared,label);};
    const uint64_t rows=capacity;
    keys_=room(rows*HY4_STREAMS*HY4_HIDDEN,"token history keys");
    steps_=room(rows*HY4_STREAMS*HY4_HIDDEN/64*sizeof(_Float16),"token history steps");
    values_=room(rows*HY4_HIDDEN*sizeof(_Float16),"token history values");
    State &s=*state_;
    s.units=units_.get();
    s.made=backend.newSharedEvent();
    s.used=backend.newSharedEvent();
    for (const auto &layer:weights.layers) if (layer.tokenHistory) {
        const auto &e=*layer.tokenHistory;
        History &h=s.layers.emplace_back();
        h.norms=host<const float>(e.headNorms);
        h.eps=weights.layout.tokenHistoryEps;
        for (uint32_t i=0;i<=HY4_STREAMS;++i) {
            const Hy4Projection &p=i<HY4_STREAMS ? e.keys[i] : e.value;
            h.w[i]=host<const uint16_t>(p.weights);
            h.bias[i]=host<const uint16_t>(p.bias);
        }
        h.keys=host<int8_t>(keys_);
        h.steps=host<_Float16>(steps_);
        h.values=host<_Float16>(values_);
        h.capacity=capacity;
        Layer &l=layers_.emplace_back(room(HY4_STREAMS*HY4_HIDDEN*sizeof(float),"token history norms"),e.perHcScales,e.preGamma);
        const auto *key=host<const float>(e.keyNorms),*query=host<const float>(e.queryNorms);
        std::transform(key,key+HY4_STREAMS*HY4_HIDDEN,query,host<float>(l.weights),std::multiplies{});
    }
}
UnitHistory::~UnitHistory() {
    std::unique_lock lock(state_->mutex);
    state_->units=nullptr;
    state_->ended.wait(lock,[&] {return !state_->running;});
}

void UnitHistory::begin(std::span<const uint32_t> rows) {
    State &s=*state_;
    std::unique_lock lock(s.mutex);
    s.ended.wait(lock,[&] {return !s.running;});
    s.base+=s.jobs.size();
    s.next=0;
    s.free=true;
    s.blocks=rows.size();
    s.jobs.clear();
    for (uint32_t l=0;l<s.layers.size();++l) for (const uint32_t n:rows) s.jobs.push_back({l,n});
}

void UnitHistory::rowsRead(uint32_t index,uint32_t block,const uint16_t *x) {
    State &s=*state_;
    const std::lock_guard guard(s.mutex);
    if (!x) return s.made.signal(s.base+s.jobs.size());   // the GPU goes through the rest of a failed pass
    auto &job=s.jobs.at(index*s.blocks+block);
    job.x=x;
    job.read=true;
    State::go(state_);
}

void UnitHistory::add(metal::CommandGraph &graph,uint32_t index,uint32_t block,const metal::MetalBuffer &streams,const metal::MetalBuffer &mask) const {
    const uint32_t job=index*state_->blocks+block,rows=state_->jobs.at(job).rows;
    const uint64_t value=state_->base+job+1;
    const Layer &l=layers_[index];
    graph.wait(state_->made,value);
    graph.add("p1_history",{streams,keys_,steps_,values_,l.weights,l.scales,mask,l.gamma},
              Hy4HistoryParams{rows,capacity_,state_->layers[index].eps,0},{(rows+1)/2,1,1},{1024,1,1});
    graph.signal(state_->used,value);
}

} // namespace splash::hy4
