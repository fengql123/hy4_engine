#include "hy4/UnitPicks.hpp"
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace splash::hy4 {
namespace {
using Sparse=cpu::MatrixUnits::Sparse;
constexpr uint64_t kMarks=16;   // values of `listed` and `attended` for a layer

uint64_t value(uint64_t layer,const std::vector<uint32_t> &marks,uint32_t row) {
    const auto at=std::ranges::find(marks,row);
    if (at==marks.end()) throw std::logic_error("no mark of a sparse layer's rows");
    return layer*kMarks+uint64_t(at-marks.begin());
}
}

struct UnitPicks::State {
    State(metal::MetalBackend &backend,std::shared_ptr<cpu::MatrixUnits> u)
        :units(std::move(u)),asked(backend.newSharedEvent()),queried(backend.newSharedEvent()),listed(backend.newSharedEvent()),
         attended(backend.newSharedEvent()) {}
    const std::shared_ptr<cpu::MatrixUnits> units;
    const metal::SharedEvent asked,queried,listed,attended;
    std::mutex mutex;
    uint64_t started=0,wanted=0;   // the layers whose rows choose, and may attend
    bool closed=false;

    // The reports of `asked` and `queried`, which may come in either order, and of a pass given up when a later layer raises the event.
    void choose(uint64_t layer,Sparse &&job) {
        const std::lock_guard guard(mutex);
        if (closed || asked.value()!=layer) return;
        try {units->start(std::move(job));}
        catch (const std::exception &e) {
            std::fprintf(stderr,"The processor's matrix units: %s\n",e.what());
            std::abort();   // the GPU would wait for the lists
        }
        started=layer;
        if (wanted==layer) units->attend();
    }
    void attend(uint64_t layer) {
        const std::lock_guard guard(mutex);
        if (closed || queried.value()!=layer) return;
        wanted=layer;
        if (started==layer) units->attend();
    }
};

UnitPicks::UnitPicks(metal::MetalBackend &backend,std::shared_ptr<cpu::MatrixUnits> units)
    :state_(std::make_shared<State>(backend,std::move(units))) {}
UnitPicks::~UnitPicks() {
    const std::lock_guard guard(state_->mutex);
    state_->closed=true;
    state_->units->endSparse();
}

std::optional<UnitPicks::Share> UnitPicks::share(uint32_t rows,uint32_t groups,uint32_t most) {
    // Microseconds a row, measured on an M4 Pro: the GPU's for its scores and choice, for its attention and for the products with kv_b before and
    // after it; and both matrix units', beside a busy GPU, for a choice and for the attention. Once: until they start, and the GPU's for kv_b's panel.
    const double scores=6.04e-4*groups,attention=11.6,absorb=1.15,expand=1.1,choice=.27+6.7e-4*groups,attends=23.5;
    const double start=150,panel=710;
    // The GPU makes the lists of the first rows, of as many that it finds the others' when it comes to a block of them.
    double first=0;
    for (uint32_t at=0;at<rows;at+=512) {
        const uint32_t end=std::min(at+512,rows);
        first=std::max(first,(start+end*choice-panel-at*(absorb+attention+expand)-(end-at)*absorb)/(scores+choice));
    }
    Share s;
    s.choose=(uint32_t(first)+31)/32*32;
    if (s.choose>=rows) return std::nullopt;
    const double gpu=s.choose*scores+panel+rows*(absorb+attention+expand),units=start+(rows-s.choose)*choice;
    s.attend=rows-std::min({uint32_t(std::max(gpu-units,0.)/(attention+expand+attends)),most,rows-s.choose});
    s.attend=std::min((s.attend+31)/32*32,rows);
    return s;
}

void UnitPicks::choose(metal::CommandGraph &graph,Sparse job) {
    const uint64_t n=++layer_;
    marks_=job.marks;
    ends_=job.ends;
    if (std::max(marks_.size(),ends_.size())>kMarks) throw std::logic_error("too many blocks of a sparse layer's rows");
    job.chosen=[event=state_->listed,n](uint32_t mark) {event.signal(n*kMarks+mark);};
    job.attended=[event=state_->attended,n](uint32_t end) {event.signal(n*kMarks+end);};
    graph.signal(state_->asked,n);
    state_->asked.notify(n,[state=state_,n,job=std::make_shared<Sparse>(std::move(job))] {state->choose(n,std::move(*job));});
}
void UnitPicks::attend(metal::CommandGraph &graph) const {
    graph.signal(state_->queried,layer_);
    state_->queried.notify(layer_,[state=state_,n=layer_] {state->attend(n);});
}
void UnitPicks::awaitLists(metal::CommandGraph &graph,uint32_t row) const {graph.wait(state_->listed,value(layer_,marks_,row));}
void UnitPicks::awaitLatents(metal::CommandGraph &graph,uint32_t row) const {graph.wait(state_->attended,value(layer_,ends_,row));}

} // namespace splash::hy4
