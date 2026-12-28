#include "hy4/NeuralExperts.hpp"
#include "ane/ProductText.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::hy4 {
using ane::Surface;
using metal::BufferStorage;
using metal::DispatchSize;
using Element=Surface::Element;
namespace {
constexpr uint32_t kWidth=HY4_ROUTED_WIDTH;
constexpr uint32_t kItemsATime=4,kRowsATime=8;   // SIMD groups of a threadgroup: an item of a matrix each, a pick each
constexpr uint32_t up(uint32_t n,uint32_t d) {return (n+d-1)/d;}
constexpr uint64_t kPage=16384;
constexpr uint64_t pages(uint64_t bytes) {return (bytes+kPage-1)/kPage*kPage;}

// What the plan reckons with, seconds, measured on an M4 Pro. An evaluation of a batch by the rows of its pieces and their hidden outputs; the
// weights the GPU unpacks in a second; its other steps for a pick, and their parts before the gate and up, between, and after the down product; and
// the Neural Engine's time for a row in one of the shared expert's three products.
constexpr double kGatedSeconds[3][3]={{.249e-3,.311e-3,.379e-3},{.388e-3,.463e-3,.555e-3},{.342e-3,.415e-3,.487e-3}};
constexpr double kDownSeconds[3][3]={{.140e-3,.162e-3,.193e-3},{.215e-3,.250e-3,.306e-3},{.190e-3,.222e-3,.257e-3}};
constexpr double kUnpacked=147e9,kPick=.15e-6,kBefore=.35,kBetween=.4,kAfter=.25,kSharedRow=.49e-6;
constexpr double kFull=.95;   // the most of the GPU's time that the Neural Engine is given

std::string nameOf(uint32_t rows,uint32_t channels) {return "r"+std::to_string(rows)+"k"+std::to_string(channels);}
}

static_assert(NeuralExperts::sharedFits());

NeuralExperts::NeuralExperts(MetalBackend &backend,const format::Manifest &m,std::vector<MetalBuffer> idle)
    :backend_(backend),queue_(backend,std::chrono::seconds(2)) {
    for (const auto &[layer,l]:m.experts) {
        if (l.hidden!=kWidth) throw std::invalid_argument("experts of another width");
        auto &classes=classes_[layer];
        auto &channels=channels_[layer];
        for (const auto &d:l.desc) {
            channels.push_back(d[1]);
            if (!d[1]) {classes.push_back({}); continue;}
            if (d[1]>kChannels.back()) throw std::invalid_argument("an expert of too many hidden outputs");
            const auto &c=l.cases.at(l.items.at(d[3])[0]);
            const int k=static_cast<int>(c[8]);
            classes.push_back({std::ldexp(std::bit_cast<float>(c[7]),-k)*HY4_NEURAL_SUM,std::ldexp(1.5f,25-k)});
        }
    }

    // The slots' memory: the largest first, each where it fits.
    struct Want {MetalBuffer *buffer; uint64_t bytes;};
    std::vector<Want> wants;
    const uint64_t most=kChannels.back();
    for (Slot &s:gated_) wants.insert(wants.end(),{{&s.weights,kMostPieces*kWidth*2*most},{&s.inputs,uint64_t{kMostRows}*kWidth},{&s.sums,kMostRows*2*most*2}});
    for (Slot &s:down_) wants.insert(wants.end(),{{&s.weights,kMostPieces*most*kWidth},{&s.inputs,kMostRows*most},{&s.sums,uint64_t{kMostRows}*kWidth*2}});
    std::ranges::stable_sort(wants,std::greater{},&Want::bytes);
    std::erase_if(idle,[](const MetalBuffer &b) {return !b || !b.contents();});
    std::ranges::stable_sort(idle,std::greater{},&MetalBuffer::sizeBytes);
    std::vector<uint64_t> used;
    for (const MetalBuffer &b:idle) {const auto address=reinterpret_cast<uint64_t>(b.contents()); used.push_back(pages(address)-address);}
    for (const Want &w:wants) {
        for (size_t i=0;i<idle.size() && !*w.buffer;++i) if (used[i]+pages(w.bytes)<=idle[i].sizeBytes()) {
            *w.buffer=backend.view(idle[i],used[i],w.bytes);
            used[i]+=pages(w.bytes);
        }
        if (*w.buffer) continue;
        *w.buffer=backend.allocateBuffer(pages(w.bytes),BufferStorage::Shared,"neural engine experts");
        bytes_+=w.buffer->allocatedBytes();
    }
    const auto table=[&](uint64_t bytes,const char *label) {
        auto b=backend.allocateBuffer(bytes,BufferStorage::Shared,label);
        bytes_+=b.allocatedBytes();
        return b;
    };
    scales_=table(2ull*kWaves*kEach*kMostRows*4,"neural engine experts' scales");
    sorted_=table(4ull*SPLASH_PREFILL_TOKEN_BUDGET*HY4_TOP_K,"neural engine experts' picks");
    pieces_=table(uint64_t{kWaves}*kEach*kMostPieces*sizeof(Hy4NeuralPiece),"neural engine experts' pieces");
    grids_=table(uint64_t{kWaves}*kEach*kSteps*12,"neural engine experts' grids");
    ends_=queue_.event();
    for (auto *events:{&gatedEvents_,&downEvents_}) for (auto &wave:*events) for (uint32_t &e:wave) e=queue_.event();
}

void NeuralExperts::load(AwakeClock::duration limit,const std::atomic<bool> &leave) {
    for (const bool down:{false,true}) {
        std::string text="program(1.3)\n{\n";
        for (size_t r=0;r<kRows.size();++r) for (const uint32_t k:kChannels)
            text+=ane::productText(nameOf(kRows[r],k),kRows[r],down ? k : kWidth,down ? kWidth : 2*k,kPieces[r],ane::Join::Stack);
        programs_[down]=std::make_unique<ane::Program>(text+"}\n",limit,&leave);
        bind(down);
    }
    loaded_.store(true);
}

void NeuralExperts::bind(bool down) {
    const ane::Program &program=*programs_[down];
    const std::span<const Slot> slots=down ? std::span<const Slot>(down_) : std::span<const Slot>(gated_);
    for (const Slot &s:slots) {
        Bindings &all=bindings_[down].emplace_back();
        for (size_t c=0;c<kChannels.size();++c) {
            const uint32_t k=kChannels[c],in=down ? k : kWidth,out=down ? kWidth : 2*k;
            const uint64_t matrix=uint64_t{in}*out;
            std::vector<Surface> matrices;
            for (uint32_t i=0;i<kMostPieces;++i) matrices.push_back(Surface::over(backend_.view(s.weights,i*matrix,matrix),in,out,Element::Int8));
            for (size_t r=0;r<kRows.size();++r) {
                const uint64_t part=uint64_t{kRows[r]}*in;
                const uint32_t procedure=program.procedure(nameOf(kRows[r],k)),rows=kPieces[r]*kRows[r];
                std::vector<Surface> inputs;
                for (const std::string &name:program.inputs(procedure)) {
                    const uint32_t i=std::stoul(name.substr(1));
                    inputs.push_back(name[0]=='w' ? matrices.at(i) : Surface::over(backend_.view(s.inputs,i*part,part),kRows[r],in,Element::Int8));
                }
                all[r][c]=program.bind(procedure,inputs,Surface::over(backend_.view(s.sums,0,uint64_t{rows}*out*2),rows,out,Element::Float16));
            }
        }
    }
}

std::shared_ptr<const NeuralExperts::Points> NeuralExperts::points(uint32_t rows) {
    auto p=std::make_shared<Points>();
    p->waves=waves(rows);
    for (uint32_t g=0;g<p->waves+kToDown;++g) p->groups.push_back(queue_.next(ends_));
    for (uint32_t w=0;w<p->waves;++w) for (uint32_t b=0;b<kEach;++b) {
        p->gated[w][b]=queue_.next(gatedEvents_[w][b]);
        p->down[w][b]=queue_.next(downEvents_[w][b]);
    }
    return p;
}

NeuralExperts::Share NeuralExperts::plan(const Points &at,uint32_t layer,uint32_t rows,std::span<const uint32_t> counts,std::span<const uint32_t> first,
                                         const std::function<double(uint32_t,uint32_t)> &alone,double others) {
    const auto &channels=channels_.at(layer);
    const auto &classes=classes_.at(layer);
    const auto width=[&](uint32_t e) {return static_cast<uint32_t>(std::ranges::lower_bound(kChannels,channels[e])-kChannels.begin());};
    // An expert's picks in pieces, each of the size that saves the GPU most for the Neural Engine's time, while any does.
    struct Piece {uint32_t expert=0,rows=0,size=0; double saves=0,takes=0,value=0;};
    std::vector<Piece> all,chosen;
    double gpu=0,neural=3*kSharedRow*rows;
    for (uint32_t e=0;e<counts.size();++e) {
        if (!counts[e]) continue;
        const double unpack=3.0*channels[e]*kWidth/kUnpacked;
        const uint32_t c=width(e);
        double before=alone(e,counts[e]);
        gpu+=before;
        for (uint32_t left=counts[e];left;) {
            Piece best;
            double after=0;
            for (uint32_t s=0;s<kRows.size();++s) {
                const uint32_t n=std::min(left,kRows[s]);
                const double rest=left>n ? alone(e,left-n) : 0,saves=before-rest-n*kPick-unpack;
                const double takes=(kGatedSeconds[s][c]+kDownSeconds[s][c])/kPieces[s];
                if (saves>best.value*takes) {best={e,n,s,saves,takes,saves/takes}; after=rest;}
            }
            if (!best.rows) break;
            all.push_back(best);
            left-=best.rows;
            before=after;
        }
    }
    // The best of them, until both units take equally long or the waves are full.
    std::ranges::stable_sort(all,std::greater{},&Piece::value);
    std::array<uint32_t,kRows.size()> held{};
    for (const Piece &p:all) {
        if (neural+p.takes>(gpu-p.saves)*kFull/(1+others)) break;
        auto next=held;
        ++next[p.size];
        uint32_t batches=0;
        for (size_t s=0;s<kRows.size();++s) batches+=up(next[s],kPieces[s]);
        if (batches>at.waves*kEach) continue;
        held=next;
        gpu-=p.saves;
        neural+=p.takes;
        chosen.push_back(p);
    }
    // Batches of like pieces, spread over the first waves so that these take equally long.
    std::ranges::stable_sort(chosen,[&](const Piece &a,const Piece &b) {return a.size!=b.size ? a.size>b.size : channels[a.expert]>channels[b.expert];});
    struct Batch {uint32_t size,width; std::span<const Piece> pieces; double seconds;};
    std::vector<Batch> batches;
    for (size_t i=0;i<chosen.size();) {
        const uint32_t s=chosen[i].size,c=width(chosen[i].expert);
        size_t n=1;
        while (n<kPieces[s] && i+n<chosen.size() && chosen[i+n].size==s) ++n;
        batches.push_back({s,c,std::span(chosen).subspan(i,n),kGatedSeconds[s][c]+kDownSeconds[s][c]});
        i+=n;
    }
    // Long and short ones in turn, each in the wave whose group ends when the Neural Engine is done with those before, but as many a wave as the later
    // waves cannot take. A group lasts as long as the others, or as the Neural Engine takes for a wave if that is longer.
    std::ranges::stable_sort(batches,std::greater{},&Batch::seconds);
    std::array<std::array<const Batch *,kEach>,kWaves> waves{};
    double sum=3*kSharedRow*rows,sent=0;
    for (const Batch &b:batches) sum+=b.seconds;
    const auto beside=[&](uint32_t wave) {   // the shared expert's products that run with a wave
        const uint32_t blocks=sharedBlocks(rows),gated=gatedGroup(rows);
        return (wave>=kShared && wave+kSharedFirst<kShared+2*blocks) || (wave>=gated && wave<gated+blocks) ? kSharedRow*rows/blocks : 0;
    };
    const double group=std::max(gpu/(1+others)/(at.waves+kToOutputs),sum/at.waves);
    size_t left=batches.size(),longest=0,shortest=batches.size();
    for (uint32_t w=0;w<at.waves;++w) {
        sent+=beside(w);
        for (uint32_t j=0;j<kEach && left;++j) {
            const Batch &b=j ? batches[shortest-1] : batches[longest];
            if (left<=size_t{at.waves-1-w}*kEach && sent+b.seconds/2>(w+1)*group) break;
            waves[w][j]=&b;
            sent+=b.seconds;
            --left;
            j ? void(--shortest) : void(++longest);
        }
    }

    Share share;
    for (uint32_t g=1;g<at.waves+kToOutputs;++g) {
        share.beside[g]=beside(g-1);
        for (uint32_t j=0;j<kEach;++j) {
            if (const Batch *b=g<=at.waves ? waves[g-1][j] : nullptr) share.beside[g]+=kGatedSeconds[b->size][b->width];
            if (const Batch *b=g>kToDown && g-1-kToDown<at.waves ? waves[g-1-kToDown][j] : nullptr) share.beside[g]+=kDownSeconds[b->size][b->width];
        }
    }
    for (uint32_t w=0;w<at.waves;++w) for (uint32_t j=0;j<kEach;++j) {
        auto *to=static_cast<Hy4NeuralPiece *>(pieces(w,j).contents());
        const auto grids=[&](Step step,uint32_t x,uint32_t y) {
            uint64_t offset=0;
            auto *g=reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(grid(w,j,step,offset).contents())+offset);
            g[0]=x; g[1]=y; g[2]=1;
        };
        const Batch *batch=waves[w][j];
        if (!batch) {   // a piece without rows, at which the steps' threads return
            to[0]={};
            for (uint32_t s=0;s<kSteps;++s) grids(Step(s),1,1);
            continue;
        }
        uint32_t rows=0,widest=0,i=0;
        for (const Piece &p:batch->pieces) {
            const uint32_t e=p.expert;
            to[i]={e,first[e]+share.taken[e],p.rows,i,kRows[batch->size],kChannels[batch->width],classes[e].unit,classes[e].middle};
            share.taken[e]+=p.rows;
            const double matrix=double(channels[e])*kWidth/kUnpacked;
            share.seconds[w]+=2*matrix+p.rows*kPick*kBefore;
            share.seconds[w+kToDown]+=matrix+p.rows*kPick*kBetween;
            share.seconds[w+kToOutputs]+=p.rows*kPick*kAfter;
            rows=std::max(rows,p.rows);
            widest=std::max(widest,channels[e]);
            ++i;
        }
        grids(GatedWeights,up(widest/16,kItemsATime),i);
        grids(DownWeights,up(kWidth/32,kItemsATime),i);
        for (const Step s:{Inputs,Activation,Outputs}) grids(s,up(rows,kRowsATime),i);
    }
    // The evaluations in the order in which they can start; the ends of batches that there are not, from here.
    const auto send=[&](bool down,uint32_t w,const Point &after) {
        for (uint32_t j=0;j<kEach;++j) {
            const Point &then=(down ? at.down : at.gated)[w][j];
            if (const Batch *b=waves[w][j]) queue_.add(bindings_[down][slot(w,j,down ? kToOutputs-kToDown : kToDown)][b->size][b->width],{after},then);
            else then.event.signal(then.value);
        }
    };
    for (uint32_t g=0;g<at.waves+kToDown;++g) {
        if (g<at.waves) send(false,g,at.groups[g]);
        if (g>=kToDown) send(true,g-kToDown,at.groups[g]);
    }
    return share;
}

metal::MetalBuffer NeuralExperts::pieces(uint32_t wave,uint32_t batch) const {
    const uint64_t bytes=kMostPieces*sizeof(Hy4NeuralPiece);
    return backend_.view(pieces_,(uint64_t{wave}*kEach+batch)*bytes,bytes);
}
metal::MetalBuffer NeuralExperts::scales(bool down,uint32_t wave,uint32_t batch) const {
    const uint64_t bytes=kMostRows*4;
    return backend_.view(scales_,((uint64_t{down}*kWaves+wave)*kEach+batch)*bytes,bytes);
}
metal::MetalBuffer NeuralExperts::grid(uint32_t wave,uint32_t batch,Step step,uint64_t &offset) const {
    offset=((uint64_t{wave}*kEach+batch)*kSteps+step)*12;
    return grids_;
}

void NeuralExperts::wait(CommandGraph &graph,const Points &at,uint32_t group) const {
    const auto on=[&](const auto &points,uint32_t behind) {
        if (group>=behind && group-behind<at.waves) for (const Point &p:points[group-behind]) graph.wait(p.event,p.value);
    };
    on(at.gated,kToDown);
    on(at.down,kToOutputs);
}
void NeuralExperts::end(CommandGraph &graph,const Points &at,uint32_t group) {
    if (group<at.groups.size()) graph.signal(at.groups[group].event,at.groups[group].value);
}
void NeuralExperts::steps(CommandGraph &graph,const Points &at,uint32_t group,uint32_t layer,const prefetch::LayerBuffers &b,const MetalBuffer &x,
                          const MetalBuffer &out) const {
    const auto add=[&](uint32_t wave,uint32_t batch,Step step) {
        const Slot &gated=gated_[slot(wave,batch,kToDown)],&down=down_[slot(wave,batch,kToOutputs-kToDown)];
        const auto list=pieces(wave,batch);
        const DispatchSize grids{1,1,1},items{32*kItemsATime,1,1},rows{32*kRowsATime,1,1};
        switch (step) {
        case GatedWeights: case DownWeights:
            graph.add("experts/"+std::to_string(layer)+"/x_weights",{b.addresses,b.descriptors,b.items,list,step==DownWeights ? down.weights : gated.weights},
                      uint32_t(step==DownWeights),grids,items);
            break;
        case Inputs: graph.add("neural/x_inputs",{x,b.addresses,b.descriptors,list,sorted_,gated.inputs,scales(false,wave,batch)},grids,rows); break;
        case Activation:
            graph.add("neural/x_act",{gated.sums,scales(false,wave,batch),b.addresses,b.descriptors,list,down.inputs,scales(true,wave,batch)},grids,{kWidth/4,1,1});
            break;
        default: graph.add("neural/x_out",{down.sums,scales(true,wave,batch),b.addresses,b.descriptors,list,sorted_,out},grids,rows); break;
        }
        uint64_t offset=0;
        const auto buffer=grid(wave,batch,step,offset);
        graph.indirect(metal::IndirectGrid{buffer,offset});
    };
    for (uint32_t j=0;j<kEach;++j) {
        if (group<at.waves) {add(group,j,GatedWeights); add(group,j,Inputs);}
        if (group>=kToDown && group-kToDown<at.waves) {add(group-kToDown,j,DownWeights); add(group-kToDown,j,Activation);}
        if (group>=kToOutputs && group-kToOutputs<at.waves) add(group-kToOutputs,j,Outputs);
    }
}

} // namespace splash::hy4
