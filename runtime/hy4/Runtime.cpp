// Derived from Splash (Apache-2.0): runtime/model/Runtime.cpp at upstream commit d40c250f. Modified for the Hy4 engine.
#include "hy4/Activation.hpp"
#include "hy4/Runtime.hpp"
#ifdef HY4_BACKEND_BENCHMARK
#include "benchmarks/SavedPrefix.hpp"
#endif
#include <algorithm>
#include <bit>
#include <functional>
#include <chrono>
#include "AwakeClock.hpp"
#include <cmath>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>

namespace splash::hy4 {
namespace {
using Clock=std::chrono::steady_clock;
bool tracePassStats() {
    static const bool on=[]{const char *f=std::getenv("HY4_PASS_STATS");return f && std::string_view(f)=="1";}();
    return on;
}

// The rows a pass may verify at `position`, at most `rows`: attention changes its path at the lengths `ends` (the longest
// history the short path takes, the sliding window), and a pass stays on one side, so that every row it keeps is
// computed as it would be alone.
uint32_t verifiable(uint32_t position,uint32_t rows,std::array<uint32_t,2> ends) {
    for (const auto end:ends)
        if (end && end<=ends[0] && position<end) rows=std::min(rows,end-position);
    return rows;
}
}

Runtime::Runtime(MetalBackend &g,const Weights &w,Target &t,prefetch::ExpertStore &s,
                 kv::PageStorage &k,RuntimeConfig c)
    :gpu(g),layout(w.layout),target(t),store(s),kv(k),config(c),tails(c.tailBytes),elastic{&s},slots(c.lanes) {
    if (!c.lanes || c.lanes>model::ExecutionLimits::maximumBatchWidth || c.eos>=layout.vocabularySize)
        throw std::invalid_argument("Hy4 runtime configuration");
#ifdef HY4_BACKEND_BENCHMARK
    if (const char *rows=std::getenv("HY4_PASS_FORCE_ROWS")) chooser.fixedRows=uint32_t(std::stoul(rows));
#endif
    auto buf=[&](size_t n,const char *label){return gpu.allocateBuffer(n,metal::BufferStorage::Shared,label);};
    if (c.draft) {
        draftRows=w.draft.block;
        if (draftRows<2 || draftRows>1+adaptive::kDepths) throw std::invalid_argument("invalid DFly2 block");
        // The drafter attends the keys the target's index selected, as it was trained.
        draftListBytes=w.draft.layers.size()*HY4_INDEX_LIST*sizeof(uint32_t);
        proposals=buf(uint64_t{c.lanes}*(draftRows-1)*2*sizeof(uint32_t),"Hy4 lanes proposals");
    }
    const size_t pages=(layout.nativeContextTokens+SPLASH_SPECULATIVE_SCRATCH_TOKENS+kv::kPageTokens-1)/kv::kPageTokens;
    for (auto &slot:slots) {
        slot.page=buf(pages*sizeof(SplashKvPage),"Hy4 lanes page");
        slot.index=buf(pages*sizeof(SplashKvPage),"Hy4 lanes index");
        slot.pending=buf(layout.indexPendingBytes(),"Hy4 lanes pending");
        slot.next=buf(layout.indexPendingBytes()*draftRows,"Hy4 lanes next");
        if (draftListBytes) slot.draftLists=buf(draftListBytes*draftRows,"Hy4 lanes draftLists");
        slot.previous=buf(layout.hiddenSize*activationBytes(),"Hy4 lanes previous");
    }
    logits=buf(c.lanes*draftRows*layout.vocabularySize*sizeof(float),"Hy4 lanes logits");
    hidden=buf(c.lanes*draftRows*layout.hiddenSize*activationBytes(),"Hy4 lanes hidden");
    draws=buf(uint64_t{c.lanes}*draftRows*sizeof(Hy4Draw),"Hy4 lanes draws");
    choices=buf(uint64_t{c.lanes}*draftRows*HY4_CHOICE_BLOCKS*2*sizeof(uint32_t),"Hy4 lanes choices");
}
model::CommandLimits Runtime::commandLimits() const noexcept {
    // Experts stream from the SSD: a prompt command may run in passes of
    // layers, at most one a layer (Splash's model::commandLimits).
    return {.commandRows=model::ExecutionLimits::prefillTokenBudget,.layers=layout.layers,
            .maximumPasses=layout.layers,.lanes=config.lanes,.streamsWeights=true,
            .joinAlignment=std::max(1u,config.tileRows)};
}
StateAdmission Runtime::start(const ModelRequest &r,bool resuming) {
    for (uint32_t i=0;i<slots.size();++i) if (!slots[i].busy) {
        auto &lane=resuming?requests.at(r.id):requests.try_emplace(r.id).first->second;
        if (lane.slot) throw std::logic_error("request already running");
        if (!resuming) {
            lane.sample.begin(r);
            lane.lineage=r.lineage;
            lane.masked=r.constraint==ConstraintMode::TokenMask;
            lane.ignoreEnd=r.flags&RequestIgnoreEndOfSequence;
            lane.serial=r.flags&RequestSerial;
            lane.score.assign(r.scoreTokens.begin(),r.scoreTokens.end());
        }
        lane.limit=r.maxNewTokens;
        lane.prompt=r.prompt.size();
        lane.history.assign(r.prompt.begin(),r.prompt.begin()+r.restoredTokens);
        lane.promptTokens.assign(r.prompt.begin(),r.prompt.end());
        // the first chunk's TokenHistory rows start reading at
        // admission; with lazy staging its later passes find them cached.
        if (lane.promptTokens.size()>r.restoredTokens)
            target.prefetchHistory(lane.promptTokens,r.restoredTokens,uint32_t(std::min<uint64_t>(
                lane.promptTokens.size()-r.restoredTokens,model::ExecutionLimits::prefillTokenBudget)));
        lane.committed=r.restoredTokens;
        lane.resuming=resuming;
        lane.slot=i;
        slots[i].busy=true;
        return {.lane=i};
    }
    return {.lane={},.failure=StateFailure::ConcurrencyLimit};
}
StateAdmission Runtime::begin(const ModelRequest &r){return start(r,false);}
StateAdmission Runtime::resume(const ModelRequest &r){return start(r,true);}
void Runtime::suspend(uint64_t id) {
    auto &lane=requests.at(id);
    slots.at(lane.slot.value()).busy=false;
    lane.slot.reset();
    lane.checkpoint.reset();
}
void Runtime::end(uint64_t id) {
    chooser.end(id);
    auto it=requests.find(id);
    if (it==requests.end()) return;
    if (it->second.slot) suspend(id);
    requests.erase(it);
}
void Runtime::setDraftContextPlan(uint64_t id,DraftContextPlan plan) {
    requests.at(id).draft=std::move(plan);
}
std::shared_ptr<StateReservation> Runtime::reserveState(uint64_t,uint32_t tokens,metal::AllocationFailure &) {
    return std::make_shared<Boundary>(tokens,config.states);
}
std::shared_ptr<const CompositeState> Runtime::snapshot(uint64_t id) {
    auto &r=requests.at(id);
    auto b=std::make_shared<Boundary>(r.committed,config.states);
    r.checkpoint=b;
    return b;
}
std::unique_ptr<StateRestore> Runtime::beginRestore(uint64_t id,uint32_t n,
    std::shared_ptr<const CompositeState> state,bool,std::function<void()> done) {
    auto b=std::dynamic_pointer_cast<const Boundary>(state);
    if (!b || b->position!=n || requests.at(id).committed!=n) throw std::logic_error("invalid Hy4 checkpoint");
    requests.at(id).checkpoint=b;
    return b->load(std::move(done));
}
std::optional<std::string> Runtime::provideMask(uint64_t id,std::span<const uint32_t> words,
                                               std::span<const uint32_t> forced) {
    auto &r=requests.at(id);
    if (!r.masked || r.waiting.empty() || words.size()!=(layout.vocabularySize+31)/32 || forced.size()%2)
        return "invalid Hy4 mask shape";
    r.sample.mask.assign(words.begin(),words.end());
    return {};
}

uint32_t Runtime::chosen(uint32_t row) const {
    const auto *best=static_cast<const uint32_t *>(choices.contents())+uint64_t{2}*HY4_CHOICE_BLOCKS*row;
    float top=-std::numeric_limits<float>::infinity();
    uint32_t token=0;
    for (uint32_t b=0;b<HY4_CHOICE_BLOCKS;++b) {
        const float score=std::bit_cast<float>(best[2*b]);
        if (score>top || (score==top && best[2*b+1]<token)) {top=score; token=best[2*b+1];}
    }
    if (!std::isfinite(top) || token>=layout.vocabularySize) throw std::domain_error("no valid logit");
    return token;
}

void Runtime::select(Request &r,ModelStepResult &step,std::span<const float> scores,uint32_t at,
                     std::optional<uint32_t> row) {
    if (r.masked && r.sample.mask.empty()) {
        r.waiting.assign(scores.begin(),scores.end());
        step.nextDecodeStage=DecodeStage::ApplyInitialMask;
        return;
    }
    const auto token=row && r.sample.draw(at) ? r.sample.take(chosen(*row)) : r.sample.next(scores,at);
    const bool stop=token==config.eos && !r.ignoreEnd;
    if (stop || r.emitted+1>=r.limit) {
        step.outputTokens.push_back(token);
        ++r.emitted;
        step.outputTokensWithoutKv=1;
        step.finished=stop;
        r.anchor.reset();
    } else {
        r.anchor=token;
        if (!r.emitted) step.firstToken=token;
    }
}

struct Runtime::Ticket final : ModelBatchTicket {
    Runtime &rt;
    Clock::time_point begin=Clock::now();
    double start=0,graphStart=0,submit=0,queuedAt=0;
    // What each request of a decode pass may verify, the proposals the chooser asked the drafter for and, when it ran
    // (drafted), those the pass verifies; the host's time since the pass before, and the drafter's.
    std::vector<adaptive::Ask> asks;
    adaptive::Plan asked,chosen;
    bool drafted=false;
    double gapMs=0,draftMs=0,draftGpuMs=0,chooseMs=0;
    prefetch::StoreCounters before;
    bool decode,mask,restored=false;
    // The layers this command runs: all, or one pass of a prompt command
    // (Splash's Runtime::prefillAsync). Only the pass that ends the layers
    // ends its rows: one before it consumes nothing and finishes nothing.
    model::LayerRange layers;
    uint32_t pass=0,passes=1;
    bool ends() const noexcept {return layers.end==rt.layout.layers;}
    std::shared_ptr<const Boundary> tail;
    std::vector<PromptTail::Bytes> pieces;
    uint64_t reads;
    model::CommandSample result;
    struct Interval {uint32_t row,count;};
    std::vector<Interval> intervals;
    std::vector<ModelBatchItem> items;
    metal::CommandTicket command;
    Ticket(Runtime &r,const BatchPlan &plan,std::span<const ModelBatchItem> in)
        :rt(r),decode(plan.kind==WorkKind::Decode),mask(waitsForMask(plan.decodeStage)),
         layers(decode ? model::LayerRange{0,r.layout.layers}
                       : model::passLayers(plan.layer,plan.passes-plan.pass,r.layout.layers)),
         pass(plan.pass),passes(plan.passes),
         reads(r.store.counters().read),items(in.begin(),in.end()) {
            if (r.store.ledger) {
                start=awakeMilliseconds();
                before=r.store.counters();
            }
         }
    bool ready() const noexcept override {return mask || restored || command.ready();}
    // Only a terminal prefill can consume a saved strip. Its output pages
    // are private, and start after the immutable, restored KV chain. The
    // command's first pass finds the strip, then none of them runs, and the last copies it back.
    bool prepareTail(Request &r,Slot &slot,const ModelBatchItem &item,const MetalBuffer &lists) {
        if (!layers.first) r.strip.reset();
        else if (!ends()) return restored=r.strip!=nullptr;
        if (r.strip) addressTail(r,slot,item,lists,r.prompt-uint32_t(r.strip->suffix.size()));
        else {
            auto b=r.checkpoint.lock();
            if (!b || b->slot || b->position>=r.prompt || r.prompt-b->position>rt.config.tileRows ||
                b->position<r.committed || !addressTail(r,slot,item,lists,b->position)) return false;
            tail=std::move(b);
            if (!layers.first && tail->position==r.committed)
                r.strip=rt.tails.find(tail,std::span(r.history).subspan(tail->position),pieces);
        }
        restored=r.strip!=nullptr;
        if (restored && ends()) {
            r.strip->restore(pieces);
            r.strip.reset();
            // The following decode is now the expert store's first step.
            r.boundary=true;
        }
        return restored;
    }
    // The memory of the prompt's rows from `position` on: a strip is saved from it and copied back to it.
    bool addressTail(const Request &r,const Slot &slot,const ModelBatchItem &item,const MetalBuffer &lists,uint32_t position) {
        if (!rt.config.tailBytes || r.resuming || r.history.size()!=r.prompt ||
            item.pageSources || items.size()!=1) return false;
        const auto end=(r.prompt+kv::kPageTokens-1)/kv::kPageTokens;
        if (end>item.pageTable.size()) return false;
        for (size_t j=position/kv::kPageTokens;j<end;++j) {
            auto page=item.pageTable[j];
            if (rt.kv.form(page)!=kv::PageForm::Full) return false;
            auto parts=rt.kv.spans(page);
            pieces.insert(pieces.end(),parts.begin(),parts.end());
        }
        auto add=[&](const MetalBuffer &buf,size_t n) {
            pieces.emplace_back(static_cast<std::byte *>(buf.contents()),n);
        };
        if (r.prompt%HY4_INDEX_GROUP) add(slot.next,rt.layout.indexPendingBytes());
        if (lists && r.prompt>HY4_INDEX_GROUP*HY4_INDEX_LIST)
            add(lists,rt.draftListBytes);
        add(rt.hidden,rt.layout.hiddenSize*activationBytes());
        add(rt.logits,rt.layout.vocabularySize*sizeof(float));
        return true;
    }
    model::CommandSample sample() const noexcept override {return result;}
    // A decode pass's outcome for the chooser: what was proposed, verified and accepted, and what the pass took.
    void learn(std::span<const ModelStepResult> steps,const metal::CommandTiming &timing,double targetGpuMs) {
        const size_t n=items.size();
        std::vector<uint32_t> made(n),verified(n),accepted(n);
        std::vector<std::span<const float>> chances(n);
        // No sample of the price: a request's first decode pass, which follows its prompt, and a pass whose GPU start
        // waited more than a quarter of its wall behind other work.
        bool sample=1000*timing.gpuBeginSeconds-queuedAt<=0.25*result.wallMilliseconds;
        uint32_t proposed=0,taken=0,kept=0,drafting=0;
        for (size_t i=0;i<n;++i) {
            auto &r=rt.requests.at(items[i].requestId);
            sample&=std::exchange(r.decoded,true);
            proposed+=made[i]=r.proposals;
            taken+=verified[i]=intervals[i].count-1;
            kept+=accepted[i]=steps[i].acceptedDraftTokens;
            drafting+=made[i]>0;
            chances[i]=std::span<const float>(r.chances).first(made[i]);
        }
        const double idle=std::max(0.0,1000*timing.gpuSeconds-targetGpuMs);
        rt.chooser.observe(asks,asked,made,verified,accepted,chances,result.wallMilliseconds,draftMs,idle,gapMs,sample);
        if (!tracePassStats()) return;
        // Predicted (the drafter's term before it ran, the others with the verified rows) against measured, by term.
        const auto &plan=drafted ? chosen : asked;
        std::fprintf(stderr,"MEASURED adaptive pass lanes %zu real %u verified %u drafted %u draft_lanes %u "
            "pred_model %.3f pred_draft %.3f pred_wait %.3f model %.3f draft %.3f wait %.3f gap %.3f wall %.3f "
            "expected_a %.3f expected_b %.3f accepted %u probe %d bootstrap %d sample %d period %u bucket %u\n",
            n,uint32_t(n),taken,proposed,drafting,plan.price.model,asked.price.draft,plan.price.wait,
            std::max(0.0,result.wallMilliseconds-draftMs-idle)+gapMs,draftMs,idle,gapMs,result.wallMilliseconds,
            asked.expected-double(n),plan.expected-double(n),kept,int(asked.probe),int(asked.bootstrap),int(sample),
            rt.chooser.period(),asked.bucket);
    }
    std::vector<ModelStepResult> wait() override {
        metal::CommandTiming timing;
        if (!mask && !restored) timing=command.wait();
        const double targetGpuMs=timing.busySeconds*1000;
        const double done=start?awakeMilliseconds():0;
        double stateMs=0,rejectMs=0,selectMs=0;
        std::vector<ModelStepResult> steps(items.size());
        uint32_t kept=0;
        for (size_t i=0;i<items.size();++i) {
            const auto &item=items[i];
            auto &step=steps[i];
            step.requestId=item.requestId;
            auto &r=rt.requests.at(item.requestId);
            try {
                if (mask) {
                    rt.select(r,step,r.waiting,r.history.size());
                    r.waiting.clear();
                    continue;
                }
                // A pass before the last: its rows' state stays in prefill memory.
                if (!decode && !ends()) continue;
                auto &slot=rt.slots.at(*r.slot);
                auto [row,count]=intervals.at(i);
                auto v=rt.layout.vocabularySize;
                auto scores=[&](uint32_t j) {
                    return std::span<const float>(static_cast<const float *>(rt.logits.contents())+(row+j)*v,v);
                };
                uint32_t accepted=0;
                if (decode) {
                    step.draftedTokens=count-1;
                    for (uint32_t j=0;j<count;++j) {
                        if (!r.anchor || r.history[r.committed+j]!=*r.anchor) break;
                        step.outputTokens.push_back(*r.anchor);
                        ++r.emitted;
                        ++kept;
                        r.anchor.reset();
                        const double selectBegin=start?awakeMilliseconds():0;
                        rt.select(r,step,scores(j),r.committed+j+1,row+j);
                        if (start) selectMs+=awakeMilliseconds()-selectBegin;
                        if (j) ++accepted;
                    }
                    step.acceptedDraftTokens=accepted;
                    const double truncate=start?awakeMilliseconds():0;
                    r.history.resize(r.committed+1+accepted);
                    if (start) rejectMs+=awakeMilliseconds()-truncate;
                } else {
                    step.consumedPromptTokens=item.tokenCount;
                }
                const double stamp=start?awakeMilliseconds():0;
                r.committed=r.history.size();
                auto pendingBytes=rt.layout.indexPendingBytes();
                if (r.committed%HY4_INDEX_GROUP)
                    std::memcpy(slot.pending.contents(),
                        static_cast<const uint8_t *>(slot.next.contents())+pendingBytes*accepted,pendingBytes);
                auto h=rt.layout.hiddenSize;
                // With an anchor followed by A accepted proposals the
                // last valid target input is row A. Prefill stores only its tail.
                slot.sourceRow=accepted;
                std::memcpy(slot.previous.contents(),
                    static_cast<const uint8_t *>(rt.hidden.contents())+(row+accepted)*h*activationBytes(),h*activationBytes());
                for (const auto &capture:item.stateCaptures) if (capture.tokens<=r.committed) {
                    auto state=std::dynamic_pointer_cast<Boundary>(capture.reservation);
                    if (!state || state->position!=capture.tokens) throw std::logic_error("invalid capture");
                    step.capturedStates.push_back(std::move(state));
                }
                if (start) stateMs+=awakeMilliseconds()-stamp;
                if (decode || r.committed<r.prompt) continue;
                if (tail && !restored) rt.tails.save(tail,std::span(r.history).subspan(tail->position),pieces);
                if ((tail || restored) && std::getenv("HY4_TAIL_STATS"))
                    std::fprintf(stderr,"MEASURED prompt_tail request %llu hit %u bytes %zu\n",
                        static_cast<unsigned long long>(item.requestId),unsigned(restored),rt.tails.bytes());
                if (!r.score.empty()) {
                    for (auto id:r.score) step.scoreLogits.push_back(scores(0)[id]);
                    step.finished=true;
                    continue;
                }
                if (r.resuming && (r.anchor || !r.waiting.empty())) {
                    if (!r.anchor) step.nextDecodeStage=DecodeStage::ApplyInitialMask;
                    r.resuming=false;
                    continue;
                }
                rt.select(r,step,scores(0),r.committed,restored ? std::nullopt : std::optional(row));
            } catch (const std::domain_error &e) {
                step.failure=e.what();
            }
        }
        if (!mask && !restored) {
            // Layer 0 is dense: a pass of it alone routes nothing.
            rt.target.settle();
            if (layers.end>1) rt.store.commit(kept,rt.config.trace,layers.end);
        }
        result.work.weightReadBytes=rt.store.counters().read-reads;
        // A restored pass ran nothing: without a time no later command is sized by it (Scheduler::complete).
        result.ran=!restored;
        if (!restored) result.wallMilliseconds=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        if (!mask) {rt.lastWasDecode=decode && !restored; rt.lastDecodeEnd=Clock::now();}
        if (decode && !mask && !restored) learn(steps,timing,targetGpuMs);
        // HY4_PASS_STATS=1: one line per model
        // pass with its lanes and rows. No effect on the computation.
        if (tracePassStats() && !mask && !restored) {
            uint32_t rows=0;
            std::string lanes;
            for (size_t i=0;i<items.size();++i) {
                const auto count=intervals.at(i).count;
                rows+=count;
                lanes+=" "+std::to_string(items[i].requestId)+":"+std::to_string(count)+":"+
                       std::to_string(steps[i].acceptedDraftTokens);
            }
            std::fprintf(stderr,"MEASURED pass kind %s lanes %zu rows %u target_gpu_ms %.5f draft_gpu_ms %.5f wall_ms %.5f read %llu pass %u/%u layers %u-%u items%s\n",
                decode?"decode":"prefill",items.size(),rows,targetGpuMs,draftGpuMs,result.wallMilliseconds,
                static_cast<unsigned long long>(result.work.weightReadBytes),pass+1,passes,layers.first,layers.end,
                lanes.c_str());
            if (decode && expertBias()>0) {
                // Routing penalty: cumulative changed-pick counters (Target.hpp BiasCounters).
                const auto b=biasCounters();
                std::fprintf(stderr,"MEASURED bias penalty %.4f picks %llu changed %llu rows %llu changed_rows %llu\n",
                    double(expertBias()),static_cast<unsigned long long>(b.picks),static_cast<unsigned long long>(b.changed),
                    static_cast<unsigned long long>(b.rows),static_cast<unsigned long long>(b.changedRows));
            }
        }
        if (start && !mask && !restored) {
            const double end=awakeMilliseconds();
            auto bytes=rt.store.counters();
            auto overlap=[&](double a,double b) {
                double s=0;
                if (timing.gaps) for (auto gap:*timing.gaps)
                    s+=std::max(0.,std::min(b,gap.end)-std::max(a,gap.begin));
                return 1000*s;
            };
            double stall=0,readBatch=0,reissue=0,postread=0;
            // idle: GPU idle at the host steps of layers whose experts were waited for.
            double pickup=0,work=0,restart=0,idle=0;
            for (const auto &t:rt.store.hostSteps) {
                const double entered=t.returned-t.workSeconds;
                if (std::ranges::any_of(rt.store.waits,[&](const auto &w) {return w.returned==t.returned;}))
                    idle+=overlap(entered-t.pickupSeconds,t.returned+t.resumeSeconds);
                pickup+=overlap(entered-t.pickupSeconds,entered);
                work+=overlap(entered,t.returned);
                restart+=overlap(t.returned,t.returned+t.resumeSeconds);
            }
            for (auto w:rt.store.waits) {
                stall+=overlap(w.begin,w.end);
                reissue+=overlap(w.returned,w.resumed);
                postread+=overlap(w.end,w.returned);
                readBatch+=1000*(w.end-w.begin);
            }
            uint32_t n=0;
            for (auto range:intervals) n+=range.count;
            auto delta=[](uint64_t a,uint64_t b){return static_cast<unsigned long long>(a-b);};
            std::fprintf(stderr,
                "MEASURED ledger id %llu lanes %zu decode %d pos %u rows %u kept %u "
                "begin %.6f end %.6f wall %.6f prep %.6f graph %.6f submit %.6f "
                "busy %.6f kv %.6f attention %.6f gap %.6f spin %.6f stall %.6f state %.6f sample %.6f "
                "held %.6f runs %u miss %llu late %llu intime %llu batch %zu io %.6f "
                "resume %.6f postread %.6f idle %.6f proposal %.6f draftgpu %.6f score %.6f reject %.6f "
                "presubmit %.6f wake %.6f select %.6f ledger %.6f "
                "pickup %.6f work %.6f restart %.6f intervals %zu "
                "read %llu spec %llu used %llu ready %llu demand %llu hit %llu\n",
                static_cast<unsigned long long>(items.front().requestId),items.size(),int(decode),
                unsigned(items.front().logicalPosition),n,kept,start,end,end-start,
                graphStart-start,submit-graphStart,done-submit-1000*timing.gpuSeconds,
                targetGpuMs,0.0,0.0,1000*timing.gpuSeconds-targetGpuMs,timing.spinSeconds*1000,stall,stateMs,done?end-done-stateMs:0.,
                1000*timing.heldSeconds,timing.heldRuns,delta(bytes.misses,before.misses),delta(bytes.late,before.late),
                delta(bytes.inTime,before.inTime),rt.store.waits.size(),readBatch,
                reissue,postread,idle,draftMs,draftGpuMs,chooseMs,rejectMs,
                1000*timing.gpuBeginSeconds-submit,done-1000*timing.gpuEndSeconds,
                selectMs,rt.previousLedgerMs,pickup,work,restart,timing.gaps?timing.gaps->size():size_t(0),
                delta(bytes.read,before.read),delta(bytes.speculative,before.speculative),
                delta(bytes.used,before.used),delta(bytes.ready,before.ready),
                delta(bytes.demand,before.demand),delta(bytes.hit,before.hit));
            rt.previousLedgerMs=awakeMilliseconds()-end;
        }
#ifdef HY4_BACKEND_BENCHMARK
        if (!decode && !restored && ends() && items.size()==1) benchmark::prefix.capture(rt.kv,items.front());
#endif
        return steps;
    }
};

// The proposals of a decode pass: the chooser says how many to ask of each request, one drafter pass makes them, and the
// chooser takes those worth a row in the target's pass. They follow the anchor in the request's history.
void Runtime::propose(Ticket &ticket,std::span<const ModelBatchItem> items) {
    for (const auto &item:items) {
        auto &r=requests.at(item.requestId);
        r.history.push_back(r.anchor.value());
        r.proposals=0;
        // The TokenHistory rows of the pass's first layer are read while the drafter runs, the proposals' below.
        target.warmHistory(r.history,r.committed,1);
        uint32_t rows=1;
        if (config.draft && !r.masked && !r.serial)
            rows=std::max(1u,verifiable(r.committed,std::min({draftRows,r.limit-r.emitted-1,layout.nativeContextTokens-r.committed}),
                                        {target.shortAttentionLimit(),layout.slidingWindow}));
        ticket.asks.push_back({item.requestId,rows,r.committed});
    }
    ticket.asked=chooser.stageA(ticket.asks);
    std::vector<uint32_t> order;
    for (uint32_t i=0;i<items.size();++i) if (ticket.asked.rows[i]>1) order.push_back(i);
    if (order.empty()) return;
    std::ranges::stable_sort(order,std::greater{},[&](uint32_t i) {return ticket.asked.rows[i];});
    const auto began=Clock::now();
    std::vector<DraftLane> lanes;
    for (uint32_t i:order) {
        const auto &r=requests.at(items[i].requestId);
        const auto &s=slots.at(r.slot.value());
        lanes.push_back({{r.history,r.committed,0,ticket.asked.rows[i],s.page,s.index,s.pending,s.next,s.draftLists,s.sourceRow},
                         *r.anchor,s.previous,r.sample.draw(0).value_or(Hy4Draw{})});
    }
    CommandGraph graph;
    target.draft(graph,kv,lanes,proposals);
    ticket.draftGpuMs=1000*gpu.submitCommandAsync(graph.command()).wait().busySeconds;
    ticket.draftMs=std::chrono::duration<double,std::milli>(Clock::now()-began).count();
    ticket.drafted=true;
    std::vector<uint32_t> made(items.size());
    std::vector<std::span<const float>> chances(items.size());
    const auto proposal=[&](size_t lane,uint32_t j) {
        return static_cast<const uint32_t *>(proposals.contents())+2*(lane*(draftRows-1)+j);
    };
    for (size_t k=0;k<order.size();++k) {
        const uint32_t i=order[k];
        auto &r=requests.at(items[i].requestId);
        r.proposals=made[i]=ticket.asked.rows[i]-1;
        for (uint32_t j=0;j<made[i];++j) {
            const double logit=std::bit_cast<float>(proposal(k,j)[1]);
            r.chances[j]=float(std::isfinite(logit) ? 1/(1+std::exp(-logit)) : 0.0);
        }
        chances[i]=std::span<const float>(r.chances).first(made[i]);
    }
    const auto choosing=Clock::now();
    ticket.chosen=chooser.stageB(ticket.asks,ticket.asked,made,chances,ticket.draftMs);
    ticket.chooseMs=std::chrono::duration<double,std::milli>(Clock::now()-choosing).count();
    for (size_t k=0;k<order.size();++k) {
        const uint32_t i=order[k],taken=ticket.chosen.rows[i]-1;
        auto &r=requests.at(items[i].requestId);
        for (uint32_t j=0;j<taken;++j) {
            const uint32_t token=*proposal(k,j);
            if (token>=layout.vocabularySize) throw std::runtime_error("invalid DFly token");
            r.history.push_back(token);
        }
        target.warmHistory(r.history,r.committed+1,taken);
    }
}

std::unique_ptr<ModelBatchTicket> Runtime::submit(const BatchPlan &plan,
    std::span<const ModelBatchItem> items,std::function<void()> completion) {
    if (items.empty() || plan.pass>=plan.passes || (plan.kind!=WorkKind::Prefill && plan.passes!=1) ||
        plan.passes>layout.layers || !plan.pass!=!plan.layer || plan.layer+(plan.passes-plan.pass)>layout.layers)
        throw std::logic_error("invalid Hy4 command");
    auto ticket=std::make_unique<Ticket>(*this,plan,items);
    if (ticket->mask) return ticket;
    // The host's time since the last decode pass ended (0 after a prompt pass: that time is not a decode cost).
    if (ticket->decode && lastWasDecode)
        ticket->gapMs=std::max(0.0,std::chrono::duration<double,std::milli>(ticket->begin-lastDecodeEnd).count());
    bool boundary=false;
    for (const auto &item:items) {
        auto &r=requests.at(item.requestId);
        auto &s=slots.at(r.slot.value());
        // A prompt command's later passes find its rows in the history. A
        // command abandoned between its passes (PassCommand::yield) left
        // its rows there uncommitted: its lane starts them again.
        const bool begins=ticket->decode || !ticket->layers.first;
        if (!ticket->decode && begins && r.history.size()>r.committed) r.history.resize(r.committed);
        if (r.committed!=item.logicalPosition ||
            r.history.size()!=r.committed+(begins ? 0 : item.tokenCount))
            throw std::logic_error("misaligned Hy4 sequence");
        kv.writeEntries(item.pageTable,0,s.page);
        kv.writeIndexEntries(item.pageTable,0,s.index);
        boundary|=std::exchange(r.boundary,false);
        if (!ticket->decode && begins) {
            r.history.insert(r.history.end(),item.inputTokens.begin(),item.inputTokens.end());
            for (const auto &capture:item.stateCaptures)
                r.checkpoint=std::dynamic_pointer_cast<Boundary>(capture.reservation);
        }
    }
    if (ticket->decode) propose(*ticket,items);
    uint32_t rows=0;
    std::vector<Sequence> seq;
    for (const auto &item:items) {
        auto &r=requests.at(item.requestId);
        auto &s=slots.at(r.slot.value());
        const uint32_t n=r.history.size()-r.committed;
        ticket->intervals.push_back({ticket->decode?rows:uint32_t(seq.size()),n});
#ifdef HY4_BACKEND_BENCHMARK
        // The benchmark can restore a checksummed prefix on complete pages.
        // Always compute the terminal chunk and every emitted token normally.
        // In passes only the last restores: the earlier ones' work is
        // overwritten whole, and they consume nothing.
        if (!ticket->decode && ticket->ends() && items.size()==1 && r.history.size()<r.prompt &&
            benchmark::prefix.restore(kv,item)) {
            ticket->restored=true;
            r.boundary=true;
            return ticket;
        }
#endif
        if (!ticket->decode && ticket->prepareTail(r,s,item,s.draftLists)) return ticket;
        // A decode pass chooses a token after every row, a prompt's last one after its last.
        auto *how=static_cast<Hy4Draw *>(draws.contents())+ticket->intervals.back().row;
        if (ticket->decode) for (uint32_t j=0;j<n;++j) how[j]=r.sample.draw(r.committed+j+1).value_or(Hy4Draw{});
        else *how=r.sample.draw(r.history.size()).value_or(Hy4Draw{});
        seq.push_back({r.history,r.committed,rows,n,s.page,s.index,s.pending,s.next,s.draftLists,s.sourceRow});
        rows+=n;
        ticket->result.work.layerAttentionPairs+=uint64_t(n)*r.committed+uint64_t(n)*(n+1)/2;
    }
    ticket->result.work.attentionPairs=ticket->result.work.layerAttentionPairs*
        (ticket->layers.end-ticket->layers.first);
    if (ticket->start) ticket->graphStart=awakeMilliseconds();
    const auto lineage=items.size()==1?requests.at(items.front().requestId).lineage:0;

    const Chunk chunk{seq,rows,ticket->decode,boundary,false,lineage};
    // The GPU runs the first layers while the graph of the later ones is built. The command that ends the layers ends with
    // the choice of the tokens.
    CommandGraph graph;
    ticket->queuedAt=awakeMilliseconds();
    if (ticket->start) ticket->submit=ticket->queuedAt;
    auto next=target.parts(chunk,kv,hidden,logits,ticket->decode,ticket->layers.first,ticket->layers.end);
    bool choosing=ticket->ends();
    ticket->command=gpu.submitCommandPartsAsync([&] {
        graph=CommandGraph{};
        if (next(graph)) return graph.command();
        if (!std::exchange(choosing,false)) return metal::Command{};
        graph.add("hy4_choose",{logits,draws,choices},layout.vocabularySize/128,
                  {HY4_CHOICE_BLOCKS/8,ticket->decode ? rows : uint32_t(seq.size()),1});
        return graph.command();
    },std::move(completion));
    // a prompt chunk's first pass starts reading the next
    // chunk's TokenHistory rows, so that chunk's first pass finds them cached
    // and its host preparation stays short (the decoder's longest pause).
    if (!ticket->decode && plan.pass==0)
        for (auto &item:items) {
            auto &r=requests.at(item.requestId);
            const uint64_t from=r.history.size();
            if (from<r.promptTokens.size())
                target.prefetchHistory(r.promptTokens,from,
                    uint32_t(std::min<uint64_t>(r.promptTokens.size()-from,model::ExecutionLimits::prefillTokenBudget)));
        }
    return ticket;
}
} // namespace splash::hy4
