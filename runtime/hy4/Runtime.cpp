// Derived from Splash (Apache-2.0): runtime/model/Runtime.cpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#include "hy4/Activation.hpp"
#include "hy4/Runtime.hpp"
#ifdef HY4_BACKEND_BENCHMARK
#include "benchmarks/SavedPrefix.hpp"
#include "benchmarks/ReadLedger.hpp"
#include "benchmarks/RowSweep.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <thread>
#include "AwakeClock.hpp"
#include <cmath>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>

namespace splash::hy4 {
namespace {
// Measurement only: HY4_DRAFT_SLOW=F (F > 1) makes every drafter call F times as long on the wall by waiting
// (F - 1) x its measured time after it finished (the GPU idles meanwhile), so the chooser's draft term can be tested
// against a slower drafter. Unset or <= 1: no effect.
template<class Point> void slowDrafter(Point start) {
    static const double factor=[]{ const char *v=std::getenv("HY4_DRAFT_SLOW"); return v&&*v ? std::atof(v) : 1.0; }();
    if (factor<=1) return;
    const auto took=std::chrono::steady_clock::now()-start;
    std::this_thread::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(took*(factor-1)));
}
using Clock=std::chrono::steady_clock;
bool tracePassStats() {
    static const bool on=[]{const char *f=std::getenv("HY4_PASS_STATS");return f && std::string_view(f)=="1";}();
    return on;
}
// Use v2's own restricted search so that prices, posterior observations
// and the launched attention span all refer to the same choice.
void chooseAtSpan(NativeCycle &cycle,unsigned width) {
    // At history zero the complete short request fits inside 512 tokens.
    const auto span=cycle.history>width ? width : 0u;
    auto choice=cycle.adaptive->decide(cycle.history,cycle.cap,cycle.limit,span,
                                       RowChooserV2::Launch::Adaptive,cycle.quote);
    cycle.plan=choice.plan;
    cycle.window=choice.window;
    cycle.cost=RowChooserV2::price(cycle.history,cycle.window,cycle.quote);
    if (cycle.plan.paid && cycle.window!=span)
        throw std::logic_error("v2 changed the prescribed attention span");
}
}

// HY4_INDEX_PRICES selects the drafter column d[1..5] of the shared-index
// table. refreshed: isolated kernel medians. original: the dense
// in-engine table, unchanged. corrected (default): the dense in-engine entry
// at history zero plus the measured index-share kernel growth from zero.
// Target prices c and other time h are the dense entries in every mode.
unsigned Runtime::indexPriceMode() {
    const char *value=std::getenv("HY4_INDEX_PRICES");
    const std::string_view mode=value ? value : "";
    if (mode=="refreshed") return 0;
    if (mode=="original") return 1;
    if (mode.empty() || mode=="corrected") return 2;
    throw std::invalid_argument("HY4_INDEX_PRICES must be refreshed, original or corrected");
}

void Runtime::priceIndex(NativeCycle &cycle) {
    using Online=model::StepCosts::Online;
    const auto history=Online::bucket(cycle.history);
    const auto mode=indexPriceMode();
    auto [it,fresh]=indexQuotes.try_emplace({mode,history});
    auto &entry=it->second;
    if (fresh) {
        // M4 Pro medians.
        // Use the nearest measured history within the existing price buckets.
        // Keep the engine target and host costs. No window enters this search.
        entry.compiled=Online::compiled(history);
        auto &d=entry.compiled.front().d;
        using Row=std::array<double,5>;
        const auto measured=[](unsigned h) {
            return h==0 ? Row{3.719,4.785,5.902,7.218,8.418} :
                h==2048 ? Row{4.344,5.595,6.767,8.185,9.671} :
                h<18432 ? Row{4.350,5.610,6.746,8.230,9.655} :
                h<81920 ? Row{4.249,5.510,6.691,8.176,9.653} :
                          Row{4.328,5.601,6.731,8.220,9.684};
        };
        Row price=measured(history);
        if (mode==2) {
            const auto origin=Online::compiled(0).front().d;
            const auto zero=measured(0);
            for (unsigned k=0;k<price.size();++k) price[k]=origin[k+1]+price[k]-zero[k];
        }
        if (mode!=1) std::copy(price.begin(),price.end(),d.begin()+1);
    }
    if (cycle.prices && !entry.seeded) {
        cycle.prices->start(history,entry.compiled);
        entry.seeded=true;
    }
    cycle.quote=cycle.prices ? &cycle.prices->prices(history) : &entry.compiled;
    cycle.cost=cycle.quote->front();
}

Runtime::Runtime(MetalBackend &g,const Weights &w,Target &t,prefetch::ExpertStore &s,
                 kv::PageStorage &k,RuntimeConfig c)
    :gpu(g),costs(ops::draftCosts(g.capabilities())),layout(w.layout),target(t),store(s),kv(k),config(c),tails(c.tailBytes),elastic{&s},slots(c.lanes) {
    if (!c.lanes || c.lanes>model::ExecutionLimits::maximumBatchWidth || c.eos>=layout.vocabularySize)
        throw std::invalid_argument("Hy4 runtime configuration");
    printLedger=store.ledger;
    // Automatic pricing needs the normal wait callbacks even without logging.
    if (forecasts.adaptive()) store.ledger=true;
    // HY4_AHEAD_ADAPT needs the store's wait records too (not printed unless HY4_LEDGER).
    if (store.adapting()) store.ledger=true;
    // The 8-row default stays when HY4_NARROW_LATE widens the late product.
    decodeRows=std::min(metal::WeightPolicy::select(gpu.capabilities(),false).narrowLate,8u);
    if (auto flag=std::getenv("HY4_ENCODE_AHEAD")) encodeAhead=std::string_view(flag)=="1";
    if (auto flag=std::getenv("HY4_ENCODE_AHEAD_LANES")) encodeAheadLanes=std::string_view(flag)!="0";
    // up to the narrow width a pass of one row a lane runs the narrow products; more lanes (a build of
    // HY4_LANES above 8) run a one-row-a-lane pass of up to 16 rows on the wide ones, as 8 lanes x 2 rows do.
    const uint32_t laneWidth=SPLASH_MAXIMUM_BATCH_WIDTH>8u ? std::max<uint32_t>(decodeRows,SPLASH_MAXIMUM_BATCH_WIDTH) : decodeRows;
    if (c.lanes>laneWidth)
        throw std::invalid_argument("decode width above narrow product capacity");
    if (c.draft) {
        mode=draftMode(gpu.capabilities());
        draftRows=w.draft.block;
        if (draftRows<2 || draftRows>model::ExecutionLimits::targetVerifyRows)
            throw std::invalid_argument("invalid DFly2 block");
        auto limit=[](const char *name,uint32_t fallback,uint32_t minimum,uint32_t maximum) {
            const char *cap=std::getenv(name);
            if (!cap) return fallback;
            size_t used=0;
            const auto value=std::stoul(cap,&used);
            if (cap[used] || value<minimum || value>maximum)
                throw std::invalid_argument(std::string(name)+" outside the supported range");
            return static_cast<uint32_t>(value);
        };
        // E33's proposed schedule includes the anchor in each row cap.
        const auto rows=mode==DraftMode::Prefix?std::min(draftRows,4u):draftRows;
        neuralRows=limit("HY4_DRAFT_LIMIT",rows,2,draftRows);
        shortRows=limit("HY4_DRAFT_SHORT",neuralRows,2,neuralRows);
        success=limit("HY4_DRAFT_SUCCESS",1,1,shortRows-1);
        if (auto value=std::getenv("HY4_DRAFT_CUTOFF")) {
            size_t used=0;
            cutoff=std::stod(value,&used);
            if (value[used] || !(cutoff>=0 && cutoff<=1))
                throw std::invalid_argument("invalid draft cutoff");
        }
        draftRows=neuralRows;
        laneBound=draftRows;
    }
    passRows=decodePassRows(decodeRows,c.lanes,laneBound);
    passChooser=passChooserEnabled();
    // the chooser's models, seeded from measured passes
    // (draft/PassChooser.hpp), up to lanes x rows a lane.
    passRuleUsed=passRule(std::getenv("HY4_PASS_CHOOSER"));
    passWallModel=PassWallModel(c.lanes,c.lanes*laneBound);
    passLine=SplashLine(c.lanes,laneBound);
    if (const char *t=std::getenv("HY4_PASS_TRIM")) passTrim=std::string_view(t)=="1";
    // HY4_MODEL_BALANCE=S (tokens; default 0 = off since c4), the model chooser's balance span (modelBalance).
    if (const char *t=std::getenv("HY4_MODEL_BALANCE"); t && *t) {
        size_t used=0;
        modelBalanceSpan=std::stod(t,&used);
        if (t[used] || !(modelBalanceSpan>=0)) throw std::invalid_argument("HY4_MODEL_BALANCE must be a token count >= 0");
    }
    // HY4_SPLIT_TOTAL=table (default 8 until measured) or 8.
    if (const char *t=std::getenv("HY4_SPLIT_TOTAL"); t && *t) {
        const std::string_view v=t;
        if (v!="table" && v!="8") throw std::invalid_argument("HY4_SPLIT_TOTAL must be table or 8");
        splitTable=v=="table";
    }
    splitRowsByLanes.assign(c.lanes+1,0);
    splitRowsAt.assign(c.lanes+1,0);
    if (const char *t=std::getenv("HY4_PASS_FORCE_ROWS"); t && *t) {
        for (std::string_view v=t;!v.empty();) {
            const auto comma=v.find(',');
            const auto value=std::stoul(std::string(v.substr(0,comma)));
            if (value<1 || value>laneBound) throw std::invalid_argument("HY4_PASS_FORCE_ROWS entries must be 1 to the lane bound");
            forceRows.push_back(uint32_t(value));
            v=comma==std::string_view::npos ? std::string_view{} : v.substr(comma+1);
        }
        if (const char *e=std::getenv("HY4_PASS_FORCE_EVERY"); e && *e) forceEvery=std::max(1ul,std::stoul(e));
    }
    // Branch m: batched drafter on by default (unset or empty = on); HY4_DRAFT_BATCH=0 restores the per-lane path.
    {const char *t=std::getenv("HY4_DRAFT_BATCH"); batchDraftOn=!t || !*t || std::string_view(t)!="0";}
    if (const char *t=std::getenv("HY4_DRAFT_BATCH_CHECK")) draftCheck=batchDraftOn && std::string_view(t)=="1";
    // Check runs only: HY4_DRAFT2_CHECK=1 runs each batched draft with the plain forms and then with the
    // configured HY4_DRAFT_LANES / HY4_DRAFT_EMBED forms on the same inputs and compares their proposals and logits.
    if (const char *t=std::getenv("HY4_DRAFT2_CHECK")) draftFormCheck=batchDraftOn && std::string_view(t)=="1";
    // Index share is the default: the
    // drafter attends to the target's selected keys as DFly2 was trained.
    if (const auto *share=std::getenv("HY4_DRAFT_INDEX_SHARE"); c.draft) {
        if (!share || !*share) share="1";
        if (std::string_view(share)=="1")
            draftListBytes=w.draft.layers.size()*HY4_INDEX_LIST*sizeof(uint32_t);
        else if (std::string_view(share)!="0")
            throw std::invalid_argument("HY4_DRAFT_INDEX_SHARE must be 0 or 1");
    }
    auto buf=[&](size_t n){return gpu.allocateBuffer(n,metal::BufferStorage::Shared,"Hy4 lanes");};
    const size_t pages=(layout.nativeContextTokens+SPLASH_SPECULATIVE_SCRATCH_TOKENS+kv::kPageTokens-1)/kv::kPageTokens;
    for (auto &slot:slots) {
        slot.page=buf(pages*sizeof(SplashKvPage));
        slot.index=buf(pages*sizeof(SplashKvPage));
        slot.pending=buf(layout.indexPendingBytes());
        slot.next=buf(layout.indexPendingBytes()*draftRows);
        if (draftListBytes) slot.draftLists=buf(draftListBytes*draftRows);
        slot.previous=buf(layout.hiddenSize*activationBytes());
        slot.predictions=buf(8*draftRows);
    }
    logits=buf(c.lanes*draftRows*layout.vocabularySize*sizeof(float));
    hidden=buf(c.lanes*draftRows*layout.hiddenSize*activationBytes());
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
            lane.greedy=r.sampling.temperature==0;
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
    next={};
    auto &lane=requests.at(id);
    slots.at(lane.slot.value()).busy=false;
    lane.slot.reset();
    lane.checkpoint.reset();
}
void Runtime::end(uint64_t id) {
    adaptiveChooser.end(id);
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

void Runtime::select(Request &r,ModelStepResult &step,std::span<const float> scores) {
    if (r.masked && r.sample.mask.empty()) {
        r.waiting.assign(scores.begin(),scores.end());
        step.nextDecodeStage=DecodeStage::ApplyInitialMask;
        return;
    }
    const auto token=r.sample.next(scores);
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
    double draftWallMs=0,draftGpuMs=0;
    double start=0,graphStart=0,submit=0,encodeMs=0,queuedAt=0;
    bool prepared=false;
    Forecast *price=nullptr; // stable entry for this submitted command
    double draftStep=0,scoreMs=0;
    // the choice for this pass (chosen: the chooser
    // set its rows) and the measured drafting of it: wall from each lane's
    // drafter launch to its proposals, lanes that drafted, drafter proposals.
    PassChoice choice;
    bool chosen=false;
    // the model chooser's stage A expected commits (choice.expected is stage B's when stageB).
    double expectedA=-1;
    // this pass's asks, stage A and stage B plans (stage B: when somebody drafted), the host gap before it.
    bool adaptive=false,adaptiveB=false;
    std::vector<adaptive::Ask> asks;
    adaptive::Plan planA,planB;
    double gapMs=0;
    bool stageB=false;
    double draftMs=0;
    uint32_t draftLanes=0,draftProposals=0;
    uint32_t draftBatches=0; // DRAFT: drafter forwards that took several lanes
    prefetch::StoreCounters before;
    uint32_t draftedRows=0,cap=0;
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
            if (r.printLedger) {
                start=awakeMilliseconds();
                before=r.store.counters();
            }
         }
    bool ready() const noexcept override {return mask || restored || command.ready();}
    // Only a terminal prefill can consume a saved strip. Its output pages
    // are private, and start after the immutable, restored KV chain.
    bool prepareTail(Request &r,Slot &slot,const ModelBatchItem &item,const MetalBuffer &lists) {
        if (!rt.config.tailBytes || r.resuming || r.history.size()!=r.prompt ||
            item.pageSources || items.size()!=1) return false;
        auto b=r.checkpoint.lock();
        if (!b || b->slot || b->position>=r.prompt || r.prompt-b->position>rt.config.tileRows ||
            b->position<r.committed) return false;
        const auto end=(r.prompt+kv::kPageTokens-1)/kv::kPageTokens;
        if (end>item.pageTable.size()) return false;
        for (size_t j=b->position/kv::kPageTokens;j<end;++j) {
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
        tail=std::move(b);
        const auto suffix=std::span(r.history).subspan(tail->position);
        if (tail->position==r.committed && rt.tails.restore(tail,suffix,pieces)) {
            restored=true;
            // The following decode is now the expert store's first step.
            r.boundary=true;
        }
        return restored;
    }
    model::CommandSample sample() const noexcept override {return result;}
    std::vector<ModelStepResult> wait() override {
        metal::CommandTiming timing;
        if (!mask && !restored) timing=command.wait();
        const double targetGpuMs=timing.busySeconds*1000;
        NativeCycle *pricedCycle=nullptr;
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
                    rt.select(r,step,r.waiting);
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
                        rt.select(r,step,scores(j));
                        if (start) selectMs+=awakeMilliseconds()-selectBegin;
                        if (j) ++accepted;
                    }
                    step.acceptedDraftTokens=accepted;
                    if (rt.mode==DraftMode::Prefix && r.greedy && !r.masked && !r.serial && items.size()==1)
                        r.depth.observe(accepted,rt.success);
                    if (auto *cycle=r.draftBudget.pendingNative()) {
#ifdef HY4_BACKEND_BENCHMARK
                        if (std::getenv("HY4_DRAFT_STATS"))
                            std::fprintf(stderr,"MEASURED prediction id %llu position %u rows %u expected %.7f accepted %u target %.6f window %u paid %u history %u drafter %.6f other %.6f\n",
                                static_cast<unsigned long long>(item.requestId),r.committed,count,cycle->plan.expected,accepted,
                                cycle->cost.c[count],cycle->window,cycle->plan.paid,cycle->history,
                                cycle->cost.d[cycle->plan.paid],cycle->cost.h);
#endif
                        std::optional<bool> boundaryHit;
                        if (cycle->adaptive && accepted+1==count && accepted<cycle->plan.paid && r.anchor) {
                            auto *pairs=static_cast<const uint32_t *>(slot.predictions.contents());
                            boundaryHit=pairs[2*accepted]==*r.anchor;
                        }
                        cycle->finish(count,accepted,boundaryHit);
                        if (cycle->prices) pricedCycle=cycle;
                    }
                    else if (rt.config.draft && !r.serial && !r.masked && items.size()==1 &&
                        usesCostGate(rt.mode)) {
                        if (rt.mode==DraftMode::Priced)
                            r.draftBudget.observeWork(draftedRows,count,accepted+1,rt.costs);
                        else
                            r.draftBudget.observe(std::chrono::duration<double,std::milli>(Clock::now()-begin).count(),
                                                  accepted+1,rt.mode==DraftMode::Feedback);
                    }
                    static const bool traceRounds=[]{
                        const char *flag=std::getenv("HY4_DRAFT_STATS");
                        return flag && std::string_view(flag)=="1";
                    }();
                    if (traceRounds && !r.serial && !r.masked && rt.config.draft && items.size()==1) {
                        auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
                        std::fprintf(stderr,"MEASURED round request %llu position %u draft %u verify %u accepted %u "
                            "draft_gpu_ms %.5f draft_wall_ms %.5f target_gpu_ms %.5f wall_ms %.5f read %llu "
                            "cap %u\n",
                            static_cast<unsigned long long>(item.requestId),r.committed,draftedRows,count,accepted,
                            draftGpuMs,draftWallMs,targetGpuMs,elapsed,
                            static_cast<unsigned long long>(rt.store.counters().read-reads),cap);
                        if (draftedRows && usesConfidence(rt.mode)) {
                            auto *pairs=static_cast<const uint32_t *>(slot.predictions.contents());
                            for (uint32_t j=1;j<draftedRows;++j) {
                                auto p=1./(1.+std::exp(-double(std::bit_cast<float>(pairs[2*j-1]))));
                                std::fprintf(stderr,"MEASURED confidence depth %u probability %.7f verified %d eligible %d accepted %d\n",
                                    j,p,j<count,j<count && j<=accepted+1,j<=accepted);
                            }
                        }
                    }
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
                if (tail) {
                    auto suffix=std::span(r.history).subspan(tail->position);
                    if (!restored) rt.tails.save(tail,suffix,pieces);
                    if (std::getenv("HY4_TAIL_STATS"))
                        std::fprintf(stderr,"MEASURED prompt_tail request %llu rows %zu hit %u bytes %zu\n",
                            static_cast<unsigned long long>(item.requestId),suffix.size(),
                            unsigned(restored),rt.tails.bytes());
                }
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
                rt.select(r,step,scores(0));
            } catch (const std::domain_error &e) {
                step.failure=e.what();
            }
        }
        if (!mask && !restored) {
            if (decode && rt.config.trace && rt.config.trace->byRow)
                for (size_t i=0;i<items.size();++i) {
                    const auto [row,count]=intervals.at(i);
                    for (uint32_t j=0;j<count;++j)
                        rt.config.trace->label(row+j,items[i].requestId,items[i].logicalPosition+j,j);
                }
            // Layer 0 is dense: a pass of it alone routes nothing.
            if (layers.end>1) rt.store.commit(kept,rt.config.trace,layers.end);
        }
        result.work.weightReadBytes=rt.store.counters().read-reads;
        result.wallMilliseconds=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        if (!mask) {rt.lastWasDecode=decode && !restored; rt.lastDecodeEnd=Clock::now();}
        if (decode && !mask && !restored && rt.passChooser) {
            uint32_t total=0,commits=0;
            for (size_t i=0;i<items.size();++i) {
                total+=intervals.at(i).count;
                commits+=1+steps[i].acceptedDraftTokens;
            }
            // By cause, not a price sample: a request's first decode pass
            // (it follows the prefill) and a pass whose GPU start waited
            // more than a quarter of its wall behind other work.
            bool first=false;
            for (const auto &item:items) {
                auto found=rt.requests.find(item.requestId);
                if (found!=rt.requests.end() && !found->second.decodePasses++) first=true;
            }
            const double waited=1000*timing.gpuBeginSeconds-queuedAt;
            const bool sample=total && !first && !(waited>0.25*result.wallMilliseconds);
            double passes=0;
            for (size_t i=0;i<items.size();++i)
                passes+=PassWallModel::passes(items[i].logicalPosition,intervals.at(i).count);
            uint32_t widest=0;
            for (size_t i=0;i<items.size();++i) widest=std::max(widest,intervals.at(i).count-1);
            if (adaptive && asks.size()==items.size()) {
                // the pass's outcome into the adaptive chooser (labels, prices, probe verdict).
                const size_t n=items.size();
                std::vector<uint32_t> drafted(n,0),verified(n,0),accepted(n,0);
                std::vector<std::span<const float>> conf(n);
                uint32_t sv=0,sd=0,sa=0,dl=0;
                for (size_t i=0;i<n;++i) {
                    auto found=rt.requests.find(items[i].requestId);
                    if (found==rt.requests.end()) continue;
                    auto &q=found->second;
                    drafted[i]=adaptiveB ? q.modelDrafted : 0;
                    verified[i]=intervals.at(i).count-1;
                    accepted[i]=steps[i].acceptedDraftTokens;
                    if (drafted[i]) conf[i]=std::span<const float>(q.modelRaw.data(),drafted[i]);
                    sv+=verified[i]; sd+=drafted[i]; sa+=accepted[i]; dl+=drafted[i]>0;
                }
                const double idle=std::max(0.0,1000*timing.gpuSeconds-targetGpuMs);
                rt.adaptiveChooser.observe(asks,planA,drafted,verified,accepted,conf,result.wallMilliseconds,draftMs,idle,
                                           gapMs,sample);
                for (size_t i=0;i<n;++i)
                    if (auto found=rt.requests.find(items[i].requestId);found!=rt.requests.end()) found->second.modelDrafted=0;
                if (tracePassStats()) {
                    // Predicted (stage B's plan when the drafter ran, else stage A's; the drafter's term from stage A)
                    // against measured, by term; expected against realised accepted drafts.
                    const auto &pb=adaptiveB ? planB : planA;
                    // Labels this pass gave by depth: hard (verified, the row before accepted) and soft (cut by stage
                    // B while the chain reached it: its calibrated chance).
                    std::array<unsigned,5> hard{};
                    std::array<unsigned,5> soft{};
                    for (size_t i=0;i<n;++i) {
                        const uint32_t v=std::min(verified[i],drafted[i]),k=std::min(accepted[i],v);
                        for (uint32_t j=0;j<v && j<=k && j<5;++j) ++hard[j];
                        if (k==v) for (uint32_t j=v;j<drafted[i] && j<5;++j) ++soft[j];
                    }
                    std::fprintf(stderr,"MEASURED adaptive labels hard %u,%u,%u,%u,%u soft %u,%u,%u,%u,%u\n",
                        hard[0],hard[1],hard[2],hard[3],hard[4],soft[0],soft[1],soft[2],soft[3],soft[4]);
                    std::fprintf(stderr,"MEASURED adaptive pass lanes %zu real %u verified %u drafted %u draft_lanes %u "
                        "pred_model %.3f pred_draft %.3f pred_wait %.3f model %.3f draft %.3f wait %.3f gap %.3f wall %.3f "
                        "expected_a %.3f expected_b %.3f accepted %u probe %d bootstrap %d sample %d period %u bucket %u\n",
                        n,uint32_t(n),sv,sd,dl,pb.price.model,planA.price.draft,pb.price.wait,
                        std::max(0.0,result.wallMilliseconds-draftMs-idle)+gapMs,draftMs,idle,gapMs,result.wallMilliseconds,
                        planA.expected-double(n),pb.expected-double(n),sa,int(planA.probe),int(planA.bootstrap),int(sample),
                        rt.adaptiveChooser.period(),planA.bucket);
                }
            } else {
            if (sample) rt.passWallModel.observe(uint32_t(items.size()),total,draftLanes,draftProposals,widest,passes,
                                                 result.wallMilliseconds,draftMs);
            // Splash's line counts every committing pass (a stall at twice
            // its price at most).
            if (total) rt.passLine.observe(uint32_t(items.size()),total,commits,result.wallMilliseconds);
            }
            // the model's learning: calibration labels (verified drafts up to and including the first
            // rejection, at the decile of the drafter's probability), each request's correction, and the
            // predicted against realised accepted drafts of this pass.
            const bool model=rt.passRuleUsed==PassRule::Model && stageB;
            double predictedAccepted=0;
            uint32_t realisedAccepted=0;
            if (model) rt.acceptCalibration.decay();
            for (size_t i=0;i<items.size();++i) {
                auto found=rt.requests.find(items[i].requestId);
                if (found==rt.requests.end()) continue;
                const uint32_t verified=intervals.at(i).count-1, accepted=steps[i].acceptedDraftTokens;
                auto &q=found->second;
                q.passModel.observe(verified,accepted);
                q.passChosen=UINT32_MAX;
                if (!model) continue;
                const uint32_t v=std::min(verified,q.modelDrafted);
                for (uint32_t j=1;j<=v && j<=accepted+1;++j)
                    rt.acceptCalibration.label(AcceptCalibration::bucket(q.modelRaw[j-1]),j-1,j<=accepted);
                q.modelCorrection.observe(v,accepted,std::span<const float>(q.modelBase.data(),v));
                q.modelChosen.observe(q.modelDrafted,accepted,rt.acceptCalibration);
                for (uint32_t j=0;j<v;++j) predictedAccepted+=q.modelP[j];
                realisedAccepted+=accepted;
            }
            static const bool tracePass=[]{const char *f=std::getenv("HY4_PASS_STATS");return f && std::string_view(f)=="1";}();
            // Model error per pass: predicted (at choice) against measured.
            // predicted_a = stage A's expected commits (model), predicted_accepted = stage B's expected
            // accepted drafts over the verified rows, accepted = realised.
            if (tracePass && chosen && !adaptive)
                std::fprintf(stderr,"MEASURED chooser pass rule %s lanes %zu rows %u chosen_rows %u k %u draft_lanes %u draft_rows %u predicted_wall %.3f wall %.3f draft_ms %.3f predicted_commits %.3f commits %u sample %d explore %d floor %.4f passes %.2f predicted_a %.3f predicted_accepted %.3f accepted %u\n",
                    rt.passRuleUsed==PassRule::Model?"model":rt.passRuleUsed==PassRule::Argmax?"argmax":"splash",
                    items.size(),total,choice.total,choice.extra,
                    draftLanes,draftProposals,choice.wall,result.wallMilliseconds,draftMs,choice.expected,commits,
                    int(sample),int(choice.explore),choice.floor,passes,model?expectedA:-1.0,predictedAccepted,realisedAccepted);
        }
        // HY4_PASS_STATS=1: every drafted lane of a decode pass of several lanes: verified and accepted
        // drafts and the drafter's probabilities (calibration data, any rule).
        if (decode && !mask && !restored && items.size()>1)
            for (size_t i=0;i<items.size();++i) {
                auto found=rt.requests.find(items[i].requestId);
                if (found==rt.requests.end() || !found->second.modelDrafted) continue;
                auto &q=found->second;
                if (tracePassStats()) {
                    std::string ps;
                    for (uint32_t j=0;j<q.modelDrafted;++j) {
                        char b[16];
                        std::snprintf(b,sizeof b,"%s%.4f",j?",":"",double(q.modelRaw[j]));
                        ps+=b;
                    }
                    std::fprintf(stderr,"MEASURED modelconf id %llu verified %u accepted %u p %s\n",
                        static_cast<unsigned long long>(items[i].requestId),intervals.at(i).count-1,
                        steps[i].acceptedDraftTokens,ps.c_str());
                }
                q.modelDrafted=0;
            }
        // HY4_PASS_STATS=1: one line per model
        // pass with its lanes and rows. No effect on the computation.
        static const bool tracePasses=[]{
            const char *flag=std::getenv("HY4_PASS_STATS");
            return flag && std::string_view(flag)=="1";
        }();
        if (tracePasses && !mask && !restored) {
            uint32_t rows=0;
            std::string lanes;
            for (size_t i=0;i<items.size();++i) {
                const auto count=intervals.at(i).count;
                rows+=count;
                lanes+=" "+std::to_string(items[i].requestId)+":"+std::to_string(count)+":"+
                       std::to_string(steps[i].acceptedDraftTokens);
            }
            std::fprintf(stderr,"MEASURED pass kind %s lanes %zu rows %u target_gpu_ms %.5f draft_gpu_ms %.5f wall_ms %.5f read %llu pass %u/%u layers %u-%u draft_batches %u items%s\n",
                decode?"decode":"prefill",items.size(),rows,targetGpuMs,draftGpuMs,result.wallMilliseconds,
                static_cast<unsigned long long>(result.work.weightReadBytes),pass+1,passes,layers.first,layers.end,
                draftBatches,lanes.c_str());
            if (decode && expertBias()>0) {
                // Routing penalty: cumulative changed-pick counters (Target.hpp BiasCounters).
                const auto b=biasCounters();
                std::fprintf(stderr,"MEASURED bias penalty %.4f picks %llu changed %llu rows %llu changed_rows %llu\n",
                    double(expertBias()),static_cast<unsigned long long>(b.picks),static_cast<unsigned long long>(b.changed),
                    static_cast<unsigned long long>(b.rows),static_cast<unsigned long long>(b.changedRows));
            }
        }
        if (pricedCycle)
            pricedCycle->observeCost(targetGpuMs,draftGpuMs,result.wallMilliseconds);
        // HY4_AHEAD_ADAPT: the decode pass's store stall (the miss waits that left the GPU idle, as the
        // ledger's 'stall'; the whole wait where no GPU gaps were recorded) teaches the read-ahead depth.
        if (decode && !mask && !restored && rt.store.adapting()) {
            double stallMs=0;
            for (auto w:rt.store.waits) {
                if (!timing.gaps) { stallMs+=1000*(w.end-w.begin); continue; }
                for (auto gap:*timing.gaps) stallMs+=1000*std::max(0.,std::min(w.end,gap.end)-std::max(w.begin,gap.begin));
            }
            rt.store.aheadPass(stallMs);
        }
        if ((start || (price && price->adaptive())) && !mask && !restored) {
            const double end=awakeMilliseconds();
            auto bytes=rt.store.counters();
            auto overlap=[&](double a,double b) {
                double s=0;
                if (timing.gaps) for (auto gap:*timing.gaps)
                    s+=std::max(0.,std::min(b,gap.end)-std::max(a,gap.begin));
                return 1000*s;
            };
            double stall=0,copy=0,workers=0,copies=0,readBatch=0,reissue=0,postread=0;
            double pickup=0,work=0,restart=0;
            for (const auto &t:rt.store.hostSteps) {
                const double entered=t.returned-t.workSeconds;
                pickup+=overlap(entered-t.pickupSeconds,entered);
                work+=overlap(entered,t.returned);
                restart+=overlap(t.returned,t.returned+t.resumeSeconds);
            }
            for (auto w:rt.store.waits) {
                stall+=overlap(w.begin,w.end);
#ifdef HY4_BACKEND_BENCHMARK
                if (decode) benchmark::reads::idle.push_back(overlap(w.begin,w.end));
#endif

                reissue+=overlap(w.returned,w.resumed);
                postread+=overlap(w.end,w.returned);
                copy+=overlap(w.copyStart,w.copyEnd);
                workers+=w.worker*1000;
                copies+=w.copies*1000;
                readBatch+=1000*(w.end-w.begin);
            }
            const double gap=1000*timing.gpuSeconds-targetGpuMs;
            const double predicted=1000*timing.forecastSeconds;
            if (price) price->observe(gap,reissue,predicted);
            if (!start) return steps; // decode with automatic pricing and no printed ledger
            uint32_t n=0;
            for (auto range:intervals) n+=range.count;
            auto delta=[](uint64_t a,uint64_t b){return static_cast<unsigned long long>(a-b);};
            std::fprintf(stderr,
                "MEASURED ledger id %llu lanes %zu decode %d pos %u rows %u kept %u "
                "begin %.6f end %.6f wall %.6f prep %.6f graph %.6f submit %.6f "
                "busy %.6f kv %.6f attention %.6f gap %.6f spin %.6f stall %.6f copy %.6f state %.6f sample %.6f "
                "held %.6f runs %u miss %llu batch %zu io %.6f workers %.6f copies %.6f "
                "resume %.6f postread %.6f proposal %.6f draftgpu %.6f score %.6f reject %.6f "
                "prepared %d encode %.6f presubmit %.6f wake %.6f select %.6f ledger %.6f "
                "pickup %.6f work %.6f restart %.6f intervals %zu "
                "forecast %.6f read %llu spec %llu used %llu ready %llu demand %llu hit %llu\n",
                static_cast<unsigned long long>(items.front().requestId),items.size(),int(decode),
                unsigned(items.front().logicalPosition),n,kept,start,end,end-start,
                graphStart-start,submit-graphStart,done-submit-1000*timing.gpuSeconds,
                targetGpuMs,1000*timing.kvSeconds,1000*timing.attentionSeconds,1000*timing.gpuSeconds-targetGpuMs,timing.spinSeconds*1000,stall,copy,stateMs,done?end-done-stateMs:0.,
                1000*timing.heldSeconds,timing.heldRuns,delta(bytes.misses,before.misses),rt.store.waits.size(),readBatch,workers,copies,
                reissue,postread,draftStep,draftGpuMs,scoreMs,rejectMs,
                int(prepared),encodeMs,1000*timing.gpuBeginSeconds-submit,done-1000*timing.gpuEndSeconds,
                selectMs,rt.previousLedgerMs,pickup,work,restart,timing.gaps?timing.gaps->size():size_t(0),
                predicted,delta(bytes.read,before.read),delta(bytes.speculative,before.speculative),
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

// the rows of each lane of a decode pass of several lanes, by the
// rule HY4_PASS_CHOOSER names (draft/PassChooser.hpp): splash (Splash's floor
// on each row's chance from an online line per lane count) or argmax
// (expected commits / expected wall over every prefix of the ranked rows,
// every 16th choice one ranked row more or, alternately, one fewer). Bound: min(32, lanes x laneBound).
std::vector<uint32_t> Runtime::chooseLaneRows(std::span<const ModelBatchItem> items,uint32_t maxBlock) {
    const size_t n=items.size();
    std::vector<uint32_t> cap(n,1);
    std::vector<uint64_t> history(n);
    std::vector<const PassAcceptance *> models(n);
    for (size_t i=0;i<n;++i) {
        const auto &r=requests.at(items[i].requestId);
        models[i]=&r.passModel;
        history[i]=items[i].logicalPosition;
        if (r.masked || r.serial || !config.draft) continue;
        cap[i]=std::min({maxBlock,neuralRows,r.limit-r.emitted-1,layout.nativeContextTokens-r.committed});
        cap[i]=std::max(cap[i],1u);
    }
    ++passChoices;
    if (passRuleUsed==PassRule::Adaptive) {
        // Adaptive stage A: rows each request asks the drafter for (draft/AdaptiveChooser.hpp).
        adaptiveAsks.resize(n);
        for (size_t i=0;i<n;++i) adaptiveAsks[i]={items[i].requestId,cap[i],uint32_t(items[i].logicalPosition)};
        adaptivePlan=adaptiveChooser.stageA(adaptiveAsks);
        lastChoice=PassChoice{};
        lastChoice.rows=adaptivePlan.rows;
        lastChoice.total=adaptivePlan.real+adaptivePlan.proposals;
        lastChoice.extra=adaptivePlan.proposals;
        lastChoice.draftLanes=adaptivePlan.drafting;
        lastChoice.expected=adaptivePlan.expected;
        lastChoice.wall=adaptivePlan.price.total();
        lastChoice.explore=adaptivePlan.probe || adaptivePlan.bootstrap;
        for (size_t i=0;i<n;++i) requests.at(items[i].requestId).passChosen=lastChoice.rows[i]-1;
        return lastChoice.rows;
    }
    // argmax's bound is the geometry only (lanes x rows a lane); splash keeps Splash's store round.
    const uint32_t bound=passRuleUsed==PassRule::Argmax ? uint32_t(n)*laneBound
        : passRuleUsed==PassRule::Model ? std::min(kModelRowBound,uint32_t(n)*laneBound)
        : std::min(kPassStoreRound,uint32_t(n)*laneBound);
    if (passRuleUsed==PassRule::Model) {
        // Model chooser, stage A: P_r(j) = product of r's realised conditional rates of drafted rows (RequestChosen).
        std::vector<ModelLane> lanes(n);
        const uint32_t most=modelMostLeft();
        for (size_t i=0;i<n;++i) {
            const auto &r=requests.at(items[i].requestId);
            lanes[i].weight=modelBalance(r.limit>r.emitted ? r.limit-r.emitted : 0,most,modelBalanceSpan);
            lanes[i].cap=std::min<uint32_t>(cap[i],uint32_t(lanes[i].chance.size()));
            double c=1;
            for (uint32_t j=1;j<lanes[i].cap;++j) {
                c*=std::min(0.995,r.modelChosen.rate(j-1,acceptCalibration.chosenRate(j-1)));
                lanes[i].chance[j]=c;
            }
        }
        // No exploration (c1 explored one row past the best every 64th choice: 4 passes of 276 at 2,048 N=16, each
        // a drafter forward for one row; the table is measured offline instead).
        lastChoice=chooseModel(lanes,passWallModel,bound,std::nullopt,false);
    } else if (passRuleUsed==PassRule::Argmax)
        // Every 16th choice explores, alternately one row up and one down.
        // every 64th choice (offset 40) the no-draft shape.
        lastChoice=choosePassRows(models,cap,history,passWallModel,bound,
                                  passChoices%32==16,passChoices%32==0,passChoices%64==40);
    else lastChoice=chooseSplash(models,cap,passLine,bound);
    const auto &chosen=lastChoice.rows;
    for (size_t i=0;i<n;++i) requests.at(items[i].requestId).passChosen=chosen[i]-1;
    for (size_t i=0;i<n;++i) (chosen[i]<cap[i]?passStopPrice:passStopAvailable)++;
    static const bool trace=[]{const char *f=std::getenv("HY4_PASS_STATS");return f && std::string_view(f)=="1";}();
    if (trace) {
        std::string lanes,ids;
        for (size_t i=0;i<n;++i) {
            lanes+=" "+std::to_string(chosen[i])+"/"+std::to_string(cap[i]);
            ids+=(i?",":"")+std::to_string(items[i].requestId);
        }
        // expected: predicted committed tokens; wall: predicted pass wall ms;
        // k: drafting rows taken of the ranked candidates; floor: splash's
        // (-1 for argmax); ids pair the line with its pass.
        std::fprintf(stderr,"MEASURED choice total %u expected %.3f wall %.3f explore %d ids %s k %u candidates %u draft_lanes %u floor %.4f draft_entry %.3f history_k %.4f per_ms %.5f lanes%s\n",
            lastChoice.total,lastChoice.expected,lastChoice.wall,int(lastChoice.explore),ids.c_str(),
            lastChoice.extra,lastChoice.candidates,lastChoice.draftLanes,lastChoice.floor,passWallModel.draftEntry(),
            passWallModel.historyK(),lastChoice.expected/lastChoice.wall,lanes.c_str());
    }
    return chosen;
}

// Model chooser, stage B (see PassChooser.hpp): after the batched drafter, the rows of every lane from this step's
// confidences. The drafter's j-th probability (sigmoid of its logit, a conditional acceptance) goes through the
// shared calibration (decile x position), the product gives the shared estimate P(j) (recorded for learning and
// for stage A's survival), times the request's correction (capped at 0.995, non-increasing) gives P_r(j). The
// drafter's measured wall is a constant of the pass.
// the most tokens any request the runtime holds has left (modelBalance).
uint32_t Runtime::modelMostLeft() const {
    uint32_t most=0;
    for (const auto &[id,r]:requests) if (r.limit>r.emitted) most=std::max(most,r.limit-r.emitted);
    return most;
}

PassChoice Runtime::modelStageB(std::span<Request *const> lanes,std::span<const uint32_t> blocks,
                                std::span<const MetalBuffer *const> predictions,double draftMs) {
    const size_t n=lanes.size();
    std::vector<ModelLane> m(n);
    const uint32_t most=modelMostLeft();
    for (size_t i=0;i<n;++i) {
        auto &r=*lanes[i];
        m[i].weight=modelBalance(r.limit>r.emitted ? r.limit-r.emitted : 0,most,modelBalanceSpan);
        m[i].cap=std::clamp<uint32_t>(blocks[i],1,uint32_t(m[i].chance.size()));
        r.modelDrafted=0;
        if (m[i].cap<2 || !predictions[i]) continue;
        const auto *pairs=static_cast<const uint32_t *>(predictions[i]->contents());
        double base=1,chance=1;
        r.modelDrafted=m[i].cap-1;
        for (uint32_t j=1;j<m[i].cap;++j) {
            const double logit=std::bit_cast<float>(pairs[2*j-1]);
            const double p=std::isfinite(logit) ? 1/(1+std::exp(-logit)) : 0.0;
            base*=acceptCalibration.rate(AcceptCalibration::bucket(p),j-1);
            chance=std::min(chance,std::min(0.995,base*r.modelCorrection.factor(j-1)));
            r.modelRaw[j-1]=float(p);
            r.modelBase[j-1]=float(base);
            r.modelP[j-1]=float(chance);
            m[i].chance[j]=chance;
            acceptCalibration.drafted(j,base);
        }
    }
    return chooseModel(m,passWallModel,std::min(kModelRowBound,uint32_t(n)*laneBound),draftMs,false);
}

std::unique_ptr<ModelBatchTicket> Runtime::submit(const BatchPlan &plan,
    std::span<const ModelBatchItem> items,std::function<void()> completion) {
    if (items.empty() || plan.pass>=plan.passes || (plan.kind!=WorkKind::Prefill && plan.passes!=1) ||
        plan.passes>layout.layers || !plan.pass!=!plan.layer || plan.layer+(plan.passes-plan.pass)>layout.layers)
        throw std::logic_error("invalid Hy4 command");
    auto ticket=std::make_unique<Ticket>(*this,plan,items);
    Pending prepared=std::exchange(next,Pending{});
    if (ticket->mask) return ticket;
    // the host gap since the previous decode pass ended (0 after a prompt pass: that time is not a decode cost).
    if (ticket->decode && lastWasDecode)
        ticket->gapMs=std::max(0.0,std::chrono::duration<double,std::milli>(ticket->begin-lastDecodeEnd).count());
    if (ticket->decode && forecasts.adaptive()) {
        // One decision for the whole pass. For a joined batch use the
        // longest history. A returning single lane starts with its winner.
        uint32_t history=0;
        for (const auto &item:items) history=std::max(history,uint32_t(item.logicalPosition));
        const bool first=items.size()==1 && history==requests.at(items.front().requestId).prompt;
        ticket->price=&forecasts.select(model::StepCosts::Online::bucket(history),
                                        store.state().capBytes,first);
    }
    auto &forecast=ticket->price ? *ticket->price : forecasts.fixed();
    bool boundary=false;
    // The last narrow expert product and vector trunk must cover the
    // whole decode batch. A neighbour must not turn verification into
    // a wide prompt matrix product.
    // With HY4_DECODE_ROWS above it, a lane keeps up to the narrow width of
    // its own rows and the pass total may pass the narrow width.
    // R11: one request may verify up to its verify bound; several share the
    // pass total (passRows) unless the pass chooser prices each lane.
    // HY4_PASS_FORCE_ROWS (measurement only) fixes every lane's rows of this decode pass.
    const uint32_t forceAll=ticket->decode && !forceRows.empty()
        ? forceRows[(forcePasses++/forceEvery)%forceRows.size()] : 0;
    uint32_t splitBlock=0;
    if (ticket->decode && !forceAll && !passChooser && splitTable && items.size()>1 &&
        items.size()<splitRowsByLanes.size()) {
        // rows a request from the price table, decided once per lane count, again every 64 passes.
        const uint32_t n=uint32_t(items.size());
        ++splitPasses;
        if (!splitRowsByLanes[n] || splitPasses-splitRowsAt[n]>=64) {
            double rate=0;
            const uint32_t r=splitTableRows(n,laneBound,passWallModel,&rate);
            static const bool trace=[]{const char *f=std::getenv("HY4_PASS_STATS");return f && std::string_view(f)=="1";}();
            if (trace && r!=splitRowsByLanes[n])
                std::fprintf(stderr,"MEASURED split total lanes %u rows_a_request %u total %u per_ms %.5f\n",n,r,n*r,rate);
            splitRowsByLanes[n]=r;
            splitRowsAt[n]=splitPasses;
        }
        splitBlock=splitRowsByLanes[n];
    }
    const uint32_t maxBlock=forceAll ? forceAll : items.size()==1 ? laneBound
        : splitBlock ? splitBlock : std::clamp<uint32_t>(passRows/uint32_t(items.size()),1,laneBound);
    uint32_t rows=0;
    std::vector<Sequence> seq;
    std::vector<uint32_t> laneRows;
    if (forceAll) laneRows.assign(items.size(),forceAll);
    else if (ticket->decode && passChooser && (items.size()>1 || adaptiveRule())) {
        laneRows=chooseLaneRows(items,maxBlock);
        ticket->choice=lastChoice;
        ticket->chosen=true;
        if (adaptiveRule()) {
            ticket->adaptive=true;
            ticket->asks=adaptiveAsks;
            ticket->planA=adaptivePlan;
        }
    }
    size_t laneIndex=0;
    // HY4_ENCODE_AHEAD_LANES=1: the pass of several lanes encoded while the previous one ran is used when
    // it has the same lanes in the same order, each one row on (no drafting: maxBlock 1), at the positions,
    // page tables and bindings it was encoded for. Its page-table entries are those already written.
    bool lanesPrepared=encodeAheadLanes && ticket->decode && items.size()>1 && prepared.start &&
        prepared.lanes.size()==items.size() &&
        ((maxBlock==1 && laneRows.empty()) || (!laneRows.empty() && std::ranges::all_of(laneRows,[](uint32_t x){return x==1;}))) &&
        (!forceAll || forceAll==1) &&
        prepared.predict==forecast.enabled() && prepared.bindings==gpu.bindingGeneration();
    for (size_t i=0;lanesPrepared && i<items.size();++i) {
        const auto &r=requests.at(items[i].requestId);
        const auto &p=prepared.lanes[i];
        lanesPrepared=items[i].requestId==p.request && items[i].pageTableGeneration==p.pageGeneration &&
            r.committed==p.position && !r.boundary && !r.masked && r.anchor;
    }
    // DRAFT (HY4_DRAFT_BATCH=1): with several lanes, every drafting lane's
    // block goes into ONE drafter forward (Target::draftBatch), submitted and
    // waited once after the lane loop; lanes then trim and join the pass in
    // their order. One lane, or lanes the batch cannot take, draft as before.
#ifdef HY4_BACKEND_BENCHMARK
    const bool batchDrafts=false; // a lane's lists may be a local of its iteration there
#else
    // one request too goes through the batched path (its stage B after its own drafter forward).
    const bool batchDrafts=ticket->decode && (items.size()>1 || ticket->adaptive) && batchDraftOn;
#endif
    struct Pending {
        Request *r=nullptr;
        Slot *s=nullptr;
        const MetalBuffer *lists=nullptr;
        uint32_t block=0; // rows drafted (anchor included); 0: the lane does not draft
    };
    std::vector<Pending> pending;
    // A finished proposal's trim and its tokens into the lane's history.
    auto takeProposal=[&](Request &r,Slot &s,uint32_t block,uint32_t forced,NativeCycle *cycle) {
        const double scored=ticket->start?awakeMilliseconds():0;
        auto *results=static_cast<const uint32_t *>(s.predictions.contents());
        // rows the pass chooser chose are verified as chosen
        // (its model prices them); HY4_PASS_TRIM=1 lets the
        // confidence trim below drop some.
        if (forced) block=forced;
        else if (!laneRows.empty() && !passTrim) {}
        else if (cycle) block=cycle->verifyRows(results);
        else if (mode==DraftMode::Prefix)
            block=prefixRows(results,block,cutoff);
        else if (mode==DraftMode::Priced)
            block=pricedRows(results,block,costs);
        else if (usesConfidence(mode))
            block=proposalRows(results,block,costs);
        for (uint32_t j=0;j<block-1;++j) {
            if (results[2*j]>=layout.vocabularySize) throw std::runtime_error("invalid DFly token");
            r.history.push_back(results[2*j]);
        }
        // HOST 1b (ii): and the drafted positions' rows as soon as this lane's proposals are back.
        target.warmHistory(r.history,r.committed+1,block-1);
        if (scored) ticket->scoreMs+=awakeMilliseconds()-scored;
        return scored;
    };
    for (auto &item:items) {
        const uint32_t laneCap=laneRows.empty()?UINT32_MAX:laneRows.at(laneIndex);
        ++laneIndex;
        auto &r=requests.at(item.requestId);
        auto &s=slots.at(r.slot.value());
#ifdef HY4_BACKEND_BENCHMARK
        const MetalBuffer disabled;
        const auto &lists=benchmark::shareIndex.value_or(true) ? s.draftLists : disabled;
        if (benchmark::shareIndex && bool(lists)!=*benchmark::shareIndex)
            throw std::logic_error("unexpected draft index allocation");
#else
        const auto &lists=s.draftLists;
#endif
        // A prompt command's later passes find its rows in the history. A
        // command abandoned between its passes (PassCommand::yield) left
        // its rows there uncommitted: its lane starts them again.
        const bool begins=ticket->decode || !ticket->layers.first;
        if (!ticket->decode && begins && r.history.size()>r.committed) r.history.resize(r.committed);
        if (r.committed!=item.logicalPosition ||
            r.history.size()!=r.committed+(begins ? 0 : item.tokenCount))
            throw std::logic_error("misaligned Hy4 sequence");
        ticket->prepared=lanesPrepared || (prepared.start && prepared.predict==forecast.enabled() &&
            ticket->decode && items.size()==1 && prepared.lanes.empty() && r.serial &&
            !r.boundary && r.greedy && !r.masked && prepared.request==item.requestId &&
            r.committed==prepared.position && prepared.pageGeneration==item.pageTableGeneration &&
            prepared.bindings==gpu.bindingGeneration());
        if (!ticket->prepared) {
            prepared={};
            kv.writeEntries(item.pageTable,0,s.page);
            kv.writeIndexEntries(item.pageTable,0,s.index);
        }
        boundary|=std::exchange(r.boundary,false);
        if (ticket->decode) {
            r.history.push_back(r.anchor.value());
            // HOST 1b (ii): the anchor's first-layer TokenHistory rows are read while the drafters run.
            target.warmHistory(r.history,r.committed,1);
            uint32_t block=std::min({maxBlock,laneCap,r.limit-r.emitted-1,layout.nativeContextTokens-r.committed});
            // A verification block must not move its first rows onto the
            // long-context attention kernel before serial decode would.
            if (p1Arithmetic())
                block=verificationBlock(r.committed,block,target.shortAttentionLimit(),layout.slidingWindow);
            auto priceHistory=r.committed;
            // With shared indices only the index price column is eligible.
            std::optional<uint32_t> restricted;
            if (lists) restricted=0;
#ifdef HY4_BACKEND_BENCHMARK
            priceHistory=benchmark::chooserHistory.value_or(priceHistory);
            if (!lists) restricted=benchmark::draftSpan;
#endif
            auto *cycle=config.draft && mode==DraftMode::Priced && items.size()==1 && !forceAll && !ticket->adaptive &&
                        r.greedy && !r.masked && !r.serial
                ? r.draftBudget.beginNative(priceHistory,block,neuralRows,lists ? &onlineIndexPrices : &draftPrices)
                : nullptr;
            if (lists && cycle && cycle->adaptive) priceIndex(*cycle);
            uint32_t forced=0;
#ifdef HY4_BACKEND_BENCHMARK
            if (benchmark::verifyFive) {
                // The target repairs the short-attention prefix when a block
                // straddles the boundary. The normal output cap still applies
                // in select(), so unused terminal rows never enter history.
                const auto *repair=std::getenv("HY4_EXACT_VERIFY_PREFIX");
                if (cycle || r.serial || r.masked || !r.greedy || !r.ignoreEnd || items.size()!=1 ||
                    !config.draft || mode!=DraftMode::Priced || neuralRows!=6 || maxBlock<6 ||
                    r.committed+6>layout.nativeContextTokens || r.committed+6>item.pageTable.size()*kv::kPageTokens ||
                    !repair || std::string_view(repair)!="1" || model::StepCosts::draftWindow()!=benchmark::draftSpan.value_or(0) ||
                    !benchmark::sweep.continuation.empty())
                    throw std::logic_error("invalid full draft measurement");
                forced=block=neuralRows;
            } else if (!benchmark::sweep.continuation.empty()) {
                if (cycle || r.serial || r.masked || items.size()!=1 || block==0)
                    throw std::logic_error("unexpected row sweep configuration");
                forced=block=std::min(block,benchmark::sweep.next());
            }
#endif
            const bool skip=!forced && !forceAll && !cycle && !ticket->adaptive && items.size()==1 && usesCostGate(mode) &&
                !r.draftBudget.allow();
            bool eligible=block>1 && !r.masked && !r.serial;
            ticket->cap=block;
            auto launchRows=[&] {
                if (cycle->adaptive && restricted) {
                    chooseAtSpan(*cycle,*restricted);
                    return 1+cycle->plan.paid;
                }
                return cycle->launchRows();
            };
            if (eligible && !skip && (!cycle || launchRows()>1)) {
                if (cycle) block=cycle->plan.paid+1;
                else if (mode==DraftMode::Prefix && r.greedy && items.size()==1)
                    block=r.depth.rows(block,shortRows,neuralRows);
                else block=std::min(block,neuralRows);
                if (batchDrafts) {
                    pending.push_back({&r,&s,&lists,block});
                    continue;
                }
                const double draftBegin=ticket->start?awakeMilliseconds():0;
                const auto draftClock=Clock::now();
                CommandGraph proposal;
                Sequence window{r.history,r.committed,0,block,s.page,s.index,s.pending,s.next,lists,s.sourceRow};
                {
                    auto selected=cycle ? cycle->selectedWindow() : std::nullopt;
                    if (restricted) selected=restricted;
                    model::StepCosts::DraftScope span(selected);
                    target.draft(proposal,kv,window,*r.anchor,s.previous,s.predictions,logits);
                }
                ticket->draftedRows=block;
                auto drafting=gpu.submitCommandAsync(proposal.command());
                // The score-trimmed policies reveal their count only at
                // completion. A fixed width can overlap the proposal itself.
                if (encodeAhead && items.size()==1 && !usesConfidence(mode) && !forced && !cycle) {
                    const double begin=ticket->start?awakeMilliseconds():0;
                    prepared.start=target.encodeNext({{&window,1},block,true,boundary,false,r.lineage,forecast.enabled()},
                                                      kv,hidden,logits);
                    ticket->prepared=bool(prepared.start);
                    if (begin) ticket->encodeMs=awakeMilliseconds()-begin;
                }
                // DRAFT: adds (it was assigned, so several lanes kept only the last lane's).
                ticket->draftGpuMs+=drafting.wait().busySeconds*1000;
                slowDrafter(draftClock);
                ticket->draftMs+=std::chrono::duration<double,std::milli>(Clock::now()-draftClock).count();
                ++ticket->draftLanes;
                ticket->draftProposals+=block-1;
                ticket->draftWallMs=std::chrono::duration<double,std::milli>(Clock::now()-ticket->begin).count();
                const double scored=takeProposal(r,s,block,forced,cycle);
                ticket->draftStep+=scored-draftBegin;
            }
        } else if (begins) {
            r.history.insert(r.history.end(),item.inputTokens.begin(),item.inputTokens.end());
            for (const auto &capture:item.stateCaptures)
                r.checkpoint=std::dynamic_pointer_cast<Boundary>(capture.reservation);
        }
        if (batchDrafts) {
            pending.push_back({&r,&s,&lists,0});
            continue;
        }
        uint32_t n=r.history.size()-r.committed;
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
        if (!ticket->decode && ticket->ends() && ticket->prepareTail(r,s,item,lists)) return ticket;
        seq.push_back({r.history,r.committed,rows,n,s.page,s.index,s.pending,s.next,lists,s.sourceRow});
        rows+=n;
        ticket->result.work.layerAttentionPairs+=uint64_t(n)*r.committed+uint64_t(n)*(n+1)/2;
    }
    if (batchDrafts) {
        std::vector<Pending *> drafting;
        for (auto &p:pending) if (p.block) drafting.push_back(&p);
        if (!drafting.empty()) {
            const double draftBegin=ticket->start?awakeMilliseconds():0;
            const auto draftClock=Clock::now();
            std::vector<Sequence> windows;
            std::vector<DraftLane> lanes;
            windows.reserve(drafting.size());
            lanes.reserve(drafting.size());
            bool shared=true;
            for (auto *p:drafting) {
                auto &r=*p->r;
                auto &s=*p->s;
                windows.push_back({r.history,r.committed,0,p->block,s.page,s.index,s.pending,s.next,*p->lists,s.sourceRow});
                lanes.push_back({&windows.back(),*r.anchor,s.previous,s.predictions,{}});
                shared&=bool(*p->lists);
            }
            // With shared indices the drafter's window is the index (as one lane's restricted span).
            const std::optional<uint32_t> selected=shared ? std::optional<uint32_t>(0) : std::nullopt;
            CommandGraph proposal;
            bool one=false;
            if (drafting.size()>1) {
                model::StepCosts::DraftScope span(selected);
                // HY4_DRAFT_BATCH_CHECK=1 (check runs only): each lane's one-lane
                // proposal and logits first, then the batched forward's, compared.
                std::vector<std::vector<uint32_t>> refWords(draftCheck ? lanes.size() : 0);
                std::vector<std::vector<float>> refLogits(refWords.size());
                for (size_t k=0;k<refWords.size();++k) {
                    CommandGraph g;
                    target.draft(g,kv,windows[k],lanes[k].anchor,lanes[k].previous,lanes[k].predictions,logits,true);
                    static_cast<void>(gpu.submitCommandAsync(g.command()).wait());
                    const uint32_t m=windows[k].rows-1;
                    auto *w=static_cast<const uint32_t *>(lanes[k].predictions.contents());
                    refWords[k].assign(w,w+2*m);
                    auto *l=static_cast<const float *>(logits.contents());
                    refLogits[k].assign(l,l+uint64_t(m)*layout.vocabularySize);
                }
                if (draftFormCheck && !draftCheck) {
                    // plain forms first, then the configured ones, each its own command on the same inputs.
                    const auto forms=Target::draftForms();
                    std::vector<std::vector<uint32_t>> words[2];
                    std::vector<std::vector<float>> scores[2];
                    bool built[2]{};
                    const uint32_t v=layout.vocabularySize;
                    for (int arm=0;arm<2;++arm) {
                        Target::setDraftForms(arm && forms.first,arm && forms.second);
                        CommandGraph g;
                        built[arm]=target.draftBatch(g,kv,lanes,logits,true);
                        if (!built[arm]) break;
                        static_cast<void>(gpu.submitCommandAsync(g.command()).wait());
                        auto *l=static_cast<const float *>(logits.contents());
                        for (auto &lane:lanes) {
                            const uint32_t m=lane.window->rows-1;
                            auto *w=static_cast<const uint32_t *>(lane.predictions.contents());
                            words[arm].emplace_back(w,w+2*m);
                            auto &row=scores[arm].emplace_back();
                            for (uint32_t j=0;j<m;++j) row.insert(row.end(),l+uint64_t(lane.logitRows.at(j))*v,
                                                                  l+uint64_t(lane.logitRows.at(j)+1)*v);
                        }
                    }
                    Target::setDraftForms(forms.first,forms.second);
                    if (built[0] && built[1]) {
                        static uint64_t formPass=0;
                        ++formPass;
                        for (size_t k=0;k<lanes.size();++k) {
                            const uint32_t m=lanes[k].window->rows-1;
                            uint64_t ha=1469598103934665603ull,hb=ha;
                            uint32_t same=0,bits=0;
                            double maxAbs=0,worstRel=0;
                            for (uint32_t j=0;j<m;++j) {
                                ha=(ha^words[0][k][2*j])*1099511628211ull;
                                hb=(hb^words[1][k][2*j])*1099511628211ull;
                                same+=words[0][k][2*j]==words[1][k][2*j];
                                bits+=words[0][k][2*j+1]==words[1][k][2*j+1];
                                const float *a=scores[0][k].data()+uint64_t(j)*v,*b=scores[1][k].data()+uint64_t(j)*v;
                                double rowMax=0,rowAbs=0;
                                for (uint32_t c=0;c<v;++c) {
                                    rowMax=std::max(rowMax,double(std::fabs(a[c])));
                                    rowAbs=std::max(rowAbs,double(std::fabs(a[c]-b[c])));
                                }
                                maxAbs=std::max(maxAbs,rowAbs);
                                if (rowMax>0) worstRel=std::max(worstRel,rowAbs/rowMax);
                            }
                            std::fprintf(stderr,"MEASURED draftform pass %llu lanes %zu lane %zu rows %u ids_equal %u/%u "
                                         "conf_equal %u/%u hash_plain %016llx hash_form %016llx logits_maxabs %.6g worst_rel %.6g\n",
                                         static_cast<unsigned long long>(formPass),lanes.size(),k,lanes[k].window->rows,
                                         same,m,bits,m,static_cast<unsigned long long>(ha),
                                         static_cast<unsigned long long>(hb),maxAbs,worstRel);
                        }
                    }
                }
                one=target.draftBatch(proposal,kv,lanes,logits,draftCheck);
                if (one && draftCheck) {
                    static_cast<void>(gpu.submitCommandAsync(proposal.command()).wait());
                    proposal=CommandGraph{};
                    static uint64_t checkPass=0;
                    ++checkPass;
                    const uint32_t v=layout.vocabularySize;
                    for (size_t k=0;k<lanes.size();++k) {
                        const uint32_t m=windows[k].rows-1;
                        auto *w=static_cast<const uint32_t *>(lanes[k].predictions.contents());
                        auto *l=static_cast<const float *>(logits.contents());
                        uint64_t ha=1469598103934665603ull,hb=ha;
                        uint32_t same=0,first=m;
                        double conf=0,maxAbs=0,worstRel=0;
                        for (uint32_t j=0;j<m;++j) {
                            ha=(ha^refWords[k][2*j])*1099511628211ull;
                            hb=(hb^w[2*j])*1099511628211ull;
                            if (refWords[k][2*j]==w[2*j]) ++same;
                            else if (first==m) first=j;
                            if (usesConfidence(mode) && j<=first)
                                conf=std::max(conf,double(std::fabs(std::bit_cast<float>(refWords[k][2*j+1])-
                                                                     std::bit_cast<float>(w[2*j+1]))));
                            if (j>first) continue;
                            const float *a=refLogits[k].data()+uint64_t(j)*v;
                            const float *b=l+uint64_t(lanes[k].logitRows.at(j))*v;
                            double rowMax=0,rowAbs=0;
                            for (uint32_t c=0;c<v;++c) {
                                rowMax=std::max(rowMax,double(std::fabs(a[c])));
                                rowAbs=std::max(rowAbs,double(std::fabs(a[c]-b[c])));
                            }
                            maxAbs=std::max(maxAbs,rowAbs);
                            if (rowMax>0) worstRel=std::max(worstRel,rowAbs/rowMax);
                        }
                        std::fprintf(stderr,"MEASURED draftcheck pass %llu lanes %zu lane %zu history %u rows %u "
                                     "ids_equal %u/%u first_diff %d hash_lane %016llx hash_batch %016llx "
                                     "conf_maxabs %.6g logits_maxabs %.6g worst_rel %.6g\n",
                                     static_cast<unsigned long long>(checkPass),lanes.size(),k,
                                     unsigned(windows[k].committed),windows[k].rows,same,m,first==m?-1:int(first),
                                     static_cast<unsigned long long>(ha),static_cast<unsigned long long>(hb),
                                     conf,maxAbs,worstRel);
                    }
                }
            }
            if (one) {
                if (!draftCheck) ticket->draftGpuMs+=gpu.submitCommandAsync(proposal.command()).wait().busySeconds*1000;
            } else {
                for (size_t k=0;k<lanes.size();++k) {
                    CommandGraph g;
                    {
                        const std::optional<uint32_t> own=bool(windows[k].draftLists) ? std::optional<uint32_t>(0) : std::nullopt;
                        model::StepCosts::DraftScope span(own);
                        target.draft(g,kv,windows[k],lanes[k].anchor,lanes[k].previous,lanes[k].predictions,logits);
                    }
                    ticket->draftGpuMs+=gpu.submitCommandAsync(g.command()).wait().busySeconds*1000;
                }
            }
            if (one) ++ticket->draftBatches;
            slowDrafter(draftClock);
            ticket->draftMs+=std::chrono::duration<double,std::milli>(Clock::now()-draftClock).count();
            ticket->draftLanes+=uint32_t(drafting.size());
            for (auto *p:drafting) ticket->draftProposals+=p->block-1;
            ticket->draftedRows=drafting.back()->block;
            ticket->draftWallMs=std::chrono::duration<double,std::milli>(Clock::now()-ticket->begin).count();
            if (draftBegin) ticket->draftStep+=awakeMilliseconds()-draftBegin;
            // the model chooser's stage B over all lanes of the pass (an exploring pass keeps its blocks);
            // with another rule, the drafted lanes' probabilities are only recorded for the modelconf trace.
            std::vector<uint32_t> stageRows(pending.size(),0);
            if (ticket->adaptive) {
                // Adaptive stage B: the drafter's conditional confidences of each drafting request's proposals.
                std::vector<uint32_t> drafted(pending.size(),0);
                std::vector<std::span<const float>> conf(pending.size());
                for (size_t i=0;i<pending.size();++i) {
                    auto &p=pending[i];
                    p.r->modelDrafted=0;
                    if (p.block<2) continue;
                    auto *pairs=static_cast<const uint32_t *>(p.s->predictions.contents());
                    const uint32_t d=std::min<uint32_t>(p.block-1,uint32_t(p.r->modelRaw.size()));
                    for (uint32_t j=1;j<=d;++j) {
                        const double logit=std::bit_cast<float>(pairs[2*j-1]);
                        p.r->modelRaw[j-1]=float(std::isfinite(logit) ? 1/(1+std::exp(-logit)) : 0.0);
                    }
                    p.r->modelDrafted=d;
                    drafted[i]=d;
                    conf[i]=std::span<const float>(p.r->modelRaw.data(),d);
                }
                ticket->planB=adaptiveChooser.stageB(ticket->asks,ticket->planA,drafted,conf,ticket->draftMs);
                ticket->adaptiveB=true;
                for (size_t i=0;i<pending.size();++i)
                    if (pending[i].block>1) stageRows[i]=std::clamp<uint32_t>(ticket->planB.rows[i],1,pending[i].block);
            } else if (ticket->chosen && passRuleUsed==PassRule::Model) {
                std::vector<Request *> lanes;
                std::vector<uint32_t> blocks;
                std::vector<const MetalBuffer *> preds;
                for (auto &p:pending) {
                    lanes.push_back(p.r);
                    blocks.push_back(std::max(p.block,1u));
                    preds.push_back(p.block>1 ? &p.s->predictions : nullptr);
                }
                const auto b=modelStageB(lanes,blocks,preds,ticket->draftMs);
                ticket->expectedA=ticket->choice.expected;
                ticket->stageB=true;
                if (!ticket->choice.explore) {
                    for (size_t i=0;i<pending.size();++i) if (pending[i].block>1) stageRows[i]=b.rows[i];
                    ticket->choice.rows=b.rows;
                    ticket->choice.total=b.total;
                    ticket->choice.extra=b.extra;
                    ticket->choice.expected=b.expected;
                    ticket->choice.wall=b.wall;
                }
            } else if (tracePassStats()) {
                for (auto *p:drafting) {
                    auto *pairs=static_cast<const uint32_t *>(p->s->predictions.contents());
                    p->r->modelDrafted=std::min<uint32_t>(p->block-1,uint32_t(p->r->modelRaw.size()));
                    for (uint32_t j=1;j<=p->r->modelDrafted;++j) {
                        const double logit=std::bit_cast<float>(pairs[2*j-1]);
                        p->r->modelRaw[j-1]=float(std::isfinite(logit) ? 1/(1+std::exp(-logit)) : 0.0);
                    }
                }
            }
            for (size_t i=0;i<pending.size();++i)
                if (pending[i].block) takeProposal(*pending[i].r,*pending[i].s,pending[i].block,stageRows[i],nullptr);
        }
        for (auto &p:pending) {
            auto &r=*p.r;
            auto &s=*p.s;
            uint32_t n=r.history.size()-r.committed;
            ticket->intervals.push_back({rows,n});
            seq.push_back({r.history,r.committed,rows,n,s.page,s.index,s.pending,s.next,*p.lists,s.sourceRow});
            rows+=n;
            ticket->result.work.layerAttentionPairs+=uint64_t(n)*r.committed+uint64_t(n)*(n+1)/2;
        }
    }
    ticket->result.work.attentionPairs=ticket->result.work.layerAttentionPairs*
        (ticket->layers.end-ticket->layers.first);
    // a lane that took other than one row (it cannot draft at maxBlock 1, but its cap may be 0) makes
    // the pass encoded ahead the wrong shape: it is dropped and this pass encoded now.
    if (lanesPrepared && (rows!=items.size() || seq.size()!=items.size())) {
        ticket->prepared=false;
        prepared={};
    }
    CommandGraph graph;
    if (ticket->start) ticket->graphStart=awakeMilliseconds();
    const auto lineage=items.size()==1?requests.at(items.front().requestId).lineage:0;

#ifdef HY4_BACKEND_BENCHMARK
    if (ticket->decode) ++benchmark::reads::step;
#endif
    const Chunk chunk{seq,rows,ticket->decode,boundary,false,lineage,forecast.enabled()};
    if (ticket->prepared) target.prepareInputs(chunk,kv);
    else target.forward(graph,chunk,kv,hidden,logits,ticket->decode,ticket->layers.first,ticket->layers.end);
    ticket->queuedAt=awakeMilliseconds();
    if (ticket->start) ticket->submit=ticket->queuedAt;
    ticket->command=ticket->prepared ? prepared.start(std::move(completion)) :
                    gpu.submitCommandAsync(graph.command(),std::move(completion));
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
    // HY4_ENCODE_AHEAD_LANES=1: with several lanes of one row each, the next pass (each lane one row
    // further) is encoded now, while this one runs; its inputs are written once this pass has ended
    // (Target::prepareInputs). Dropped at the next submit unless that pass has the same shape (above).
    if (encodeAheadLanes && !forecast.endsEpoch() && ticket->decode && items.size()>1 &&
        rows==items.size() && seq.size()==items.size()) {
        bool fits=true;
        std::vector<Runtime::Pending::Lane> lanes;
        std::vector<Sequence> steps;
        for (size_t i=0;fits && i<items.size();++i) {
            const auto &item=items[i];
            const auto &r=requests.at(item.requestId);
            fits=item.pageTableGeneration && !r.masked && r.emitted+2<r.limit &&
                r.committed+2<=layout.nativeContextTokens &&
                r.committed+2<=item.pageTable.size()*kv::kPageTokens && seq[i].rows==1;
            if (!fits) break;
            Sequence step=seq[i];
            step.history={};
            ++step.committed;
            steps.push_back(step);
            lanes.push_back({item.requestId,item.pageTableGeneration,uint32_t(step.committed)});
        }
        if (fits) {
            const double begin=ticket->start?awakeMilliseconds():0;
            auto deferred=target.encodeNext({steps,uint32_t(steps.size()),true,false,false,0,forecast.enabled()},
                                            kv,hidden,logits);
            if (deferred) {
                next={0,0,gpu.bindingGeneration(),0,std::move(deferred),forecast.enabled(),std::move(lanes)};
            }
            if (begin) ticket->encodeMs=awakeMilliseconds()-begin;
        }
    }
    // Do not encode the first pass of an undecided epoch with the old arm.
    if (encodeAhead && !forecast.endsEpoch() && ticket->decode && rows==1 && requests.size()==1 &&
        items.front().pageTableGeneration) {
        const auto &item=items.front();
        const auto &r=requests.at(item.requestId);
        if (r.serial && r.greedy && !r.masked && r.emitted+2<r.limit &&
            r.committed+2<=layout.nativeContextTokens &&
            r.committed+2<=item.pageTable.size()*kv::kPageTokens) {
            const double begin=ticket->start?awakeMilliseconds():0;
            Sequence step=seq.front();
            step.history={};
            ++step.committed;
            auto deferred=target.encodeNext({{&step,1},1,true,false,false,lineage,forecast.enabled()},kv,hidden,logits);
            next={item.requestId,item.pageTableGeneration,gpu.bindingGeneration(),step.committed,
                  std::move(deferred),forecast.enabled(),{}};
            if (begin) ticket->encodeMs=awakeMilliseconds()-begin;
        }
    }
    return ticket;
}
} // namespace splash::hy4
