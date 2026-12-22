// Derived from Splash (Apache-2.0): runtime/model/Runtime.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once
#include "hy4/Target.hpp"
#include "hy4/Forecast.hpp"
#include <cstdlib>
#include <stdexcept>
#include <array>
#include <string_view>
#include "hy4/PromptTail.hpp"
#include "draft/DraftPolicy.hpp"
#include "draft/LaneAcceptance.hpp"
#include "draft/PassChooser.hpp"
#include "draft/AdaptiveChooser.hpp"
#include "hy4/Checkpoint.hpp"
#include "hy4/Sampling.hpp"
#include <map>
#include <chrono>

namespace splash::hy4 {

// R11: the most rows of one decode pass over all its lanes, as the fork's
// stepRows(lanes) = lanes x rows a lane, with our drafter's rows a lane
// (the sure row and its proposals, DFly2's block of 6): lanes x laneRows.
// With HY4_PASS_CHOOSER=splash or argmax a pass chooser picks the rows inside it each step.
// HY4_PASS_CHOOSER=0: the narrow width (8) split evenly, which
// the chooser did not match within 1% in 4 of 7 cells (m-r12-r-*.log against
// m-r12-qs-*.log). HY4_DECODE_ROWS fixes a total (narrow width to 64).
// a cost-model chooser (draft/PassChooser.hpp: splash or argmax)
// picks the rows, with no fixed pass total.
// the default is HY4_PASS_CHOOSER=model (chooseModel): no fixed pass total and no rows-a-request rule in
// the default path; the split (8 rows in all, 1 a request above 8 requests) is HY4_PASS_CHOOSER=split.
inline bool passChooserEnabled() {
    return passRule(std::getenv("HY4_PASS_CHOOSER"))!=PassRule::Split;
}
inline uint32_t decodePassRows(uint32_t narrow,uint32_t lanes,uint32_t laneRows) {
    const char *v=std::getenv("HY4_DECODE_ROWS");
    if (!v || !*v) return passChooserEnabled() ? lanes*laneRows : narrow;
    const unsigned long n=std::strtoul(v,nullptr,10);
    if (n<narrow || n>64) throw std::invalid_argument("HY4_DECODE_ROWS must be the narrow width to 64");
    return uint32_t(n);
}

struct RuntimeConfig {
    uint32_t lanes=model::ExecutionLimits::defaultLanes;
    uint32_t eos{};
    ::hy4::RouteRecorder *trace{};
    bool draft=false,verifyAll=false;
    std::shared_ptr<model::SlotFile> states{};
    size_t tailBytes{};
    uint32_t tileRows{};
};

class Runtime final : public model::Model {
public:
    Runtime(MetalBackend &,const Weights &,Target &,prefetch::ExpertStore &,kv::PageStorage &,RuntimeConfig);
    StateAdmission begin(const ModelRequest &) override;
    void suspend(uint64_t) override;
    StateAdmission resume(const ModelRequest &) override;
    std::unique_ptr<StateRestore> beginRestore(uint64_t,uint32_t,std::shared_ptr<const CompositeState>,
                                                bool,std::function<void()>) override;
    void setDraftContextPlan(uint64_t,DraftContextPlan) override;
    std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &,std::span<const ModelBatchItem>,
                                             std::function<void()>) override;
    std::shared_ptr<StateReservation> reserveState(uint64_t,uint32_t,metal::AllocationFailure &) override;
    bool capturesInDecode() const noexcept override {return true;}
    std::shared_ptr<const CompositeState> snapshot(uint64_t) override;
    uint64_t releaseIdleBuffer(bool) noexcept override {return 0;}
    std::span<model::ElasticPool *const> pools() noexcept override {return elastic;}
    std::optional<std::string> provideMask(uint64_t,std::span<const uint32_t>,std::span<const uint32_t>) override;
    model::CommandLimits commandLimits() const noexcept override;
    void end(uint64_t) override;
    void setEncodeAhead(bool value) { next={}; encodeAhead=value; }
private:
    struct Request {
        std::optional<uint32_t> slot,anchor;
        bool boundary=true,masked{},ignoreEnd{},resuming{},serial{},greedy{};
        uint32_t prompt{},limit{},committed{},emitted{};
        uint64_t lineage{};
        std::vector<uint32_t> history,score;
        // the whole prompt, for reading a later chunk's TokenHistory rows ahead.
        std::vector<uint32_t> promptTokens;
        std::vector<float> waiting;
        std::weak_ptr<const Boundary> checkpoint;
        Sampling sample;
        DraftContextPlan draft;
        DraftBudget draftBudget;
        DraftDepth depth;
        // drafter acceptance by depth (training prior +
        // this request's verified labels).
        PassAcceptance passModel;
        // Drafting rows the pass chooser gave this lane in the pass now in
        // flight (UINT32_MAX: not chosen, take the verified rows).
        uint32_t passChosen=UINT32_MAX;
        // R12: decode passes so far; the first after the prefill is not a
        // pass wall sample.
        uint32_t decodePasses=0;
        // Model chooser: this request's correction to the shared acceptance estimate, and for the
        // pass in flight the drafter's probabilities (raw) and the shared estimate's P(j) / with the correction,
        // by draft position (0 = the first proposal); modelDrafted = proposals drafted (0: none recorded).
        RequestCorrection modelCorrection;
        RequestChosen modelChosen;
        std::array<float,8> modelRaw{},modelBase{},modelP{};
        uint32_t modelDrafted=0;
    };
    // Pass chooser: adaptive (default; one request and several), model, splash or argmax; split when off.
    bool passChooser=false;
    // the adaptive chooser (draft/AdaptiveChooser.hpp) and the end of the last decode pass (the host gap to the
    // next one is part of the model term's sample).
    adaptive::Chooser adaptiveChooser;
    std::chrono::steady_clock::time_point lastDecodeEnd{};
    bool lastWasDecode=false;
    bool adaptiveRule() const {return passRuleUsed==PassRule::Adaptive;}
    PassRule passRuleUsed=PassRule::Split;
    SplashLine passLine;
    uint64_t passStopPrice=0,passStopAvailable=0,passChoices=0;
    // argmax's pass wall model, and whether the drafter's
    // confidence trim may drop rows the chooser chose (HY4_PASS_TRIM=1).
    PassWallModel passWallModel;
    bool passTrim=false;
    // HY4_SPLIT_TOTAL=table|8 (split rule, 2 or more lanes): rows a request from the price table
    // (splitTableRows, cached per lane count, recomputed every 64 decode passes) or min(laneBound, 8 / lanes).
    bool splitTable=false;
    std::vector<uint32_t> splitRowsByLanes;
    std::vector<uint64_t> splitRowsAt;
    uint64_t splitPasses=0;
    // Measurement only: HY4_PASS_FORCE_ROWS=r[,r...] gives every lane of every decode pass r rows
    // (anchor included; at most its cap), bypassing the chooser and the confidence trim; a list rotates every
    // HY4_PASS_FORCE_EVERY decode passes (default 10). Unset: no effect.
    std::vector<uint32_t> forceRows;
    uint32_t forceEvery=10;
    uint64_t forcePasses=0;
    // DRAFT: HY4_DRAFT_BATCH=1 drafts every lane of a pass in one forward;
    // HY4_DRAFT_BATCH_CHECK=1 also compares it with each lane's own draft.
    bool batchDraftOn=false,draftCheck=false,draftFormCheck=false; // HY4_DRAFT2_CHECK
    PassChoice lastChoice;
    // the model chooser's shared acceptance calibration (drafter probability -> acceptance).
    AcceptCalibration acceptCalibration;
    double modelBalanceSpan=0.0;  // c4: off by default (c3's 32 tokens left only the last request drafting at N=4 / N=2)
    uint32_t modelMostLeft() const;
    // Stage B of the model chooser: the rows of every lane of a pass after drafting (block: drafted rows, 1 for
    // a lane that did not draft), from this step's confidences; records each lane's predictions for learning.
    PassChoice modelStageB(std::span<Request *const> lanes,std::span<const uint32_t> blocks,
                           std::span<const MetalBuffer *const> predictions,double draftMs);
    std::vector<uint32_t> chooseLaneRows(std::span<const ModelBatchItem> items,uint32_t maxBlock);
    // stage A's asks and plan of the pass being submitted (chooseLaneRows fills them).
    std::vector<adaptive::Ask> adaptiveAsks;
    adaptive::Plan adaptivePlan;
    struct Slot {
        MetalBuffer page,index,pending,next,previous,predictions,draftLists;
        uint32_t sourceRow{};
        bool busy{};
    };
    size_t draftListBytes{};
    struct Pending {
        uint64_t request=0,pageGeneration=0,bindings=0;
        uint32_t position=0;
        metal::EncodedCommand start;
        bool predict=true;
        // HY4_ENCODE_AHEAD_LANES=1: a pass of several lanes encoded ahead, one row a lane:
        // each lane's request, page-table generation and first position, in pass order. Empty: one lane.
        struct Lane {uint64_t request=0,pageGeneration=0; uint32_t position=0;};
        std::vector<Lane> lanes;
    } next;
    bool encodeAheadLanes=false;  // off: +0.24% at 2,048 tokens and 8 requests; HY4_ENCODE_AHEAD_LANES=1 on
    ForecastTable forecasts{std::getenv("HY4_FORECAST")};
    std::unique_ptr<model::StepCosts::Online> draftPrices;
    struct IndexPrices {
        model::StepCosts::Online::Table compiled;
        bool seeded=false;
    };
    std::map<std::pair<unsigned,uint32_t>,IndexPrices> indexQuotes;
    static unsigned indexPriceMode();
    std::unique_ptr<model::StepCosts::Online> onlineIndexPrices;
    void priceIndex(NativeCycle &);
    bool printLedger=false;
    bool encodeAhead=false;
    double previousLedgerMs=0;
    struct Ticket;
    DraftMode mode=DraftMode::Gated;
    MetalBackend &gpu;
    const ops::DraftCosts &costs;
    const Hy4FlashLayout &layout;
    Target &target;
    prefetch::ExpertStore &store;
    kv::PageStorage &kv;
    RuntimeConfig config;
    PromptTail tails;
    model::ElasticPool *elastic[1];
    std::vector<Slot> slots;
    std::map<uint64_t,Request> requests;
    uint32_t draftRows=1,decodeRows=1,neuralRows=1,passRows=1;
    // R11: the most rows one request verifies in a pass: the sure row and
    // the drafter's proposals (neuralRows, 6 with DFly2), 1 without a drafter.
    uint32_t laneBound=1;
    uint32_t shortRows=1,success=1;
    double cutoff=.35;
    MetalBuffer hidden,logits;
    StateAdmission start(const ModelRequest &,bool);
    void select(Request &,ModelStepResult &,std::span<const float> scores);
};
} // namespace splash::hy4
