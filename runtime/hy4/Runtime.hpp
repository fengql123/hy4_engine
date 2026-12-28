// Derived from Splash (Apache-2.0): runtime/model/Runtime.hpp at upstream commit d40c250f. Modified for the Hy4 engine.
#pragma once
#include "hy4/Target.hpp"
#include <cstdlib>
#include <stdexcept>
#include <array>
#include <string_view>
#include "draft/AdaptiveChooser.hpp"
#include "hy4/Checkpoint.hpp"
#include "hy4/Sampling.hpp"
#include <map>
#include <chrono>

namespace splash::hy4 {

struct RuntimeConfig {
    uint32_t lanes=model::ExecutionLimits::defaultLanes;
    uint32_t eos{};
    ::hy4::RouteRecorder *trace{};
    bool draft=false,verifyAll=false;
    std::shared_ptr<model::SlotFile> states{};
    uint32_t tileRows{};
    // Where not all experts fit: how many chunks of a prompt go through a pass's layers one after the other (Target::parts), the most layers they do so
    // together, and that the store reads for the layers in turn (Chunk::turns).
    uint32_t blocks=1,groupLayers=0;
    bool turns=false;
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
private:
    struct Ticket;
    struct Request {
        std::optional<uint32_t> slot,anchor;
        bool boundary=true,masked{},ignoreEnd{},resuming{},serial{};
        uint32_t prompt{},limit{},committed{},emitted{};
        uint64_t lineage{};
        std::vector<uint32_t> history,score;
        // the whole prompt, for reading a later chunk's TokenHistory rows ahead.
        std::vector<uint32_t> promptTokens;
        std::vector<float> waiting;
        Sampling sample;
        DraftContextPlan draft;
        // The proposals of the pass in flight and the chance the drafter gave each.
        uint32_t proposals=0;
        std::array<float,adaptive::kDepths> chances{};
        bool decoded=false; // a decode pass of it has ended
    };
    // How many proposals the drafter makes and how many of them a pass verifies (draft/AdaptiveChooser.hpp).
    adaptive::Chooser chooser;
    // The end of the last decode pass: the host's time to the next one is part of a pass's price.
    std::chrono::steady_clock::time_point lastDecodeEnd{};
    bool lastWasDecode=false;
    // The drafter for the requests of a decode pass: their proposals follow the anchors in their histories.
    void propose(Ticket &,std::span<const ModelBatchItem>);
    metal::CommandTicket send(std::span<const Chunk> blocks,model::LayerRange,uint32_t chosen,std::function<void()> completion);
    metal::CommandTiming again(Ticket &);
    struct Slot {
        MetalBuffer page,index,pending,next,previous,draftLists;
        uint32_t sourceRow{};
        bool busy{};
    };
    size_t draftListBytes{};
    double previousLedgerMs=0;
    MetalBackend &gpu;
    const Hy4FlashLayout &layout;
    Target &target;
    prefetch::ExpertStore &store;
    kv::PageStorage &kv;
    RuntimeConfig config;
    model::ElasticPool *elastic[1];
    std::vector<Slot> slots;
    std::map<uint64_t,Request> requests;
    // The request whose prompt the store reads for, and whether it was given up since: the store hears of it before the next command.
    std::optional<uint64_t> reading;
    bool readingEnds=false;
    // The most rows a request verifies in a pass: the token it has and the drafter's proposals.
    uint32_t draftRows=1;
    // Proposal j of the k-th drafting request and the logit of its chance (Target::draft).
    MetalBuffer proposals;
    MetalBuffer hidden,logits;
    // How the token after each of a pass's rows with logits is drawn, and the best token of every block of its vocabulary
    // (hy4_choose).
    MetalBuffer draws,choices;
    StateAdmission start(const ModelRequest &,bool);
    // The token the GPU chose after the pass's `row`.
    uint32_t chosen(uint32_t row) const;
    // The request's next token, at place `at` of its sequence: the GPU's choice after `row`, or drawn from the row's
    // logits where the host must.
    void select(Request &,ModelStepResult &,std::span<const float> scores,uint32_t at,std::optional<uint32_t> row={});
};
} // namespace splash::hy4
