#pragma once
#include <utility>
#include "hy4/Weights.hpp"
#include "ops/PageStorage.hpp"
#include <span>
#include <vector>

namespace splash::hy4 {

// The short Sushi softmax uses one SIMD group with four values per lane.
// One column is reserved for the sink.
inline constexpr uint32_t shortKeyLimit=32*4-1;

// A contiguous path of a prompt, serial decode or a verification block.
// history includes all committed tokens plus the rows in this step.
struct Sequence {
    std::span<const uint32_t> history;
    uint32_t committed{}, rowBegin{}, rows{};
    MetalBuffer pageTable,indexTable,auxiliaryIn,auxiliaryOut;
    // Optional [possible source row][draft layer][compressed group].
    MetalBuffer draftLists{};
    uint32_t sourceRow{};
};
struct Chunk {
    std::span<const Sequence> sequences;
    uint32_t rows{};
    bool decode{}, newPrompt{}, warmup{};
    uint64_t lineage{};
    bool forecast=true;
};

// DRAFT: one drafting lane of a batched DFly2 forward (Target::draftBatch): its
// proposal window (rows = anchor + proposals), anchor, previous hidden row and
// predictions buffer. logitRows is filled with each proposal's logits row when
// the logits are retained.
struct DraftLane {
    const Sequence *window{};
    uint32_t anchor{};
    MetalBuffer previous,predictions;
    std::vector<uint32_t> logitRows;
};

kv::Layout pagesFor(const format::Manifest &m);
// Lossy, off by default: the expert-cache routing penalty (--expert-cache-bias, HY4_EXPERT_BIAS,
// 0..2; 0 = exact routing, the unchanged path and the default; "on" / "1" / the flag with no value = 0.2). At decode widths (decode commands of at most
// ExpertStore::cycleRows rows) the top-k of a routed layer is taken of sigmoid(logit) + bias - penalty for
// every expert not resident in the expert store (address 0 at the layer's route); the mixing weights use
// the unbiased sigmoid(logit). Prefill and the next-layer forecast keep exact routing.
float expertBias();
// HY4_LANE_TABLE: whether the lane-batched kernels reach their lanes' buffers through one address table a
// dispatch (1) or one bound buffer a lane (0, Splash's lane bindings, only at a width of 8 lanes). Default 0 at width
// 8; above 8 lanes the table is the only form (0 refused).
bool laneTableOn();
// Cumulative counts over every biased route since start: picks (rows x top_k), picks that differ from the
// exact selection, token-layers (rows) and token-layers with at least one changed pick.
struct BiasCounters { uint64_t picks{}, changed{}, rows{}, changedRows{}; };
BiasCounters biasCounters();
// HY4_KV_RANGES diagnostic: prints and clears the per-layer KV value ranges written since the last call.
void kvRangeReport(const char *tag);
class Target {
public:
    Target(MetalBackend &,const Weights &,Products &,prefetch::ExpertStore &,
           const std::filesystem::path &root,uint32_t tileRows,bool probe=false);
    ~Target();
    uint64_t tokenHistoryBytes() const;
    // the TokenHistory row caches' read-ahead as an elastic pool; null without prefetching.
    model::ElasticPool *tokenHistoryPool();
    void onTokenHistoryHeld(std::function<void(int64_t)> changed);
    uint32_t shortAttentionLimit() const;
    void readMissing(Hy4TokenHistoryTables::Reader);
    void draft(CommandGraph &,const kv::PageStorage &,const Sequence &,uint32_t anchor,
               const MetalBuffer &previous,const MetalBuffer &predictions,const MetalBuffer &logits,
               bool retainDraftLogits=false);
    // DRAFT (HY4_DRAFT_BATCH=1): every lane's DFly2 block in one forward, the
    // weights read once for all lanes' rows. False (graph untouched) when the
    // lanes cannot share one forward; the caller then drafts lane by lane.
    // the batched draft's lane-batched attention / KV writes (HY4_DRAFT_LANES) and gathered embedding
    // (HY4_DRAFT_EMBED); set by HY4_DRAFT2_CHECK runs to compare the forms in one process.
    static void setDraftForms(bool lanes,bool embed);
    static std::pair<bool,bool> draftForms();
    bool draftBatch(CommandGraph &,const kv::PageStorage &,std::span<DraftLane>,
                    const MetalBuffer &logits,bool retainDraftLogits=false);
    // Layers [firstLayer, endLayer) of a chunk: a prompt command's pass
    // (BatchPlan::passes); a decode runs every layer.
    void forward(CommandGraph &,const Chunk &,const kv::PageStorage &,
                 const MetalBuffer &hidden,const MetalBuffer &logits,bool allRows,
                 uint32_t firstLayer=0,uint32_t endLayer=UINT32_MAX);
    // A fixed-width decode graph depends on position and live bindings.
    // Populate sampled inputs only after the preceding pass completes.
    metal::EncodedCommand encodeNext(const Chunk &,const kv::PageStorage &,
                                     const MetalBuffer &hidden,const MetalBuffer &logits);
    void prepareInputs(const Chunk &,const kv::PageStorage &);
    // starts reading the TokenHistory rows of prompt positions
    // [first, first + count) of `tokens` for a later chunk (a hint).
    void prefetchHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const;
    // HOST 1b (ii) (HY4_HISTORY_WARM, default on): starts reading the first TokenHistory layer's rows of decode positions
    // [first, first + count) of `tokens`, a hint the next pass's stage finishes. No effect when the switch is off.
    void warmHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const;
    // times the decode kernels' alternatives at 1..maxRows rows on this device and fills
    // metal::KernelTable (nothing under HY4_KERNEL_SELECT=compiled). withExperts reads a few layers' experts.
    struct KernelCalibrationSummary {
        double seconds=0, warmSeconds=0, expertLoadSeconds=0;
        uint64_t submits=0, timings=0;
        uint32_t decisions=0, changed=0, units=0;
        // Wall seconds by family (trunk, router, kvb, expert) and by row range (1-16, 17+).
        double familySeconds[4]={}, lowRowSeconds=0, highRowSeconds=0;
        // Bytes allocated for calibration beyond the engine's planned buffers (0 when the planned scratch held it).
        uint64_t extraBytes=0;
    };
    KernelCalibrationSummary calibrateKernels(uint32_t maxRows,bool withExperts);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace splash::hy4
