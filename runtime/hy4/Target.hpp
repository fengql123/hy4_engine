#pragma once
#include <functional>
#include <utility>
#include "hy4/Weights.hpp"
#include "metal/kernels/hy4/draw.h"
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
    // Of a prompt: the store reads for the layers in turn (ExpertStore::Turn), and the prompt goes on after these rows.
    bool turns{}, more{};
    // Every expert is in memory until the command ends (ExpertStore::holdsAll): what only serves loading is left out.
    bool resident{};
};

// A request in a drafter pass: its block (the anchor and the rows that make proposals) behind its committed tokens, the
// anchor, the target's last hidden row of the token before it, and how its tokens are drawn (the place is the drafter's
// to fill in).
struct DraftLane {
    Sequence window;
    uint32_t anchor{};
    MetalBuffer previous;
    Hy4Draw draw{};
};

kv::Layout pagesFor(const format::Manifest &m);
// Lossy, 0.2 by default: the expert-cache routing penalty (--expert-cache-bias, HY4_EXPERT_BIAS,
// 0..2; 0 = exact routing, the unchanged path; "on" / "1" / the flag with no value = 0.2). At decode widths (decode commands of at most
// ExpertStore::cycleRows rows) the top-k of a routed layer is taken of sigmoid(logit) + bias - penalty for
// every expert that is not in memory as the layer is routed (ExpertStore::away: one read ahead counts as here from
// the end of its read on); the mixing weights use the unbiased sigmoid(logit). Prefill and the next-layer forecast,
// which decides what is read ahead, keep exact routing.
float expertBias();
// Cumulative counts over every biased route since start: picks (rows x top_k), picks that differ from the
// exact selection, token-layers (rows) and token-layers with at least one changed pick.
struct BiasCounters { uint64_t picks{}, changed{}, rows{}, changedRows{}; };
BiasCounters biasCounters();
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
    // One drafter pass for up to eight requests, longest block first: proposals[k][j] is proposal j of lanes[k] (a token)
    // and the logit of the chance that the target takes it; [k] has room for a full block.
    void draft(CommandGraph &,const kv::PageStorage &,std::span<const DraftLane> lanes,const MetalBuffer &proposals);
    // Layers [firstLayer, endLayer) of a chunk: a prompt command's pass
    // (BatchPlan::passes); a decode runs every layer.
    void forward(CommandGraph &,const Chunk &,const kv::PageStorage &,
                 const MetalBuffer &hidden,const MetalBuffer &logits,bool allRows,
                 uint32_t firstLayer=0,uint32_t endLayer=UINT32_MAX);
    // The same work in parts, for MetalBackend::submitCommandPartsAsync: each call adds the next part to an empty
    // graph, false once none is left. The GPU starts on the first layers while the rest is still built. The chunks,
    // the pages and the buffers stay until the last call.
    // A prompt command may have several chunks, its blocks, each of which goes on where the one before it ends: every
    // block goes through the layers of the pass before the next one does, so that they use the same experts. Hidden and
    // logits are the last block's. A pass then has at most kGroupLayers layers.
    std::function<bool(CommandGraph &)> parts(std::span<const Chunk> blocks,const kv::PageStorage &,
                 const MetalBuffer &hidden,const MetalBuffer &logits,bool allRows,
                 uint32_t firstLayer=0,uint32_t endLayer=UINT32_MAX);
    static constexpr uint32_t kGroupBlocks=4,kGroupLayers=10;   // as many layers lie between those with token history, whose rows share their places
    // Memory for prompt commands of up to so many blocks, one from the start on: before the first command.
    void group(uint32_t blocks);
    [[nodiscard]] uint32_t blocks() const noexcept;
    [[nodiscard]] uint64_t groupBytes(uint32_t blocks) const;   // what group(blocks) takes
    // Waits until the store has taken up every forecast of a command that ended.
    void settle() const noexcept;
    // Of a command that ended, once: whether the Neural Engine finished all that the command gave it. If not, its results are worthless, and
    // the commands after it do without the Neural Engine until repeated() says that one of them has done its work again. After a third failure
    // they do without for good.
    [[nodiscard]] bool whole();
    void repeated();
    // starts reading the TokenHistory rows of prompt positions
    // [first, first + count) of `tokens` for a later chunk (a hint).
    void prefetchHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const;
    // Starts reading the first TokenHistory layer's rows of decode positions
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
