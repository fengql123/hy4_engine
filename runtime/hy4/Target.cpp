#include "hy4/Neural.hpp"
#include "hy4/PassProducts.hpp"
#include "hy4/PrefillTiles.hpp"
#include "hy4/UnitHistory.hpp"
#include "hy4/UnitPicks.hpp"
// The Hy4-flash path of Splash's Hy4FlashTarget. One host load per
// routed layer covers all its tiles. A verify block is a contiguous path.
#include "hy4/Target.hpp"
#include "hy4/Rotary.hpp"
#include "device/KernelCalibration.hpp"
#include "device/KernelTable.hpp"
#include <atomic>
#include <functional>
#include <map>
#include <numeric>
#include <string_view>
#include <thread>
#include "AwakeClock.hpp"
#include "hy4/Activation.hpp"
#include "metal/abi/VerifyTree.h"
#include "metal/abi/StateCodec.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneBindings.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdio>

namespace splash::hy4 {
namespace { BiasCounters biasTotals; }
float expertBias() {
    static const float penalty=[] {
        const char *e=std::getenv("HY4_EXPERT_BIAS");
        // 0.2 by default, also when turned on without a number ("on" or "1"); "off" or 0 is exact routing.
        if (!e || !*e) return 0.2F;
        // Any other number 0..2 is still accepted for experiments ("1.0" is a number, "1" means on).
        const std::string_view sv(e);
        if (sv=="on" || sv=="1") return 0.2F;
        if (sv=="off") return 0.0F;
        char *end=nullptr;
        const float v=std::strtof(e,&end);
        if (end==e || *end || !(v>=0.0F && v<=2.0F)) throw std::invalid_argument("HY4_EXPERT_BIAS expects 0..2");
        return v;
    }();
    return penalty;
}
BiasCounters biasCounters() {return biasTotals;}
kv::Layout pagesFor(const format::Manifest &m) {
    kv::Layout l;
    l.attentionLayers=m.descriptor.layers;
    l.kvHeads=1; l.headDimension=HY4_KV_SLOT;
    l.format=kv::Format::Int8;
    l.valuesTokenMajor=true;
    l.windowTokens=m.descriptor.window;
    l.indexedLayers=m.descriptor.sparseLayers;
    l.windowedLayers=((1ull<<l.attentionLayers)-1)&~l.indexedLayers;
    l.indexDimension=HY4_INDEX_DIM;
    l.packedSlim=kvPack4();
    return l;
}
namespace {
constexpr uint32_t kThreads = 256;
constexpr uint64_t bf16Bytes = 2, f32Bytes = 4;
constexpr uint32_t kChunkRows = SPLASH_PREFILL_TOKEN_BUDGET;
constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kTokenHistoryLayers = 4;
constexpr uint32_t kAttendSplits = 8;      // splits of a DSA decode row's keys (window rows: half)
constexpr uint32_t kAttendSplitsMax = 32;  // scratch capacity
inline std::pair<uint32_t,uint32_t> attendSplits(uint32_t rows) {
  constexpr std::pair all{kAttendSplits,kAttendSplits/2};
  constexpr std::pair one{2*kAttendSplits,kAttendSplits};
  return rows==1?one:all;
}
constexpr uint32_t kTokenHistoryRow = HY4_TOKEN_HISTORY_HEADS * HY4_TOKEN_HISTORY_DIM;

uint32_t ceilDiv(uint64_t a, uint64_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

template <class T> T *contents(const MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// The rows of a command's token history that are still being read, by layer, and the reads that start once the first layer's rows are in.
struct HistoryReads final {
  std::vector<Hy4TokenHistoryTables::Job> later;
  std::array<std::vector<std::shared_ptr<Hy4TokenHistoryTables::Pending>>,64> rows;
};

// A slot of rows whose streams persist through a command's passes: a prompt chunk's (kChunkRows) or a decode
// step's (tileRows), with the host's inputs of its rows.
struct Slot final {
  uint32_t capacity = 0;
  MetalBuffer streams;     // [rows][4][3072], half in a prompt pass over all its rows (onePass), else float
  MetalBuffer rows;        // Hy4RowInfo [rows]
  MetalBuffer positions;   // u32 [rows]
  MetalBuffer lanes;       // SplashLaneRows [tiles + 1][kLanes], tile-local rows, then the command's
  MetalBuffer tokenHistoryRows;  // bf16 [4][rows][16][96]: of the four layers; the blocks of a group share them, each one's of the layer they are at
  MetalBuffer tokenHistoryMask;  // u32 [4][rows]
  MetalBuffer embedRows;   // the rows by token (byToken)
  // The current DSA layer's BF16 token keys. Later tiles pool the groups crossing tile boundaries.
  MetalBuffer indexKeys;
  // A decode pass writes its indexer lists with the row info (pool groups, pending copies and score batches).
  MetalBuffer laneItems;
  HistoryReads reads;
  bool unitHistory=false;  // the processor's matrix units have the token history of its rows (UnitHistory)
};


struct Scratch {
  MetalBuffer x,normed,branch,queryA,queryNormed,query,kv,latent,queryLatent,outputLatent,gate,heads,
              denseGateUp,denseActivation,routerLogits,combined,sharedGateUp,sharedActivation,routed,
              tokenHistoryEmbedding,tokenHistoryKeys,tokenHistoryQueries,tokenHistoryValue,headNormed,post,sharedOut,chosen,
              routeWeights,latentRows,frequencies,mixPartials,guessMix,indexQuery,indexWeights,
              indexSelected,indexScores,indexPool,attendParts,attendMaxima,output,guessX,
              guessNormed,guessPost,guessIds,guessScores,guessWeights;
  MetalBuffer earlyIds,lateIds,earlySlots,aheadStreams;
  MetalBuffer laneScores;  // index scores of a decode pass's rows (kLaneScoreRows x stride)
  MetalBuffer exactChosen; // Routing penalty: the exact picks beside the biased ones (HY4_EXPERT_BIAS > 0 only)
};
// Lane-batched indexer bounds: the rows of a decode pass it takes (else one dispatch per request) and its item lists.
constexpr uint32_t kLaneScoreRows = 64;
constexpr uint32_t kLaneItems = 3 * kLaneScoreRows + 2 * SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kMixSlices=HY4_STREAMS*HY4_HIDDEN/1024;
// A row's index token key, bf16.
constexpr uint64_t kIndexKeyBytes = uint64_t{HY4_INDEX_DIM} * 2;
// The score scratch's groups a row: those of the model's native context and a verify block past it.
constexpr uint32_t indexScoreStride(const Hy4FlashLayout &l) {
  return static_cast<uint32_t>((uint64_t{l.nativeContextTokens} + 64 + HY4_INDEX_GROUP - 1) / HY4_INDEX_GROUP);
}

struct Placed final {
  uint64_t bytes;
  bool shared;
  const char *label;
};

} // namespace

namespace {
// Who makes a prompt pass's gates and output products, in evaluations of 512 rows: the Neural Engine alone needs longer for a window layer's
// products (25 ms for 2,048 rows on an M4 Pro) than the GPU for its attention, so the processor's matrix units take some. By a simulation of the
// three with their measured times.
struct AttentionShares {
  struct One {uint32_t block,evaluation;};
  bool early=false;                   // the Neural Engine makes the first evaluation of the gates before all else, while the GPU has other rows to do
  std::vector<One> gates,outputs;     // the processor's, in its order
  std::vector<uint32_t> after;        // the block whose attention comes before the GPU makes a block's output inputs
  // For `blocks` of rows, the last of `last`, after others whose tokens they see or not.
  static AttentionShares of(uint32_t blocks,uint32_t last,bool before) {
    switch (blocks) {
    case 1: return {false,{{0,1}},{{0,3}},{0}};
    case 2: if (before) return {false,{{0,1}},{{0,3},{1,3}},{0,1}};
            return {true,{{0,1}},{{0,3},{1,3}},{0,1}};
    case 3: if (before) return {true,{{0,1},{2,1}},{{0,3},{1,3},{2,3}},{0,1,2}};
            if (last<=256) return {false,{{1,1},{2,0},{2,1}},{{0,0},{2,0},{2,3}},{1,1,2}};
            return {true,{{0,1},{2,1}},{{0,2},{0,3},{2,3}},{1,1,2}};
    case 4: if (before) return {false,{{0,1},{2,1},{3,1}},{{0,3},{1,3},{2,3},{3,3}},{1,2,2,3}};
            return {true,{{0,1},{2,1}},{{0,3},{1,2},{1,3},{2,3},{3,3}},{1,1,2,3}};
    default: return {false,{},{},{0,1,2,3}};
    }
  }
};
}
struct Target::Impl {
    MetalBackend &backend_;
    const Weights &weights_;
    const Hy4FlashLayout &layout_;
    Products &products_;
    prefetch::ExpertStore &store_;
    Hy4TokenHistoryTables tokenHistory_;
    uint32_t tileRows_,stripRows_=PrefillTiles::window;
    Scratch s_;
    Slot slot_;
    std::vector<MetalBuffer Scratch::*> scratchOwners_;
    // Prefill memory: a slot for each block of a prompt command, which no decode or
    // draft touches. A command that runs in layer passes keeps its rows'
    // streams and inputs here while other lanes decode between its passes
    // (BatchPlan::passes; Splash's prefill memory, QwenTarget).
    std::vector<Slot> prefill_;
    static_assert(kGroupBlocks<=kTokenHistoryLayers);   // the places of the token history's rows
    // The drafter's inputs. They are its own so that the target's next ones can be written while it runs.
    Slot draft_;
    MetalBuffer draftPrevious_,draftRows_,draftDraws_,allGroups_;
    MetalBuffer current_;
    bool halves_=false;      // whether these streams are
    // kvPack4: a prompt chunk's packed pages of one layer as INT8 pages (hy4_kv_unpack), and the table that finds them.
    static constexpr uint32_t kInt8LayerPageBytes=2*kv::kPageTokens*(HY4_KV_SLOT+4), kUnpackRows=16;
    uint32_t unpackPages_=0;
    MetalBuffer unpacked_,unpackedTable_,kvPanel_;
    MetalBuffer passSums_;   // the expert sums of a prompt pass's rows (Products::passSums)
    // Scratch of a prompt pass's rows (promptLayer): a sublayer's input and output, half [rows][3072]; the prepared inputs of the
    // products that read the input (pass::prepare), then of one that reads another's output; the sums of products in parts; the query
    // through its first product and the keys as they go to the pages; the router's scores; and half rows as wide as the heads: their
    // queries, their gates, whose place the outputs take, and the output projection's prepared inputs. A gated block has its gate and
    // up in the first two and its last product's inputs in the third.
    struct Pass {
      MetalBuffer x,output,partial,queryA,kv,latent,router,query,gate;
      pass::Inputs second,wide;
      std::array<pass::Inputs,3> prepared;
    } pass_;
    // Attention of a prompt pass over a range of tokens from expanded keys and values (hy4/window.metal): the rings of the
    // tokens' keys, rotary keys and values, the probabilities of 512 rows, the gathered latents of a product, and its result where the GPU makes it.
    // They take scratch of the latent form: the values and this result the page-unpack scratch, the keys the top of the attended latents, the
    // probabilities and latents the absorbed queries. No `values`: no room, the latent form stays.
    static constexpr uint32_t kWindowRing=1024,kWindowPrior=512,kExpandedRows=256;
    struct Window { MetalBuffer keys,values,steps,rope,weights,latent,expanded; } window_;
    // The products with matrices of fixed weights on the Neural Engine, where this Mac has them.
    std::unique_ptr<Neural> neural_;
    std::unique_ptr<NeuralExperts> neuralExperts_;   // only with neural_
    struct Loading {
        std::atomic<bool> leave{false};
        std::thread thread;
        ~Loading() {leave.store(true); if (thread.joinable()) thread.join();}
    } loading_;                                      // of their programs
    std::unique_ptr<UnitExperts> units_;             // none where the processor has no matrix units
    std::unique_ptr<UnitHistory> unitHistory_;       // only with units_
    std::unique_ptr<UnitPicks> unitPicks_;           // only with units_
    bool unitsAwake_=false;                          // when the prompt pass under way began
    uint32_t historyNext_=0;                         // the layer whose rows a group's blocks read next, among those with token history
    bool neuralUsed_=false;                          // by a command since whole() was asked
    // The rings' slots for each head: a sliding-window layer's 1,024 tokens, the 2,048 of a sparse layer's half as many heads.
    uint32_t ringSlots(uint32_t heads) const { return kWindowRing*layout_.attentionQueryHeads/heads; }
    static uint64_t windowBytes(uint64_t rows,uint64_t heads,uint64_t columns) {   // probabilities, then the tiles' masses and units
      return rows*heads*(columns*2+columns/HY4_WINDOW_TILE*(f32Bytes+2));
    }
    // A decode pass's packed groups decoded once a layer (hy4_kv_need, hy4_kv_gather) into the same scratch.
    bool gather_=false;
    MetalBuffer gatherList_,gatherNeed_;
    const char *act="f32";
    ops::KernelCalibration::DraftKernels draftKernels_{};
    // The panels of the head, of 128 tokens each, a drafter step scores for each lane. Of the first hidden rows' best 64
    // of 944 panels, a step's own best token lies outside once in 200 proposals.
    static constexpr uint32_t kDraftPanels=64;
    // For measurements (HY4_DRAFT_HEAD=full): every step scores the whole vocabulary.
    const bool draftFullHead_=[] {
        const char *e=std::getenv("HY4_DRAFT_HEAD");
        const std::string_view v(e?e:"");
        if (!v.empty() && v!="full" && v!="two-stage") throw std::invalid_argument("HY4_DRAFT_HEAD expects two-stage or full");
        return v=="full";
    }();
    std::array<MetalBuffer,3> draftFull_;
    uint32_t splitAttentionRows_=8;
    metal::SharedEvent forecast_;
    // Whether a layer's forecast still goes to the store, on the backend's runner, after the GPU went on.
    std::atomic<bool> naming_{false};
    uint64_t serial_=0;
    uint32_t projectionTile_=0,sharedMixFrom_=0;
    metal::WeightPolicy::ProjectionPolicy projection_{};
    Impl(MetalBackend &backend,const Weights &weights,Products &products,prefetch::ExpertStore &store,
         const std::filesystem::path &root,uint32_t tileRows,bool probe)
        :backend_(backend),weights_(weights),layout_(weights.layout),products_(products),store_(store),
         tokenHistory_(root,probe,&store.ssdReaders()),tileRows_(tileRows) {
        if (!tileRows || (tileRows>PrefillTiles::window && tileRows!=2*PrefillTiles::window)) throw std::invalid_argument("Hy4 tile capacity");
        std::fprintf(stderr,"MEASURED lane batch kv 1 attend 1 index 1\n");
        forecast_=backend.newSharedEvent();
        {
            auto policy=metal::WeightPolicy::select(backend.capabilities());
            draftKernels_=ops::KernelCalibration::of(backend.capabilities()).draftKernels;
            splitAttentionRows_=policy.splitAttentionRows;
            if (expertBias()>0) {
                s_.exactChosen=backend.allocateBuffer(uint64_t{kChunkRows}*layout_.expertsPerToken*4,
                                                      metal::BufferStorage::Shared,"BIAS exact picks");
            }
            {
                // Every decode pass up to cycleRows splits (as the fork), so the split buffers hold that many rows.
                const uint64_t rows=std::max(policy.narrowLate,Products::splitRows());
                const auto slots=rows*layout_.expertsPerToken;
                using Storage=metal::BufferStorage;
                s_.earlyIds=backend.allocateBuffer(slots*4,Storage::Shared,"resident picks");
                s_.lateIds=backend.allocateBuffer(slots*4,Storage::Shared,"pending picks");
                s_.earlySlots=backend.allocateBuffer(slots*layout_.expertIntermediateSize*4,
                                                    Storage::Private,"saved expert outputs");
                s_.aheadStreams=backend.allocateBuffer(rows*layout_.hiddenSize*HY4_STREAMS*activationBytes(),
                                                       Storage::Private,"forecast streams");
            }
            stripRows_=policy.stripRows;
            projection_=policy.projection;
            sharedMixFrom_=policy.projectionTile;
            projectionTile_=policy.projectionTile;
        }
        const auto allocate=[&](Placed p) {
            return backend.allocateBuffer(p.bytes,p.shared?metal::BufferStorage::Shared:metal::BufferStorage::Private,p.label);
        };
        // Only the streams, routing results and per-chunk data survive a tile.
        // Each row below names the same bytes in successive, serial GPU phases.
        // Use bounded views and keep independent allocations for calibration.
        uint64_t outputViews=0;   // the longest view at the start of the attended latents
        forEachScratch(layout_,tileRows_,[&](MetalBuffer Scratch::*field,Placed p){
            if (field==&Scratch::attendParts || field==&Scratch::output) {
                auto spare=products_.betweenExperts(backend,p.bytes,field==&Scratch::output);
                if (spare) {
                    s_.*field=std::move(spare);
                    return;
                }
            }
            MetalBuffer *owner=nullptr;
            // Token history precedes QKV. Expansion follows the last attention
            // read of Q and absorbed Q. The FFN follows expansion, also in DFly.
            if (field==&Scratch::tokenHistoryEmbedding) owner=&s_.normed;
            if (field==&Scratch::tokenHistoryValue || field==&Scratch::heads ||
                field==&Scratch::routerLogits || field==&Scratch::routed || field==&Scratch::guessX) owner=&s_.query;
            if (field==&Scratch::tokenHistoryKeys || field==&Scratch::gate ||
                field==&Scratch::denseGateUp || field==&Scratch::sharedGateUp ||
                field==&Scratch::combined) owner=&s_.queryLatent;
            if (field==&Scratch::tokenHistoryQueries || field==&Scratch::indexQuery ||
                field==&Scratch::denseActivation || field==&Scratch::sharedActivation ||
                field==&Scratch::branch) owner=&s_.outputLatent;
            // Split-attention partials live only between attention and merge.
            if (field==&Scratch::indexScores ||
                field==&Scratch::laneScores) owner=&s_.attendParts;
            // The batched draft gather writes one panel per listed tile
            // while later corrections still need their guessX inputs.
            const bool correction=field==&Scratch::guessX;
            const uint64_t panels=ceilDiv(layout_.vocabularySize,128);
            if (correction && owner->sizeBytes()<p.bytes+kLanes*panels*128*4)
                owner=nullptr;
            if (owner && owner->sizeBytes()>=p.bytes) {
                if (owner==&s_.outputLatent) outputViews=std::max(outputViews,p.bytes);
                s_.*field=view(*owner,correction?owner->sizeBytes()-p.bytes:0,p.bytes);
            } else {
                // The Neural Engine reads and writes the attention's while the experts run.
                const bool lent=field==&Scratch::queryLatent || field==&Scratch::outputLatent || field==&Scratch::query ||
                                field==&Scratch::latentRows || field==&Scratch::sharedOut;   // the last two the processor's matrix units too
                s_.*field=allocate({p.bytes,p.shared || lent,p.label});
                if (!p.shared) scratchOwners_.push_back(field);
            }
        });
        // A decode pass: the lanes' verified rows.
        slot_.capacity=kLanes*std::max(SPLASH_DRAFT_QUERY_ROWS,weights_.draft.block+1);
        forEachSlot(layout_,{slot_.capacity,tileRows,stripRows_},f32Bytes,[&](MetalBuffer Slot::*field,Placed p){slot_.*field=allocate(p);});
        if (const uint32_t block=weights.draft.block) {
            using Storage=metal::BufferStorage;
            const auto shared=[&](uint64_t bytes,const char *label) { return backend.allocateBuffer(bytes,Storage::Shared,label); };
            draft_.capacity=kLanes*block;
            draft_.streams=slot_.streams;
            draft_.rows=shared(draft_.capacity*sizeof(Hy4RowInfo),"draft row info");
            draft_.positions=shared(draft_.capacity*4ull,"draft positions");
            draft_.lanes=shared(kLanes*sizeof(SplashLaneRows),"draft lanes");
            draft_.embedRows=shared((kLanes+1)*12ull,"draft tokens");
            draftPrevious_=shared(uint64_t{kLanes}*layout_.hiddenSize*activationBytes(),"draft previous rows");
            draftRows_=shared(draft_.capacity*4ull,"draft proposal rows");
            draftDraws_=shared(draft_.capacity*sizeof(Hy4Draw),"draft draws");
            allGroups_=shared(HY4_INDEX_LIST*4ull,"draft dense groups");
            if (draftFullHead_) {
                const uint64_t panels=weights_.lmHead.encoded->matrix->out/128,rows=draft_.capacity;
                draftFull_={shared(rows*panels*4,"draft all panels"),shared(rows*panels*8,"draft panel winners"),
                            shared(rows*panels*128*4,"draft all scores")};
            }
            std::iota(contents<uint32_t>(allGroups_),contents<uint32_t>(allGroups_)+HY4_INDEX_LIST,0u);
        }
        // One contiguous BF16 kv_b panel serves all wide tiles of a
        // layer. The next layer overwrites it only after the final expand.
        const uint64_t maxHeads=std::max(layout_.attentionQueryHeads,layout_.sparseQueryHeads);
        kvPanel_=allocate({maxHeads*HY4_KV_B_ROWS*HY4_LATENT*bf16Bytes,false,"hy4-kv-panel"});
        prefill_.reserve(kGroupBlocks);   // a command keeps a reference
        prefill_.emplace_back().capacity=kChunkRows;
        static_assert(2*Products::splitRows()<=kChunkRows);   // whose streams are floats
        forEachSlot(layout_,{kChunkRows,tileRows,stripRows_},bf16Bytes,[&](MetalBuffer Slot::*field,Placed p){prefill_.front().*field=allocate(p);});
        if (kvPack4()) {
            // A prompt chunk's unpacked pages of one layer (hy4_kv_unpack), and the page table its rows read them by.
            unpackPages_=2048;
            unpacked_=backend.allocateBuffer(uint64_t{unpackPages_}*kInt8LayerPageBytes,metal::BufferStorage::Shared,
                                             "hy4-kv-unpacked",metal::BufferReach::Addressed);
            unpackedTable_=backend.allocateBuffer(uint64_t{ceilDiv(layout_.nativeContextTokens,kv::kPageTokens)}*sizeof(SplashKvPage),
                                                  metal::BufferStorage::Shared,"hy4-kv-unpacked-table");
            backend.setTableReach(unpackedTable_,std::array{unpacked_});
            gather_=unpacked_.sizeBytes()>=uint64_t{HY4_GATHER_TOKENS}*(2*HY4_KV_SLOT+8);
            if (gather_) {
                gatherList_=backend.allocateBuffer((HY4_GATHER_TOKENS/HY4_INDEX_GROUP+kLanes)*sizeof(uint32_t),
                                                   metal::BufferStorage::Private,"hy4-kv-gather-list");
                gatherNeed_=backend.allocateBuffer(HY4_GATHER_ROWS*HY4_INDEX_LIST*sizeof(uint32_t),
                                                   metal::BufferStorage::Private,"hy4-kv-gather-need");
            }
        }
        // The attention's scratch is idle from the experts' sums to the last projection that reads them.
        std::vector<MetalBuffer> spare;   // what the GPU's own products leave of it to the experts on the Neural Engine
        {
            const uint64_t bytes=4ull*kChunkRows*layout_.expertIntermediateSize;
            passSums_=s_.queryLatent.sizeBytes()>=bytes ? view(s_.queryLatent,0,bytes)
                                                        : allocate({bytes,false,"prompt pass sums"});
            // So is it while they run: room for the slots of two batches.
            std::array<MetalBuffer,4> slots;
            std::array<uint64_t,4> used{};
            const std::array<const MetalBuffer *,4> idle{&unpacked_,&s_.queryLatent,&s_.outputLatent,&s_.query};
            const uint64_t need=products_.passBytes();
            for (auto &slot:slots) {
                if (&slot==&slots[2])
                    for (size_t j=0;j<idle.size();++j) if (idle[j]->sizeBytes()>used[j]) spare.push_back(view(*idle[j],used[j],idle[j]->sizeBytes()-used[j]));
                for (size_t j=0;j<idle.size() && !slot;++j) if (idle[j]->sizeBytes()>=used[j]+need) {
                    slot=view(*idle[j],used[j],need);
                    used[j]+=need;
                }
                if (!slot) slot=allocate({need,false,"prompt pass slots"});
            }
            products_.passScratch(std::move(slots));
        }
        slot_.laneItems=allocate({uint64_t{kLaneItems}*16,true,"hy4-lane-items"});
        {
            // A prompt pass's scratch, where the other steps of a layer leave memory idle:
            //   the experts' products    the gates, then the queries; at the queries' end the partial sums, dead before the queries are
            //                            written and written again after their last use
            //   the attended latents     the sublayer's input and what the keys are made of, before the first attended latent; the
            //                            router's scores after the keys
            //   the tiles' queries       the sublayer's output, from its last product to the next sublayer's input; the first query factor
            //   the absorbed queries     the inputs of the attention's output product, after the attention
            //   the routed and the shared expert's rows   the prepared inputs, read before those rows are written
            const uint64_t rows=kChunkRows, h=layout_.hiddenSize, routed=layout_.expertIntermediateSize;
            const uint64_t wide=std::max<uint64_t>(layout_.attentionQueryHeads*HY4_VALUE_DIMS,layout_.intermediateSize);
            const auto place=[&](const MetalBuffer &owner,uint64_t &used,uint64_t width,uint64_t bytes,const char *label) {
                const uint64_t size=rows*width*bytes, at=used;
                if (!owner || owner.sizeBytes()<at+size) return allocate({size,false,label});
                used+=size;
                return view(owner,at,size);
            };
            const auto between=products_.betweenExperts(backend,2*rows*wide*2,false);
            uint64_t gated=0,latents=0,queries=0,absorbed=0,routedRows=0,sharedRows=0;
            pass_.gate=place(between,gated,wide,2,"pass gates"); pass_.query=place(between,gated,wide,2,"pass queries");
            const uint64_t sums=rows*(h+routed)*4;
            if (sums+rows*routed*2>pass_.query.sizeBytes()) throw std::logic_error("Hy4 prompt pass sums");   // the shared expert's gates precede them
            pass_.partial=view(pass_.query,pass_.query.sizeBytes()-sums,sums);
            pass_.x=place(s_.outputLatent,latents,h,2,"pass input"); pass_.second.x=place(s_.outputLatent,latents,routed,2,"pass second inputs");
            pass_.kv=place(s_.outputLatent,latents,HY4_LATENT+HY4_ROPE_DIMS,4,"pass keys");
            pass_.latent=place(s_.outputLatent,latents,std::max(HY4_LATENT,layout_.experts),4,"pass latents"); pass_.router=pass_.latent;
            outputViews=std::max(outputViews,latents);
            pass_.output=place(s_.query,queries,h,2,"pass output"); pass_.queryA=place(s_.query,queries,layout_.queryRank,4,"pass query");
            pass_.wide.x=place(s_.queryLatent,absorbed,wide,2,"pass wide inputs");
            pass_.prepared[0].x=place(s_.latentRows,routedRows,h,2,"pass prepared inputs");
            for (const int j:{1,2}) pass_.prepared[j].x=place(s_.sharedOut,sharedRows,h,2,"pass prepared inputs");
            for (auto *to:{&pass_.second,&pass_.wide,&pass_.prepared[0],&pass_.prepared[1],&pass_.prepared[2]})
                to->factors=allocate({to->x.sizeBytes()/pass::kSum,false,"pass factors"});
        }
        if (layout_.slidingWindow && layout_.slidingWindow<=kWindowPrior && tileRows_>=kWindowPrior) {
            const uint64_t heads=layout_.attentionQueryHeads;
            const uint64_t keys=heads*kWindowRing*HY4_NOPE_DIMS, values=heads*kWindowRing*HY4_VALUE_DIMS, steps=2*heads*kWindowRing*f32Bytes;
            const uint64_t expanded=kExpandedRows*heads*HY4_KV_B_ROWS*2;
            const uint64_t slots=std::max(kWindowRing,layout_.sparseQueryHeads ? ringSlots(layout_.sparseQueryHeads) : 0u);
            const uint64_t rope=HY4_WINDOW_TOKENS*(HY4_ROPE_DIMS+f32Bytes), latent=uint64_t{kWindowPrior}*HY4_LATENT*f32Bytes;
            const uint64_t weights=std::max(windowBytes(tileRows_,heads,kWindowPrior+64),
                                            windowBytes(tileRows_,layout_.sparseQueryHeads,slots));
            const uint64_t out=s_.outputLatent.sizeBytes(), query=s_.queryLatent.sizeBytes();
            if (unpacked_.sizeBytes()>=values+steps+expanded && out>=outputViews+keys+rope && query>=weights+latent &&
                slots<=HY4_WINDOW_COLUMNS) {
                window_.values=view(unpacked_,0,values);
                window_.steps=view(unpacked_,values,steps);
                window_.expanded=view(unpacked_,values+steps,expanded);
                window_.keys=view(s_.outputLatent,out-keys-rope,keys);
                window_.rope=view(s_.outputLatent,out-rope,rope);
                window_.latent=view(s_.queryLatent,query-latent,latent);
                window_.weights=view(s_.queryLatent,0,weights);
            }
        }
        if (const char *v=std::getenv("HY4_NEURAL"); !probe && !(v && std::string_view(v)=="0")) {
            try {
                if (const auto why=ane::unavailable()) throw std::runtime_error(*why);
                // Window layers leave the unpacked pages of the others idle, but for their rings.
                const uint64_t rings=window_.values.sizeBytes()+window_.steps.sizeBytes()+window_.expanded.sizeBytes(),need=pass_.gate.sizeBytes();
                const bool room=window_.expanded && unpacked_.sizeBytes()>=rings+need+16384;
                neural_=std::make_unique<Neural>(backend,weights,pass_.gate,pass_.query,
                                                 room ? view(unpacked_,(unpacked_.sizeBytes()-need)/16384*16384,need) : MetalBuffer{});
                spare.push_back(neural_->lent());
                neuralExperts_=std::make_unique<NeuralExperts>(backend,store.manifest(),std::move(spare));
                products_.passNeural(neuralExperts_.get());
                // Its programs take seconds to load, and half a minute where macOS has not compiled them before: prompts go without them until then.
                loading_.thread=std::thread([&leave=loading_.leave,products=neural_.get(),experts=neuralExperts_.get()] {
                    const auto begin=AwakeClock::now();
                    const auto since=[&] {return std::chrono::duration<double>(AwakeClock::now()-begin).count();};
                    try {
                        products->load(std::chrono::seconds(120),leave);
                        const double first=since();
                        experts->load(std::chrono::seconds(120),leave);
                        std::fprintf(stderr,"MEASURED neural engine loaded seconds %.1f %.1f bytes %llu %llu\n",first,since(),
                                     static_cast<unsigned long long>(products->bytes()),static_cast<unsigned long long>(experts->bytes()));
                    } catch (const std::exception &e) {
                        if (!leave.load()) std::fprintf(stderr,"Prompts go without the Neural Engine: %s\n",e.what());
                    }
                });
                if (v && std::string_view(v)=="wait") loading_.thread.join();
            } catch (const std::exception &e) {
                std::fprintf(stderr,"Prompts go without the Neural Engine: %s\n",e.what());
            }
        }
        if (const char *v=std::getenv("HY4_UNITS"); !probe && !(v && std::string_view(v)=="0") && UnitExperts::available()) {
            const auto processor=std::make_shared<cpu::MatrixUnits>();
            units_=std::make_unique<UnitExperts>(backend,store.manifest(),processor);
            products_.passUnits(units_.get());
            if (neural_) neural_->lendUnits(processor);
            unitHistory_=std::make_unique<UnitHistory>(backend,weights,processor,kChunkRows);
            unitPicks_=std::make_unique<UnitPicks>(backend,processor);
        }
    // Every DSA layer's pooling weights in one buffer (the commit pools any layer's in one dispatch).
    for (uint32_t layer = 0; layer < layout_.layers; ++layer) {
      const auto &indexer = weights_.layers[layer].attention.indexer;
      if (!layout_.sparse(layer) || !indexer) continue;
      float *block = contents<float>(s_.indexPool) + uint64_t{layout_.sparseIndex(layer)} * HY4_INDEX_POOL_FLOATS;
      const auto copy = [&](const MetalBuffer &from, uint64_t floats) {
        if (!from.contents() || from.sizeBytes() < floats * f32Bytes)
          throw std::invalid_argument("a Hy4 indexer pooling weight is not CPU-visible or too small");
        std::memcpy(block, from.contents(), floats * f32Bytes);
        block += floats;
      };
      constexpr uint64_t d = HY4_INDEX_DIM;
      copy(indexer->keyValue, d * d);
      copy(indexer->keyGate, d * d);
      copy(indexer->positions, HY4_INDEX_GROUP * d);
      copy(indexer->keyNorm, d);
    }
    fillRotaryFrequencies(contents<float>(s_.frequencies), layout_.rotaryTheta, layout_.slidingTheta);

    }

    // The reads under way tell members that end before the tables do.
    ~Impl() {for (Slot &slot:prefill_) joinHistory(slot);}

    // What the blocks of a group have for themselves; the rest lives within a layer, or a block's place in it is one of the token history's four.
    static bool own(MetalBuffer Slot::*field) {
        return field!=&Slot::indexKeys && field!=&Slot::tokenHistoryRows && field!=&Slot::tokenHistoryMask;
    }
    uint64_t groupBytes(uint32_t blocks) const {
        uint64_t bytes=0;
        forEachSlot(layout_,{kChunkRows,tileRows_,stripRows_},bf16Bytes,[&](MetalBuffer Slot::*field,Placed p){if (own(field)) bytes+=p.bytes;});
        return (blocks-1)*bytes;
    }
    void group(uint32_t blocks) {
        if (!blocks || blocks>kGroupBlocks) throw std::invalid_argument("Hy4 prompt blocks");
        while (prefill_.size()<blocks) {
            const Slot &first=prefill_.front();
            Slot slot;
            slot.capacity=kChunkRows;
            forEachSlot(layout_,{kChunkRows,tileRows_,stripRows_},bf16Bytes,[&](MetalBuffer Slot::*field,Placed p) {
                slot.*field=own(field) ? backend_.allocateBuffer(p.bytes,p.shared ? metal::BufferStorage::Shared : metal::BufferStorage::Private,p.label)
                                       : first.*field;
            });
            prefill_.push_back(std::move(slot));
        }
    }

    static_assert(PrefillTiles::window*HY4_TOP_K==4096);
    using Tile=PrefillTiles::Tile;
    struct Rows { uint32_t first=0,count=0; };
    // A sublayer's output in a prompt pass, whose residual update the next sublayer's input step makes on the way (advance).
    struct Branch {
        MetalBuffer output,other;          // half [rows][3072]; `other` adds to it (the shared expert's output), or is none
        const MetalBuffer *norm=nullptr;   // none: the streams have every update
        // Where the Neural Engine makes them, a block of rows at a time (arrive): the products of a layer whose sums become them, for these rows,
        // whole blocks if others follow, which are there already.
        struct From {uint32_t layer=0; Neural::Role output{}; std::optional<Neural::Role> other; Rows rows;};
        std::optional<From> from{};
    };
    struct Command {
        const Chunk &chunk;
        Slot &slot;
        const kv::PageStorage &kv;
        PrefillTiles tiles;
        // The layers this command or pass of a command runs: [firstLayer, endLayer).
        uint32_t firstLayer=0,endLayer=UINT32_MAX;
        // Whether every row's hidden state and logits are wanted, else those of each request's last row.
        bool all=false;
        // Which of a prompt command's blocks these rows are: each goes through the pass's layers before the next one does.
        uint32_t block=0,blocks=1;
        Branch pending{};
        // The rows of the pending branch that are still sums of the Neural Engine's products (arrive).
        struct Arrived {Neural::Sums sums; Rows rows;};
        std::optional<Arrived> arrived{};

        // What follows a layer: the block's next one, the next block's first, or the next pass.
        struct Next {uint32_t layer=0,block=0;};
        [[nodiscard]] Next after(uint32_t layer) const {
            if (layer+1<endLayer) return {layer+1,block};
            return block+1<blocks ? Next{firstLayer,block+1} : Next{layer+1,0};
        }
        // The pass's first layer with routed experts.
        [[nodiscard]] uint32_t routedFrom() const {return std::max(firstLayer,1u);}
        // Whether the store reads for the layers in turn (ExpertStore::Turn).
        [[nodiscard]] bool turns() const {return chunk.turns;}
    };
  template <class Use> void forEachScratch(const Hy4FlashLayout &l, uint32_t tileRows, Use use) {
    const uint64_t r = tileRows, c = kChunkRows, hidden = l.hiddenSize, heads = l.attentionQueryHeads;
    const uint64_t width = l.expertIntermediateSize, topK = l.expertsPerToken;
    const auto add = [&](MetalBuffer Scratch::*field, uint64_t bytes, const char *label, bool shared = false) {
      use(field, Placed{bytes, shared, label});
    };
    const uint64_t maxHeads = std::max(l.attentionQueryHeads, l.sparseQueryHeads);
    add(&Scratch::attendParts, uint64_t{splitAttentionRows_} * kAttendSplitsMax * maxHeads * HY4_LATENT * f32Bytes,
        "hy4-attend-parts");
    add(&Scratch::attendMaxima,uint64_t{splitAttentionRows_}*kAttendSplitsMax*maxHeads*2*f32Bytes,"attention maxima");

    add(&Scratch::laneScores,uint64_t{kLaneScoreRows}*indexScoreStride(l)*4,"hy4-lane-scores");
    add(&Scratch::x, r * hidden * activationBytes(), "hy4-x");
    add(&Scratch::normed, r * hidden * activationBytes(), "hy4-normed");
    add(&Scratch::queryA, r * l.queryRank * activationBytes(), "hy4-query-a");
    add(&Scratch::queryNormed, r * l.queryRank * activationBytes(), "hy4-query-normed");
    add(&Scratch::query, r * heads * HY4_QUERY_HEAD * activationBytes(), "hy4-query");
    add(&Scratch::kv, r * (HY4_LATENT + HY4_ROPE_DIMS) * activationBytes(), "hy4-kv");
    add(&Scratch::latent, r * HY4_LATENT * activationBytes(), "hy4-latent");
    add(&Scratch::queryLatent, r * heads * HY4_Q_LATENT * f32Bytes, "hy4-query-latent");
    add(&Scratch::outputLatent, r * heads * HY4_LATENT * f32Bytes, "hy4-output-latent");
    add(&Scratch::branch, r * hidden * activationBytes(), "hy4-branch");
    add(&Scratch::gate, r * heads * HY4_VALUE_DIMS * activationBytes(), "hy4-gate");
    add(&Scratch::heads, r * heads * HY4_VALUE_DIMS * activationBytes(), "hy4-heads");
    add(&Scratch::denseGateUp, r * 2 * l.intermediateSize * activationBytes(), "hy4-dense-gate-up");
    add(&Scratch::denseActivation, r * l.intermediateSize * activationBytes(), "hy4-dense-activation");
    add(&Scratch::routerLogits, r * l.experts * f32Bytes, "hy4-router-logits");
    add(&Scratch::sharedGateUp, r * 2 * width * activationBytes(), "hy4-shared-gate-up");
    add(&Scratch::sharedActivation, r * width * activationBytes(), "hy4-shared-activation");
    add(&Scratch::routed, r * hidden * activationBytes(), "hy4-routed");
    add(&Scratch::tokenHistoryEmbedding, r * kTokenHistoryRow * activationBytes(), "hy4-tokenHistory-embedding");
    add(&Scratch::tokenHistoryKeys, r * HY4_STREAMS * hidden * activationBytes(), "hy4-tokenHistory-keys");
    add(&Scratch::tokenHistoryQueries, r * HY4_STREAMS * hidden * activationBytes(), "hy4-tokenHistory-queries");
    add(&Scratch::tokenHistoryValue, r * hidden * activationBytes(), "hy4-tokenHistory-value");
    const uint64_t decodeRows=std::min<uint64_t>(r,kLanes*std::max(1u,weights_.draft.block));
    add(&Scratch::headNormed, decodeRows * hidden * activationBytes(), "hy4-head-normed");
    add(&Scratch::post, c * HY4_STREAMS * f32Bytes, "hy4-post");
    add(&Scratch::sharedOut, c * hidden * activationBytes(), "hy4-shared-out");
    add(&Scratch::chosen, c * topK * 4, "hy4-chosen", true);
    add(&Scratch::routeWeights, c * topK * f32Bytes, "hy4-route-weights");
    add(&Scratch::latentRows, c * width * f32Bytes, "hy4-routed-latent");
    add(&Scratch::frequencies, HY4_ROPE_DIMS * f32Bytes, "hy4-rope-frequencies", true);
    add(&Scratch::mixPartials, std::max(8ull * kMixSlices * 9, 2ull * HY4_STREAMS * tileRows) * f32Bytes, "hy4-mix-partials");
    add(&Scratch::guessX, r * hidden * activationBytes(), "hy4-guess-x");
    add(&Scratch::guessNormed, r * hidden * activationBytes(), "hy4-guess-normed");
    add(&Scratch::guessPost, r * HY4_STREAMS * f32Bytes, "hy4-guess-post");
    add(&Scratch::guessMix, std::max(8ull * kMixSlices * 9, 2ull * HY4_STREAMS * tileRows) * f32Bytes, "hy4-guess-mix");
    const uint64_t sparse = std::popcount(l.sparseLayers);
    add(&Scratch::indexQuery, r * HY4_INDEX_HEADS * kIndexKeyBytes, "hy4-index-query");
    add(&Scratch::indexWeights, r * HY4_INDEX_HEADS * bf16Bytes, "hy4-index-weights");
    add(&Scratch::indexSelected, r * HY4_INDEX_LIST * 4, "hy4-index-selected");
    add(&Scratch::indexScores, uint64_t{HY4_INDEX_SCORE_ROWS} * indexScoreStride(l) * 4, "hy4-index-scores");
    add(&Scratch::indexPool, sparse * HY4_INDEX_POOL_FLOATS * f32Bytes, "hy4-index-pool", true);
    add(&Scratch::combined,r*width*f32Bytes,"combined");
    uint64_t widest=std::max({uint64_t(l.intermediateSize),heads*HY4_VALUE_DIMS,heads*HY4_QUERY_HEAD});
    add(&Scratch::output,r*widest*f32Bytes,"product output");
    add(&Scratch::guessIds,r*topK*4,"ahead IDs",true);
    add(&Scratch::guessScores,r*l.experts*4,"ahead logits",true);
    add(&Scratch::guessWeights,r*topK*4,"ahead scores",true);
  }
  template <class Use>
  static void forEachSlot(const Hy4FlashLayout &l, PrefillTiles tiles, uint64_t streamBytes, Use use) {
    const uint64_t r = tiles.rows;
    use(&Slot::indexKeys, Placed{r * kIndexKeyBytes, false, "hy4-index-keys"});
    use(&Slot::streams, Placed{r * HY4_STREAMS * l.hiddenSize * streamBytes, false, "hy4-streams"});
    use(&Slot::rows, Placed{r * sizeof(Hy4RowInfo), true, "hy4-row-info"});
    use(&Slot::positions, Placed{r * 4, true, "hy4-positions"});
    use(&Slot::lanes, Placed{(tiles.slots() + 1) * uint64_t{kLanes} * sizeof(SplashLaneRows), true, "hy4-lanes"});
    use(&Slot::tokenHistoryRows, Placed{kTokenHistoryLayers * r * kTokenHistoryRow * bf16Bytes, true, "hy4-tokenHistory-rows"});
    use(&Slot::tokenHistoryMask, Placed{kTokenHistoryLayers * r * 4, true, "hy4-tokenHistory-mask"});
    use(&Slot::embedRows, Placed{r * 12, true, "hy4-embed-rows"});
  }

  // The rows of `ids` by token, for `embed`: the different tokens, each with the end of its rows, in the first 8 bytes a row of `to`, then the rows.
  // How many tokens.
  static uint32_t byToken(const MetalBuffer &to, std::span<const uint32_t> ids) {
    auto *tokens = contents<std::array<uint32_t, 2>>(to);
    auto *rows = reinterpret_cast<uint32_t *>(tokens + ids.size());
    std::iota(rows, rows + ids.size(), 0u);
    std::sort(rows, rows + ids.size(), [&](uint32_t a, uint32_t b) { return ids[a] != ids[b] ? ids[a] < ids[b] : a < b; });
    uint32_t count = 0;
    for (uint32_t i = 0; i < ids.size(); ++i) {
      if (!i || ids[rows[i]] != ids[rows[i - 1]]) tokens[count++][0] = ids[rows[i]];
      tokens[count - 1][1] = i + 1;
    }
    return count;
  }

  // The host's inputs of a command's rows; how many different tokens they are.
  uint32_t prepareRows(const Command &command) const {
    const Chunk &chunk = command.chunk;
    auto *info = contents<Hy4RowInfo>(command.slot.rows);
    auto *positions = contents<uint32_t>(command.slot.positions);
    for (const Sequence &sequence : chunk.sequences)
      for (uint32_t i = 0; i < sequence.rows; ++i) {
        const uint32_t position = static_cast<uint32_t>(sequence.committed) + i;
        positions[sequence.rowBegin + i] = position;
        info[sequence.rowBegin + i] = {position, position, position + 1, 0, 0,
                                       static_cast<uint32_t>(&sequence - chunk.sequences.data()), 0, 0};
      }

    std::vector<uint32_t> tokens(chunk.rows);
    for (const auto &seq:chunk.sequences) {
        if (seq.committed>seq.history.size() || seq.rows>seq.history.size()-seq.committed)
            throw std::invalid_argument("Hy4 short history");
        const auto from=seq.history.subspan(seq.committed,seq.rows);
        if (std::ranges::any_of(from,[&](uint32_t id){return id>=layout_.vocabularySize;}))
            throw std::invalid_argument("invalid embedding ID");
        std::ranges::copy(from,tokens.begin()+seq.rowBegin);
    }
    const uint32_t different=byToken(command.slot.embedRows,tokens);
    auto *lanes = contents<SplashLaneRows>(command.slot.lanes);
    // Those of each tile, then those of the command.
    for (uint32_t t = 0; t <= command.tiles.count(); ++t) {
      const Tile tile = t < command.tiles.count() ? command.tiles[t] : Tile{t, 0, chunk.rows};
      if (chunk.sequences.size() > kLanes) throw std::invalid_argument("a Hy4 chunk holds more sequences than lanes");
      for (uint32_t s = 0; s < kLanes; ++s) {
        SplashLaneRows &rows = lanes[t * kLanes + s];
        rows = {0, 0};
        if (s >= chunk.sequences.size()) continue;
        const Sequence &sequence = chunk.sequences[s];
        const uint32_t begin = std::max(sequence.rowBegin, tile.first);
        const uint32_t end = std::min(sequence.rowBegin + sequence.rows, tile.first + tile.rows);
        if (begin < end) rows = {begin - tile.first, end - begin};
      }
    }
    if (laneIndex(command)) {
      const LaneIndexLists lists = laneIndexLists(chunk);
      auto *items = contents<std::array<uint32_t, 4>>(command.slot.laneItems);
      std::copy(lists.pool.begin(), lists.pool.end(), items);
      std::copy(lists.pending.begin(), lists.pending.end(), items + lists.pool.size());
      std::copy(lists.batches.begin(), lists.batches.end(), items + lists.pool.size() + lists.pending.size());
    }
    return different;
  }
  // The token history's rows of a command from the first layer on: ends the reads of one that was given up, and starts its own. Those of a group's
  // blocks have one layer's place each (groupHistory).
  void prepareHistory(std::span<const Command> blocks) {
    const Command &command=blocks.front();
    const Chunk &chunk=command.chunk;
    if (chunk.decode) joinHistory(command.slot);
    else for (Slot &slot:prefill_) joinHistory(slot);
    std::vector<uint32_t> rows;   // of the blocks whose token history goes to the units
    for (const Command &c:blocks) {
      c.slot.unitHistory=unitHistory_ && onePass(c) && units_->takes(c.chunk.rows);
      if (c.slot.unitHistory) rows.push_back(c.chunk.rows);
    }
    if (!rows.empty()) unitHistory_->begin(rows);
    if (!chunk.decode) historyNext_=0;   // others decode between a group's passes
    if (blocks.size()>1) return;
    const bool units=command.slot.unitHistory;
    auto &reads=command.slot.reads;
    std::vector<Hy4TokenHistoryTables::Job> now, ahead;
    for (uint32_t e = 0, layer = 0; layer < layout_.layers; ++layer) {
      if (!layout_.tokenHistory(layer)) continue;
      // Each TokenHistory layer after the first is read after submit. The host step before it,
      // in a prompt chunk the one of an earlier pass, waits for its rows (awaitHistory). A prompt's rows
      // and those of a decode's first layer are read ahead (prefetchHistory, warmHistory); what is not in the cache by
      // then is read here, and no reply waits for another request's read-ahead.
      const bool first=layer==firstHistoryLayer();
      auto jobs=historyJobs(command,layer,e);
      // One job (parts() has checked that the rows follow each other). The GPU waits for the units' results, so the later layers' reads start
      // in any case, whichever host steps of the pass fail.
      if (units) {
        tokenHistory_.open(layer);
        jobs.front().then=[this,e,first,&slot=command.slot,x=jobs.front().rows](bool read) {
          if (first) readLater(slot);
          unitHistory_->rowsRead(e,0,read ? x : nullptr);
        };
      }
      if (!first && historyFirstAhead()) {
        // The later layers start once the first layer is ready (awaitHistory).
        const std::lock_guard lock(aheadMutex_);
        for (auto &job:jobs) reads.later.push_back(std::move(job));
      } else for (auto &job:jobs) (first && !historyFirstAhead() ? now : ahead).push_back(std::move(job));
      ++e;
    }
    for (auto &job:ahead) {
      const std::lock_guard lock(aheadMutex_);
      auto &rows=reads.rows[job.layer];
      rows.push_back(tokenHistory_.rowsAsync(std::move(job)));
    }
    if (!now.empty()) tokenHistory_.rowsAll(std::move(now));
  }
  // Starts the reads of the next layer's rows for all blocks of a group, as a pass begins whose layers lie behind the last one's that used the places.
  void groupHistory(std::span<const Command> blocks) {
    uint32_t layer=0, before=0, e=0;   // the historyNext_th, and the one before it
    for (;layer<layout_.layers;++layer) if (layout_.tokenHistory(layer)) {
      if (e==historyNext_) break;
      before=layer;
      ++e;
    }
    if (layer==layout_.layers || (e && before>=blocks.front().firstLayer)) return;
    ++historyNext_;
    tokenHistory_.open(layer);
    for (const Command &command:blocks) {
      auto jobs=historyJobs(command,layer,command.block);
      if (command.slot.unitHistory) jobs.front().then=[this,e,block=command.block,x=jobs.front().rows](bool read) {
        unitHistory_->rowsRead(e,block,read ? x : nullptr);
      };
      const std::lock_guard lock(aheadMutex_);
      for (auto &job:jobs) command.slot.reads.rows[layer].push_back(tokenHistory_.rowsAsync(std::move(job)));
    }
  }
  // Stage the first TokenHistory layer after submit when an earlier layer can overlap it.
  // The preceding layer's host step waits for the rows. After a dense layer the history layer waits itself.
  bool historyFirstAhead() const {
    return firstHistoryLayer()>0 && firstHistoryLayer()<layout_.layers;
  }
  mutable std::mutex aheadMutex_; // of the slots' reads
  // Of a layer among those with token history.
  uint32_t historyIndex(uint32_t layer) const {
    uint32_t index=0;
    for (uint32_t l=0;l<layer;++l) index+=layout_.tokenHistory(l);
    return index;
  }
  uint32_t firstHistoryLayer() const {
    for (uint32_t layer=0;layer<layout_.layers;++layer) if (layout_.tokenHistory(layer)) return layer;
    return UINT32_MAX;
  }
  // One job for the layer's rows of all of the command's sequences when their rows are contiguous (forward()
  // checks they are), else one a sequence.
  std::vector<Hy4TokenHistoryTables::Job> historyJobs(const Command &command,uint32_t layer,uint32_t e) const {
    const Chunk &chunk=command.chunk;
    const auto lookup=std::span<const int32_t>(weights_.layers[layer].tokenHistory->lookup);
    struct Placed final { Hy4TokenHistoryTables::Job job; uint32_t rowBegin; };
    std::vector<Placed> jobs;
    for (const Sequence &sequence : chunk.sequences) {
      auto histories=tokenHistory_.histories(sequence.history,sequence.committed,sequence.rows);
      if (!jobs.empty() && jobs.back().job.histories.size()+jobs.back().rowBegin==sequence.rowBegin) {
        jobs.back().job.histories.insert(jobs.back().job.histories.end(),histories.begin(),histories.end());
        continue;
      }
      jobs.push_back({{layer,lookup,std::move(histories),tokenHistoryRows(command.slot,e,sequence.rowBegin),
                       tokenHistoryMask(command.slot,e,sequence.rowBegin)},sequence.rowBegin});
    }
    std::vector<Hy4TokenHistoryTables::Job> out;
    for (auto &j:jobs) out.push_back(std::move(j.job));
    return out;
  }
  // The preceding layer waits for these rows in its host step, just as it waits for missing experts.
  void awaitHistory(uint32_t layer,Slot &slot) const {
    auto &reads=slot.reads;
    std::vector<std::shared_ptr<Hy4TokenHistoryTables::Pending>> pending;
    {
      const std::lock_guard lock(aheadMutex_);
      pending.swap(reads.rows[layer]);
    }
    if (!pending.empty()) {
      for (auto &p:pending) p->wait();
    }
    // The first layer is ready. Start the later reads, each awaited
    // by its own host step as before.
    if (layer==firstHistoryLayer()) readLater(slot);
  }
  // The host's work before a step whose rows need `next`'s token history, if it has any: waits for what follows a layer, in the slot of its block.
  std::function<void()> awaiting(const Command &command,Command::Next next) {
    if (next.layer>=layout_.layers || !layout_.tokenHistory(next.layer)) return {};
    return [this,layer=next.layer,&slot=command.chunk.decode ? slot_ : prefill_.at(next.block)] {awaitHistory(layer,slot);};
  }
  void readLater(Slot &slot) const {
    auto &reads=slot.reads;
    const std::lock_guard lock(aheadMutex_);
    for (auto &job:reads.later) {
      auto &rows=reads.rows[job.layer];
      rows.push_back(tokenHistory_.rowsAsync(std::move(job)));
    }
    reads.later.clear();
  }
  // Every read started ahead ends before new rows are staged (a command given up before its host step).
  void joinHistory(Slot &slot) const {
    auto &reads=slot.reads;
    {
      // Reads never started (a command given up before its first TokenHistory layer): not needed any more.
      const std::lock_guard lock(aheadMutex_);
      reads.later.clear();
    }
    for (uint32_t layer=0;layer<layout_.layers;++layer) {
      std::vector<std::shared_ptr<Hy4TokenHistoryTables::Pending>> pending;
      {
        const std::lock_guard lock(aheadMutex_);
        pending.swap(reads.rows[layer]);
      }
      for (auto &p:pending) try { p->wait(); } catch (...) {}
    }
  }
  // Which of the four places has a command's rows of a layer.
  uint32_t historyPlace(const Command &command, uint32_t layer) const {return command.blocks > 1 ? command.block : historyIndex(layer);}
  [[nodiscard]] uint16_t *tokenHistoryRows(const Slot &slot, uint32_t e, uint32_t row) const {
    return contents<uint16_t>(slot.tokenHistoryRows) + (uint64_t{e} * slot.capacity + row) * kTokenHistoryRow;
  }
  [[nodiscard]] uint32_t *tokenHistoryMask(const Slot &slot, uint32_t e, uint32_t row) const {
    return contents<uint32_t>(slot.tokenHistoryMask) + uint64_t{e} * slot.capacity + row;
  }

  // ----------------------------------------------------------------------------------------- views

  [[nodiscard]] MetalBuffer view(const MetalBuffer &base, uint64_t offset) const {
    return backend_.view(base, offset, base.sizeBytes() - offset);
  }
  [[nodiscard]] MetalBuffer view(const MetalBuffer &base, uint64_t offset, uint64_t bytes) const {
    return backend_.view(base, offset, bytes);
  }
  [[nodiscard]] MetalBuffer rowsOf(const MetalBuffer &base, uint32_t row, uint64_t width,
                                   uint64_t bytes = activationBytes()) const {
    return view(base, uint64_t{row} * width * bytes);
  }
  // The rows from `row` on whose streams the next steps take.
  void useStreams(const Command &command, uint32_t row) {
    halves_ = onePass(command);
    current_ = rowsOf(command.slot.streams, row, uint64_t{HY4_STREAMS} * layout_.hiddenSize, halves_ ? bf16Bytes : f32Bytes);
  }
  [[nodiscard]] MetalBuffer post(const Tile &tile) const { return rowsOf(s_.post, tile.first, HY4_STREAMS, f32Bytes); }

  // ----------------------------------------------------------------------------------------- operators
  void linear(CommandGraph &graph, const Hy4Projection &w, const MetalBuffer &x, const MetalBuffer &y, uint32_t rows,
              const char *in, const char *out, uint32_t xStride = 0, uint32_t yStride = 0, uint32_t yColumn = 0) const {

    if (w.encoded) {
      if (w.bias) throw std::invalid_argument("bias on packed weight");
      bool narrow=std::strcmp(out,"bf16")==0;
      bool strided=yColumn || (yStride && yStride!=w.outputs);
      // Write the gate and up products straight into their halves of each
      // activation row. The split sums are still tightly packed.
      const bool copy=narrow || (strided && (rows>32 || w.encoded->matrix->scaleGroup));
      auto dst=copy?s_.output:yColumn?view(y,4ull*yColumn):y;
      products_.linear(graph,*w.encoded,x,dst,rows,copy?0:yStride);
      if (copy)
        graph.add(narrow?"hy4_narrow":"hy4_scatter",{s_.output,y},std::array<uint32_t,4>{w.outputs,yStride?yStride:w.outputs,yColumn,0},
                  {ceilDiv(w.outputs,kThreads),rows,1});
      return;
    }
    const Hy4LinearParams p{rows,
                            w.outputs,
                            w.inputs,
                            xStride ? xStride : w.inputs,
                            yStride ? yStride : w.outputs,
                            yColumn,
                            w.scaleOffset,
                            w.bias ? 1u : 0u};
    if (w.inputs%128==0 && w.outputs%4==0 &&
        std::strcmp(in,"f32")==0 && std::strcmp(out,"f32")==0) {
      if (rows%projectionTile_==0 && w.outputs%projectionTile_==0) {
        graph.add("p1_linear64",{w.weights,x,y,w.bias?w.bias:w.weights},p,
                  {w.outputs/projectionTile_,rows/projectionTile_,1},{128,1,1});
        return;
      }
      if (projection_.matrixEdge && rows>=projection_.linearEdge && w.outputs%32==0) {
        graph.add("p1_linear_edge",{w.weights,x,y,w.bias?w.bias:w.weights},p,
                  {w.outputs/32,ceilDiv(rows,16),1},{32,1,1});
        return;
      }
      graph.add("p1_linear",{w.weights,x,y,w.bias?w.bias:w.weights},p,
                {ceilDiv(w.outputs,16),rows,1},{128,1,1});
      return;
    }
    // Up to 8 rows: the decode passes (16-byte weight reads), where the shapes and alignment allow them.
    const uint32_t perPass = 32 * (8);
    // A Shared buffer's view is checked; a Private one's (the target's scratch) starts at a multiple of 16 bytes
    // by construction (every row and column offset is of whole 8-element groups).
    const auto aligned = [](const MetalBuffer &b) {
      return !b.contents() || reinterpret_cast<uintptr_t>(b.contents()) % 16 == 0;
    };
    if (rows <= 8 && w.inputs % perPass == 0 && aligned(w.weights) && aligned(x) &&
        (xStride ? xStride : w.inputs) % 8 == 0) {
      const char *pass="hy4_linear_dec8_";
      graph.add(std::string(pass) + "bf16w" + "_" + in + "_" + out,
                {w.weights, x, y, w.bias ? w.bias : w.weights}, p, {ceilDiv(w.outputs, 32), 1, 1});
      return;
    }
    graph.add(std::string("hy4_linear_") + "bf16w" + "_" + in + "_" + out,
              {w.weights, x, y, w.bias ? w.bias : w.weights}, p, {ceilDiv(w.outputs, 32), ceilDiv(rows, 8), 1});
  }

  void norm(CommandGraph &graph, const MetalBuffer &x, const MetalBuffer &y, const MetalBuffer &weight,
            uint32_t rows, uint32_t width, float eps, uint32_t xStride = 0, uint32_t yStride = 0,
            uint32_t groups = 1, uint32_t weightStride = 0, const char *types = nullptr) const {
    if (!types) types="f32_f32";
    const Hy4NormParams p{rows, width, xStride ? xStride : width * groups, yStride ? yStride : width * groups,
                          eps, weight ? 1u : 0u, groups, weightStride};
    if (width>4096) throw std::invalid_argument("P1i RMS width");
    graph.add(std::string("p1_rms_")+types,{x,y,weight?weight:x},p,
              {rows,groups,1},{32*ceilDiv(width,128),1,1});
  }

  void mixNorm(CommandGraph &graph, const Hy4HyperWeights &w, uint32_t mixes, const Tile &tile,
               const MetalBuffer &weight, const MetalBuffer &out, bool guess=false) const {
    auto streams=current_;
    auto dest=guess?s_.guessPost:post(tile);
    if (halves_) {
      graph.add(mixes==HY4_STREAMS ? "p1_advance_head" : "p1_advance_f32",{out,out,weight,dest,streams,w.halves,w.base,w.scale,weight,out},
                Hy4AdvanceParams{tile.rows,0,layout_.normEps,layout_.hyperEps,layout_.hyperPostMagnitude,0,0,0},{tile.rows,1,1},{kStreamThreads,1,1});
      return;
    }
    const Hy4HyperParams p{tile.rows,mixes,layout_.normEps,layout_.hyperEps,layout_.hyperPostMagnitude,0,0,0};
    // Small batches leave a single threadgroup waiting for all
    // streams. Keep the parallel mix at one to three rows.
    if (((tile.rows>=4 && tile.rows<=16) || (tile.rows==512 && sharedMixFrom_)) && mixes==2*HY4_STREAMS) {
      graph.add("p1_streams",{streams,w.fn,w.base,w.scale,weight,out,dest},p,{tile.rows,1,1},{1024,1,1});
      return;
    }
    auto sums=guess?s_.guessMix:s_.mixPartials;
    if (sharedMixFrom_ && tile.rows>=sharedMixFrom_ && mixes==2*HY4_STREAMS)
      graph.add("p1_mix_rows",{streams,w.fn,sums},p,{tile.rows,1,1},{1024,1,1});
    else
      graph.add("p1_mix",{streams,w.fn,sums},p,{mixes,tile.rows,1},{1024,1,1});
    graph.add("p1_collapse",{streams,sums,w.base,w.scale,weight,out,dest},p,{tile.rows,1,1},{1024,1,1});
  }

  void hyperPost(CommandGraph &graph, const MetalBuffer &streamRows, const MetalBuffer &f, const Tile &tile) const {
    const Hy4HyperPostParams p{tile.rows, 0, 0, 0};
    graph.add("hy4_hyper_post", {streamRows, f, post(tile)}, p,
              {ceilDiv(layout_.hiddenSize / 4, kThreads), tile.rows, 1});
  }

  void rope(CommandGraph &graph, const MetalBuffer &positions, const MetalBuffer &x, uint32_t rows, uint32_t heads,
            uint32_t rowStride, uint32_t headStride, uint32_t offset, bool sparse) const {
    const Hy4RopeParams p{rows, heads, rowStride, headStride, offset, 0.0F, 0, 0};
    graph.add("hy4_rope", {x, positions, view(s_.frequencies, sparse ? 0 : HY4_ROPE_DIMS / 2 * f32Bytes)}, p,
              {1, heads, rows}, {HY4_ROPE_DIMS / 2, 1, 1});
  }

  // ----------------------------------------------------------------------------------------- a layer

  static constexpr size_t kTcAttendBuffers = 10;
  void checkAttendTc(const Hy4AttendParams &p, size_t buffers, uint32_t laneRows, size_t lanes) const {
    const bool ok = buffers == kTcAttendBuffers && p.heads % 16 == 0 && p.heads <= 128 && p.splits >= 1 &&
                    p.splits <= kAttendSplitsMax && p.lane < lanes && lanes <= HY4_MAX_LANES &&
                    laneRows <= HY4_MAX_COMMAND_ROWS && (p.splits == 1 || laneRows <= splitAttentionRows_) &&
                    p.extent_pages > 0 && p.scale > 0.0F && p.top <= HY4_INDEX_TOP;
    if (!ok) throw std::logic_error("Hy4FlashTarget: hy4_mla_attend_tc inputs out of range");
  }

  // The predictive branch still needs the materialized post-norm tensor.
  void addRoutedUp(CommandGraph &graph, const Hy4FfnWeights &f, const Tile &tile, const MetalBuffer &combined) const {
    const uint32_t rows = tile.rows, hidden = layout_.hiddenSize;
    linear(graph, f.routedUp, combined, s_.routed, rows, "f32", act);
    {
      const Hy4AddParams p{rows, hidden, 0, 0};
      graph.add("hy4_add", {s_.routed, rowsOf(s_.sharedOut, tile.first, hidden), s_.x}, p,
                {ceilDiv(hidden / 4, kThreads), rows, 1});
    }
    norm(graph, s_.x, s_.branch, f.postNorm, rows, hidden, layout_.normEps);
  }

  // The target consumes a post-normalized branch exactly once, as a
  // residual update. DFly instead needs the materialized normalized row.
  void finishBranch(CommandGraph &graph, const Tile &tile,
                    const MetalBuffer &weight, bool routed=false) {
    const uint32_t rows=tile.rows, hidden=layout_.hiddenSize;
    const auto shared=routed ? rowsOf(s_.sharedOut,tile.first,hidden) : s_.x;
    if (halves_) {
      graph.add("p1_update_f32",{routed?s_.routed:s_.x,shared,weight,post(tile),current_},
                Hy4AdvanceParams{rows,routed?2u:1u,layout_.normEps,0,0,0,0,0},{rows,1,1},{kStreamThreads,1,1});
      return;
    }
    const Hy4ResidualParams p{layout_.normEps,routed?1u:0u};
    graph.add("p1_residual",{routed?s_.routed:s_.x,shared,weight,post(tile),current_},p,
              {rows,1,1},{HY4_HIDDEN/4,1,1});
  }

  // `values` numbers as halves, and the product of a prompt pass's rows with a plain matrix (plain.metal).
  static void halves(CommandGraph &graph,const char *from,const MetalBuffer &in,const MetalBuffer &out,uint64_t values) {
    graph.add(std::string("to_half_")+from,{in,out},{static_cast<uint32_t>(ceilDiv(values,1024)),1,1},{256,1,1});
  }
  static void plainProduct(CommandGraph &graph,const Hy4Projection &w,const char *types,const MetalBuffer &weights,const MetalBuffer &in,
                           const MetalBuffer &out,uint32_t rows,uint32_t yStride=0,uint32_t yColumn=0) {
    graph.add(std::string("plain_product_")+types,{weights,in,out,w.bias ? w.bias : w.weights},
              Hy4LinearParams{rows,w.outputs,w.inputs,w.inputs,yStride ? yStride : w.outputs,yColumn,0,w.bias ? 1u : 0u},
              {ceilDiv(w.outputs,128),ceilDiv(rows,32),1},{128,1,1});
  }

  void addTokenHistory(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4TokenHistoryWeights &e,
                 uint32_t layer) const {
    const uint32_t index = historyPlace(command, layer);
    const uint32_t hidden = layout_.hiddenSize, rows = tile.rows;
    const float eps = layout_.tokenHistoryEps;
    const Slot &slot = command.slot;
    const MetalBuffer rowsIn =
        view(slot.tokenHistoryRows, (uint64_t{index} * slot.capacity + tile.first) * kTokenHistoryRow * bf16Bytes);
    const MetalBuffer mask = view(slot.tokenHistoryMask, (uint64_t{index} * slot.capacity + tile.first) * 4);
    norm(graph, rowsIn, s_.tokenHistoryEmbedding, e.headNorms, rows, HY4_TOKEN_HISTORY_DIM, eps, kTokenHistoryRow, kTokenHistoryRow,
         HY4_TOKEN_HISTORY_HEADS, HY4_TOKEN_HISTORY_DIM,"bf16_f32");
    const bool wide = onePass(command);
    if (wide) {   // the five products of a prompt pass's rows, from halves (plain.metal)
      std::array<const Hy4Projection *, HY4_STREAMS + 1> all{};
      for (uint32_t i = 0; i < HY4_STREAMS; ++i) all[i] = &e.keys[i];
      all[HY4_STREAMS] = &e.value;
      const uint64_t values = uint64_t{e.value.inputs} * e.value.outputs;
      graph.together([&] {
        halves(graph, "f32", s_.tokenHistoryEmbedding, pass_.query, uint64_t{rows} * kTokenHistoryRow);
        if (!tile.first)
          for (uint32_t i = 0; i < all.size(); ++i) halves(graph, "bf16", all[i]->weights, view(pass_.gate, i * values * 2, values * 2), values);
      });
      graph.together([&] {
        for (uint32_t i = 0; i < all.size(); ++i) {
          const bool key = i < HY4_STREAMS;
          plainProduct(graph, *all[i], "half_f32", view(pass_.gate, i * values * 2, values * 2), pass_.query,
                       key ? s_.tokenHistoryKeys : s_.tokenHistoryValue, rows, key ? HY4_STREAMS * hidden : hidden, key ? i * hidden : 0);
        }
      });
    }
    for (uint32_t i = 0; i < HY4_STREAMS; ++i) {
      if (!wide)
        linear(graph, e.keys[i], s_.tokenHistoryEmbedding, s_.tokenHistoryKeys, rows, act, act, kTokenHistoryRow,
               HY4_STREAMS * hidden, i * hidden);
      norm(graph, view(s_.tokenHistoryKeys, i * hidden * activationBytes()), view(s_.tokenHistoryKeys, i * hidden * activationBytes()),
           view(e.keyNorms, i * hidden * f32Bytes), rows, hidden, eps, HY4_STREAMS * hidden, HY4_STREAMS * hidden);
      norm(graph, view(current_, i * hidden * (halves_ ? bf16Bytes : f32Bytes)), view(s_.tokenHistoryQueries, i * hidden * activationBytes()),
           view(e.queryNorms, i * hidden * f32Bytes), rows, hidden, eps, HY4_STREAMS * hidden, HY4_STREAMS * hidden, 1, 0,
           halves_ ? "half_f32" : "f32_f32");
    }
    if (!wide) linear(graph, e.value, s_.tokenHistoryEmbedding, s_.tokenHistoryValue, rows, act, act, kTokenHistoryRow);
    graph.add(halves_ ? "p1_tokenHistory_half" : "p1_tokenHistory",
              {current_,s_.tokenHistoryKeys,s_.tokenHistoryQueries,s_.tokenHistoryValue,e.perHcScales,mask,e.preGamma},
              eps,{rows,HY4_STREAMS,1},{hidden/4,1,1});
  }

  // The small BF16 index projections have specialized kernels through 16 rows.
  static uint32_t indexNarrowRows() {
    return 16;
  }
  uint32_t shortAttentionLimit() const {
    return 2*(shortKeyLimit+1)-1;
  }

  // K and V use opposite orientations of the same trellis tiles. Each
  // group must have live input for every lane of its row specialization.
  static void directKV(CommandGraph &graph,const Projection &projection,uint32_t rows,
                       uint32_t heads,bool value,const MetalBuffer &x,const MetalBuffer &gate,
                       const MetalBuffer &out) {
    const auto &a=*projection.matrix;
    // packedKV only admits exact, single-tile specializations.
    const uint32_t batch=rows;
    graph.add(std::string(value?"trunk/t_kvb_value_":"trunk/t_kvb_key_")+std::to_string(batch),
              {projection.tiles,projection.suh,projection.svh,x,gate,out},
              std::array<uint32_t,1>{heads},{value?3u:4u,heads,rows/batch},{256,1,1});
    graph.specialize(a.constants());
  }

  // Whether a stage of this command runs lane-batched: a decode pass of several requests in one tile.
  bool laneBatched(const Command &command) const {
    return command.chunk.decode && command.chunk.sequences.size() >= 2 &&
           command.chunk.sequences.size() <= kLanes && command.tiles.count() == 1;
  }
  // A per-lane buffer of every sequence, lane 0's in the slots past them (Splash ops::laneBindings), each through
  // `at` (a view of the lane's buffer).
  template <class At>
  static std::array<MetalBuffer, kLanes> laneTables(std::span<const Sequence> sequences, At at) {
    std::vector<MetalBuffer> each;
    each.reserve(sequences.size());
    for (const Sequence &sequence : sequences) each.push_back(at(sequence));
    return ops::laneBindings(each);
  }
  static void appendLanes(std::vector<MetalBuffer> &buffers, const std::array<MetalBuffer, kLanes> &tables,
                          size_t from = 0) {
    buffers.insert(buffers.end(), tables.begin() + from, tables.end());
  }
  // the same products for up to 32 rows a dispatch on the packed tiles, one read of them (hy4cd_trunk.metal
  // kvb_mma). Rows past the live count are neither read nor written.
  static void mmaKV(CommandGraph &graph,const Projection &projection,uint32_t rows,
                    uint32_t heads,bool value,const MetalBuffer &x,const MetalBuffer &gate,
                    const MetalBuffer &out) {
    const auto &a=*projection.matrix;
    const uint32_t height=metal::WeightPolicy::kvbHeight(rows);
    const char *family=height<=16 ? "trunk/t_kvb_mmd" : "trunk/t_kvb_mma";
    graph.add(std::string(family)+(value?"_value_":"_key_")+std::to_string(height),
              {projection.tiles,projection.suh,projection.svh,x,gate,out},
              std::array<uint32_t,2>{heads,rows},{value?3u:4u,heads,(rows+height-1)/height},{256,1,1});
    graph.specialize(a.constants());
  }
  // The packed vector products have exact row specializations. Matrix
  // products handle the other decode widths, including old table choice 3.
  int16_t kvbCode(bool decode,uint32_t rows) const {
    if (!decode && rows>32) return 0;
    const int16_t v=metal::KernelTable::instance().choice(metal::KernelTable::kvbKey(),rows);
    if (!metal::WeightPolicy::packedKV(rows) || v==2 || v==3) return 2;
    return v==1 || rows<metal::WeightPolicy::kvbRows ? 1 : 2;
  }
  void unpackKV(CommandGraph &graph,const Hy4Projection &kv) const {
    const auto &p=*kv.encoded;
    graph.add("trunk/t_kvb_unpack",{p.tiles,p.suh,p.svh,kvPanel_},
              std::array<uint32_t,1>{kv.outputs},{kv.outputs/128,HY4_LATENT/16,1},{256,1,1});
    graph.specialize(p.matrix->constants());
  }
  // The kv_b key product (absorb) of a layer's attention, as a pass encodes it.
  void kvbKeyProduct(CommandGraph &graph,bool decode,const Hy4AttentionWeights &a,uint32_t rows,
                     uint32_t heads,uint32_t queryWidth,bool edge) const {
      const Hy4AbsorbParams p{rows, heads, queryWidth, a.kvB.scaleOffset};
      const int16_t code=kvbCode(decode,rows);
      if (code==2)
        mmaKV(graph,*a.kvB.encoded,rows,heads,false,s_.query,s_.query,s_.queryLatent);
      else if (code==1)
        directKV(graph,*a.kvB.encoded,rows,heads,false,s_.query,s_.query,s_.queryLatent);
      else if (projectionTile_ && rows%projectionTile_==0)
        graph.add("p1_absorb64",{s_.query,kvPanel_,s_.queryLatent},p,
                  {HY4_LATENT/64,rows/projectionTile_,heads},{128,1,1});
      else if (edge)
        graph.add("p1_absorb_edge",{s_.query,kvPanel_,s_.queryLatent},p,
                  {HY4_LATENT/32,ceilDiv(rows,16),heads},{32,1,1});
      else if (const auto batch=projection_.batch(projection_.padded(rows,tileRows_,false),false)) {
        graph.add(batch==8 ? "p1_absorb_r8" : batch==6 ? "p1_absorb_r6" : "p1_absorb_r4",
                  {s_.query,kvPanel_,s_.queryLatent},p,
                  {HY4_LATENT/(batch==4 ? 64u : 32u),heads,projection_.padded(rows,tileRows_,false)/batch},{128,1,1});
      } else
        graph.add("p1_absorb",{s_.query,kvPanel_,s_.queryLatent},p,
                  {HY4_LATENT/64,heads,rows},{128,1,1});
  }
  // The kv_b value product (expand) of a layer's attention, as a pass encodes it.
  void kvbValueProduct(CommandGraph &graph,bool decode,const Hy4AttentionWeights &a,uint32_t rows,
                       uint32_t heads,bool edge) const {
      const Hy4ExpandParams p{rows, heads, heads * HY4_VALUE_DIMS, a.kvB.scaleOffset};
      const int16_t code=kvbCode(decode,rows);
      if (code==2)
        mmaKV(graph,*a.kvB.encoded,rows,heads,true,s_.outputLatent,s_.gate,s_.heads);
      else if (code==1)
        directKV(graph,*a.kvB.encoded,rows,heads,true,s_.outputLatent,s_.gate,s_.heads);
      else if (projectionTile_ && rows%projectionTile_==0)
        graph.add("p1_expand64",{s_.outputLatent,kvPanel_,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/64,rows/projectionTile_,heads},{128,1,1});
      else if (edge)
        graph.add("p1_expand_edge",{s_.outputLatent,kvPanel_,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/32,ceilDiv(rows,16),heads},{32,1,1});
      else if (const auto batch=projection_.batch(projection_.padded(rows,tileRows_,true),true)) {
        graph.add(batch==4 ? "p1_expand_r4" : "p1_expand_r2",
                  {s_.outputLatent,kvPanel_,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/16,heads,projection_.padded(rows,tileRows_,true)/batch},{128,1,1});
      } else
        graph.add("p1_expand",{s_.outputLatent,kvPanel_,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/16,heads,rows},{128,1,1});
  }

  // The window kernels take blocks of 64 rows.
  static constexpr uint32_t kBlock=64;
  static uint32_t windowRows(uint32_t rows) { return ceilDiv(rows,kBlock)*kBlock; }
  // Whether the rows of a one-request prompt pass from `first` on (at a block of 64) attend expanded keys and values at a layer: all
  // see one range of tokens (a sliding window, or every token before them in a sparse layer up to where its rows select), and the
  // multiply-adds say it pays. A (row, head, key) costs 512 + 64 + 512 in the latent form and 192 + 64 + 256 here, over the keys of a
  // 64-row block, masked ones included; the `prior` tokens before the rows also have to be expanded (448 outputs a head from 512
  // inputs each). The pass's own tokens cost what the two kv_b products of its rows did.
  struct Expansion {
    uint32_t prior=0,base=0;   // base: the position in slot 0 of the rings
  };
  std::optional<Expansion> expansion(const Command &command,const Hy4AttentionWeights &a,uint32_t layer,uint32_t first) const {
    const auto &sequences=command.chunk.sequences;
    if (!window_.values || sequences.size()!=1 || !a.kvB.encoded) return std::nullopt;
    const bool sparse=layout_.sparse(layer);
    const uint32_t committed=sequences.front().committed, end=command.chunk.rows, slots=ringSlots(layout_.queryHeads(layer));
    // The pass's first row starts a block of 64 slots.
    const uint32_t before=sparse ? windowRows(committed) : kWindowPrior;
    if (sparse && ((kvPack4() && committed>layout_.slidingWindow) || committed+end>HY4_INDEX_LIST*HY4_INDEX_GROUP ||
                   before+windowRows(end)>slots)) return std::nullopt;
    const uint64_t start=uint64_t{committed}+first, stop=uint64_t{committed}+end, window=sparse ? slots : layout_.slidingWindow;
    const Expansion e{!start ? 0 : sparse ? before+first : kWindowPrior,committed-before};
    // Products per head. The latent way unpacks kv_b first, for as long as the expansion of kUnpackTokens tokens takes.
    constexpr uint64_t kUnpackTokens=160, token=HY4_KV_B_ROWS*HY4_LATENT;
    uint64_t latent=kUnpackTokens*token,expanded=e.prior*token;
    for (uint64_t block=start;block<stop;block+=64) {
      for (uint64_t p=block;p<std::min(block+64,stop);++p) latent+=std::min(p+1,window)*(2*HY4_LATENT+HY4_ROPE_DIMS);
      expanded+=64*(std::min<uint64_t>(block,window)+64)*(HY4_NOPE_DIMS+HY4_ROPE_DIMS+HY4_VALUE_DIMS);
    }
    return expanded<latent ? std::optional(e) : std::nullopt;
  }
  // Tokens of the request that go into the rings at once: `rows` from `first` on, those outside [begin, limit) none of them.
  struct RingBlock { uint32_t first=0,rows=0,begin=0,limit=0; };
  // The tokens before the rows that these see, then the rows, kWindowPrior at a time.
  std::vector<RingBlock> ringBlocks(uint32_t start,uint32_t rows,uint32_t prior,bool sparse) const {
    std::vector<RingBlock> all;
    const uint32_t begin=start-std::min(start,sparse ? start : layout_.slidingWindow-1);
    for (uint32_t at=start-prior,left=prior,c;left;at+=c,left-=c) {
      c=std::min(left,kWindowPrior);
      all.push_back({at,c,begin,start});
    }
    for (uint32_t row=0;row<rows;row+=kWindowPrior) {
      const uint32_t count=std::min(rows-row,kWindowPrior);
      all.push_back({start+row,windowRows(count),start+row,start+row+count});
    }
    return all;
  }
  // A block's latents, as the pages hold them, for the product with kv_b, and its rotary keys, for which there is room without a ring. A packing
  // layer's pages hold both in a turned basis, which the rotary keys keep.
  void ringLatents(CommandGraph &graph,const Sequence &seq,const SplashKvLayer &place,uint32_t base,const RingBlock &b,bool turned) const {
    static_assert(kWindowPrior+kChunkRows<=HY4_WINDOW_TOKENS && kWindowRing*2<=HY4_WINDOW_TOKENS);
    graph.add("win_gather_q8",{seq.pageTable,window_.latent,window_.rope},
              Hy4WindowGather{b.first,b.begin,b.limit,base,place.extent_pages,place.offset},
              {1,b.rows,1},{(HY4_LATENT+HY4_ROPE_DIMS)/4,1,1});
    if (turned)
      graph.add("hy4_kv_basis_f32",{window_.latent,window_.latent},Hy4BasisParams{1,HY4_LATENT,0,0,1,0,0,0},{1,b.rows,1},{64,1,1});
  }
  Products::Ring ringOf(uint32_t slots,uint32_t base,const RingBlock &b) const {
    return {window_.keys,window_.values,window_.steps,(b.first-base)&(slots-1),slots-1};
  }
  // The factors of the queries of rows from `row` on, an even one, for the expanded attention.
  MetalBuffer pairBacks(uint32_t row,uint32_t heads) const {
    const uint64_t at=uint64_t{row/2}*heads*HY4_WINDOW_SUMS*4;
    return view(pass_.wide.factors,at,pass_.wide.factors.sizeBytes()-at);
  }
  // The attention of up to kWindowPrior rows from `row` on, whose tokens and those they see are in the rings: of their queries in pass_.query, two
  // rows in an operand, times their gates in the gates' place, or without them in the queries'.
  void ringAttention(CommandGraph &graph,const Hy4AttentionWeights &a,uint32_t layer,uint32_t start,uint32_t base,uint32_t count,uint32_t row,bool gated) const {
    constexpr uint32_t tileGroups=2;   // win_weights: tiles of keys a threadgroup takes
    const bool sparse=layout_.sparse(layer);
    const uint32_t heads=layout_.queryHeads(layer), width=heads*HY4_QUERY_HEAD, slots=ringSlots(heads);
    const uint32_t rows=std::min(count-row,kWindowPrior), first=start+row, blocks=windowRows(rows)/64;
    const uint32_t columns=sparse ? first-base+windowRows(rows) : kWindowPrior+64;
    const Hy4WindowParams p{rows,heads,first,base,slots-1,sparse ? slots : layout_.slidingWindow,
                            sparse ? base : first-kWindowPrior,sparse ? 0u : 1u,columns,
                            1.0F/std::sqrt(static_cast<float>(HY4_QUERY_HEAD)),!gated};
    const uint64_t tiles=uint64_t{windowRows(rows)}*heads*(columns/HY4_WINDOW_TILE);
    const auto masses=view(window_.weights,tiles*HY4_WINDOW_TILE*2,tiles*f32Bytes),
               units=view(window_.weights,tiles*(HY4_WINDOW_TILE*2+f32Bytes),tiles*2);
    const auto queries=rowsOf(pass_.query,row,width,2), values=gated ? rowsOf(pass_.gate,row,width,2) : queries;
    graph.add("win_weights",{queries,pairBacks(row,heads),window_.keys,window_.steps,window_.rope,window_.weights,masses,units},p,
              {ceilDiv(columns,HY4_WINDOW_TILE*tileGroups),blocks,heads},{128,1,1});
    graph.add("win_values",{window_.weights,masses,units,window_.values,a.sinks,values,values},p,{1,blocks,heads},{512,1,1});
  }

  // The tokens a sparse layer's row attends at most; a row past them selects.
  static constexpr uint32_t kDense=HY4_INDEX_LIST*HY4_INDEX_GROUP;
  // The groups a tile's rows selected that the request's drafter will attend.
  void keepSelections(CommandGraph &graph,const Command &command,const Tile &tile,uint32_t layer,const MetalBuffer &lists,bool draft=false) const {
    const auto &sequences=command.chunk.sequences;
    if (!sequences.front().draftLists) return;
    constexpr uint64_t bytes=HY4_INDEX_LIST*sizeof(uint32_t);
    const auto &layers=weights_.draft.layers;
    const uint64_t stride=layers.size()*bytes;
    for (size_t j=0;j<layers.size();++j) if (layers[j].target==layer) {
      for (const auto &seq:sequences) {
        if (draft) {
          const auto src=seq.committed>kDense ? view(seq.draftLists,seq.sourceRow*stride+j*bytes,bytes) : allGroups_;
          graph.add("state_copy",{src,view(lists,uint64_t{seq.rowBegin}*bytes)},
                    StateCodecParams{0,bytes,0,bytes/16,0},{1,seq.rows,1},{bytes/16,1,1});
          continue;
        }
        // Intersect the necessary lane rows with this tile and skip
        // dense source positions, whose lists have never been written.
        const uint32_t end=seq.rowBegin+seq.rows;
        const auto lo=std::max({tile.first,command.chunk.decode ? seq.rowBegin : end-1,
                               seq.rowBegin+(kDense-std::min(kDense,seq.committed))});
        const auto hi=std::min(end,tile.first+tile.rows);
        if (hi<=lo) continue;
        const auto first=command.chunk.decode ? lo-seq.rowBegin : 0u;
        auto src=view(lists,(lo-tile.first)*bytes);
        auto dst=view(seq.draftLists,first*stride+j*bytes);
        graph.add("state_copy",{src,dst},StateCodecParams{bytes,stride,0,bytes/16,0},
                  {1,hi-lo,1},{bytes/16,1,1});
      }
    }
  }

  // With `keys` alone, the rows write their K/V and index keys and have no queries.
  void addAttention(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4AttentionWeights &a,
                    uint32_t layer, bool draft=false, bool keys=false) const {
    const uint32_t rows = tile.rows, heads = keys ? 0 : layout_.queryHeads(layer);
    const bool sparse = layout_.sparse(layer);
    const bool edge=projection_.matrixEdge && !command.chunk.decode && rows>=projection_.matrixEdge;
    const uint32_t kvWidth = HY4_LATENT + HY4_ROPE_DIMS, queryWidth = heads * HY4_QUERY_HEAD;
    const MetalBuffer positions = view(command.slot.positions, tile.first * 4ull);
    const MetalBuffer info = view(command.slot.rows, tile.first * uint64_t{sizeof(Hy4RowInfo)});
    // A decode step's lanes are the runtime's lane rows, which a prompt tile's are of its own.
    const MetalBuffer lanes = view(command.slot.lanes, tile.index * uint64_t{kLanes} * sizeof(SplashLaneRows));
    bool paired=!keys && rows<=8 && a.queryA.encoded && a.kvA.encoded &&
        !a.queryA.bias && !a.kvA.bias && products_.queryKV(graph,*a.queryA.encoded,*a.kvA.encoded,
                                                       s_.normed,s_.queryA,s_.kv,rows);
    if (!keys) {
      if (!paired) linear(graph, a.queryA, s_.normed, s_.queryA, rows, act, act);
      norm(graph, s_.queryA, s_.queryNormed, a.queryNorm, rows, layout_.queryRank, layout_.normEps);
      linear(graph, a.queryB, s_.queryNormed, s_.query, rows, act, act);
    }
    if (!paired) linear(graph, a.kvA, s_.normed, s_.kv, rows, act, act);
    {
      const Hy4KeyParams p{heads,layout_.normEps};
      graph.add("p1_qk_ready",{s_.query,s_.kv,positions,
                view(s_.frequencies,sparse?0:HY4_ROPE_DIMS/2*f32Bytes),a.kvNorm,s_.latent},p,
                {ceilDiv(heads,4)+1,rows,1},{128,1,1});
    }
    const SplashKvLayer place = command.kv.layers()[layer];
    const auto &sequences = command.chunk.sequences;
    // A layer whose old pages are packed (kvPack4) keeps its K/V in the rotated basis from the start, so that its
    // queries turn once for pages of both forms (kv_pack.metal).
    const bool packs = kvPack4() && sparse;
    if (packs)
      graph.add("hy4_kv_basis", {s_.latent, view(s_.kv, HY4_LATENT * activationBytes())},
                Hy4BasisParams{1, HY4_LATENT, kvWidth, 1, 0, 0, 0, 0}, {1, rows, 1}, {64, 1, 1});
    // Rows whose history may hold packed pages: only the staged kernels that decode them may read it.
    const auto pastWindow = [&](const Sequence &seq) { return packs && seq.committed > layout_.slidingWindow; };
    const bool packedKeys = packs && std::ranges::any_of(sequences, pastWindow);
    // A prompt chunk of one request reads its packed pages from a scratch they are unpacked into once a layer.
    const uint32_t chunkPages = packedKeys ? ceilDiv(uint64_t{sequences.front().committed}+command.chunk.rows,kv::kPageTokens) : 0;
    const bool unpacks = packedKeys && unpackPages_ && !command.chunk.decode && !draft && sequences.size()==1 &&
                         command.chunk.rows>=kUnpackRows && place.extent_pages<=unpackPages_;
    const uint32_t unpackCapacity = unpacks ? unpackPages_/place.extent_pages*place.extent_pages : 0;
    if (unpacks && !tile.index)
      graph.add("hy4_kv_unpack",{sequences.front().pageTable,unpackedTable_,unpacked_},
                Hy4UnpackParams{unpacked_.gpuAddress(),place.extent_pages,place.offset,chunkPages,unpackCapacity},
                {chunkPages,1,1},{32,1,1});
    // A decode lane's rows are at most its lane cap; a prompt tile's sequence's at most the tile's.
    const uint32_t laneRows = rows;
    // Lane-batched KV write (int8 pages): one dispatch over the pass's rows, each through its lane's page table.
    const bool laneKv = laneBatched(command);
    if (laneKv) {
      const auto tables = laneTables(sequences, [](const Sequence &q) { return q.pageTable; });
      std::vector<MetalBuffer> buffers{s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, tables[0], lanes};
      appendLanes(buffers, tables, 1);
      graph.add("hy4_kv_int8_lanes", std::move(buffers), {1, laneRows, 1},
                {HY4_KV_SLOT, 1, 1});
      graph.parameterAt(5, Hy4KvWriteParams{0, HY4_LATENT, kvWidth, place.extent_pages, place.offset, 0, laneRows, 0});
    }
    for (uint32_t s = 0; s < sequences.size() && !laneKv; ++s) {
      const Hy4KvWriteParams p{s, HY4_LATENT, kvWidth, place.extent_pages, place.offset, 0, 0, 0};
      graph.add("hy4_kv_int8",
                {s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, sequences[s].pageTable, lanes},
                p, {1, laneRows, 1}, {HY4_KV_SLOT, 1, 1});
    }
    if (keys) {
      if (sparse && a.indexer) static_cast<void>(addIndexer(graph, command, tile, *a.indexer, layer, true));
      return;
    }
    kvbKeyProduct(graph,command.chunk.decode,a,rows,heads,queryWidth,edge);
    if (packs)
      graph.add("hy4_kv_basis_f32", {s_.queryLatent, view(s_.queryLatent, HY4_LATENT * f32Bytes)},
                Hy4BasisParams{heads, HY4_Q_LATENT, HY4_Q_LATENT, 1, 0, 0, 0, 0}, {heads, rows, 1}, {64, 1, 1});
    // A DSA layer's indexer: its rows' token keys, the groups they complete, and the selection of its rows past
    // the dense ones.
    // The drafter shares the index of the target layer whose keys it reads: a target row past the dense prefix leaves
    // its selected groups to the request (draftLists: 511 complete groups and the row's own), and the request's next
    // block attends them, with the block's rows before each row. A lane still inside the prefix lists every group.
    const bool selects = draft ? std::ranges::any_of(sequences,[](const Sequence &q) { return q.committed>kDense; })
                               : sparse && a.indexer && addIndexer(graph, command, tile, *a.indexer, layer);
    if (selects) keepSelections(graph,command,tile,layer,s_.indexSelected,draft);
    const bool decodeRows = command.chunk.decode;
    // Sushi short rows use two products and a separate sink-softmax.
    // Contiguous positions, before either eviction or index selection.
    const bool shortRows=!packedKeys && rows<=16 && !selects && heads%8==0 &&
        std::ranges::all_of(sequences,[&](const Sequence &seq) {
          const auto n=seq.committed+seq.rows;
          return n<=shortAttentionLimit() &&
                 (sparse || n<=layout_.slidingWindow);
        });
    const bool tcAttend = !shortRows && heads % 16 == 0;
    bool splitKeys=decodeRows && std::ranges::any_of(sequences,[](const Sequence &seq){
      return seq.committed+seq.rows>HY4_INDEX_GROUP*kAttendSplits;
    });
    uint32_t splits = splitKeys ? (sparse ? attendSplits(rows).first : attendSplits(rows).second) : 1;
    if (decodeRows && rows > splitAttentionRows_)
      splits = std::max(1u, std::min(splits, splitAttentionRows_ * kAttendSplitsMax / rows));
    // Few rows over packed pages: each group of tokens they attend is decoded once, for every row, head and use.
    const bool gathers = packedKeys && gather_ && !unpacks && tcAttend && rows <= HY4_GATHER_ROWS &&
        command.tiles.count() == 1 && sequences.size() <= kLanes &&
        uint64_t{rows} * splits <= uint64_t{splitAttentionRows_} * kAttendSplitsMax &&
        std::ranges::all_of(sequences, [&](const Sequence &seq) {
          const auto past = seq.committed + seq.rows;
          return past <= HY4_GATHER_HISTORY && (selects || past <= HY4_INDEX_LIST * HY4_INDEX_GROUP);
        });
    if (gathers) {
      const auto tables = laneTables(sequences, [](const Sequence &q) { return q.pageTable; });
      const auto count = static_cast<uint32_t>(sequences.size());
      const uint32_t capacity = HY4_GATHER_TOKENS / HY4_INDEX_GROUP / count;
      uint32_t most = 0;
      for (const Sequence &q : sequences) most = std::max(most, q.rows);
      const Hy4KvGatherParams g{rows, count, selects ? HY4_INDEX_TOP : 0u, place.extent_pages, place.offset, capacity, 0, 0};
      std::vector<MetalBuffer> need(tables.begin(), tables.end()), decode = need;
      need.insert(need.end(), {info, lanes, s_.indexSelected, gatherList_, gatherNeed_});
      graph.add("hy4_kv_need", std::move(need), g, {count, 1, 1}, {128, 1, 1});
      decode.insert(decode.end(), {gatherList_, unpacked_});
      graph.add("hy4_kv_gather", std::move(decode), g,
                {ceilDiv(std::min(capacity, most * HY4_INDEX_LIST), 128 / HY4_INDEX_GROUP), count, 1}, {512, 1, 1});
    }
    for (uint32_t s = 0; s < sequences.size(); ++s) {
      const Hy4AttendParams p{s,
                              heads,
                              queryWidth,
                              sparse ? 0u : layout_.slidingWindow,
                              place.extent_pages,
                              place.offset,
                              1.0F / std::sqrt(static_cast<float>(HY4_QUERY_HEAD)),
                              selects ? HY4_INDEX_TOP : 0u,
                              tcAttend ? splits : 1u,
                              0,
                              0,
                              0};
      // The heads batched on the tensor units, 16 a threadgroup (hy4_attend_tc.metal); a decode step's rows
      // split their keys over threadgroups (hy4_mla_merge after the lanes).
      if (!packedKeys && !decodeRows && !selects && (edge || rows%projectionTile_==0) && heads%16==0) {
        graph.add("p1_range_q8",{s_.queryLatent,info,sequences[s].pageTable,a.sinks,s_.outputLatent,lanes},
                  p,{heads/16,laneRows,1},{HY4_LATENT,1,1});
      } else if (shortRows) {
        const auto keys=sequences[s].committed+sequences[s].rows;
        const bool tiny=!draft && decodeRows && keys<=8 && keys<=projection_.shortKeys && rows>=2 && rows<=8;
        graph.add(tiny ? "p1_short8_q8" : keys<=projection_.shortKeys ? "p1_short16_q8" : "p1_short_q8",
                  {s_.queryLatent,info,sequences[s].pageTable,a.sinks,s_.outputLatent,lanes},
                  p,{laneRows,heads/8,1},{256,1,1});
      } else if (tcAttend) {
        // The kernel's params sit at buffer(kTcAttendBuffers) (hy4_attend_tc.metal): checked with the rest.
        std::vector<MetalBuffer> buffers{s_.queryLatent, s_.query, info, sequences[s].pageTable, a.sinks,
                                         s_.outputLatent, lanes, s_.indexSelected, s_.attendParts, s_.attendMaxima};
        const uint32_t tcRows = decodeRows && sequences[s].rows ? std::min(sequences[s].rows, laneRows) : laneRows;
        checkAttendTc(p, buffers.size(), tcRows, sequences.size());
        // Dense draft history can take the page path. Index Share uses normal sparse attention.
        // Keep the short two-row path where staging is cheaper.
        // A batched draft chooses by each lane's own block (one lane: its rows are the tile's).
        const uint32_t blockRows = draft ? sequences[s].rows : rows;
        const bool pageKeys = !packedKeys && draft && !selects && sparse && heads == 32 && blockRows <= 6 &&
            sequences[s].committed >= (blockRows == 2 ? draftKernels_.pageKeysTwoRows :
                                                        draftKernels_.pageKeysManyRows);
        const char *attention=pageKeys ? "hy4_mla_draft_q8l" : sparse ? "hy4_mla_attend_tc_q8l" : "hy4_mla_attend_tcw_q8l";
        if (!draft && !sparse && !selects && decodeRows && heads==64 && splitKeys) {
            if (rows==1 || rows==2 || rows==3 || rows==7) attention="hy4_mla_w1_q8l";
        }
        if (packedKeys) attention=unpacks && chunkPages<=unpackCapacity ? "hy4_mla_attend_tc_q8l" : "hy4_mla_attend_tc_q8lp";
        if (gathers) {   // every request's rows in one dispatch, as lane-batched below
          Hy4AttendParams q = p;
          q.lane = 0;
          q.rows = laneRows;
          const auto tables = laneTables(sequences, [](const Sequence &x) { return x.pageTable; });
          buffers[3] = tables[0];
          appendLanes(buffers, tables, 1);
          buffers.insert(buffers.end(), {gatherNeed_, unpacked_});
          graph.add("hy4_mla_attend_tc_q8lg", std::move(buffers), {laneRows, heads / 16, splits}, {128, 1, 1});
          graph.parameterAt(kTcAttendBuffers, q);
          break;
        }
        // Lane-batched: the default int8 kernels take every request's rows in one dispatch, each row
        // through its lane's page table; the grid is the pass's rows, as the per-request dispatches' sum.
        const std::string_view chosenName(attention);
        if (!unpacks && s == 0 && laneBatched(command) &&
            (chosenName == "hy4_mla_attend_tc_q8l" || chosenName == "hy4_mla_attend_tc_q8lp" || chosenName == "hy4_mla_attend_tcw_q8l" ||
             chosenName == "hy4_mla_w1_q8l")) {
          if (uint64_t{laneRows} * splits > uint64_t{splitAttentionRows_} * kAttendSplitsMax)
            throw std::logic_error("Hy4FlashTarget: lane-batched attention past the split scratch");
          Hy4AttendParams q = p;
          q.lane = 0;
          q.rows = laneRows;
          const auto tables = laneTables(sequences, [](const Sequence &x) { return x.pageTable; });
          buffers[3] = tables[0];
          appendLanes(buffers, tables, 1);
          graph.add(std::string(attention) + "_lanes", std::move(buffers),
                    {laneRows, heads / 16, splits}, {128, 1, 1});
          graph.parameterAt(kTcAttendBuffers, q);
          break;
        }
        if (unpacks) {
          // The request's own table is bound too, for the memory its other pages lie in.
          buffers[3] = unpackedTable_;
          buffers.push_back(sequences[s].pageTable);
          graph.add(attention, std::move(buffers), {tcRows, heads / 16, splits}, {128, 1, 1});
          graph.parameterAt(kTcAttendBuffers, p);
        } else
        graph.add(attention, std::move(buffers), p,
                  {tcRows, heads / 16, splits}, {128, 1, 1});
      }
      else if (packs)
        throw std::logic_error("Hy4FlashTarget: a packing layer has no reader for these rows");
      else
        graph.add("hy4_mla_attend_q8",
                  {s_.queryLatent, s_.query, info, sequences[s].pageTable, a.sinks, s_.outputLatent, lanes,
                   s_.indexSelected},
                  p, {laneRows, heads, 1});
    }
    if (tcAttend && splits > 1) {
      const Hy4MergeParams p{rows, heads, splits, 0};
      graph.add("hy4_mla_merge", {s_.attendParts, s_.attendMaxima, s_.outputLatent}, p, {rows, heads, 1}, {128, 1, 1});
    }
    // A block spanning the short-attention cutoff used to run *every* row
    // with the later kernel. Restore just the serial prefix after the merge.
    // Both paths see identical causal KV slots. No proposal is discarded.
    if (sequences.size()>1 && decodeRows && !shortRows && (rows<=splitAttentionRows_ || tcAttend) && heads%8==0) {
      const uint32_t limit=sparse ? shortAttentionLimit() : std::min(shortAttentionLimit(),layout_.slidingWindow);
      for (uint32_t s=0;s<sequences.size();++s) {
        const auto &seq=sequences[s];
        if (seq.committed>=limit || pastWindow(seq)) continue;
        auto prefix=std::min(seq.rows,limit-static_cast<uint32_t>(seq.committed));
        const Hy4AttendParams p{s,heads,queryWidth,sparse ? 0u : layout_.slidingWindow,
                                place.extent_pages,place.offset,1.0F/std::sqrt(static_cast<float>(HY4_QUERY_HEAD)),
                                0,1,0,0,0};
        graph.add(seq.committed+prefix<=projection_.shortKeys ? "p1_short16_q8" : "p1_short_q8",
                  {s_.queryLatent,info,seq.pageTable,a.sinks,s_.outputLatent,lanes},
                  p,{prefix,heads/8,1},{256,1,1});
      }
    }
    linear(graph, a.gate, s_.normed, s_.gate, rows, act, act);
    if (packs)
      graph.add("hy4_kv_basis_f32", {s_.outputLatent, s_.outputLatent},
                Hy4BasisParams{heads, HY4_LATENT, 0, 0, 1, 0, 0, 0}, {heads, rows, 1}, {64, 1, 1});
    kvbValueProduct(graph,command.chunk.decode,a,rows,heads,edge);
    linear(graph, a.output, s_.heads, s_.x, rows, act, act);
  }

  // Indexer: a decode pass of several requests in one tile, its rows within the lane score rows, on the
  // decode step kernels (p1_index_step_*).
  bool laneIndex(const Command &command) const {
    return laneBatched(command) && command.slot.laneItems && command.chunk.rows <= kLaneScoreRows;
  }
  // The pass's indexer work as lists (the same for every DSA layer): groups its lanes' rows complete (lane, group,
  // committed, first row), pending-key copies (lane, j, through, committed), and score batches (lane, row0, rows,
  // groups) ordered by their rows (one step kernel each), as the per-request loop of addIndexer makes them.
  struct LaneIndexLists {
    std::vector<std::array<uint32_t, 4>> pool, pending, batches;
    std::array<uint32_t, HY4_INDEX_SCORE_ROWS + 1> first{}, count{};  // batches of each row count
  };
  static LaneIndexLists laneIndexLists(const Chunk &chunk) {
    LaneIndexLists l;
    std::vector<std::array<uint32_t, 4>> batches;
    const uint32_t denseEnd = (HY4_INDEX_TOP + 1) * HY4_INDEX_GROUP;
    for (uint32_t s = 0; s < chunk.sequences.size(); ++s) {
      const Sequence &q = chunk.sequences[s];
      const auto committed = static_cast<uint32_t>(q.committed);
      const uint32_t past = committed + q.rows;
      for (uint32_t g = committed / HY4_INDEX_GROUP; g < past / HY4_INDEX_GROUP; ++g)
        l.pool.push_back({s, g, committed, q.rowBegin});
      for (uint32_t j = 0; j < q.rows; ++j) {
        const uint32_t through = committed + j + 1;
        if (through % HY4_INDEX_GROUP) l.pending.push_back({s, j, through, committed});
      }
      if (past <= denseEnd) continue;
      for (uint32_t row0 = committed >= denseEnd ? 0 : denseEnd - committed; row0 < q.rows; row0 += HY4_INDEX_SCORE_ROWS)
        batches.push_back({s, row0, std::min(q.rows - row0, HY4_INDEX_SCORE_ROWS),
                           (committed + std::min(row0 + HY4_INDEX_SCORE_ROWS, q.rows) - 1) / HY4_INDEX_GROUP});
    }
    for (uint32_t r = 1; r <= HY4_INDEX_SCORE_ROWS; ++r) {
      l.first[r] = static_cast<uint32_t>(l.batches.size());
      for (const auto &b : batches)
        if (b[2] == r) l.batches.push_back(b);
      l.count[r] = static_cast<uint32_t>(l.batches.size()) - l.first[r];
    }
    if (l.pool.size() + l.pending.size() + l.batches.size() > kLaneItems)
      throw std::logic_error("Hy4FlashTarget: lane-batched indexer items past their buffer");
    return l;
  }
  // The lane-batched indexer after the token keys (laneIndex): pool, pending, then the queries and one score dispatch
  // per batch row count and one selection, every lane's in one dispatch each.
  bool addIndexerLanes(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4IndexerWeights &x,
                       uint32_t layer, const MetalBuffer &pool) const {
    const Slot &slot = command.slot;
    const auto &sequences = command.chunk.sequences;
    const uint32_t rows = tile.rows, place = layout_.sparseIndex(layer);
    const uint32_t indexOffset = command.kv.indexOffset(layer);
    const uint64_t pendingBytes = uint64_t{HY4_INDEX_GROUP} * kIndexKeyBytes;
    const LaneIndexLists l = laneIndexLists(command.chunk);
    const MetalBuffer lanes = view(slot.lanes, tile.index * uint64_t{kLanes} * sizeof(SplashLaneRows));
    const MetalBuffer info = view(slot.rows, tile.first * uint64_t{sizeof(Hy4RowInfo)});
    for (const Sequence &q : sequences)
      if (!q.indexTable || !q.auxiliaryIn || !q.auxiliaryOut)
        throw std::invalid_argument("a Hy4 prompt sequence without its index table or pending keys");
    const auto tables = laneTables(sequences, [](const Sequence &q) { return q.indexTable; });
    const auto pendingIn = laneTables(sequences, [&](const Sequence &q) {
      return backend_.view(q.auxiliaryIn, place * pendingBytes, pendingBytes);
    });
    const uint64_t poolCount = l.pool.size(), pendingCount = l.pending.size();
    if (poolCount) {
      std::vector<MetalBuffer> b{slot.indexKeys, pool, s_.frequencies, slot.laneItems};
      appendLanes(b, pendingIn);
      appendLanes(b, tables);
      graph.add("hy4_index_pool_lanes", std::move(b),
                {static_cast<uint32_t>(poolCount), 1, 1}, {HY4_INDEX_DIM, 1, 1});
      graph.parameterAt(4, Hy4LaneIndexParams{static_cast<uint32_t>(poolCount), indexOffset, layout_.normEps, 0});
    }
    if (pendingCount) {
      const auto pendingOut = laneTables(sequences, [&](const Sequence &q) { return view(q.auxiliaryOut, place * pendingBytes); });
      std::vector<MetalBuffer> b{slot.indexKeys, lanes, view(slot.laneItems, poolCount * 16)};
      appendLanes(b, pendingIn);
      appendLanes(b, pendingOut);
      graph.add("hy4_index_pending_lanes", std::move(b),
                {static_cast<uint32_t>(pendingCount), 1, 1}, {HY4_INDEX_DIM, 1, 1});
      graph.parameterAt(3, Hy4LaneIndexParams{static_cast<uint32_t>(pendingCount), 0, 0.0F,
                                              static_cast<uint32_t>(layout_.indexPendingBytes() / 2)});
    }
    if (l.batches.empty()) return false;
    const MetalBuffer positions = view(slot.positions, tile.first * 4ull);
    const bool narrow = rows <= indexNarrowRows();
    if (narrow && !x.query.encoded && !x.query.bias && x.query.inputs == 1024 &&
        x.query.outputs == HY4_INDEX_HEADS * HY4_INDEX_DIM) {
      // p1_index_query1/2/3/4/5/7 exist; 9-16 rows take groups of 4, 2 or 1.
      const uint32_t reuse = rows>1 && rows<=8 && rows%2 ? rows : rows % 4 == 0 ? 4 : rows % 2 == 0 ? 2 : 1;
      graph.add("p1_index_query" + std::to_string(reuse), {x.query.weights, s_.queryNormed, s_.indexQuery},
                {x.query.outputs, rows / reuse, 1}, {32, 1, 1});
    } else linear(graph, x.query, s_.queryNormed, s_.indexQuery, rows, act, "bf16");
    rope(graph, positions, s_.indexQuery, rows, HY4_INDEX_HEADS, HY4_INDEX_HEADS * HY4_INDEX_DIM, HY4_INDEX_DIM,
         HY4_INDEX_DIM - HY4_ROPE_DIMS, true);
    if (narrow && !x.headWeight.encoded && !x.headWeight.bias && x.headWeight.inputs == HY4_HIDDEN &&
        x.headWeight.outputs == HY4_INDEX_HEADS) {
      graph.add("p1_index_heads", {x.headWeight.weights, s_.normed, s_.indexWeights},
                {HY4_INDEX_HEADS, rows, 1}, {32, 1, 1});
    } else linear(graph, x.headWeight, s_.normed, s_.indexWeights, rows, act, "bf16");
    const float scale = 1.0F / std::sqrt(static_cast<float>(HY4_INDEX_HEADS * HY4_INDEX_DIM));
    const uint32_t stride = indexScoreStride(layout_);
    const uint64_t batchItems = (poolCount + pendingCount) * 16;
    for (uint32_t r = 1; r <= HY4_INDEX_SCORE_ROWS; ++r) {
      if (!l.count[r]) continue;
      uint32_t groups = 0;
      for (uint32_t i = 0; i < l.count[r]; ++i) groups = std::max(groups, l.batches[l.first[r] + i][3]);
      if (groups > stride) throw std::invalid_argument("a Hy4 row past the indexer's native context");
      std::vector<MetalBuffer> b{s_.indexQuery, s_.indexWeights, info, lanes, tables[0], s_.laneScores,
                                 view(slot.laneItems, batchItems + uint64_t{l.first[r]} * 16)};
      appendLanes(b, tables, 1);
      graph.add("p1_index_step_" + std::to_string(r) + "_lanes", std::move(b),
                {ceilDiv(groups, 64), l.count[r], 1}, {128, 1, 1});
      graph.parameterAt(6, Hy4IndexScoreParams{0, 0, stride, indexOffset, HY4_INDEX_TOP, scale, 0, 0});
    }
    graph.add("hy4_index_select_lanes", {s_.laneScores, info, lanes, s_.indexSelected, view(slot.laneItems, batchItems)},
              {HY4_INDEX_SCORE_ROWS, static_cast<uint32_t>(l.batches.size()), 1}, {1024, 1, 1});
    graph.parameterAt(4, Hy4IndexSelectParams{0, 0, stride, HY4_INDEX_TOP});
    return true;
  }

  // A DSA layer's compressed indexer over a tile's rows (hy4_abi.h): their token keys into the slot's; a prompt
  // sequence's groups its rows of the tile complete into its index, and after its last rows its pending keys (a
  // decode lane's commit pools its accepted rows', addStateCommit); then, when a row of the tile is past
  // HY4_INDEX_TOP groups, the rows' queries and head weights, and in batches of HY4_INDEX_SCORE_ROWS rows of a
  // lane their scores and selections, unless only their `keys` are wanted. Whether it selected (the attention of its
  // rows past the dense ones reads their selections). A prompt pass takes these steps over all its rows (promptAttention).
  bool addIndexer(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4IndexerWeights &x,
                  uint32_t layer, bool keysOnly = false) const {
    const Slot &slot = command.slot;
    const uint32_t rows = tile.rows;
    const MetalBuffer keys = view(slot.indexKeys, uint64_t{tile.first} * kIndexKeyBytes);
    if (rows<=indexNarrowRows() && !x.tokenKey.encoded && !x.tokenKey.bias &&
        x.tokenKey.inputs==HY4_HIDDEN && x.tokenKey.outputs==HY4_INDEX_DIM) {
      graph.add("p1_index_key",{x.tokenKey.weights,s_.normed,keys},
                {HY4_INDEX_DIM,rows,1},{32,1,1});
    } else linear(graph, x.tokenKey, s_.normed, keys, rows, act, "bf16");
    norm(graph, keys, keys, x.tokenKeyNorm, rows, HY4_INDEX_DIM, layout_.normEps,0,0,1,0,"bf16_bf16");
    if (laneIndex(command)) return addIndexerLanes(graph, command, tile, x, layer, indexPooling(layer));
    indexCommit(graph, command, tile, layer);
    const auto batches = indexBatches(command, tile);
    if (keysOnly || batches.empty()) return false;
    const MetalBuffer positions = view(slot.positions, tile.first * 4ull);
    const bool narrow = rows <= indexNarrowRows();
    if (narrow && !x.query.encoded && !x.query.bias && x.query.inputs == 1024 &&
        x.query.outputs == HY4_INDEX_HEADS * HY4_INDEX_DIM) {
      const uint32_t reuse = command.chunk.decode && rows>1 && rows<=8 && rows%2 ? rows :
                             rows % 4 == 0 ? 4 : rows % 2 == 0 ? 2 : 1;
      graph.add("p1_index_query" + std::to_string(reuse), {x.query.weights, s_.queryNormed, s_.indexQuery},
                {x.query.outputs, rows / reuse, 1}, {32, 1, 1});
    } else linear(graph, x.query, s_.queryNormed, s_.indexQuery, rows, act, "bf16");
    rope(graph, positions, s_.indexQuery, rows, HY4_INDEX_HEADS, HY4_INDEX_HEADS * HY4_INDEX_DIM, HY4_INDEX_DIM,
         HY4_INDEX_DIM - HY4_ROPE_DIMS, true);
    if (narrow && !x.headWeight.encoded && !x.headWeight.bias && x.headWeight.inputs == HY4_HIDDEN &&
        x.headWeight.outputs == HY4_INDEX_HEADS) {
      graph.add("p1_index_heads", {x.headWeight.weights, s_.normed, s_.indexWeights},
                {HY4_INDEX_HEADS, rows, 1}, {32, 1, 1});
    } else linear(graph, x.headWeight, s_.normed, s_.indexWeights, rows, act, "bf16");
    indexSelect(graph, command, tile, layer, batches, {s_.indexQuery, s_.indexWeights, s_.indexScores, s_.indexSelected});
    return true;
  }
  // The layer's pooling weights.
  MetalBuffer indexPooling(uint32_t layer) const {
    constexpr uint64_t bytes = uint64_t{HY4_INDEX_POOL_FLOATS} * f32Bytes;
    return view(s_.indexPool, layout_.sparseIndex(layer) * bytes, bytes);
  }
  // The groups a tile's rows complete, and a request's pending keys after its last rows.
  void indexCommit(CommandGraph &graph, const Command &command, const Tile &tile, uint32_t layer) const {
    const uint32_t place = layout_.sparseIndex(layer), indexOffset = command.kv.indexOffset(layer);
    const uint64_t pendingBytes = uint64_t{HY4_INDEX_GROUP} * kIndexKeyBytes;
    const MetalBuffer pool = indexPooling(layer), chunkKeys = command.slot.indexKeys;
    for (const Sequence &sequence : command.chunk.sequences) {
      const auto committed = static_cast<uint32_t>(sequence.committed);
      // The verifier builds all possible accepted prefixes. They share
      // the prompt path's causal pool and may overwrite uncommitted pages.
      const uint32_t begin = std::max(sequence.rowBegin, tile.first);
      const uint32_t end = std::min(sequence.rowBegin + sequence.rows, tile.first + tile.rows);
      if (begin >= end) continue;
      if (!sequence.indexTable || !sequence.auxiliaryIn || !sequence.auxiliaryOut)
        throw std::invalid_argument("a Hy4 prompt sequence without its index table or pending keys");
      const MetalBuffer pendingIn = view(sequence.auxiliaryIn, place * pendingBytes, pendingBytes);
      const uint32_t first = committed + (begin - sequence.rowBegin), past = committed + (end - sequence.rowBegin);
      const uint32_t firstGroup = first / HY4_INDEX_GROUP, endGroup = past / HY4_INDEX_GROUP;
      if (endGroup > firstGroup) {
        const Hy4IndexPoolParams p{firstGroup, endGroup - firstGroup, committed, sequence.rowBegin,
                                   indexOffset, layout_.normEps, 0, 0};
        graph.add("hy4_index_pool", {chunkKeys, pendingIn, pool, s_.frequencies, sequence.indexTable}, p,
                  {endGroup - firstGroup, 1, 1}, {HY4_INDEX_DIM, 1, 1});
      }
      // Preserve pending group keys for each possible acceptance length.
      // Completed groups are in the index plane. Any group past the
      // accepted length will be overwritten when it actually completes.
      if (end == sequence.rowBegin + sequence.rows) {
        auto count=command.chunk.decode?sequence.rows:1;
        for (uint32_t j=0;j<count;++j) {
          uint32_t through=past-count+j+1;
          if (through%HY4_INDEX_GROUP==0) continue;
          const Hy4IndexPendingParams p{committed,through,sequence.rowBegin,0};
          auto dest=view(sequence.auxiliaryOut,j*layout_.indexPendingBytes()+place*pendingBytes,pendingBytes);
          graph.add("hy4_index_pending",{chunkKeys,pendingIn,dest},p,{1,1,1},{HY4_INDEX_DIM,1,1});
        }
      }
    }
  }
  // The rows of a tile (of the command's from `from` on) that select, those past group HY4_INDEX_TOP, in batches of a lane's rows. (Those
  // before attend densely.)
  struct IndexBatch final {
    uint32_t lane, row0, groups, live;   // from row0 of the lane's rows of the tile; the furthest one's own group
  };
  std::vector<IndexBatch> indexBatches(const Command &command, const Tile &tile, uint32_t from = 0) const {
    std::vector<IndexBatch> batches;
    const auto &sequences = command.chunk.sequences;
    for (uint32_t s = 0; s < sequences.size(); ++s) {
      const uint32_t begin = std::max(sequences[s].rowBegin, tile.first);
      const uint32_t end = std::min(sequences[s].rowBegin + sequences[s].rows, tile.first + tile.rows);
      if (begin >= end) continue;
      const uint32_t first = static_cast<uint32_t>(sequences[s].committed) + (begin - sequences[s].rowBegin), count = end - begin;
      for (uint32_t row0 = std::max(kDense - std::min(kDense, first), from - std::min(from, begin)); row0 < count; row0 += HY4_INDEX_SCORE_ROWS)
        batches.push_back({s, row0, (first + std::min(row0 + HY4_INDEX_SCORE_ROWS, count) - 1) / HY4_INDEX_GROUP,
                           std::min(count - row0, HY4_INDEX_SCORE_ROWS)});
    }
    return batches;
  }
  // Their scores and selections, from the tile's queries and head weights.
  struct IndexScratch final { MetalBuffer queries, shares, scores, selected; };
  void indexSelect(CommandGraph &graph, const Command &command, const Tile &tile, uint32_t layer, const std::vector<IndexBatch> &batches,
                   const IndexScratch &at) const {
    const auto &sequences = command.chunk.sequences;
    const uint32_t indexOffset = command.kv.indexOffset(layer);
    const MetalBuffer info = view(command.slot.rows, tile.first * uint64_t{sizeof(Hy4RowInfo)});
    const MetalBuffer lanes = view(command.slot.lanes, tile.index * uint64_t{kLanes} * sizeof(SplashLaneRows));
    // heads^-0.5 x dim^-0.5.
    const float scale = 1.0F / std::sqrt(static_cast<float>(HY4_INDEX_HEADS * HY4_INDEX_DIM));
    const uint32_t stride = indexScoreStride(layout_);
    const uint64_t capacity = at.scores.sizeBytes() / (uint64_t{HY4_INDEX_SCORE_ROWS} * 4);
    for (size_t i = 0; i < batches.size();) {
      const IndexBatch &b = batches[i++];
      const MetalBuffer &table = sequences[b.lane].indexTable;
      if (!table) throw std::invalid_argument("a Hy4 lane without its index table");
      if (b.groups > stride) throw std::invalid_argument("a Hy4 row past the indexer's native context");
      // Only whole, live row tiles (no padded query reads). A batch belongs
      // to one lane and starts after the dense prefix of that lane.
      const bool matrix = !command.chunk.decode && b.live == HY4_INDEX_SCORE_ROWS;
      const bool step = command.chunk.decode &&
                        (b.live >= 1 && b.live <= 8);
      // Consecutive whole prompt batches can share one score/selection grid. Pack
      // only their live group range into the existing native-context scratch.
      uint32_t tiles = 1, columns = b.groups;
      if (matrix) {
        while (i < batches.size()) {
          const IndexBatch &next = batches[i];
          if (next.lane != b.lane || next.live != HY4_INDEX_SCORE_ROWS ||
              next.row0 != b.row0 + tiles * HY4_INDEX_SCORE_ROWS ||
              next.groups > capacity / (tiles + 1)) break;
          columns = next.groups;
          ++tiles;
          ++i;
        }
      }
      const uint32_t pitch = tiles > 1 ? columns : stride;
      const Hy4IndexScoreParams sp{b.lane, b.row0, pitch, indexOffset, HY4_INDEX_TOP, scale, 0, 0};
      const auto name = step ? "p1_index_step_" + std::to_string(b.live)
                             : matrix ? "hy4_index_score_prefill" : "hy4_index_score";
      const uint32_t groups = step ? 64u : matrix ? HY4_INDEX_TILE_GROUPS : 32u;
      graph.add(name, {at.queries, at.shares, info, lanes, table, at.scores}, sp,
                {ceilDiv(columns, groups), step || matrix ? tiles : HY4_INDEX_SCORE_ROWS / 4, 1}, {128, 1, 1});
      const Hy4IndexSelectParams lp{b.lane, b.row0, pitch, HY4_INDEX_TOP};
      graph.add("hy4_index_select", {at.scores, info, lanes, at.selected}, lp,
                {HY4_INDEX_SCORE_ROWS, tiles, 1}, {1024, 1, 1});
    }
  }

  // The shared expert, unclamped, into the command's shared rows, and a tile's routed latent rows (routed_down of its FFN input).
  void addShared(CommandGraph &graph, const Hy4FfnWeights &f, const Tile &tile, const MetalBuffer &in) const {
    const uint32_t width = layout_.expertIntermediateSize, rows = tile.rows;
    bool together=rows<=8 && f.gate.encoded && f.up.encoded &&
        f.routedDown.encoded && !f.gate.bias && !f.up.bias && !f.routedDown.bias &&
        products_.shared(graph,*f.gate.encoded,*f.up.encoded,*f.routedDown.encoded,
                         in,s_.sharedGateUp,rowsOf(s_.latentRows,tile.first,width,4),rows);
    if (!together) {
      linear(graph, f.gate, in, s_.sharedGateUp, rows, act, act);
      linear(graph, f.up, in, rowsOf(s_.sharedGateUp, rows, width), rows, act, act);
    }
    // One product writes gate and up side by side in each row, two products a plane each.
    const Hy4SwigluParams p{rows, width, together ? 2 * width : width, together ? width : rows * width};
    graph.add("hy4_swiglu", {s_.sharedGateUp, s_.sharedActivation}, p, {ceilDiv(width, kThreads), rows, 1});
    linear(graph, f.down, s_.sharedActivation, rowsOf(s_.sharedOut, tile.first, layout_.hiddenSize), rows, act, act);
    if (!together) linear(graph, f.routedDown, in, rowsOf(s_.latentRows, tile.first, width, 4), rows, act, "f32");
  }

  // Routing penalty: whether this command's routes of `layer` take the expert-cache penalty. None is away for a command
  // that has them all.
  bool biased(const Command &command, uint32_t layer) const {
    return expertBias()>0 && command.chunk.decode && !command.chunk.resident && command.chunk.rows<=prefetch::ExpertStore::cycleRows &&
           command.tiles.count()==1 && store_.buffers(layer).addresses;
  }

  // A tile's routes: its rows of the command's chosen experts and weights.
  void addRouting(CommandGraph &graph, const Hy4FfnWeights &f, const Tile &tile, const MetalBuffer &in, bool bias,
                  uint32_t layer) const {
    const uint32_t rows = tile.rows, topK = layout_.expertsPerToken;
    linear(graph, f.router, in, s_.routerLogits, rows, act, "f32");
    if (bias) {
      const Hy4RouteBiasParams b{rows, layout_.experts, topK, layout_.expertRoutedScale, expertBias()};
      graph.add("hy4_route_bias",
                {s_.routerLogits, f.routerBias, rowsOf(s_.chosen, tile.first, topK, 4),
                 rowsOf(s_.routeWeights, tile.first, topK, f32Bytes), rowsOf(store_.away(), layer, layout_.experts, 4),
                 rowsOf(s_.exactChosen, tile.first, topK, 4)},
                b, {rows, 1, 1}, {layout_.experts, 1, 1});
      return;
    }
    const Hy4RouteParams p{rows, layout_.experts, topK, layout_.expertRoutedScale};
    graph.add("hy4_route",
              {s_.routerLogits, f.routerBias, rowsOf(s_.chosen, tile.first, topK, 4),
               rowsOf(s_.routeWeights, tile.first, topK, f32Bytes)},
              p, {rows, 1, 1}, {layout_.experts, 1, 1});
  }

  // The store's part of a block's first load in a pass; none for its other layers.
  std::function<void()> beginning(const Command &command,uint32_t layer) const {
    if (layer!=command.routedFrom()) return {};
    using Turn=prefetch::ExpertStore::Turn;
    return [this,decode=command.chunk.decode,boundary=command.chunk.newPrompt,n=command.chunk.rows,warm=command.chunk.warmup,layer,
            block=command.block,end=command.endLayer,
            turn=command.turns() ? std::optional(Turn{command.endLayer,command.block,command.blocks,command.chunk.more}) : std::nullopt] {
      if (block) store_.commit(0,nullptr,end);
      store_.beginStep(decode,boundary,n,warm,layer,turn);
    };
  }
  // What the store does once the GPU goes on after a load of layers in turn.
  std::function<void()> turnReads() {
    return [this] {
      if (!naming_.load()) return;
      struct Done {std::atomic<bool> &busy; ~Done() {busy.store(false);}} done{naming_};
      store_.readAhead();
    };
  }
  // A decode pass, or a prompt command of no more rows than its split takes (onePass): one tile.
  void layerPass(CommandGraph &graph,const Command &command,uint32_t layer) {
    auto &w=weights_.layers[layer];
    auto &f=w.ffn;
    const auto tile=command.tiles[0];
    const auto n=command.chunk.rows, picks=layout_.expertsPerToken;
    const bool decodes=command.chunk.decode;
    useStreams(command,tile.first);
    // After a dense layer no host step waits for this layer's rows; one of its own does (forward itself, where a pass starts here).
    if (w.tokenHistory && layer>command.firstLayer && (layer!=firstHistoryLayer() || historyFirstAhead()) &&
        weights_.layers[layer-1].ffn.dense)
      graph.host([this,layer,&slot=command.slot]{awaitHistory(layer,slot);});
    if (w.tokenHistory) addTokenHistory(graph,command,tile,*w.tokenHistory,layer);
    mixNorm(graph,w.attentionHyper,2*HY4_STREAMS,tile,w.inputNorm,s_.normed);
    addAttention(graph,command,tile,w.attention,layer);
    finishBranch(graph,tile,w.attention.postNorm);
    mixNorm(graph,w.ffnHyper,2*HY4_STREAMS,tile,w.postAttentionNorm,s_.normed);
    if (f.dense) {
      feedForward(graph,f,s_.normed,n);
      finishBranch(graph,tile,f.postNorm);
      return;
    }
    addRouting(graph,f,tile,s_.normed,biased(command,layer),layer);

    // The next router, forecast from this layer's streams with the next layer's own mix, normalization, bias and router. No KV writes.
    // It names what to read ahead, and the split below computes beside a load: a command that has every expert needs neither.
    const bool resident=command.chunk.resident;
    const bool speculate=!resident && n<=prefetch::ExpertStore::cycleRows && layer+1<layout_.layers && !command.turns();
    const auto wait=speculate && forecast_?++serial_:0;
    const auto forecast=[&] {
      const auto &future=weights_.layers[layer+1];
      mixNorm(graph,future.ffnHyper,2*HY4_STREAMS,tile,future.postAttentionNorm,s_.guessNormed,true);
      linear(graph,future.ffn.router,s_.guessNormed,s_.guessScores,n,act,"f32");
      graph.add("hy4_route",{s_.guessScores,future.ffn.routerBias,s_.guessIds,s_.guessWeights},
                Hy4RouteParams{n,layout_.experts,picks,layout_.expertRoutedScale},{n,1,1},{layout_.experts,1,1});
    };
    if (speculate && !wait) forecast();
    // A held command executes only at a partial miss, after addShared.
    // It has no KV or TokenHistory writes. Only the original unweighted
    // resident slots survive into the exact target reduction.
    auto held=speculate && decodes && products_.canSplit(layer,n)
        ?std::make_shared<metal::HeldBuffer>():nullptr;
    // The next layer's TokenHistory rows, read since submit, are awaited at the end of this step.
    const auto historyNext=awaiting(command,command.after(layer));
    // Starts the reads of the next layer's experts. That is the store's work once the GPU goes on with this layer, and
    // the end of the pass waits for it (settle()).
    const auto readAhead=[this,layer,count=uint64_t{n}*picks,wait] {
      if (forecasted(wait)) store_.readAhead(layer+1,{contents<uint32_t>(s_.guessIds),count},{contents<float>(s_.guessWeights),count});
    };
    std::function<void()> then;
    if (command.turns()) then=turnReads();
    if (speculate) then=[this,readAhead] {
      if (!naming_.load()) return;
      struct Done {std::atomic<bool> &busy; ~Done() {busy.store(false);}} done{naming_};
      readAhead();
    };
    auto load=[this,layer,n,picks,held,speculate,readAhead,decodes,
                begin=beginning(command,layer),historyNext,bias=biased(command,layer),
                exact=resident && decodes && expertBias()>0,turns=command.turns()]{
      if (begin) begin();
      if (bias) {
        // Routing penalty counters: picks of the biased route that the exact route did not make.
        const auto *got=contents<uint32_t>(s_.chosen), *want=contents<uint32_t>(s_.exactChosen);
        for (uint32_t r=0;r<n;++r) {
          uint32_t changed=0;
          for (uint32_t a=0;a<picks;++a) {
            bool found=false;
            for (uint32_t b=0;b<picks && !found;++b) found=got[r*picks+a]==want[r*picks+b];
            changed+=!found;
          }
          biasTotals.picks+=picks;
          biasTotals.changed+=changed;
          ++biasTotals.rows;
          biasTotals.changedRows+=changed>0;
        }
      } else if (exact) {
        // Picks that no penalty could change, so that the share of the changed ones stays that of all.
        biasTotals.picks+=uint64_t{n}*picks;
        biasTotals.rows+=n;
      }
      std::span<uint32_t> selected{contents<uint32_t>(s_.chosen),uint64_t{n}*picks};
      // A reply's layer that waits for its own experts starts the next one's reads meanwhile.
      bool named=false,ran=false;
      std::function<void()> meanwhile;
      if (speculate && decodes) meanwhile=[&] {
        readAhead();
        named=true;
      };
      if (held) {
        auto *early=contents<uint32_t>(s_.earlyIds);
        auto *late=contents<uint32_t>(s_.lateIds);
        std::copy(selected.begin(),selected.end(),late);
        store_.route(layer,selected,[&] {
          auto *address=contents<uint64_t>(store_.buffers(layer).addresses);
          for (size_t j=0;j<selected.size();++j) {
            auto e=selected[j];
            early[j]=e<layout_.experts && address[e]?e:UINT32_MAX;
          }
          // A wide split part groups on the host like the missing part.
          if (products_.hostSplitGroups(layer,n)) products_.groupRoutes(store_,layer,{early,selected.size()});
          // If the encoder hasn't reached this layer yet, use the normal
          // product. No held buffer can commit after this callback.
          if (!held->commit()) return;
          const auto limit=AwakeClock::now()+std::chrono::seconds(2);
          while (!held->completedNow()) {
            if ((held->ended() || AwakeClock::now()>=limit) && !held->completedNow())
              throw std::runtime_error("resident pass failed or timed out");
            std::this_thread::yield();
          }
          for (size_t j=0;j<selected.size();++j) if (early[j]!=UINT32_MAX) late[j]=UINT32_MAX;
          ran=true;
        },meanwhile);
        if (!ran) held->discard();
        selected={late,selected.size()};
      } else {
        store_.route(layer,selected,{},meanwhile);
      }
      if (products_.hostGroups(n)) products_.groupRoutes(store_,layer,selected);
      if (historyNext) historyNext();
      naming_.store(turns || (speculate && !named));
    };
    std::function<void(const metal::HostStepTiming &)> timed;
    if (store_.ledger) timed=[this,layer](const auto &t){store_.annotate(layer,t);};
    auto writes=store_.writes();
    if (products_.hostGroups(n)) writes.push_back(products_.routeGroups());
    if (held) { writes.push_back(s_.earlyIds); writes.push_back(s_.lateIds); }
    graph.host(load,timed,metal::HostStepGpu::Awake,then,[&] {
      if (wait) {
        forecast();
        graph.besideSignal(forecast_,wait);
      }
      addShared(graph,f,tile,s_.normed);
    },std::move(writes));
    if (held) graph.held(held,[&] {
      products_.experts(graph,store_,layer,s_.earlyIds,s_.routeWeights,s_.latentRows,
                        s_.combined,n,products_.hostSplitGroups(layer,n),s_.earlySlots);
      addRoutedUp(graph,f,tile,s_.combined);
      const uint64_t bytes=uint64_t(n)*layout_.hiddenSize*HY4_STREAMS*activationBytes();
      StateCodecParams p{bytes,bytes,0,uint32_t(bytes/16),0};
      graph.add("state_copy",{current_,s_.aheadStreams},p,
                {ceilDiv(p.threads_per_layer,kThreads),1,1},{kThreads,1,1});
      hyperPost(graph,s_.aheadStreams,s_.branch,tile);
      const auto original=current_;
      current_=s_.aheadStreams;
      forecast();
      current_=original;
    });
    products_.experts(graph,store_,layer,held?s_.lateIds:s_.chosen,s_.routeWeights,s_.latentRows,s_.combined,n,
                      products_.hostGroups(n),{},held?s_.earlySlots:MetalBuffer{});
    linear(graph,f.routedUp,s_.combined,s_.routed,n,"f32",act);
    finishBranch(graph,tile,f.postNorm,true);
  }

  // ------------------------------------------------------------------------ a prompt pass over all its rows

  // A prompt command of more rows than a decode pass's takes every layer over all of them at once (promptLayer).
  bool onePass(const Command &command) const {return !command.chunk.decode && products_.passFits(command.chunk.rows);}
  // Its rows that leave `layer`: in the last one those from the first row on whose output is wanted.
  Rows leaving(const Command &command,uint32_t layer) const {
    if (command.all || layer+1<layout_.layers) return {0,command.chunk.rows};
    uint32_t first=command.chunk.rows;
    for (const auto &seq:command.chunk.sequences) first=std::min(first,seq.rowBegin+seq.rows-1);
    return {first,command.chunk.rows-first};
  }
  // Those that go on past its keys and values, from a block of 64 on.
  Rows goingOn(const Command &command,uint32_t layer) const {
    const uint32_t first=leaving(command,layer).first/kBlock*kBlock;
    return {first,command.chunk.rows-first};
  }
  // `step` for the rows `on` of the pass's pending branch: in the blocks in which its output comes from the Neural Engine, or at once, or in blocks
  // anyway where `split` says so.
  void arrive(CommandGraph &graph,Command &command,Rows on,const std::function<void(Rows)> &step,bool split=false) const {
    const Branch b=command.pending;
    if (!b.from && !split) return step(on);
    const Rows all=b.from ? b.from->rows : on;
    for (const auto &part:Neural::parts(on.first+on.count-all.first)) {
      const uint32_t first=std::max(all.first+part.first,on.first),end=std::min(all.first+part.first+part.rows,on.first+on.count);
      if (first>=end) continue;
      if (b.from && part.first<all.count) {
        neural_->wait(graph,b.from->output,part.first);
        if (b.from->other) neural_->wait(graph,*b.from->other,part.first);
        command.arrived={{b.from->layer,b.from->output,b.from->other,part},{all.first+part.first,part.rows}};
      }
      command.pending={b.output,b.other,b.norm};
      step({first,end-first});
    }
  }
  // The pending branch's rows from the sums, where these have arrived.
  void settle(CommandGraph &graph,Command &command) const {
    const auto there=std::exchange(command.arrived,{});
    if (!there) return;
    const auto &s=there->sums;
    graph.together([&] {
      neural_->rows(graph,s.layer,s.role,branchRows(command.pending.output,there->rows.first),s.part);
      if (s.other) neural_->rows(graph,s.layer,*s.other,branchRows(command.pending.other,there->rows.first),s.part);
    });
  }
  // The update of the pass's pending branch alone.
  void finishPending(CommandGraph &graph,Command &command,Rows rows) const {
    arrive(graph,command,rows,[&](Rows r) {updateStreams(graph,command,r);});
  }
  // What a prompt pass's branches take and give, and its streams (kernels/hy4/streams.metal).
  static constexpr uint32_t kStreamThreads=384;
  MetalBuffer branchRows(const MetalBuffer &base,uint32_t row) const {return rowsOf(base,row,layout_.hiddenSize,bf16Bytes);}
  MetalBuffer streamRows(const Command &command,uint32_t row) const {return branchRows(command.slot.streams,HY4_STREAMS*row);}
  void updateStreams(CommandGraph &graph,Command &command,Rows rows) const {
    settle(graph,command);
    const Branch b=std::exchange(command.pending,{});
    if (!b.norm) return;
    graph.add("p1_update",{branchRows(b.output,rows.first),branchRows(b.other ? b.other : b.output,rows.first),*b.norm,
                           rowsOf(s_.post,rows.first,HY4_STREAMS),streamRows(command,rows.first)},
              Hy4AdvanceParams{rows.count,b.other ? 2u : 1u,layout_.normEps,0,0,0,0,0},{rows.count,1,1},{kStreamThreads,1,1});
  }
  // A sublayer's input rows into pass_.x: the pending branch's update of the streams, their mix and its norm. Then the inputs of the products `roles`
  // of these rows, a part of the layer's pass, for the Neural Engine. Where it made the pending branch as well, all of this is one step, which leaves
  // the rows themselves in pass_.x only if `keep` says so.
  void advance(CommandGraph &graph,Command &command,const Hy4HyperWeights &w,const MetalBuffer &norm,Rows rows,uint32_t layer=0,
               const Neural::Part &part={0},std::initializer_list<Neural::Role> roles={},bool keep=true) const {
    const auto x=branchRows(pass_.x,rows.first),post=rowsOf(s_.post,rows.first,HY4_STREAMS),streams=streamRows(command,rows.first);
    const auto params=[&](const Branch &b) {
      return Hy4AdvanceParams{rows.count,!b.norm ? 0u : b.other ? 2u : 1u,layout_.normEps,layout_.hyperEps,layout_.hyperPostMagnitude,0,0,0};
    };
    if (const auto &there=command.arrived;roles.size() && there && there->rows.first==rows.first && there->rows.count==rows.count) {
      const Branch b=std::exchange(command.pending,{});
      neural_->between(graph,there->sums,{*b.norm,post,streams,w.halves,w.base,w.scale,norm,x},params(b),layer,part,roles,keep);
      command.arrived.reset();
      return;
    }
    settle(graph,command);
    const Branch b=std::exchange(command.pending,{});
    const auto output=b.norm ? branchRows(b.output,rows.first) : x;
    graph.add("p1_advance",{output,b.other ? branchRows(b.other,rows.first) : output,b.norm ? *b.norm : norm,post,streams,w.halves,w.base,w.scale,norm,x},
              params(b),{rows.count,1,1},{kStreamThreads,1,1});
    if (roles.size()) neural_->inputs(graph,layer,x,part,roles);
  }

  void promptLayer(CommandGraph &graph,Command &command,uint32_t layer) {
    if (units_ && layer==command.firstLayer && !command.block && units_->takes(command.chunk.rows)) unitsAwake_=units_->wake();
    const auto &w=weights_.layers[layer];
    if (w.tokenHistory) {
      finishPending(graph,command,{0,command.chunk.rows});
      // As in layerPass: after a dense layer no host step has waited for this layer's rows.
      if (layer>command.firstLayer && (layer!=firstHistoryLayer() || historyFirstAhead()) && weights_.layers[layer-1].ffn.dense)
        graph.host([this,layer,&slot=command.slot]{awaitHistory(layer,slot);});
      if (command.slot.unitHistory) {
        const uint64_t place=historyPlace(command,layer);
        unitHistory_->add(graph,historyIndex(layer),command.block,command.slot.streams,view(command.slot.tokenHistoryMask,place*command.slot.capacity*4));
      } else for (uint32_t t=0;t<command.tiles.count();++t) {
        useStreams(command,command.tiles[t].first);
        addTokenHistory(graph,command,command.tiles[t],*w.tokenHistory,layer);
      }
    }
    const Rows on=goingOn(command,layer);
    if (!neuralAttention(graph,command,layer,on)) promptAttention(graph,command,layer,on);
    promptFeed(graph,command,layer,leaving(command,layer));
  }

  // Whether the scratch of unpacked pages holds every request's packed ones at once: what the attention of a prompt pass in the latent
  // form reads. (A longer history takes the rows tile by tile, with a kernel that decodes the oldest pages again for each row.)
  bool unpacksWhole(const Command &command,uint32_t layer) const {
    if (!kvPack4() || !layout_.sparse(layer)) return true;
    const uint32_t extent=command.kv.layers()[layer].extent_pages;
    return std::ranges::all_of(command.chunk.sequences,[&](const Sequence &q) {
      return q.committed<=layout_.slidingWindow || ceilDiv(uint64_t{q.committed}+q.rows,kv::kPageTokens)<=unpackPages_/extent*extent;
    });
  }

  void promptAttention(CommandGraph &graph,Command &command,uint32_t layer,Rows on) {
    const auto &w=weights_.layers[layer];
    const auto &a=w.attention;
    const uint32_t n=command.chunk.rows;
    const auto expanded=expansion(command,a,layer,on.first);
    if (!expanded && !unpacksWhole(command,layer)) {
      finishPending(graph,command,{0,n});
      unpackKV(graph,a.kvB);
      for (uint32_t t=0;t<command.tiles.count();++t) {
        const auto tile=command.tiles[t];
        const bool keys=tile.first+tile.rows<=on.first;
        useStreams(command,tile.first);
        mixNorm(graph,w.attentionHyper,2*HY4_STREAMS,tile,w.inputNorm,s_.normed);
        addAttention(graph,command,tile,a,layer,false,keys);
        if (!keys) finishBranch(graph,tile,a.postNorm);
      }
      return;
    }
    const auto &queryA=*a.queryA.encoded,&queryB=*a.queryB.encoded,&kvA=*a.kvA.encoded,&gate=*a.gate.encoded,&output=*a.output.encoded;
    const uint32_t heads=layout_.queryHeads(layer), kvWidth=HY4_LATENT+HY4_ROPE_DIMS;
    // A layer whose old pages are packed keeps its K/V in the rotated basis from the start (addAttention).
    const bool sparse=layout_.sparse(layer), turned=kvPack4() && sparse;
    const SplashKvLayer place=command.kv.layers()[layer];
    const auto frequencies=view(s_.frequencies,sparse ? 0 : HY4_ROPE_DIMS/2*f32Bytes);
    const auto keyPartial=view(pass_.partial,pass::partialBytes(queryA,on.count)), ropes=view(pass_.kv,HY4_LATENT*f32Bytes);

    arrive(graph,command,{0,n},[&](Rows r) {advance(graph,command,w.attentionHyper,w.inputNorm,r);});
    graph.together([&] {
      pass::prepare(graph,branchRows(pass_.x,on.first),on.count,{{&queryA,pass_.prepared[0]},{&gate,pass_.prepared[1]}},true);
      pass::prepare(graph,pass_.x,n,{{&kvA,pass_.prepared[2]}},true);
    });
    graph.together([&] {
      pass::product(graph,gate,pass_.prepared[1],pass_.gate,on.count);
      pass::splitProduct(graph,queryA,pass_.prepared[0],pass_.partial,on.count);
      pass::splitProduct(graph,kvA,pass_.prepared[2],keyPartial,n);
    });
    graph.together([&] {
      pass::sumSplits(graph,queryA,pass_.partial,pass_.queryA,on.count);
      pass::sumSplits(graph,kvA,keyPartial,pass_.kv,n);
    });
    graph.together([&] {
      norm(graph,pass_.queryA,pass_.queryA,a.queryNorm,on.count,layout_.queryRank,layout_.normEps);
      graph.add("p1_qk_ready",{pass_.query,pass_.kv,command.slot.positions,frequencies,a.kvNorm,pass_.latent},
                Hy4KeyParams{0,layout_.normEps},{1,n,1},{128,1,1});
    });
    if (turned)
      graph.add("hy4_kv_basis",{pass_.latent,ropes},Hy4BasisParams{1,HY4_LATENT,kvWidth,1,0,0,0,0},{1,n,1},{64,1,1});
    graph.together([&] {
      pass::prepare(graph,pass_.queryA,on.count,{{&queryB,pass_.second}});
      for (uint32_t s=0;s<command.chunk.sequences.size();++s)
        graph.add("hy4_kv_int8",{pass_.latent,ropes,command.slot.rows,command.chunk.sequences[s].pageTable,
                                 view(command.slot.lanes,command.tiles.count()*uint64_t{kLanes}*sizeof(SplashLaneRows))},
                  Hy4KvWriteParams{s,HY4_LATENT,kvWidth,place.extent_pages,place.offset,0,0,0},{1,n,1},{HY4_KV_SLOT,1,1});
    });
    pass::product(graph,queryB,pass_.second,pass_.query,on.count);
    const auto positions=view(command.slot.positions,on.first*4ull);
    if (expanded) {
      graph.add("win_pair",{pass_.query,positions,frequencies,pairBacks(0,heads)},std::array<uint32_t,4>{heads,turned,on.count,0},
                {ceilDiv(heads,8),ceilDiv(on.count,2),1},{32,1,1});
      expandedAttention(graph,command,a,layer,on,*expanded,turned);
    } else {
      graph.add("win_turn",{pass_.query,positions,frequencies},std::array<uint32_t,2>{heads,turned},{heads/4,on.count,1},{128,1,1});
      latentAttention(graph,command,a,layer,on,turned);
    }
    pass::prepareMixed(graph,output,pass_.gate,pass_.wide,on.count);
    pass::splitProduct(graph,output,pass_.wide,pass_.partial,on.count);
    pass::sumSplits(graph,output,pass_.partial,branchRows(pass_.output,on.first),on.count,true);
    command.pending={pass_.output,{},&a.postNorm};
  }

  // Whether a layer's products for these rows go to the Neural Engine.
  bool neural(const Command &command,uint32_t layer) const {return neural_ && layer<layout_.layers && neural_->takes(goingOn(command,layer).count);}

  // promptAttention with its products on the Neural Engine, while the GPU attends: the gates, which only the output product needs, are made
  // beside the attention. Whether the layer goes this way.
  bool neuralAttention(CommandGraph &graph,Command &command,uint32_t layer,Rows on) {
    if (!neural(command,layer)) return false;
    const auto &w=weights_.layers[layer];
    const auto &a=w.attention;
    const uint32_t n=command.chunk.rows, heads=layout_.queryHeads(layer), kvWidth=HY4_LATENT+HY4_ROPE_DIMS;
    const auto expanded=expansion(command,a,layer,on.first);
    if (!expanded && !unpacksWhole(command,layer)) return false;
    const bool sparse=layout_.sparse(layer), turned=kvPack4() && sparse;
    const SplashKvLayer place=command.kv.layers()[layer];
    const auto frequencies=view(s_.frequencies,sparse ? 0 : HY4_ROPE_DIMS/2*f32Bytes);
    const auto ropes=view(pass_.kv,HY4_LATENT*f32Bytes);
    auto &ne=*neural_;
    neuralUsed_=true;
    using Role=Neural::Role;

    // A request alone goes in blocks of rows from the start: while the GPU updates the later ones' streams, the Neural Engine makes the first ones'
    // queries. It keeps to the order in which its products are given here (Neural::run).
    const bool parted=command.chunk.sequences.size()==1 && !on.first;
    const auto starts=parted ? Neural::parts(n) : std::vector<Neural::Part>{n};
    const auto going=[&](const Neural::Part &p) {return parted ? p : Neural::Part{on.count};};   // of the rows that go on
    const Sequence &seq=command.chunk.sequences.front();
    const uint32_t slots=ringSlots(heads), start=static_cast<uint32_t>(seq.committed)+on.first;
    // The keys and values of the tokens the rows see, in blocks: some before the rows, then theirs. The sums of the first `early` have memory.
    const auto blocks=expanded ? ringBlocks(start,on.count,expanded->prior,sparse) : std::vector<RingBlock>{};
    const uint32_t before=blocks.size()-(blocks.empty() ? 0 : ceilDiv(on.count,kWindowPrior)), early=std::min<uint32_t>(blocks.size(),Neural::kKeySums);
    const auto tokens=[&](uint32_t b) {return Neural::Part{b*Neural::kBlock,blocks[b].rows,blocks[b].rows};};
    const auto asking=parted || !blocks.empty() ? Neural::parts(on.count) : std::vector<Neural::Part>{on.count};   // of the queries
    const uint32_t queryBlocks=ceilDiv(on.count,Neural::kBlock);
    const auto shares=AttentionShares::of(expanded && ne.hasUnits() ? queryBlocks : 0,on.count-(queryBlocks-1)*Neural::kBlock,before);

    // The first factors of the queries and the keys, and the gates' inputs.
    std::vector<Neural::Point> first;   // the GPU's part of them done, of each of `starts`
    const auto begin=[&](const Neural::Part &p) {
      if (!parted) graph.together([&] {
        ne.inputs(graph,layer,branchRows(pass_.x,on.first),going(p),{Role::QueryA,Role::Gate});
        ne.inputs(graph,layer,pass_.x,p,{Role::KeyA});
      });
      first.push_back(ne.ready(graph));
      if (shares.early && first.size()==1) ne.run(layer,Role::Gate,asking.front(),0,{first.back()});
      ne.run(layer,Role::KeyA,p,{first.back()});
      ne.run(layer,Role::QueryA,going(p),{first.back()});
    };
    const auto keyInputs=[&](uint32_t b) {
      ringLatents(graph,seq,place,expanded->base,blocks[b],turned);
      ne.inputs(graph,layer,window_.latent,tokens(b),{Role::KeyB});
    };
    const auto keyProduct=[&](uint32_t b,const Neural::Point &there) {
      std::vector<Neural::Point> after{there};
      if (b%Neural::kKeySums==Neural::kKeySums-1) after.push_back(first.back());   // the last layer's outputs lay there until then
      ne.run(layer,Role::KeyB,tokens(b),std::move(after));
    };
    // The second ones: of the keys before the rows, then a block at a time, once the first are there, whose keys go into the pages too.
    const auto prepare=[&] {
      ne.unpack(graph,layer,{Role::QueryB,Role::KeyB,Role::Output});
      for (uint32_t b=before;b-->0;) keyInputs(b);
      if (!before) return;
      const auto there=ne.ready(graph);
      for (uint32_t b=0;b<std::min(before,early);++b) keyProduct(b,there);
    };
    size_t resumed=0;
    const auto resume=[&] {
      const auto &p=starts.at(resumed);
      const auto q=going(p);
      const auto query=rowsOf(pass_.queryA,q.first,layout_.queryRank),key=rowsOf(pass_.kv,p.first,kvWidth),latent=rowsOf(pass_.latent,p.first,HY4_LATENT),
                 rope=view(key,HY4_LATENT*f32Bytes);
      ne.wait(graph,Role::KeyA,p.first); ne.wait(graph,Role::QueryA,q.first);
      graph.together([&] {
        ne.rows(graph,layer,Role::QueryA,query,q);
        ne.rows(graph,layer,Role::KeyA,key,p);
      });
      graph.together([&] {
        norm(graph,query,query,a.queryNorm,q.rows,layout_.queryRank,layout_.normEps);
        graph.add("p1_qk_ready",{pass_.query,key,view(command.slot.positions,p.first*4ull),frequencies,a.kvNorm,latent},
                  Hy4KeyParams{0,layout_.normEps},{1,p.rows,1},{128,1,1});
      });
      if (turned)
        graph.add("hy4_kv_basis",{latent,rope},Hy4BasisParams{1,HY4_LATENT,kvWidth,1,0,0,0,0},{1,p.rows,1},{64,1,1});
      graph.together([&] {
        ne.inputs(graph,layer,query,q,{Role::QueryB});
        for (uint32_t s=0;s<command.chunk.sequences.size();++s)
          graph.add("hy4_kv_int8",{latent,rope,view(command.slot.rows,p.first*uint64_t{sizeof(Hy4RowInfo)}),command.chunk.sequences[s].pageTable,
                                   view(command.slot.lanes,command.tiles.count()*uint64_t{kLanes}*sizeof(SplashLaneRows))},
                    Hy4KvWriteParams{s,HY4_LATENT,kvWidth,place.extent_pages,place.offset,0,0,0},{1,p.rows,1},{HY4_KV_SLOT,1,1});
      });
      const auto within=[&](const auto &step) {   // the blocks of queries, and the keys and values of the same rows
        for (const auto &one:asking) if (one.first>=q.first && one.first<q.first+q.rows) step(one,before+one.first/kWindowPrior);
      };
      within([&](const auto &,uint32_t b) {if (expanded) keyInputs(b);});
      const auto there=ne.ready(graph);
      within([&](const auto &one,uint32_t b) {
        ne.run(layer,Role::QueryB,one,{there});
        if (b<early) keyProduct(b,there);
      });
      if (++resumed==std::min<size_t>(2,starts.size()) && !w.ffn.dense)
        ne.unpack(graph,layer,{Role::RoutedDown,Role::SharedGate,Role::SharedUp,Role::SharedDown,Role::RoutedUp});   // while the GPU would wait
    };
    // The streams of two more blocks are updated before the first goes on: by then its products are there. Sums that would take the place of the last
    // layer's outputs come after all.
    const size_t ahead=before<Neural::kKeySums-1 ? 2 : starts.size();
    ne.unpack(graph,layer,{Role::QueryA,Role::KeyA,Role::Gate});
    arrive(graph,command,{0,n},[&](Rows r) {
      if (!parted) return advance(graph,command,w.attentionHyper,w.inputNorm,r);
      const auto &part=starts.at(first.size());
      advance(graph,command,w.attentionHyper,w.inputNorm,r,layer,part,{Role::QueryA,Role::Gate,Role::KeyA},bool(a.indexer));
      begin(part);
      if (first.size()==ahead+1) prepare();
      if (first.size()>ahead) resume();
    },true);
    if (!parted) begin(starts.front());
    if (starts.size()<=ahead) prepare();
    while (resumed<starts.size()) resume();

    // The gates and the output product go in blocks too, so that the last can start on the first rows while the others' gates are made and the GPU
    // attends them. The processor takes some evaluations of both, which else the GPU would wait for.
    const auto parts=Neural::parts(on.count);
    const auto given=[&](const std::vector<AttentionShares::One> &some,uint32_t block,uint32_t evaluation) {
      return std::ranges::any_of(some,[&](const auto &s) {return s.block==block && s.evaluation==evaluation;});
    };
    const uint32_t gateParts=ne.evaluations(layer,Role::Gate),outputParts=ne.evaluations(layer,Role::Output);
    uint32_t awaited=0;   // the Neural Engine's evaluations of the first block's output product
    for (const auto &s:shares.gates) if (s.evaluation<gateParts)
      ne.runOnUnits(layer,std::vector<Neural::Share>{{Role::Gate,parts.at(s.block),s.evaluation}},
                    {parted && !ne.behindGates(layer) ? first.at(s.block) : first.back()});
    const auto gates=[&] {   // after the queries and keys, which the GPU needs first
      for (uint32_t b=0;b<parts.size();++b) for (uint32_t e=0;e<gateParts;++e)
        if (!given(shares.gates,b,e) && !(shares.early && !b && !e)) ne.run(layer,Role::Gate,parts[b],e,{first.back()});
    };
    const auto outputs=[&](uint32_t block) {   // of attended rows
      const auto &part=parts[block];
      ne.wait(graph,Role::Gate,part.first);
      ne.mixedInputs(graph,layer,part,rowsOf(pass_.query,part.first,heads*HY4_VALUE_DIMS,2));
      const auto there=ne.ready(graph);
      std::vector<Neural::Share> own;
      for (uint32_t e=0;e<outputParts;++e)
        if (given(shares.outputs,block,e)) own.push_back({Role::Output,part,e});
        else ne.run(layer,Role::Output,part,e,{there});
      ne.runOnUnits(layer,own,{there});
      if (!block) awaited=outputParts-own.size();
    };
    if (blocks.size()<=early) gates();
    const auto queries=[&](const Neural::Part &part) {
      ne.wait(graph,Role::QueryB,part.first);
      ne.queries(graph,layer,part,view(command.slot.positions,(on.first+part.first)*4ull),frequencies,turned,
                 expanded ? pairBacks(part.first,heads) : MetalBuffer{});
    };
    if (expanded) {
      queries(asking.front());
      if (sparse && a.indexer && passIndexer(graph,command,*a.indexer,layer,on)) throw std::logic_error("Hy4FlashTarget: selected tokens in expanded keys");
      const auto keys=[&](uint32_t b) {
        ne.wait(graph,Role::KeyB,tokens(b).first);
        ne.keys(graph,layer,tokens(b),ringOf(slots,expanded->base,blocks[b]));
      };
      for (uint32_t b=0;b<=before;++b) keys(b);
      if (blocks.size()>early) {   // the sums of the blocks so far have been read
        if (blocks.size()-early>before+1) throw std::logic_error("Hy4FlashTarget: blocks of keys");
        const auto third=ne.ready(graph);
        for (uint32_t b=early;b<blocks.size();++b) keyProduct(b,third);
        gates();
      }
      for (uint32_t b=before;b<blocks.size();++b) {
        if (b>before) {queries(asking.at(b-before)); keys(b);}
        ringAttention(graph,a,layer,start,expanded->base,on.count,(b-before)*kWindowPrior,false);
        for (uint32_t c=0;c<parts.size();++c) if (shares.after[c]==b-before) outputs(c);
      }
    } else {
      latentAttention(graph,command,a,layer,on,turned,false,[&,next=size_t{0}](uint32_t end) mutable {   // the queries of the rows up to there
        for (;next<asking.size() && asking[next].first<end-on.first;++next) queries(asking[next]);
      },[&,next=uint32_t{0}](uint32_t end) mutable {   // the output product of the rows attended so far
        for (;next<parts.size() && parts[next].first+parts[next].rows<=end-on.first;++next) outputs(next);
      });
    }
    if (on.count<Neural::kIdle) ne.occupy(graph,layer,Role::Output,parts.front(),awaited);
    command.pending={pass_.output,{},&a.postNorm,Branch::From{layer,Role::Output,{},on}};
    return true;
  }

  // The rows' attention from expanded keys and values (window.metal): of their queries in pass_.query, times their gates, in the gates' place.
  void expandedAttention(CommandGraph &graph,const Command &command,const Hy4AttentionWeights &a,uint32_t layer,Rows on,
                         const Expansion &expanded,bool turned) const {
    const bool sparse=layout_.sparse(layer);
    const Sequence &seq=command.chunk.sequences.front();
    if (sparse && a.indexer && passIndexer(graph,command,*a.indexer,layer,on)) throw std::logic_error("Hy4FlashTarget: selected tokens in expanded keys");
    // The tokens before the rows into the rings (those before the prompt read as zero), then the rows 512 at a time.
    const uint32_t heads=layout_.queryHeads(layer), slots=ringSlots(heads), start=static_cast<uint32_t>(seq.committed)+on.first;
    const auto blocks=ringBlocks(start,on.count,expanded.prior,sparse);
    for (size_t b=0,row=0;b<blocks.size();++b) {
      const auto ring=ringOf(slots,expanded.base,blocks[b]);
      ringLatents(graph,seq,command.kv.layers()[layer],expanded.base,blocks[b],turned);
      for (uint32_t t=0;t<blocks[b].rows;t+=kExpandedRows) {
        const uint32_t rows=std::min(blocks[b].rows-t,kExpandedRows);
        pass::prepare(graph,rowsOf(window_.latent,t,HY4_LATENT),rows,{{&*a.kvB.encoded,pass_.second}});
        pass::product(graph,*a.kvB.encoded,pass_.second,window_.expanded,rows);
        graph.add("win_codes",{window_.expanded,ring.keys,ring.values,ring.steps},std::array<uint32_t,4>{heads,slots,ring.slot+t,0},
                  {heads,rows/8,1},{32,1,1});
      }
      if (blocks[b].first-start>=on.count) continue;   // before the rows
      ringAttention(graph,a,layer,start,expanded.base,on.count,row,true);
      row+=kWindowPrior;
    }
  }

  // What the processor's matrix units take of a sparse layer's rows (UnitPicks): the lists from one row on, the attention from another on, whose
  // queries as latents and weighted latents go through the host's memory.
  struct UnitRows { uint32_t choose,attend; MetalBuffer latents,attended; cpu::MatrixUnits::Sparse job; };
  // None unless all rows are a request's that select, beside the Neural Engine's products. The GPU attends `block` rows at a time.
  std::optional<UnitRows> unitRows(const Command &command,const Hy4AttentionWeights &a,uint32_t layer,Rows on,uint32_t block) const {
    const Sequence &seq=command.chunk.sequences.front();
    const uint32_t n=command.chunk.rows, heads=layout_.queryHeads(layer);
    if (!unitPicks_ || !a.indexer || heads!=HY4_PICK_HEADS || command.chunk.sequences.size()>1 || on.first || seq.committed<kDense ||
        (layer==command.firstLayer && !unitsAwake_)) return std::nullopt;
    // Of the memory that lies idle during this attention: the queries take half of theirs, and there are no products with kv_b.
    const uint32_t groups=(static_cast<uint32_t>(seq.committed)+n-1)/HY4_INDEX_GROUP;
    const uint64_t rowBytes=uint64_t{heads}*HY4_LATENT*2, half=pass_.query.sizeBytes()/2, room=cpu::MatrixUnits::sparseRoom(n,groups);
    const auto idle=neural_->idleKeys();
    if (room+rowBytes>idle.sizeBytes()) return std::nullopt;
    const auto share=UnitPicks::share(n,groups,static_cast<uint32_t>(std::min(half,idle.sizeBytes()-room)/rowBytes));
    if (!share) return std::nullopt;
    UnitRows r{share->choose,share->attend,view(pass_.query,half,half),view(idle,room,idle.sizeBytes()-room),{}};
    auto &job=r.job;
    job.position=static_cast<uint32_t>(seq.committed);
    job.rows=n; job.choose=r.choose; job.attend=r.attend;
    job.queries=contents<uint16_t>(pass_.prepared[0]); job.shares=contents<uint16_t>(pass_.prepared[1]);
    job.lists=contents<uint32_t>(pass_.prepared[2]);
    if (!job.queries || !job.shares || !job.lists) throw std::logic_error("the indexer's scratch is not CPU-visible");
    job.latents=contents<_Float16>(r.latents); job.turned=contents<_Float16>(pass_.query)+uint64_t{r.attend}*heads*HY4_QUERY_HEAD;
    job.sinks=contents<float>(a.sinks); job.out=contents<_Float16>(r.attended);
    job.room={contents<std::byte>(idle),room};
    for (uint32_t end=0;end<r.attend;) if ((end=std::min(end+block,r.attend))>r.choose) job.marks.push_back(end);
    if (r.attend<n) job.marks.push_back(n);
    for (uint32_t end=r.attend;end<n;) job.ends.push_back(end=std::min((end/Neural::kBlock+1)*Neural::kBlock,n));
    // The pages as the kernels find them: the packed ones where hy4_kv_unpack puts them.
    const uint32_t pages=ceilDiv(uint64_t{seq.committed}+n,kv::kPageTokens);
    const SplashKvLayer place=command.kv.layers()[layer];
    const auto planes=command.kv.reached(seq.indexTable,pages), extents=command.kv.reached(seq.pageTable,pages);
    const auto *index=contents<SplashKvPage>(seq.indexTable), *entries=contents<SplashKvPage>(seq.pageTable);
    for (uint32_t p=0;p<pages;++p) {
      job.keys.push_back(reinterpret_cast<const uint16_t *>(planes[p]+command.kv.indexOffset(layer))+
                         (index[p]&SPLASH_KV_PAGE_INDEX_MASK)*(kv::kPageTokens/HY4_INDEX_GROUP)*HY4_INDEX_DIM);
      const bool packed=entries[p]&SPLASH_KV_PAGE_PACKED;
      const uint32_t at=packed ? p%place.extent_pages : entries[p]&SPLASH_KV_PAGE_INDEX_MASK;
      const auto *region=packed ? contents<std::byte>(unpacked_)+uint64_t{p-at}*kInt8LayerPageBytes : extents[p]+place.offset;
      const auto tensor=[&](uint32_t t) {
        return region+splash_kv_offset(place.extent_pages,kv::kPageTokens*HY4_KV_SLOT,kv::kPageTokens*4,0,t,at);
      };
      const auto codes=[&](uint32_t t) {return reinterpret_cast<const int8_t *>(tensor(t));};
      const auto steps=[&](uint32_t t) {return reinterpret_cast<const float *>(tensor(t));};
      job.pages.push_back({codes(SPLASH_KV_KEYS),codes(SPLASH_KV_VALUES),steps(SPLASH_KV_KEY_SCALES),steps(SPLASH_KV_VALUE_SCALES)});
    }
    return r;
  }

  // The indexer over all rows of the pass: their keys, and the groups the rows from on.first select. Whether any does; their lists are in
  // pass_.prepared[2], a list for every row of the pass. The units make those of theirs, and no selections are kept.
  bool passIndexer(CommandGraph &graph,const Command &command,const Hy4IndexerWeights &x,uint32_t layer,Rows on,UnitRows *theirs=nullptr) const {
    const uint32_t n=command.chunk.rows;
    const Tile whole{command.tiles.count(),0,n};
    const auto batches=indexBatches(command,whole,on.first);
    const IndexScratch at{pass_.prepared[0],pass_.prepared[1],pass_.wide,pass_.prepared[2]};
    const auto queries=rowsOf(at.queries,on.first,x.query.outputs,bf16Bytes), shares=rowsOf(at.shares,on.first,HY4_INDEX_HEADS,bf16Bytes);
    graph.together([&] {
      plainProduct(graph,x.tokenKey,"half_bf16",x.tokenKey.weights,pass_.x,command.slot.indexKeys,n);
      if (batches.empty()) return;
      plainProduct(graph,x.headWeight,"half_bf16",x.headWeight.weights,branchRows(pass_.x,on.first),shares,on.count);
      halves(graph,"f32",pass_.queryA,pass_.second,uint64_t{on.count}*layout_.queryRank);
      halves(graph,"bf16",x.query.weights,pass_.latent,uint64_t{x.query.inputs}*x.query.outputs);
    });
    graph.together([&] {
      norm(graph,command.slot.indexKeys,command.slot.indexKeys,x.tokenKeyNorm,n,HY4_INDEX_DIM,layout_.normEps,0,0,1,0,"bf16_bf16");
      if (!batches.empty()) plainProduct(graph,x.query,"half_half",pass_.latent,pass_.second,queries,on.count);
    });
    indexCommit(graph,command,whole,layer);
    if (batches.empty()) return false;
    rope(graph,view(command.slot.positions,on.first*4ull),queries,on.count,HY4_INDEX_HEADS,HY4_INDEX_HEADS*HY4_INDEX_DIM,HY4_INDEX_DIM,
         HY4_INDEX_DIM-HY4_ROPE_DIMS,true);
    if (theirs) {
      unitPicks_->choose(graph,std::move(theirs->job));
      indexSelect(graph,command,whole,layer,indexBatches(command,{whole.index,0,theirs->choose}),at);
      return true;
    }
    indexSelect(graph,command,whole,layer,batches,at);
    keepSelections(graph,command,whole,layer,at.selected);
    return true;
  }
  // The same in the latent form (picked.metal), a block of rows at a time, after the indexer's selections where the layer has one: the
  // queries through the keys' part of kv_b, the weights of the tokens each row attends, its weighted latents, and those through the values'
  // part. Where the cached latents are turned, kv_b's panel is. Without `gated` the outputs take the queries' place, not the gates'.
  // `before` and `after`: called as the rows up to one are to be attended, and when they are.
  void latentAttention(CommandGraph &graph,const Command &command,const Hy4AttentionWeights &a,uint32_t layer,Rows on,bool turned,bool gated=true,
                       const std::function<void(uint32_t)> &before={},const std::function<void(uint32_t)> &after={}) const {
    const uint32_t heads=layout_.queryHeads(layer), width=heads*HY4_QUERY_HEAD, parts=heads/HY4_PICK_HEADS;
    const bool sparse=layout_.sparse(layer);
    const auto &sequences=command.chunk.sequences;
    const SplashKvLayer place=command.kv.layers()[layer];
    // A block of as many rows as pass_.wide holds the weights of, 64 tiles of 32 tokens a row and 32 heads: their absorbed queries, the
    // tiles' masses and the weighted latents, one after another. The whole numbers' units in the place of the output product's.
    constexpr uint64_t tileBytes=HY4_PICK_HEADS*32*2, rowBytes=HY4_PICK_TILES*tileBytes;
    const uint32_t most=static_cast<uint32_t>(std::min<uint64_t>(tileRows_,pass_.wide.x.sizeBytes()/(rowBytes*parts)/32*32));
    const uint64_t queryBytes=uint64_t{heads}*HY4_Q_LATENT*2, massBytes=uint64_t{heads}*HY4_PICK_TILES*f32Bytes, latentBytes=uint64_t{heads}*HY4_LATENT*2;
    const auto absorbed=view(s_.outputLatent,0,most*queryBytes), masses=view(s_.outputLatent,most*queryBytes,most*massBytes),
               attended=view(s_.outputLatent,most*(queryBytes+massBytes),most*latentBytes);
    const uint64_t backBytes=uint64_t{heads}*HY4_PICK_SUMS*2, unitBytes=massBytes/2;
    const auto backs=view(pass_.wide.factors,0,most*backBytes), units=view(pass_.wide.factors,most*backBytes,most*unitBytes);
    const Sequence *unpacked=nullptr;
    const auto tableOf=[&](const Sequence &seq) -> const MetalBuffer & {   // of its pages, the packed ones unpacked
      if (!turned || seq.committed<=layout_.slidingWindow) return seq.pageTable;
      if (std::exchange(unpacked,&seq)!=&seq) {
        const uint32_t pages=ceilDiv(uint64_t{seq.committed}+seq.rows,kv::kPageTokens);
        graph.add("hy4_kv_unpack",{seq.pageTable,unpackedTable_,unpacked_},
                  Hy4UnpackParams{unpacked_.gpuAddress(),place.extent_pages,place.offset,pages,unpackPages_/place.extent_pages*place.extent_pages},
                  {pages,1,1},{32,1,1});
      }
      return unpackedTable_;
    };
    auto theirs=gated || !sparse ? std::nullopt : unitRows(command,a,layer,on,most);
    const bool selects=sparse && a.indexer && passIndexer(graph,command,*a.indexer,layer,on,theirs ? &*theirs : nullptr);
    const auto &panel=*a.kvB.encoded;   // after the indexer, while the units choose
    graph.add("trunk/t_kvb_panel",{panel.tiles,panel.suh,panel.svh,kvPanel_},
              std::array<uint32_t,1>{a.kvB.outputs},{a.kvB.outputs/128,HY4_LATENT/16,1},{256,1,1});
    graph.specialize(panel.matrix->constants());
    if (turned)
      graph.add("hy4_kv_basis_half",{kvPanel_,kvPanel_},Hy4BasisParams{1,HY4_LATENT,0,0,0,0,0,0},{1,heads*HY4_KV_B_ROWS,1},{64,1,1});
    const uint32_t n=command.chunk.rows, own=theirs ? theirs->attend : n;
    const auto expand=[&](const MetalBuffer &latents,uint32_t start,uint32_t end) {
      graph.add("pick_expand",{latents,kvPanel_,rowsOf(gated ? pass_.gate : pass_.query,start-on.first,width,2)},
                std::array<uint32_t,4>{end-start,heads,!gated,0},{HY4_VALUE_DIMS/128,ceilDiv(end-start,32),heads},{128,1,1});
      if (after) after(end);
    };
    if (own<n) {   // the units' rows first: behind few tokens they have their lists before the GPU has attended a block
      before(n);
      tableOf(sequences.front());
      graph.add("pick_absorb_plain",{rowsOf(pass_.query,own,width,2),kvPanel_,theirs->latents,backs},std::array<uint32_t,2>{n-own,heads},
                {HY4_LATENT/64,ceilDiv(n-own,32),heads/2},{128,1,1});
      unitPicks_->attend(graph);
    }
    for (uint32_t start=on.first,end;start<own;start=end) {
      end=std::min(start+most,own);
      const uint32_t rows=end-start;
      const std::array<uint32_t,2> size{rows,heads};
      if (before) before(end);
      graph.add("pick_absorb",{rowsOf(pass_.query,start-on.first,width,2),kvPanel_,absorbed,backs},size,
                {HY4_LATENT/64,ceilDiv(rows,32),heads/2},{128,1,1});
      if (theirs && end>theirs->choose) unitPicks_->awaitLists(graph,end);
      for (const Sequence &seq:sequences) {
        const uint32_t lo=std::max(seq.rowBegin,start), hi=std::min(seq.rowBegin+seq.rows,end);
        if (lo>=hi) continue;
        const auto &table=tableOf(seq);
        const uint32_t count=hi-lo, first=static_cast<uint32_t>(seq.committed)+lo-seq.rowBegin, last=first+count-1;
        const uint32_t tokens=selects && last/HY4_INDEX_GROUP>HY4_INDEX_TOP ? kDense
                             : sparse ? last+1 : std::min(last+1,layout_.slidingWindow+HY4_INDEX_GROUP-1);
        const Hy4PickParams p{first,count,heads,selects ? HY4_INDEX_TOP : 0u,sparse ? 0u : layout_.slidingWindow,
                              place.extent_pages,place.offset,1.0F/std::sqrt(static_cast<float>(HY4_QUERY_HEAD))};
        const auto selected=rowsOf(pass_.prepared[2],lo,HY4_INDEX_LIST);
        // The request's own table is bound too, for the memory its other pages lie in.
        graph.add("pick_weights",{view(absorbed,(lo-start)*queryBytes),view(backs,(lo-start)*backBytes),table,selected,pass_.wide,masses,units,
                                  seq.pageTable},{ceilDiv(tokens,128),count,parts},{128,1,1});
        graph.parameterAt(7,p);
        graph.add("pick_values",{pass_.wide,masses,units,table,selected,a.sinks,view(attended,(lo-start)*latentBytes),seq.pageTable},
                  {1,count,parts},{512,1,1});
        graph.parameterAt(7,p);
      }
      expand(attended,start,end);
    }
    for (uint32_t start=own,end;start<n;start=end) {
      end=std::min((start/Neural::kBlock+1)*Neural::kBlock,n);
      unitPicks_->awaitLatents(graph,end);
      expand(rowsOf(theirs->attended,start-own,heads*HY4_LATENT,2),start,end);
    }
    if (theirs) keepSelections(graph,command,{command.tiles.count(),0,n},layer,pass_.prepared[2]);
  }

  // promptFeed of a layer without experts, on the Neural Engine, which would stand idle. Of three or four blocks of rows the GPU takes the last.
  bool neuralDense(CommandGraph &graph,Command &command,uint32_t layer,Rows on) {
    if (!neural(command,layer)) return false;
    using Role=Neural::Role;
    const auto &w=weights_.layers[layer];
    const auto &f=w.ffn;
    const uint32_t wide=f.gate.outputs;
    auto &ne=*neural_;
    neuralUsed_=true;
    const auto parts=Neural::parts(on.count);
    const uint32_t blocks=parts.size()>2 ? parts.size()-1 : parts.size();   // the Neural Engine's
    ne.unpack(graph,layer,{Role::DenseGate,Role::DenseUp});
    arrive(graph,command,on,[&](Rows r) {
      const Neural::Part part{r.first-on.first,r.count,on.count};
      if (part.first/Neural::kBlock>=blocks) return advance(graph,command,w.ffnHyper,w.postAttentionNorm,r);
      advance(graph,command,w.ffnHyper,w.postAttentionNorm,r,layer,part,{Role::DenseGate,Role::DenseUp},false);
      const auto there=ne.ready(graph);
      for (const Role role:{Role::DenseGate,Role::DenseUp}) ne.run(layer,role,part,{there});
    },true);
    ne.unpack(graph,layer,{Role::DenseDown});
    const auto down=[&](uint32_t block) {
      const auto &part=parts[block];
      ne.wait(graph,Role::DenseGate,part.first); ne.wait(graph,Role::DenseUp,part.first);
      ne.denseInputs(graph,layer,part,kvPanel_);
      ne.run(layer,Role::DenseDown,part,{ne.ready(graph)});
    };
    if (blocks==parts.size()) for (uint32_t b=0;b<blocks;++b) down(b);
    else {
      // Its gate and up lie behind the sums of the others' down product, in the places of the partial sums that follow.
      const auto &own=parts.back();
      const auto &gate=*f.gate.encoded,&up=*f.up.encoded,&last=*f.down.encoded;
      const uint64_t bytes=uint64_t{Neural::kBlock}*wide*2, end=pass_.query.sizeBytes();
      const auto gates=view(pass_.query,end-2*bytes,bytes), ups=view(pass_.query,end-bytes,bytes);
      pass::prepare(graph,branchRows(pass_.x,on.first+own.first),own.rows,{{&gate,pass_.prepared[0]},{&up,pass_.prepared[1]}},true);
      graph.together([&] {
        pass::product(graph,gate,pass_.prepared[0],gates,own.rows);
        pass::product(graph,up,pass_.prepared[1],ups,own.rows);
      });
      for (uint32_t b=0;b+1<blocks;++b) down(b);
      pass::prepareGated(graph,last,gates,ups,pass_.wide,own.rows);
      const auto sums=view(pass_.query,end-pass::partialBytes(last,own.rows),pass::partialBytes(last,own.rows));
      pass::splitProduct(graph,last,pass_.wide,sums,own.rows);
      down(blocks-1);
      pass::sumSplits(graph,last,sums,branchRows(pass_.output,on.first+own.first),own.rows,true);
    }
    command.pending={pass_.output,{},&f.postNorm,Branch::From{layer,Role::DenseDown,{},{on.first,parts[blocks-1].first+parts[blocks-1].rows}}};
    return true;
  }
  void promptFeed(CommandGraph &graph,Command &command,uint32_t layer,Rows on) {
    const auto &w=weights_.layers[layer];
    const auto &f=w.ffn;
    const auto &gate=*f.gate.encoded,&up=*f.up.encoded,&down=*f.down.encoded;
    const uint32_t k=layout_.expertIntermediateSize, picks=layout_.expertsPerToken;
    const auto x=branchRows(pass_.x,on.first), output=branchRows(pass_.output,on.first);
    // The shared expert and the projections around the routed ones go to the Neural Engine where the pass does, and run beside the router and the
    // routed experts.
    using Role=Neural::Role;
    Neural *ne=!f.dense && neural(command,layer) ? neural_.get() : nullptr;
    // The router's scores, in parts of its inputs, then their sums and the experts they choose. The parts lie at the end of the queries' memory, behind
    // the sums of the attention's outputs that the Neural Engine and the processor still write.
    const uint64_t parts=std::min<uint64_t>(pass_.partial.sizeBytes(),uint64_t{pass::padded(kChunkRows)}*layout_.experts*4*4);
    const auto scores=view(pass_.partial,pass_.partial.sizeBytes()-parts,parts);
    const auto route=[&](Rows r) {
      const auto &m=*f.router.encoded->matrix;
      const auto t=products_.weightPolicy().router(pass::padded(r.count),m.in,m.out);
      const std::array<uint32_t,4> scored{m.in,m.out,pass::padded(r.count),t.splits};
      if (!t.splits || uint64_t{scored[1]}*scored[2]*t.splits*4>parts) throw std::logic_error("Hy4 router tile");
      graph.add(t.function+"_half",{branchRows(pass_.x,r.first),f.router.encoded->tiles,f.router.encoded->svh,scores},scored,
                {scored[1]/t.columns,ceilDiv(scored[2],t.rows),scored[3]},{t.threads,1,1});
      return scored;
    };
    const auto choose=[&](Rows r,const std::array<uint32_t,4> &scored) {
      graph.add("trunk/r10sum",{scores,pass_.router},scored,{ceilDiv(uint64_t{scored[1]}*scored[2]/4,128),1,1},{128,1,1});
      graph.add("hy4_route",{pass_.router,f.routerBias,rowsOf(s_.chosen,r.first,picks,4),rowsOf(s_.routeWeights,r.first,picks,4)},
                Hy4RouteParams{r.count,layout_.experts,picks,layout_.expertRoutedScale},{r.count,1,1},{layout_.experts,1,1});
    };
    if (f.dense && neuralDense(graph,command,layer,on)) return;
    if (ne) ne->unpack(graph,layer,{Role::RoutedDown,Role::SharedGate,Role::SharedUp,Role::SharedDown,Role::RoutedUp});
    // The routed experts' inputs go a block at a time, right after the attention's outputs: so the experts begin as soon as they are chosen.
    const bool parted=ne && command.pending.from && command.pending.from->rows.first==on.first;
    const auto feeds=ne ? Neural::parts(on.count) : std::vector<Neural::Part>{};
    arrive(graph,command,on,[&](Rows r) {
      if (!ne) return advance(graph,command,w.ffnHyper,w.postAttentionNorm,r);
      const Neural::Part part{r.first-on.first,r.count,on.count};
      advance(graph,command,w.ffnHyper,w.postAttentionNorm,r,layer,part,{Role::RoutedDown,Role::SharedGate,Role::SharedUp},true);   // the router's rows
      if (parted) ne->run(layer,Role::RoutedDown,part,{ne->ready(graph)});
      choose(r,route(r));
    });
    if (f.dense) {
      pass::prepare(graph,x,on.count,{{&gate,pass_.prepared[0]},{&up,pass_.prepared[1]}},true);
      graph.together([&] {
        pass::product(graph,gate,pass_.prepared[0],pass_.query,on.count);
        pass::product(graph,up,pass_.prepared[1],pass_.gate,on.count);
      });
      pass::prepareGated(graph,down,pass_.query,pass_.gate,pass_.wide,on.count);
      pass::splitProduct(graph,down,pass_.wide,pass_.partial,on.count);
      pass::sumSplits(graph,down,pass_.partial,output,on.count,true);
      command.pending={pass_.output,{},&f.postNorm};
      return;
    }
    const auto &routedDown=*f.routedDown.encoded,&routedUp=*f.routedUp.encoded;
    const auto after=command.after(layer);
    const bool neuralNext=ne && neural(command,after.layer);
    // The experts that most rows picked go to the Neural Engine too. The shared expert's products then run among theirs, a block at a time, where the
    // groups of steps leave room for them; they are due by the layer's end only.
    const auto points=ne && neuralExperts_ && neuralExperts_->takes(on.count) ? neuralExperts_->points(on.count) : Products::Points{};
    if (ne) {
      if (!parted) ne->run(layer,Role::RoutedDown,on.count,{ne->ready(graph)});
      const auto ready=points ? std::optional<Neural::Point>{} : ne->ready(graph);
      uint32_t made=0;
      for (const auto &part:feeds) for (const Role r:{Role::SharedGate,Role::SharedUp}) {
        const uint32_t i=made++;
        ne->run(layer,r,part,{ready ? *ready : i<NeuralExperts::kSharedFirst ? ne->end(Role::RoutedDown,feeds.back().first)
                                             : points->groups.at(NeuralExperts::kShared+i-NeuralExperts::kSharedFirst)});
      }
    } else {
      std::array<uint32_t,4> scored{};
      graph.together([&] {
        pass::prepare(graph,x,on.count,{{&routedDown,pass_.prepared[0]},{&gate,pass_.prepared[1]},{&up,pass_.prepared[2]}},true);
        scored=route(on);
      });
      choose(on,scored);
    }

    // The next layer's routes, forecast from this layer's streams for as many rows as its buffers hold. More rows route nearly every
    // expert, which the store reads ahead without a forecast. A command that has every expert needs none of it.
    const bool resident=command.chunk.resident;
    const bool ahead=!resident && layer+1<layout_.layers && !command.turns();
    const Rows next=ahead ? leaving(command,layer+1) : Rows{};
    const bool speculate=ahead && next.count<=tileRows_;
    const auto wait=speculate && forecast_ ? ++serial_ : 0;
    const auto forecast=[&] {
      const auto &future=weights_.layers[layer+1];
      useStreams(command,next.first);
      mixNorm(graph,future.ffnHyper,2*HY4_STREAMS,Tile{0,0,next.count},future.postAttentionNorm,s_.guessNormed,true);
      linear(graph,future.ffn.router,s_.guessNormed,s_.guessScores,next.count,act,"f32");
      graph.add("hy4_route",{s_.guessScores,future.ffn.routerBias,s_.guessIds,s_.guessWeights},
                Hy4RouteParams{next.count,layout_.experts,picks,layout_.expertRoutedScale},{next.count,1,1},{layout_.experts,1,1});
    };
    if (speculate && !wait) forecast();
    std::function<void()> then;
    if (command.turns()) then=turnReads();
    if (ahead) then=[this,layer,speculate,wait,count=uint64_t{next.count}*picks] {
      if (!naming_.load()) return;
      struct Done {std::atomic<bool> &busy; ~Done() {busy.store(false);}} done{naming_};
      if (!speculate) store_.readAhead(layer+1);
      else if (forecasted(wait)) store_.readAhead(layer+1,{contents<uint32_t>(s_.guessIds),count},{contents<float>(s_.guessWeights),count});
    };
    const auto historyNext=awaiting(command,after);
    const auto gates=view(pass_.query,0,pass_.query.sizeBytes()-pass_.partial.sizeBytes());   // the shared expert's, beside partial sums
    // The load in two halves (Splash's order): the experts that are resident compute while the others are read, those after them.
    const auto selected=[this,on,picks] {
      return std::span<uint32_t>{contents<uint32_t>(s_.chosen)+uint64_t{on.first}*picks,uint64_t{on.count}*picks};
    };
    if (points) ne->forget();
    if (ne) neuralUsed_=true;
    const auto units=units_ && units_->takes(on.count) ? Products::UnitPoints(units_->points()) : std::nullopt;
    auto load=[this,layer,on,reads=bool(then),begin=beginning(command,layer),selected,points,units,resident] {
      try {
        if (begin) begin();
        store_.routeBegin(layer,selected());
        if (resident) {   // no second half
          if (store_.missed()) throw std::logic_error("an expert left during a command that has them all");
          store_.routeEnd(layer);
        }
        products_.planPass(store_,layer,selected(),on.first,false,points,units,s_.latentRows);
      } catch (...) {   // nothing may wait for products that never come
        if (points) neuralExperts_->retire("a plan failed");
        if (units) units->done.event.signal(units->done.value);
        throw;
      }
      naming_.store(reads);
    };
    auto rest=[this,layer,on,historyNext,selected] {
      store_.routeEnd(layer);
      products_.planPass(store_,layer,selected(),on.first,true);
      if (historyNext) historyNext();
    };
    std::function<void(const metal::HostStepTiming &)> timed;
    if (store_.ledger) timed=[this,layer](const auto &t){store_.annotate(layer,t);};
    auto writes=store_.writes();
    writes.push_back(store_.loadAddresses());
    for (const bool late:{false,true}) for (auto &table:products_.passTables(late)) writes.push_back(table);
    graph.host(load,timed,on.count<=tileRows_ ? metal::HostStepGpu::Awake : metal::HostStepGpu::Idle,then,[&] {
      if (wait) {
        forecast();
        graph.besideSignal(forecast_,wait);
      }
      if (ne) {
        if (neuralNext) ne->unpack(graph,after.layer,{Role::Output});
        if (neuralNext && !points) ne->unpack(graph,after.layer,{Role::Gate});   // else its place is lent
        return;
      }
      graph.together([&] {
        pass::product(graph,gate,pass_.prepared[1],gates,on.count);
        pass::product(graph,up,pass_.prepared[2],pass_.gate,on.count);
        pass::splitProduct(graph,routedDown,pass_.prepared[0],pass_.partial,on.count);
      });
      graph.together([&] {
        pass::sumSplits(graph,routedDown,pass_.partial,rowsOf(s_.latentRows,on.first,k,4),on.count);
        pass::prepareGated(graph,down,gates,pass_.gate,pass_.second,on.count);
      });
      pass::splitProduct(graph,down,pass_.second,pass_.partial,on.count);
      pass::sumSplits(graph,down,pass_.partial,branchRows(s_.sharedOut,on.first),on.count,true);
    },std::move(writes));
    Products::Amid amid{};
    if (ne) {
      const uint32_t group=points ? NeuralExperts::gatedGroup(on.count) : 0;
      for (const auto &part:feeds) ne->wait(graph,Role::RoutedDown,part.first);
      ne->rows(graph,layer,Role::RoutedDown,rowsOf(s_.latentRows,on.first,k,4),on.count);
      amid={group,[&] {for (const auto &part:feeds) {ne->wait(graph,Role::SharedGate,part.first); ne->wait(graph,Role::SharedUp,part.first);}},
            [&] {ne->gatedInputs(graph,layer,on.count);},[&,group] {
              const auto ready=points ? std::optional<Neural::Point>{} : ne->ready(graph);
              for (uint32_t b=0;b<feeds.size();++b) ne->run(layer,Role::SharedDown,feeds[b],{ready ? *ready : points->groups.at(group+b)});
            }};
    }
    if (units) graph.signal(units->ready.event,units->ready.value);
    products_.passProducts(graph,store_,layer,s_.latentRows,on.first,on.count,false,amid,points);
    if (!resident) {
      graph.host(rest,timed,metal::HostStepGpu::Early);
      products_.passProducts(graph,store_,layer,s_.latentRows,on.first,on.count,true);
    } else if (historyNext) graph.host(historyNext,timed,metal::HostStepGpu::Early);
    if (units) graph.wait(units->done.event,units->done.value);
    if (ne) {   // the sums a block at a time, so that the next layer begins with the first rows
      for (const auto &part:feeds) {
        products_.passSums(graph,layer,s_.routeWeights,passSums_,on.first+part.first,part.rows);
        ne->inputs(graph,layer,rowsOf(passSums_,on.first+part.first,k,4),part,{Role::RoutedUp});
        ne->run(layer,Role::RoutedUp,part,{ne->ready(graph)});
      }
      if (neuralNext) ne->unpack(graph,after.layer,{Role::QueryA,Role::KeyA,Role::Gate});   // while the GPU would wait
      command.pending={pass_.output,s_.sharedOut,&f.postNorm,Branch::From{layer,Role::RoutedUp,Role::SharedDown,on}};
      return;
    }
    products_.passSums(graph,layer,s_.routeWeights,passSums_,on.first,on.count);
    pass::prepare(graph,rowsOf(passSums_,on.first,k,4),on.count,{{&routedUp,pass_.prepared[0]}});
    pass::splitProduct(graph,routedUp,pass_.prepared[0],pass_.partial,on.count);
    pass::sumSplits(graph,routedUp,pass_.partial,output,on.count,true);
    command.pending={pass_.output,s_.sharedOut,&f.postNorm};
  }
  // Whether the forecast's rows are there to read.
  bool forecasted(uint64_t wait) const {
    if (!wait || forecast_.value()>=wait) return true;
    const auto limit=AwakeClock::now()+std::chrono::seconds(2);
    while (forecast_.value()<wait) {
      if (AwakeClock::now()>=limit) return false;
      std::this_thread::yield();
    }
    return true;
  }

  // The embeddings of rows that byToken has sorted into `ids`, `tokens` different ones, each row in `streams` streams of dst (halves or floats).
  void embed(CommandGraph &graph,const MetalBuffer &ids,uint32_t tokens,const MetalBuffer &dst,uint32_t rows,uint32_t streams,
             bool halves=false) const {
    const auto &w=*weights_.embedding.encoded;
    const auto &a=*w.matrix;
    graph.add(halves ? "trunk/t_embed_half" : "trunk/t_embed",{w.tiles,w.suh,w.svh,ids,view(ids,rows*8ull,rows*4ull),dst},
              std::array<uint32_t,4>{a.in,a.out,streams,0},{ceilDiv(a.in,8*a.blockIn),tokens,1},{8*32,1,1});
    graph.specialize(a.constants());
  }

  // A gated feed-forward block of whole matrices: the rows of `input` into s_.x. Gate and up fill a plane each.
  void feedForward(CommandGraph &graph, const Hy4FfnWeights &f, const MetalBuffer &input, uint32_t rows) const {
    const uint32_t width = f.gate.outputs;
    linear(graph, f.gate, input, s_.denseGateUp, rows, act, act);
    linear(graph, f.up, input, rowsOf(s_.denseGateUp, rows, width), rows, act, act);
    graph.add("hy4_swiglu", {s_.denseGateUp, s_.denseActivation}, Hy4SwigluParams{rows, width, width, rows * width},
              {ceilDiv(width, kThreads), rows, 1});
    linear(graph, f.down, s_.denseActivation, s_.x, rows, act, act);
  }

  // One drafter pass (DFly2) for up to kLanes requests, longest block first: each lane's anchor and its mask tokens behind
  // the committed tokens. The layers read the selected target layers' keys; their own lie in the uncommitted tail of
  // those pages, which the verifier overwrites. Proposal j of lane k and the logit of its chance to be taken go to
  // proposals[k][j].
  // The layers run every row once. A proposal then needs its row's hidden state corrected by the proposal before it, so
  // proposals are made step by step, the lanes together. The correction moves the winner little: one look at all rows
  // before it (draft_sketch) finds each row's best panels of the vocabulary, and a step scores the corrected row against
  // those alone (draft_gather).
  void draft(CommandGraph &graph, const kv::PageStorage &kv, std::span<const DraftLane> lanes, const MetalBuffer &proposals) {
    const auto &d = weights_.draft;
    const uint32_t h = layout_.hiddenSize, count = uint32_t(lanes.size()), most = d.block - 1;
    const float eps = layout_.normEps;
    if (!count || count > kLanes || proposals.sizeBytes() < uint64_t{count} * most * 8)
      throw std::invalid_argument("DFly2 lanes");
    std::vector<Sequence> sequences;
    uint32_t total = 0;
    for (const DraftLane &lane : lanes) {
      Sequence q = lane.window;
      if (q.rows < 2 || q.rows > d.block || (total && q.rows > sequences.back().rows)) throw std::invalid_argument("DFly2 rows");
      q.rowBegin = total;
      total += q.rows;
      sequences.push_back(q);
    }
    const uint32_t made = total - count;
    auto *info = contents<Hy4RowInfo>(draft_.rows);
    auto *positions = contents<uint32_t>(draft_.positions);
    auto *laneRows = contents<SplashLaneRows>(draft_.lanes);
    std::array<uint32_t, kLanes + 1> ids{};
    for (uint32_t k = 0; k < kLanes; ++k)
      laneRows[k] = k < count ? SplashLaneRows{sequences[k].rowBegin, sequences[k].rows} : SplashLaneRows{0, 0};
    for (uint32_t k = 0; k < count; ++k) {
      const Sequence &q = sequences[k];
      // Row j of a block sees the committed keys and the block's rows up to itself.
      for (uint32_t j = 0; j < q.rows; ++j) {
        info[q.rowBegin + j] = {q.committed + j, q.committed + j, q.committed, q.committed, (2u << j) - 1, k, 0, 0};
        positions[q.rowBegin + j] = q.committed + j;
      }
      ids[k] = lanes[k].anchor;
      std::memcpy(contents<uint8_t>(draftPrevious_) + uint64_t{k} * h * activationBytes(), lanes[k].previous.contents(),
                  h * activationBytes());
    }
    ids[count] = d.mask;
    // The rows that make proposals, step by step: the lanes still drafting at a step are the first ones.
    auto *rows = contents<uint32_t>(draftRows_);
    auto *draws = contents<Hy4Draw>(draftDraws_);
    std::array<uint32_t, SPLASH_TARGET_VERIFY_ROWS> live{};
    for (uint32_t j = 0, at = 0; j < most; ++j)
      for (uint32_t k = 0; k < count; ++k)
        if (const Sequence &q = sequences[k]; q.rows > j + 1) {
          draws[at] = lanes[k].draw;
          draws[at].at = q.committed + 1 + j;
          rows[at++] = q.rowBegin + 1 + j;
          ++live[j];
        }

    embed(graph, draft_.embedRows, byToken(draft_.embedRows, std::span(ids).first(count + 1)), s_.guessNormed, count + 1, 1);
    norm(graph, s_.guessNormed, s_.guessX, d.eNorm, count, h, eps, 0, 2 * h);
    norm(graph, draftPrevious_, rowsOf(s_.guessX, 1, h), d.hNorm, count, h, eps, 0, 2 * h);
    linear(graph, d.fusion, s_.guessX, s_.x, count, act, act);
    const MetalBuffer &x = draft_.streams;
    graph.add("draft_spread", {s_.guessNormed, s_.x, d.gate, draft_.rows, x}, std::array<uint32_t, 2>{h / 4, count},
              {ceilDiv(h / 4, kThreads), total, 1});
    const Chunk chunk{sequences, total, true};
    const Command command{chunk, draft_, kv, {total, tileRows_, stripRows_}};
    const auto add = [&](const MetalBuffer &a, const MetalBuffer &b) {
      graph.add("hy4_add", {a, b, x}, Hy4AddParams{total, h, 0, 0}, {ceilDiv(h / 4, kThreads), total, 1});
    };
    for (const auto &layer : d.layers) {
      norm(graph, x, s_.normed, layer.inputNorm, total, h, eps);
      addAttention(graph, command, {0, 0, total}, layer.attention, layer.target, true);
      norm(graph, s_.x, s_.branch, layer.attention.postNorm, total, h, eps);
      add(x, s_.branch);
      norm(graph, x, s_.normed, layer.postNorm, total, h, eps);
      feedForward(graph, layer.mlp, s_.normed, total);
      add(x, s_.x);
    }
    graph.add("draft_norms", {x, draftRows_, d.finalNorm, d.hiddenNorm, s_.headNormed, s_.guessX}, eps, {made, 1, 1},
              {h / 4, 1, 1});

    const auto &e = *weights_.embedding.encoded;
    const auto &table = *e.matrix;
    const auto &head = *weights_.lmHead.encoded;
    const auto &a = *head.matrix;
    const uint32_t panels = a.out / 128, keep = draftFullHead_ ? panels : std::min(kDraftPanels, panels);
    const MetalBuffer &staged = s_.normed, &peaks = s_.branch, &lists = draftFullHead_ ? draftFull_[0] : s_.queryNormed,
                      &winners = draftFullHead_ ? draftFull_[1] : s_.queryA, &scores = draftFullHead_ ? draftFull_[2] : s_.query;
    graph.add("trunk/t_stage", {s_.headNormed, head.suh, staged}, {h / 128, made, 1}, {32, 1, 1});
    graph.parameterAt(2, std::array<uint32_t, 8>{h, a.out, 0, 0, 0, 0, 0, made});
    graph.specialize(a.constants());
    const uint32_t tiles = ceilDiv(made, 8), tile = ceilDiv(made, tiles);
    graph.add("trunk/draft_sketch_" + std::to_string(tile), {staged, head.tiles, head.svh, peaks, draftDraws_},
              std::array<uint32_t, 4>{h, a.out, made, 0}, {panels, tiles, 1}, {256, 1, 1});
    graph.specialize(a.constants());
    graph.add("trunk/draft_pick", {peaks, lists}, std::array<uint32_t, 2>{panels, keep}, {made, 1, 1}, {1024, 1, 1});
    for (uint32_t j = 0, at = 0; j < most && live[j]; at += live[j++]) {
      norm(graph, s_.guessNormed, rowsOf(s_.guessX, 2 * at + 1, h), d.embedNorm, live[j], h, eps, 0, 2 * h);
      feedForward(graph, d.correction, rowsOf(s_.guessX, 2 * at, h), live[j]);
      graph.add("draft_correct", {rowsOf(s_.headNormed, at, h), s_.x, d.confidence.weights, d.confidence.bias, proposals},
                std::array<uint32_t, 2>{j, most}, {live[j], 1, 1}, {h / 4, 1, 1});
      graph.add("trunk/draft_gather",
                {s_.x, head.tiles, head.suh, head.svh, scores, rowsOf(lists, at, keep, 4), winners,
                 view(draftDraws_, at * sizeof(Hy4Draw))},
                std::array<uint32_t, 8>{h, a.out, h, 1, h, 4, keep, 1}, {keep, live[j], 1}, {256, 1, 1});
      graph.specialize(a.constants());
      const bool more = j + 1 < most && live[j + 1];
      graph.add("draft_feedback", {winners, proposals, e.tiles, e.suh, e.svh, s_.guessNormed},
                std::array<uint32_t, 8>{table.in, table.out, table.n, table.mult, table.mask, keep, j, most},
                {more ? table.in / table.blockIn : 1, live[j], 1}, {table.blockIn, 1, 1});
    }
  }

  // Layers [first, last) of the blocks, one after the other, part by part (Target::parts): the inputs, the embedding and the
  // first layers, then kPartLayers layers a part, the head with the last. A prompt command may run in passes (Splash's
  // Runtime::prefillAsync): the first pass embeds its rows, the last collapses them into hidden and logits, and the
  // rows' streams and inputs stay in prefill memory between passes.
  static constexpr uint32_t kPartLayers=2;
  std::function<bool(CommandGraph &)> parts(std::span<const Chunk> blocks,const kv::PageStorage &kv,
               const MetalBuffer &hidden,const MetalBuffer &logits,bool all,
               uint32_t first=0,uint32_t last=UINT32_MAX) {
    const uint32_t stop=std::min(last,layout_.layers), n=blocks.size();
    if (!n || (n>1 && (all || stop-first>kGroupLayers))) throw std::invalid_argument("Hy4 command blocks");
    std::vector<Command> commands;
    for (const Chunk &chunk:blocks) {
      if (first>=stop || (chunk.decode && (first || stop!=layout_.layers)))
        throw std::invalid_argument("Hy4 pass layers");
      const uint32_t block=commands.size();
      if (n>1 && (n>prefill_.size() || chunk.decode || !chunk.turns || chunk.sequences.size()!=1 ||
                  (block && chunk.sequences[0].committed!=blocks[block-1].sequences[0].committed+blocks[block-1].rows)))
        throw std::invalid_argument("Hy4 command blocks");
      Slot &slot=chunk.decode ? slot_ : prefill_[block];
      if (!chunk.rows || chunk.rows>slot.capacity || chunk.sequences.empty() ||
          chunk.sequences.size()>kLanes) throw std::invalid_argument("Hy4 chunk dimensions");
      uint32_t end=0;
      for (auto &seq:chunk.sequences) {
        if (seq.rowBegin!=end || !seq.rows || seq.rows>chunk.rows-end ||
            seq.committed>layout_.nativeContextTokens || seq.rows>layout_.nativeContextTokens-seq.committed)
          throw std::invalid_argument("Hy4 chunk interval");
        end+=seq.rows;
      }
      const uint32_t count=all?chunk.rows:chunk.sequences.size();
      if (end!=chunk.rows || hidden.sizeBytes()<uint64_t(activationBytes())*layout_.hiddenSize*count ||
          logits.sizeBytes()<4ull*layout_.vocabularySize*count)
        throw std::invalid_argument("Hy4 chunk storage");
      commands.push_back({chunk,slot,kv,{chunk.rows,tileRows_,stripRows_},first,stop,all,block,n});
    }
    return [this,commands=std::move(commands),&hidden,&logits,all,first,stop,block=size_t{0},next=first](CommandGraph &graph) mutable {
      if (block==commands.size()) return false;
      Command &command=commands[block];
      if (next==first) {
        if (!block && !first) prepareHistory(commands);
        if (!block && commands.size()>1) groupHistory(commands);
        if (!first) {
          const uint32_t tokens=prepareRows(command);
          embed(graph,command.slot.embedRows,tokens,command.slot.streams,command.chunk.rows,HY4_STREAMS,onePass(command));
        } else if (!block && weights_.layers[first].tokenHistory) awaitHistory(first,command.slot);
      }
      for (const uint32_t end=std::min(next+kPartLayers,stop);next<end;++next)
        if (onePass(command)) promptLayer(graph,command,next);
        else layerPass(graph,command,next);
      if (next<stop) return true;
      finishPending(graph,command,leaving(command,stop-1));
      if (++block<commands.size()) next=first;
      else if (stop==layout_.layers) head(graph,command,hidden,logits,all);
      return true;
    };
  }
  // The rows' streams collapsed into hidden, and their logits: every row's, or each sequence's last.
  void head(CommandGraph &graph,const Command &command,const MetalBuffer &hidden,const MetalBuffer &logits,bool all) {
    const auto h=layout_.hiddenSize,v=layout_.vocabularySize;
    auto collapse=[&](uint32_t first,uint32_t rows,uint32_t output) {
      Tile tile{0,first,rows};
      useStreams(command,first);
      auto normed=rowsOf(hidden,output,h);
      mixNorm(graph,weights_.head,HY4_STREAMS,tile,weights_.finalNorm,normed);
      linear(graph,weights_.lmHead,normed,rowsOf(logits,output,v,4),rows,act,"f32");
    };
    if (all) {
      for (uint32_t i=0;i<command.tiles.count();++i) {
        auto tile=command.tiles[i];
        collapse(tile.first,tile.rows,tile.first);
      }
    } else {
      uint32_t j=0;
      for (auto &seq:command.chunk.sequences) collapse(seq.rowBegin+seq.rows-1,1,j++);
    }
  }
  // The parts in one graph.
  void forward(CommandGraph &graph,const Chunk &chunk,const kv::PageStorage &kv,
               const MetalBuffer &hidden,const MetalBuffer &logits,bool all,
               uint32_t first=0,uint32_t last=UINT32_MAX) {
    for (auto next=parts({&chunk,1},kv,hidden,logits,all,first,last);next(graph);) {}
  }

  // -----------------------------------------------------------------------------------------
  // Start-up kernel selection on the running device. For every decision of a decode pass
  // (a trunk projection shape, the router, the expert product per layer group, kv_b) and every row count
  // 1..maxRows, the structural alternatives (the kernels the code instantiates) are encoded exactly as a pass
  // encodes them, on the loaded model's own weights (a few layers' instances of the unit) with synthetic inputs of
  // the right shape, and timed on the GPU: one untimed run (pipeline creation), then `reps` rounds over the
  // alternatives in turn; a candidate's time is its minimum. The fastest is kept unless the rule's own choice
  // (the seed) is within the larger of the two candidates' spreads, so measurement noise cannot move a choice.
  // Alternatives that give the same dispatches (names, constants and grids) are timed once.
  using CalibrationSummary=Target::KernelCalibrationSummary;
  CalibrationSummary calibrateKernels(uint32_t maxRows,bool withExperts) {
    using KT=metal::KernelTable;
    using TV=metal::TrunkVariant;
    auto &table=KT::instance();
    CalibrationSummary out;
    if (!table.measuredMode()) return out;
    const auto began=AwakeClock::now();
    const uint32_t R=std::min<uint32_t>({maxRows,KT::kMaxRows,tileRows_});
    const uint32_t reps=3;
    const uint32_t samples=2;
    // A timed run repeats its work until it holds about 300 us of GPU time (at most 16
    // repeats): the GPU stays busy across the run and the submit cost is shared.
    const double runMs=300/1000.0;
    // The rows measured: every count to 16 (the common range), then every 4 to 32 and every 8 past it, and the
    // largest; a count between two measured ones takes the lower one's choice (checked again where it is used).
    std::vector<uint32_t> ladder;
    for (uint32_t r=1;r<=R;r+=r<16?1:r<32?4:8) ladder.push_back(r);
    if (ladder.empty() || ladder.back()!=R) ladder.push_back(R);
    uint32_t inner=1;
    table.clear();
    table.activate();
    // Decisions: trunk units by shape (each use as the pass encodes it), routers, kv_b layers.
    struct Use { const Hy4Projection *w{}, *pair{}, *third{}; uint8_t site=0; };  // 0 linear, 1 q/kv pair, 2 shared trio
    std::map<uint64_t,std::vector<Use>> trunk;
    std::vector<uint64_t> order;
    std::vector<const Hy4Projection *> routers;
    uint64_t maxIn=0,maxOut=0,maxReadout=0;
    const auto keyOf=[](const Hy4Projection &w) {
      const auto &a=*w.encoded->matrix;
      return KT::trunkKey(a.in,a.out,a.blockOut,a.readout,a.rateCode());
    };
    const auto addUse=[&](Use u) {
      if (!u.w || !u.w->encoded) return;
      const auto &a=*u.w->encoded->matrix;
      if (a.scaleGroup) { routers.push_back(u.w); maxIn=std::max<uint64_t>(maxIn,a.in); maxOut=std::max<uint64_t>(maxOut,a.out); return; }
      const auto key=keyOf(*u.w);
      if (!trunk.count(key)) order.push_back(key);
      trunk[key].push_back(u);
      maxIn=std::max<uint64_t>(maxIn,a.in);
      if (a.readout) maxReadout=std::max<uint64_t>(maxReadout,a.out); else maxOut=std::max<uint64_t>(maxOut,a.out);
    };
    for (const auto &layer:weights_.layers) {
      const auto &at=layer.attention;
      addUse({&at.queryA});
      addUse({&at.queryB});
      // The pass tries the fused q / kv product (Products::queryKV) first; kv_a's tile decides it.
      if (at.kvA.encoded && at.queryA.encoded) addUse({&at.kvA,&at.queryA,nullptr,1}); else addUse({&at.kvA});
      addUse({&at.gate});
      addUse({&at.output});
      if (at.indexer) { addUse({&at.indexer->query}); addUse({&at.indexer->tokenKey}); addUse({&at.indexer->headWeight}); }
      const auto &f=layer.ffn;
      if (!f.dense && f.gate.encoded && f.up.encoded && f.routedDown.encoded &&
          keyOf(f.gate)==keyOf(f.up) && keyOf(f.gate)==keyOf(f.routedDown))
        addUse({&f.gate,&f.up,&f.routedDown,2});
      else { addUse({&f.gate}); addUse({&f.up}); addUse({&f.routedDown}); }
      addUse({&f.down});
      addUse({&f.routedUp});
      addUse({&f.router});
      if (layer.tokenHistory) { for (const auto &k:layer.tokenHistory->keys) addUse({&k}); addUse({&layer.tokenHistory->value}); }
    }
    addUse({&weights_.lmHead});
    // The fused-site units after the plain ones: their other members' tiles (q_a) are measured first.
    std::stable_partition(order.begin(),order.end(),[&](uint64_t k){ return trunk[k].front().site==0; });
    using Storage=metal::BufferStorage;
    const uint64_t rowsCap=R;
    // Inputs and outputs are views of the engine's planned scratch (sized for a prompt tile, idle before the first
    // request): the smallest unused buffer that holds each; a new buffer only if none does (counted in extraBytes).
    // Timings do not depend on the values (integer weights decoded, dense products), so the inputs are not written.
    std::vector<MetalBuffer *> planned;
    for (auto field:scratchOwners_) planned.push_back(&(s_.*field));
    std::vector<MetalBuffer> extra;
    std::vector<const MetalBuffer *> taken;
    const auto scratchOf=[&](uint64_t bytes,const char *label)->MetalBuffer {
      const MetalBuffer *best=nullptr;
      for (auto *b:planned)
        if (b->sizeBytes()>=bytes && std::find(taken.begin(),taken.end(),b)==taken.end() &&
            (!best || b->sizeBytes()<best->sizeBytes())) best=b;
      if (best) { taken.push_back(best); return view(*best,0,bytes); }
      extra.push_back(backend_.allocateBuffer(bytes,Storage::Shared,label));
      out.extraBytes+=bytes;
      return extra.back();
    };
    auto x=scratchOf(4*maxIn*rowsCap+4096,"calibration input");
    auto y=scratchOf(4*std::max(maxOut,maxReadout)*rowsCap+4096,"calibration output");
    auto y2=scratchOf(8*maxOut*rowsCap+4096,"calibration second output");
    const auto spread=[&](const std::vector<Use> &uses) {
      std::vector<Use> picked;
      const size_t n=std::min<size_t>(samples,uses.size());
      for (size_t i=0;i<n;++i) picked.push_back(uses[i*uses.size()/n]);
      return picked;
    };
    const auto signature=[](const CommandGraph &g) {
      std::string s;
      for (const auto &d:g.dispatches()) {
        s+=d.pipelineName; s+='|';
        for (auto c:d.constants) { s+=std::to_string(c); s+=','; }
        s+=std::to_string(d.threadgroups.x)+'x'+std::to_string(d.threadgroups.y)+'x'+std::to_string(d.threadgroups.z)+';';
      }
      return s;
    };
    const auto submit=[&](CommandGraph &g) {
      auto t=backend_.submitCommandAsync(g.command()).wait();
      ++out.submits;
      return t.gpuSeconds*1e3;
    };
    // One decision: candidates (0 first), a builder of a candidate's work as a list of commands (per command a
    // builder; false when the candidate cannot run), the choice recorded in the table.
    using Builder=std::function<bool(std::vector<CommandGraph> &)>;
    using Runner=std::function<double()>;
    std::string family;
    // The default run of a candidate: its commands built and submitted one after another.
    const auto submitAll=[&](const Builder &build)->Runner {
      return [&build,&submit,&inner]() {
        std::vector<CommandGraph> work;
        build(work);
        double ms=0;
        for (auto &g:work) ms+=submit(g);
        return ms/inner;
      };
    };
    const auto decide=[&](uint64_t unit,uint32_t rows,const std::vector<int16_t> &candidates,const Builder &build,
                          int16_t incumbent,const Runner &run,bool scalable)->int16_t {
      const auto d0=AwakeClock::now();
      struct Split { decltype(out) &o; uint32_t rows; uint64_t unit; decltype(d0) t; ~Split() {
        const double s=std::chrono::duration<double>(AwakeClock::now()-t).count();
        o.familySeconds[std::min<uint32_t>(3,uint32_t(unit>>56)-1)]+=s;
        (rows<=16?o.lowRowSeconds:o.highRowSeconds)+=s; } } split{out,rows,unit,d0};
      struct Cand { int16_t code; std::string sig; double best=1e30, worst=0; };
      std::vector<Cand> c;
      inner=1;
      for (auto code:candidates) {
        table.probe(unit,rows,code);
        std::vector<CommandGraph> work;
        const bool ok=build(work);
        table.clearProbe();
        if (!ok || work.empty()) continue;
        std::string sig;
        for (const auto &g:work) sig+=signature(g)+'#';
        if (std::any_of(c.begin(),c.end(),[&](const Cand &e){return e.sig==sig;})) continue;
        c.push_back({code,sig});
      }
      if (c.empty()) return incumbent;
      const auto runAll=[&](Cand &e,bool timed) {
        table.probe(unit,rows,e.code);
        const double ms=run();
        table.clearProbe();
        if (timed) { e.best=std::min(e.best,ms); e.worst=std::max(e.worst,ms); ++out.timings; }
      };
      if (c.size()>1) {
        const auto w0=AwakeClock::now();
        double first=0;
        for (auto &e:c) {
          table.probe(unit,rows,e.code);
          const double ms=run();
          table.clearProbe();
          if (&e==&c.front()) first=ms;
        }
        out.warmSeconds+=std::chrono::duration<double>(AwakeClock::now()-w0).count();
        if (scalable) inner=std::clamp<uint32_t>(uint32_t(std::ceil(runMs/std::max(first,1e-3))),1,16);
        // In rotation; after the first round a candidate over 1.25 times the fastest is not timed again.
        std::vector<bool> live(c.size(),true);
        for (uint32_t r=0;r<reps;++r) {
          for (size_t i=0;i<c.size();++i) if (const size_t j=(i+r)%c.size(); live[j]) runAll(c[j],true);
          if (r==0) {
            double low=1e30;
            for (auto &e:c) low=std::min(low,e.best);
            for (size_t i=0;i<c.size();++i) if (c[i].code!=incumbent && c[i].best>1.25*low) live[i]=false;
          }
        }
        inner=1;
      }
      size_t best=0, inc=0;
      for (size_t i=0;i<c.size();++i) {
        if (c[i].best<c[best].best) best=i;
        if (c[i].code==incumbent) inc=i;
      }
      const double noise=std::max(c[inc].worst-c[inc].best,c[best].worst-c[best].best);
      const size_t pick=c.size()<2 || c[inc].best<=c[best].best+noise ? inc : best;
      if (c.size()>1) {
        std::string line="MEASURED calib "+family+" rows "+std::to_string(rows)+" pick "+std::to_string(c[pick].code);
        for (const auto &e:c) { char t[64]; std::snprintf(t,sizeof t," %d:%.4f/%.4f",int(e.code),e.best,e.worst); line+=t; }
        std::fprintf(stderr,"%s\n",line.c_str());
      }
      return c[pick].code;
    };
    const auto record=[&](uint64_t unit,uint32_t rows,int16_t code) {
      ++out.decisions;
      // Recorded only where it gives other dispatches than the rule (the rule's own code stays 0), for this row
      // count and those up to the next measured one.
      if (!code) return;
      const auto next=std::upper_bound(ladder.begin(),ladder.end(),rows);
      const uint32_t end=next==ladder.end()?rows+1:*next;
      for (uint32_t r=rows;r<end;++r) table.set(unit,r,code);
      ++out.changed;
    };
    // Trunk units.
    for (auto key:order) {
      const auto uses=spread(trunk[key]);
      const auto &a=*uses.front().w->encoded->matrix;
      family="trunk "+std::to_string(a.in)+"x"+std::to_string(a.out)+(a.readout?"r":"")+" site "+std::to_string(uses.front().site);
      ++out.units;
      for (const uint32_t rows:ladder) {
        const Builder build=[&](std::vector<CommandGraph> &work) {
          work.emplace_back();
          auto &g=work.back();
          for (uint32_t pass=0;pass<inner;++pass) for (const auto &u:uses) {
            const auto lin=[&](const Hy4Projection &w,const MetalBuffer &dst) {
              if (!products_.fitsLinear(*w.encoded,rows)) return false;
              products_.linear(g,*w.encoded,x,dst,rows);
              return true;
            };
            if (u.site==1) {
              if (!(rows<=8 && products_.queryKV(g,*u.pair->encoded,*u.w->encoded,x,y,y2,rows)))
                if (!lin(*u.pair,y) || !lin(*u.w,y2)) return false;
            } else if (u.site==2) {
              if (!(rows<=8 && products_.shared(g,*u.w->encoded,*u.pair->encoded,*u.third->encoded,x,y2,y,rows)))
                if (!lin(*u.w,y2) || !lin(*u.pair,y2) || !lin(*u.third,y)) return false;
            } else if (!lin(*u.w,y)) return false;
          }
          return true;
        };
        const auto stage=[&](int16_t incumbent,std::vector<int16_t> cands) {
          cands.insert(cands.begin(),incumbent);
          return decide(key,rows,cands,build,incumbent,submitAll(build),true);
        };
        // (1) kind: vector, staged vector, matrix (the matrix rule's height, chains and splits).
        int16_t best=stage(0,{TV::pack(1),TV::pack(2),TV::pack(3)});
        // The matrix sub-choices, from the matrix tile that won (the seed's own tile if the seed is a matrix tile).
        table.probe(key,rows,best);
        const bool matrix=products_.weightPolicy().trunk(a.in,a.out,a.blockOut,rows,a.readout,a.rateCode()).rows>1;
        table.clearProbe();
        if (matrix) {
          auto base=best?TV::of(best):TV{3,0,0,0};
          // (2) K splits: the law, 1, 2, 4, 8.
          std::vector<int16_t> s;
          for (uint8_t k=0;k<=4;++k) s.push_back(TV::pack(3,base.height,base.chains,k));
          best=stage(best,s);
          base=best?TV::of(best):base;
          // (3) height past 8 rows: the law, next multiple of 8, next even, next multiple of 4.
          if (rows>8 && rows<=32) {
            std::vector<int16_t> h;
            for (uint8_t k=0;k<=3;++k) h.push_back(TV::pack(3,k,base.chains,base.splits));
            best=stage(best,h);
            base=best?TV::of(best):base;
          }
          // (4) chains: the law, t_xmma, every instantiated (S, U).
          std::vector<int16_t> ch;
          for (uint8_t k=0;k<2+metal::kTrunkChains.size();++k) ch.push_back(TV::pack(3,base.height,k,base.splits));
          best=stage(best,ch);
        }
        record(key,rows,best);
      }
    }
    // Router.
    if (!routers.empty()) {
      std::vector<Use> uses;
      for (auto *w:routers) uses.push_back({w});
      uses=spread(uses);
      const auto &a=*uses.front().w->encoded->matrix;
      const auto key=KT::routerKey(a.in,a.out);
      family="router "+std::to_string(a.in)+"x"+std::to_string(a.out);
      ++out.units;
      for (const uint32_t rows:ladder) {
        const Builder build=[&](std::vector<CommandGraph> &work) {
          work.emplace_back();
          for (uint32_t pass=0;pass<inner;++pass) for (const auto &u:uses) {
            if (!products_.fitsLinear(*u.w->encoded,rows)) return false;
            products_.linear(work.back(),*u.w->encoded,x,y,rows);
          }
          return true;
        };
        record(key,rows,decide(key,rows,{0,1,2},build,0,submitAll(build),true));
      }
    }
    // kv_b (key and value products of a layer's attention).
    {
      std::vector<uint32_t> layers;
      for (uint32_t l=0;l<weights_.layers.size();++l) if (weights_.layers[l].attention.kvB.encoded) layers.push_back(l);
      std::vector<uint32_t> picked;
      const size_t n=std::min<size_t>(samples,layers.size());
      for (size_t i=0;i<n;++i) picked.push_back(layers[i*layers.size()/n]);
      if (!picked.empty()) {
        family="kvb";
        ++out.units;
        for (const uint32_t rows:ladder) {
          const Builder build=[&](std::vector<CommandGraph> &work) {
            work.emplace_back();
            for (uint32_t pass=0;pass<inner;++pass) for (auto l:picked) {
              const auto &at=weights_.layers[l].attention;
              const uint32_t heads=layout_.queryHeads(l);
              kvbKeyProduct(work.back(),true,at,rows,heads,heads*HY4_QUERY_HEAD,false);
              kvbValueProduct(work.back(),true,at,rows,heads,false);
            }
            return true;
          };
          record(KT::kvbKey(),rows,decide(KT::kvbKey(),rows,{0,1,2},build,0,submitAll(build),true));
        }
      }
    }
    // Experts: a pool of resident experts in a few layers of each group (read into the store now), routes drawn
    // uniformly from it, grouped on the host where a pass groups on the host.
    if (withExperts) {
      const uint32_t L=uint32_t(weights_.layers.size());
      std::array<std::vector<uint32_t>,3> groups;
      groups[2]={1};
      for (uint32_t g=0;g<2;++g) {
        const uint32_t lo=g==0?2:18, hi=g==0?std::min(17u,L-1):L-1;
        if (lo>hi) continue;
        const uint32_t m=std::min<uint32_t>(2,hi-lo+1);
        for (uint32_t i=0;i<m;++i) groups[g].push_back(lo+(2*i+1)*(hi-lo+1)/(2*m));
      }
      const uint32_t pool=std::min<uint32_t>(128,layout_.experts);
      std::vector<std::vector<uint32_t>> chosen(L);
      for (const auto &g:groups) for (auto l:g) {
        std::vector<uint32_t> all;
        for (uint32_t e=0;e<layout_.experts;++e) if (store_.present(l,e)) all.push_back(e);
        uint64_t h=0x9e3779b97f4a7c15ULL*(l+1);
        for (size_t i=all.size();i>1;--i) { h^=h>>33; h*=0xff51afd7ed558ccdULL; h^=h>>33; std::swap(all[i-1],all[h%i]); }
        all.resize(std::min<size_t>(all.size(),pool));
        std::sort(all.begin(),all.end());
        chosen[l]=all;
      }
      const auto l0=AwakeClock::now();
      store_.beginStep(false,true,1,true);
      for (uint32_t l=1;l<L;++l) store_.route(l,chosen[l]);
      store_.commit(0);
      out.expertLoadSeconds=std::chrono::duration<double>(AwakeClock::now()-l0).count();
      // Routes are written by the host: the planned shared pick buffer (the pass writes its picks there too).
      MetalBuffer ids;
      if (s_.chosen && s_.chosen.sizeBytes()>=4ull*R*HY4_TOP_K && s_.chosen.contents())
        ids=view(s_.chosen,0,4ull*R*HY4_TOP_K);
      else { extra.push_back(backend_.allocateBuffer(4ull*R*HY4_TOP_K+64,Storage::Shared,"calibration routes"));
             out.extraBytes+=extra.back().sizeBytes(); ids=extra.back(); }
      auto scores=scratchOf(4ull*R*HY4_TOP_K+64,"calibration route weights");
      for (uint32_t g=0;g<3;++g) {
        if (groups[g].empty()) continue;
        std::vector<std::pair<uint32_t,std::vector<uint32_t>>> resident;
        for (auto l:groups[g]) {
          const auto *address=contents<uint64_t>(store_.buffers(l).addresses);
          std::vector<uint32_t> r;
          for (auto e:chosen[l]) if (address[e]) r.push_back(e);
          if (r.size()>=HY4_TOP_K) resident.push_back({l,std::move(r)});
        }
        if (resident.empty()) continue;
        family="expert group "+std::to_string(g);
        ++out.units;
        const auto key=KT::expertKey(g);
        for (const uint32_t rows:ladder) {
          // The same routes for every candidate: a fixed draw by (layer, rows).
          std::vector<std::vector<uint32_t>> routes;
          for (auto &[l,r]:resident) {
            std::vector<uint32_t> v;
            uint64_t h=0x2545f4914f6cdd1dULL*(l*131+rows);
            for (uint32_t row=0;row<rows;++row) {
              std::vector<uint32_t> pick;
              while (pick.size()<HY4_TOP_K) {
                h^=h<<13; h^=h>>7; h^=h<<17;
                const uint32_t e=r[h%r.size()];
                if (std::find(pick.begin(),pick.end(),e)==pick.end()) pick.push_back(e);
              }
              v.insert(v.end(),pick.begin(),pick.end());
            }
            routes.push_back(std::move(v));
          }
          // The candidate's dispatches (its signature), without host grouping.
          const Builder build=[&](std::vector<CommandGraph> &work) {
            for (size_t i=0;i<resident.size();++i) {
              work.emplace_back();
              products_.experts(work.back(),store_,resident[i].first,ids,scores,x,y,rows,products_.hostGroups(rows));
            }
            return true;
          };
          // A command a layer, as a pass runs it: its routes and (where a pass groups on the host) its group table
          // written first, the command submitted and finished before the next layer's routes.
          const Runner run=[&]() {
            double ms=0;
            for (size_t i=0;i<resident.size();++i) {
              const uint32_t l=resident[i].first;
              std::memcpy(ids.contents(),routes[i].data(),4*routes[i].size());
              const bool grouped=products_.hostGroups(rows);
              if (grouped) products_.groupRoutes(store_,l,routes[i]);
              CommandGraph g;
              products_.experts(g,store_,l,ids,scores,x,y,rows,grouped);
              ms+=submit(g);
            }
            return ms;
          };
          record(key,rows,decide(key,rows,{0,1,2},build,0,run,false));
        }
      }
    }
    out.seconds=std::chrono::duration<double>(AwakeClock::now()-began).count();
    return out;
  }
};

Target::Target(MetalBackend &gpu,const Weights &w,Products &products,prefetch::ExpertStore &store,
               const std::filesystem::path &root,uint32_t rows,bool probe)
    :impl_(std::make_unique<Impl>(gpu,w,products,store,root,rows,probe)) {}
Target::~Target()=default;
Target::KernelCalibrationSummary Target::calibrateKernels(uint32_t maxRows,bool withExperts) {
  return impl_->calibrateKernels(maxRows,withExperts);
}
uint32_t Target::shortAttentionLimit() const {return impl_->shortAttentionLimit();}
uint64_t Target::tokenHistoryBytes() const {return impl_->tokenHistory_.committedBytes();}
model::ElasticPool *Target::tokenHistoryPool() {
  return impl_->tokenHistory_.state().releaseUnitBytes ? &impl_->tokenHistory_ : nullptr;
}
void Target::onTokenHistoryHeld(std::function<void(int64_t)> changed) {impl_->tokenHistory_.onHeldChange(std::move(changed));}
void Target::readMissing(Hy4TokenHistoryTables::Reader read) {
  impl_->tokenHistory_.readMissing(std::move(read));
}
void Target::draft(CommandGraph &graph,const kv::PageStorage &kv,std::span<const DraftLane> lanes,
                   const MetalBuffer &proposals) {
  impl_->draft(graph,kv,lanes,proposals);
}
void Target::forward(CommandGraph &graph,const Chunk &chunk,const kv::PageStorage &kv,
                     const MetalBuffer &hidden,const MetalBuffer &logits,bool allRows,
                     uint32_t firstLayer,uint32_t endLayer) {
  impl_->forward(graph,chunk,kv,hidden,logits,allRows,firstLayer,endLayer);
}
std::function<bool(CommandGraph &)> Target::parts(std::span<const Chunk> blocks,const kv::PageStorage &kv,
                                                  const MetalBuffer &hidden,const MetalBuffer &logits,bool allRows,
                                                  uint32_t firstLayer,uint32_t endLayer) {
  return impl_->parts(blocks,kv,hidden,logits,allRows,firstLayer,endLayer);
}
void Target::group(uint32_t blocks) {impl_->group(blocks);}
uint32_t Target::blocks() const noexcept {return impl_->prefill_.size();}
uint64_t Target::groupBytes(uint32_t blocks) const {return impl_->groupBytes(blocks);}
bool Target::whole() {
  auto &t=*impl_;
  if (!std::exchange(t.neuralUsed_,false)) return true;
  const bool products=t.neural_->settle(), experts=!t.neuralExperts_ || t.neuralExperts_->settle();
  if (products && experts) return true;
  const std::string why=products ? t.neuralExperts_->reason() : t.neural_->reason();
  t.neural_->retire(why);
  if (t.neuralExperts_) t.neuralExperts_->retire(why);
  std::fprintf(stderr,"A prompt pass is repeated without the Neural Engine: %s\n",why.c_str());
  return false;
}
void Target::repeated() {
  auto &t=*impl_;
  const bool experts=!t.neuralExperts_ || t.neuralExperts_->restart();
  if (!t.neural_->restart() || !experts) std::fprintf(stderr,"Prompts go on without %s\n",experts ? "the Neural Engine" : "the Neural Engine's experts");
}
void Target::settle() const noexcept {
  while (impl_->naming_.load()) std::this_thread::yield();
}
void Target::prefetchHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const {
  for (uint32_t layer=0;layer<impl_->layout_.layers;++layer)
    if (impl_->layout_.tokenHistory(layer))
      impl_->tokenHistory_.prefetch(layer,impl_->weights_.layers[layer].tokenHistory->lookup,tokens,first,count);
}
void Target::warmHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const {
  if (!count) return;
  const uint32_t layer=impl_->firstHistoryLayer();
  if (layer>=impl_->layout_.layers) return;
  impl_->tokenHistory_.prefetch(layer,impl_->weights_.layers[layer].tokenHistory->lookup,tokens,first,count);
}
} // namespace splash::hy4
