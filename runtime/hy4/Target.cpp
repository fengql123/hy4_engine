#include "hy4/PrefillTiles.hpp"
// The Hy4-flash path of Splash's Hy4FlashTarget. One host load per
// routed layer covers all its tiles. A verify block is a contiguous path.
#include "hy4/Target.hpp"
#include "device/KernelTable.hpp"
#include <functional>
#include <map>
#include <string_view>
#include "AwakeClock.hpp"
#include "draft/DraftPolicy.hpp"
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

#ifdef HY4_COMPARE_ROWS
#include "tests/w/RowCheck.hpp"
#elif defined(HY4_TAP)
#define HY4_CHECK(site,buffer,width) capture(graph,command,layer,site,buffer,width)
#else
#define HY4_CHECK(site,buffer,width)
#endif

namespace splash::hy4 {
bool laneTableOn() {
  static const bool on = [] {
    const char *e = std::getenv("HY4_LANE_TABLE");
    const bool wide = SPLASH_MAXIMUM_BATCH_WIDTH > 8;
    if (!e || !*e) return wide;
    if (std::string_view(e) == "1") return true;
    if (std::string_view(e) != "0") throw std::invalid_argument("HY4_LANE_TABLE must be 0 or 1");
    if (wide) throw std::invalid_argument("HY4_LANE_TABLE=0 (one bound buffer a lane) holds at most 8 lanes");
    return false;
  }();
  return on;
}
namespace { uint32_t *kvRanges=nullptr; uint32_t kvRangeLayers=0; BiasCounters biasTotals; }
// the batched draft's forms (HY4_DRAFT_LANES, HY4_DRAFT_EMBED; default on, =0 restores the per-lane
// attention / KV writes and the per-row embedding), settable for in-process checks.
namespace {
bool envOn(const char *name) { const char *e=std::getenv(name); return !e || !*e || std::string_view(e)!="0"; }
bool draftLanesForm=envOn("HY4_DRAFT_LANES"), draftEmbedForm=envOn("HY4_DRAFT_EMBED");
}
void Target::setDraftForms(bool lanes,bool embed) { draftLanesForm=lanes; draftEmbedForm=embed; }
std::pair<bool,bool> Target::draftForms() { return {draftLanesForm,draftEmbedForm}; }
float expertBias() {
    static const float penalty=[] {
        const char *e=std::getenv("HY4_EXPERT_BIAS");
        if (!e || !*e) return 0.0F;
        // Off by default; turned on without a number ("on" or "1") the penalty is 0.2.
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
void kvRangeReport(const char *tag) {
    if (!kvRanges) return;
    for (uint32_t l=0;l<kvRangeLayers;++l) {
        uint32_t *s=kvRanges+l*8;
        float r,v,k,sum; std::memcpy(&r,s,4); std::memcpy(&v,s+1,4); std::memcpy(&k,s+2,4); std::memcpy(&sum,s+4,4);
        std::printf("MEASURED kv_ranges %s layer %u rows %u rope_max %.4f latent_v_max %.4f latent_k_max %.4f "
                    "max_ratio %.4f mean_row_ratio %.4f rows_rope_larger %u\n",tag,l,s[3],r,v,k,v>0?r/v:0.0f,
                    s[3]?sum/s[3]:0.0f,s[5]);
        std::memset(s,0,32);
    }
}
kv::Layout pagesFor(const format::Manifest &m) {
    kv::Layout l;
    l.attentionLayers=m.descriptor.layers;
    l.kvHeads=1; l.headDimension=HY4_KV_SLOT;
    l.format=kvInt8()?kv::Format::Int8:kv::Format::BFloat16;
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
// A decode step's attention: key splits of a DSA layer's rows (a window layer's half), for steps of at most
// splitAttentionRows_ rows (more: hy4_mla_attend).
constexpr uint32_t kAttendSplits = 8;      // splits of a DSA decode row's keys (window rows: half)
constexpr uint32_t kAttendSplitsMax = 32;  // scratch capacity; HY4_ATTEND_SPLITS=dsa,window (benchmark A/B)
inline std::pair<uint32_t,uint32_t> parseAttendSplits(const char *variable,std::pair<uint32_t,uint32_t> v) {
  if (const auto *e=std::getenv(variable); e && *e) {
    unsigned a=0,b=0;
    if (std::sscanf(e,"%u,%u",&a,&b)!=2 || !a || !b || a>kAttendSplitsMax || b>kAttendSplitsMax)
      throw std::invalid_argument(std::string("expected ")+variable+"=dsa,window within 1..32");
    v={a,b};
  }
  return v;
}
// A one-row pass splits its keys twice as finely (16 DSA, 8 window): 1-row attention 3.26 -> 2.99 ms (int8),
// 3.29 -> 2.96 ms (bf16) at 2,048, busy down 0.08-0.22 ms; verify blocks keep 8,4 (16,8 cost their 4-row passes
// 0.14 ms). At 8,192 (int8) 3.30 -> 3.03 ms, 16,16 and 24,8
// no better. HY4_ATTEND_SPLITS1 sets the one-row splits (benchmark A/B).
inline std::pair<uint32_t,uint32_t> attendSplits(uint32_t rows) {
  static const auto all=parseAttendSplits("HY4_ATTEND_SPLITS",{kAttendSplits,kAttendSplits/2});
  static const auto one=parseAttendSplits("HY4_ATTEND_SPLITS1",{2*kAttendSplits,kAttendSplits});
  return rows==1?one:all;
}
constexpr uint32_t kTokenHistoryRow = HY4_TOKEN_HISTORY_HEADS * HY4_TOKEN_HISTORY_DIM;

uint32_t ceilDiv(uint64_t a, uint64_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

template <class T> T *contents(const MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

// A slot of rows whose streams persist through a command's passes: a prompt chunk's (kChunkRows) or a decode
// step's (tileRows), with the host's inputs of its rows.
struct Slot final {
  uint32_t capacity = 0;
  MetalBuffer streams;     // bf16 [rows][4][3072]
  MetalBuffer rows;        // Hy4RowInfo [rows]
  MetalBuffer positions;   // u32 [rows]
  MetalBuffer lanes;       // SplashLaneRows [tiles][kLanes], tile-local rows
  MetalBuffer tokenHistoryRows;  // bf16 [4][rows][16][96]
  MetalBuffer tokenHistoryMask;  // u32 [4][rows]
  MetalBuffer embedRows;   // token IDs, selected column blocks and a row permutation
  // The current DSA layer's BF16 token keys. Later tiles pool the groups crossing tile boundaries.
  MetalBuffer indexKeys;
  // HY4_LANE_BATCH: a decode pass's indexer item lists (uint4: pool groups, pending copies, score batches), written
  // with the row info; allocated only with the switch.
  MetalBuffer laneItems;
};


struct Scratch {
  MetalBuffer x,normed,branch,queryA,queryNormed,query,kv,latent,queryLatent,outputLatent,gate,heads,
              denseGateUp,denseActivation,routerLogits,combined,sharedGateUp,sharedActivation,routed,
              tokenHistoryEmbedding,tokenHistoryKeys,tokenHistoryQueries,tokenHistoryValue,headNormed,post,sharedOut,chosen,
              routeWeights,latentRows,frequencies,mixPartials,guessMix,indexQuery,indexWeights,
              indexSelected,indexScores,indexPool,attendParts,attendMaxima,input,output,guessX,
              guessNormed,guessPost,guessIds,guessScores,guessWeights;
  MetalBuffer earlyIds,lateIds,earlySlots,aheadStreams;
  MetalBuffer laneScores;  // HY4_LANE_BATCH: index scores of a decode pass's rows (kLaneScoreRows x stride)
  MetalBuffer exactChosen; // Routing penalty: the exact picks beside the biased ones (HY4_EXPERT_BIAS > 0 only)
  MetalBuffer present;     // Routing penalty: [layer][expert] 1 if the expert has a record (HY4_EXPERT_BIAS > 0 only)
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
    // Prefill memory: the slot of a prompt command, which no decode or
    // draft touches. A command that runs in layer passes keeps its rows'
    // streams and inputs here while other lanes decode between its passes
    // (BatchPlan::passes; Splash's prefill memory, QwenTarget).
    Slot prefill_;
    MetalBuffer current_;
    MetalBuffer kvRanges_;
    // kvPack4: a prompt chunk's packed pages of one layer as INT8 pages (hy4_kv_unpack), and the table that finds them.
    static constexpr uint32_t kInt8LayerPageBytes=2*kv::kPageTokens*(HY4_KV_SLOT+4), kUnpackRows=16;
    uint32_t unpackPages_=0;
    MetalBuffer unpacked_,unpackedTable_;
    // A decode pass's packed groups decoded once a layer (hy4_kv_need, hy4_kv_gather) into the same scratch.
    bool gather_=false;
    MetalBuffer gatherList_,gatherNeed_;
    const char *act=fullPrecision()?"f32":"bf16";
#ifdef HY4_COMPARE_ROWS
    mutable RowCheck check_;
#endif
    bool ahead_=false,beside_=false,rangeCore_=false,wideLinear_=false;
    bool awake_=true,promptAhead_=true,runAhead_=false,promptRouter_=false;
    bool matrixIndex_=false;
    // HY4_LANE_BATCH (default 1; =0: one dispatch per request, as before): a decode pass of 2-8 requests runs its KV write
    // (kLaneKv), attention (kLaneAttend) and indexer (kLaneIndex) as one dispatch each over the pass's packed rows,
    // each row's tables picked by its Hy4RowInfo lane (Splash's PagedAttention form). =1 all three; a list of kv,
    // attend, index (A/B) only those. A one-request pass runs as before in either setting.
    static constexpr uint32_t kLaneKv=1,kLaneAttend=2,kLaneIndex=4;
    uint32_t laneBatch_=0;
    // HY4_LANE_TABLE: the lane-batched kernels reach their lanes' per-lane buffers (page tables, index tables,
    // pending keys) through one address table a dispatch (CommandGraph::addresses; kernels *_lt) instead of one
    // bound buffer a lane (Splash's lane bindings, at most 8). 0 = bound (only at width 8), 1 = table.
    bool laneTable_=false;
    ops::KernelCalibration::DraftKernels draftKernels_{};
    uint32_t splitAttentionRows_=8;
    metal::SharedEvent forecast_,meter_;
    mutable uint64_t meterSerial_=0;
    uint64_t serial_=0;
    uint32_t absorbRows_=1,expandRows_=1,projectionTile_=0,gatherFrom_=0,sharedMixFrom_=0;
    uint32_t kvbRows_=0;  // first decode row count on t_kvb_mma (HY4_KVB_ROWS), 0 off
    uint32_t kvbFrag_=0;  // HY4_KVB_FRAG (t_kvb_mmd at heights 8 / 16), 0 off
    metal::WeightPolicy::ProjectionPolicy projection_{};
    Impl(MetalBackend &backend,const Weights &weights,Products &products,prefetch::ExpertStore &store,
         const std::filesystem::path &root,uint32_t tileRows,bool probe)
        :backend_(backend),weights_(weights),layout_(weights.layout),products_(products),store_(store),
         tokenHistory_(root,probe,&store.ssdReaders()),tileRows_(tileRows) {
        if (!tileRows || (tileRows>PrefillTiles::window && tileRows!=2*PrefillTiles::window)) throw std::invalid_argument("Hy4 tile capacity");
        auto beside=std::getenv("HY4_BESIDE");
        beside_=!beside || std::string_view(beside)=="1";
        const auto on=[](const char *name) {
            const char *value=std::getenv(name);
            return !value || std::string_view(value)!="0";
        };
        if (std::getenv("HY4_LEDGER_LIVE")) meter_=backend.newSharedEvent();
        // Branch m: on by default (unset or empty = 1); HY4_LANE_BATCH=0 restores one dispatch per request.
        if (const char *e=std::getenv("HY4_LANE_BATCH"); !e || !*e || std::string_view(e)!="0") {
            const std::string_view v(e && *e ? e : "1");
            if (v=="1") laneBatch_=kLaneKv|kLaneAttend|kLaneIndex;
            else {
                if (v.find("kv")!=v.npos) laneBatch_|=kLaneKv;
                if (v.find("attend")!=v.npos) laneBatch_|=kLaneAttend;
                if (v.find("index")!=v.npos) laneBatch_|=kLaneIndex;
                if (!laneBatch_) throw std::invalid_argument("HY4_LANE_BATCH must be 0, 1 or a list of kv, attend, index");
            }
            std::fprintf(stderr,"MEASURED lane batch kv %d attend %d index %d\n",int(laneBatch_&kLaneKv?1:0),
                         int(laneBatch_&kLaneAttend?1:0),int(laneBatch_&kLaneIndex?1:0));
        }
        laneTable_=laneTableOn();
        if (laneBatch_) std::fprintf(stderr,"MEASURED lane table %d width %u\n",int(laneTable_),kLanes);
        ahead_=on("HY4_PREFETCH");
        awake_=on("HY4_KEEP_AWAKE");
        runAhead_=ahead_ && beside_ && store.canRunAhead() && on("HY4_CC_RUNAHEAD");
        promptAhead_=ahead_ && on("HY4_PREFILL_AHEAD");
        promptRouter_=std::getenv("HY4_PREFILL_ROUTER") && on("HY4_PREFILL_ROUTER");
        if (ahead_ && on("HY4_CC_GUESS_BESIDE")) forecast_=backend.newSharedEvent();
        {
            auto policy=metal::WeightPolicy::select(backend.capabilities(),false);
            draftKernels_=ops::KernelCalibration::of(backend.capabilities()).draftKernels;
            matrixIndex_=p1Arithmetic() && policy.matrixIndex;
            if (matrixIndex_) splitAttentionRows_=policy.splitAttentionRows;
            if (expertBias()>0) {
                s_.exactChosen=backend.allocateBuffer(uint64_t{kChunkRows}*layout_.expertsPerToken*4,
                                                      metal::BufferStorage::Shared,"BIAS exact picks");
                s_.present=backend.allocateBuffer(uint64_t{layout_.layers}*layout_.experts*4,
                                                  metal::BufferStorage::Shared,"BIAS present experts");
                auto *mark=contents<uint32_t>(s_.present);
                for (uint32_t l=0;l<layout_.layers;++l)
                    for (uint32_t e=0;e<layout_.experts;++e) mark[uint64_t{l}*layout_.experts+e]=store.present(l,e);
            }
            if (runAhead_) {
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
            kvbRows_=policy.kvbRows;
            kvbFrag_=policy.kvbFrag;
            if (p1Arithmetic()) projection_=policy.projection;
            const auto mode=policy.matrixRouter?std::string_view("ref"):projectionMode();
            if (policy.gatherBlocks) gatherFrom_=policy.projectionTile;
            if (policy.sharedMix) sharedMixFrom_=policy.projectionTile;
            if (mode=="1" || mode=="absorb") absorbRows_=policy.absorbRows;
            if (mode=="1" || mode=="expand") expandRows_=policy.expandRows;
            wideLinear_=mode=="wide" || mode=="ref";
            rangeCore_=mode=="core" || wideLinear_;
            if (mode=="matrix" || rangeCore_) projectionTile_=policy.projectionTile;
        }
        const auto allocate=[&](Placed p) {
#if defined(HY4_COMPARE_ROWS) || defined(HY4_TAP)
            p.shared=true;
#endif
            return backend.allocateBuffer(p.bytes,p.shared?metal::BufferStorage::Shared:metal::BufferStorage::Private,p.label);
        };
        // Reuse private allocations across strictly disjoint phases. A
        // Metal view keeps the original length checks and hazard tracking.
        const bool compact=std::getenv("HY4_MEMORY_LIMIT_BYTES") && fullPrecision();
        forEachScratch(layout_,tileRows_,[&](MetalBuffer Scratch::*field,Placed p){
            if (compact) {
                // Only the BF16 input adapter uses this workspace.
                if (field==&Scratch::input) return;
                // TokenHistory is finished before QKV. Head expansion
                // consumes outputLatent and gate, after the last Q read.
                MetalBuffer *owner=nullptr;
                if (field==&Scratch::heads || field==&Scratch::tokenHistoryValue) owner=&s_.query;
                if (field==&Scratch::tokenHistoryEmbedding) owner=&s_.gate;
                // Both dense and shared FFNs follow attention, including
                // the drafter. Neither projection is live across layers.
                if (field==&Scratch::denseGateUp || field==&Scratch::sharedGateUp ||
                    field==&Scratch::tokenHistoryKeys) owner=&s_.queryLatent;
                if (field==&Scratch::denseActivation || field==&Scratch::sharedActivation ||
                    field==&Scratch::tokenHistoryQueries) owner=&s_.outputLatent;
                if (owner && *owner && owner->sizeBytes()>=p.bytes) {
                    s_.*field=view(*owner,0,p.bytes);
                    return;
                }
            }
            s_.*field=allocate(p);
        });
        if (std::getenv("HY4_KV_RANGES")) {
            kvRanges_=backend.allocateBuffer(64*8*4,metal::BufferStorage::Shared,"kv_ranges");
            std::memset(kvRanges_.contents(),0,64*8*4);
            kvRanges=contents<uint32_t>(kvRanges_);
            kvRangeLayers=layout_.layers;
        }
        slot_.capacity=kChunkRows;
        forEachSlot(layout_,{kChunkRows,tileRows,stripRows_},[&](MetalBuffer Slot::*field,Placed p){slot_.*field=allocate(p);});
        prefill_.capacity=kChunkRows;
        forEachSlot(layout_,{kChunkRows,tileRows,stripRows_},[&](MetalBuffer Slot::*field,Placed p){prefill_.*field=allocate(p);});
        if (kvPack4()) {
            // A prompt chunk's unpacked pages of one layer (hy4_kv_unpack), and the page table its rows read them by.
            const auto *e=std::getenv("HY4_KV_UNPACK_PAGES");   // benchmark: 0 decodes in the attention instead
            unpackPages_=e && *e ? static_cast<uint32_t>(std::stoul(e)) : 2048;
            if (unpackPages_) {
                unpacked_=backend.allocateBuffer(uint64_t{unpackPages_}*kInt8LayerPageBytes,metal::BufferStorage::Shared,
                                                 "hy4-kv-unpacked",metal::BufferReach::Addressed);
                unpackedTable_=backend.allocateBuffer(uint64_t{HY4_MAX_HISTORY}/kv::kPageTokens*sizeof(SplashKvPage),
                                                      metal::BufferStorage::Shared,"hy4-kv-unpacked-table");
                backend.setTableReach(unpackedTable_,std::array{unpacked_});
            }
            const auto *g=std::getenv("HY4_KV_GATHER");   // benchmark: 0 decodes in the attention instead
            gather_=!(g && std::string_view(g)=="0") && kLanes==8 &&
                    unpacked_.sizeBytes()>=uint64_t{HY4_GATHER_TOKENS}*(2*HY4_KV_SLOT+8);
            if (gather_) {
                gatherList_=backend.allocateBuffer((HY4_GATHER_TOKENS/HY4_INDEX_GROUP+kLanes)*sizeof(uint32_t),
                                                   metal::BufferStorage::Private,"hy4-kv-gather-list");
                gatherNeed_=backend.allocateBuffer(HY4_GATHER_ROWS*HY4_INDEX_LIST*sizeof(uint32_t),
                                                   metal::BufferStorage::Private,"hy4-kv-gather-need");
            }
        }
        if (laneBatch_&kLaneIndex) {
            slot_.laneItems=allocate({uint64_t{kLaneItems}*16,true,"hy4-lane-items"});
            s_.laneScores=allocate({uint64_t{kLaneScoreRows}*indexScoreStride(layout_)*4,false,"hy4-lane-scores"});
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
    // RoPE inverse frequencies, fp32 as torch computes them: 1 / theta^(2i / 64), DSA's then the sliding layers'.
    auto *f = contents<float>(s_.frequencies);
    for (uint32_t t = 0; t < 2; ++t) {
      const float theta = t ? layout_.slidingTheta : layout_.rotaryTheta;
      for (uint32_t i = 0; i < HY4_ROPE_DIMS / 2; ++i)
        f[t * HY4_ROPE_DIMS / 2 + i] =
            p1Arithmetic()?std::log2(theta):1.0F / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(HY4_ROPE_DIMS));
    }

    }

    static_assert(PrefillTiles::window*HY4_TOP_K==4096);
    using Tile=PrefillTiles::Tile;
    struct Command {
        const Chunk &chunk;
        Slot &slot;
        const kv::PageStorage &kv;
        PrefillTiles tiles;
        // The layers this command or pass of a command runs: [firstLayer, endLayer).
        uint32_t firstLayer=0,endLayer=UINT32_MAX;
    };
  template <class Use> void forEachScratch(const Hy4FlashLayout &l, uint32_t tileRows, Use use) {
    const uint64_t r = tileRows, c = kChunkRows, hidden = l.hiddenSize, heads = l.attentionQueryHeads;
    const uint64_t width = l.expertIntermediateSize, topK = l.expertsPerToken;
    const auto add = [&](MetalBuffer Scratch::*field, uint64_t bytes, const char *label, bool shared = false) {
      use(field, Placed{bytes, shared, label});
    };
    add(&Scratch::x, r * hidden * activationBytes(), "hy4-x");
    add(&Scratch::normed, r * hidden * activationBytes(), "hy4-normed");
    add(&Scratch::branch, r * hidden * activationBytes(), "hy4-branch");
    add(&Scratch::queryA, r * l.queryRank * activationBytes(), "hy4-query-a");
    add(&Scratch::queryNormed, r * l.queryRank * activationBytes(), "hy4-query-normed");
    add(&Scratch::query, r * heads * HY4_QUERY_HEAD * activationBytes(), "hy4-query");
    add(&Scratch::kv, r * (HY4_LATENT + HY4_ROPE_DIMS) * activationBytes(), "hy4-kv");
    add(&Scratch::latent, r * HY4_LATENT * activationBytes(), "hy4-latent");
    add(&Scratch::queryLatent, r * heads * HY4_Q_LATENT * f32Bytes, "hy4-query-latent");
    add(&Scratch::outputLatent, r * heads * HY4_LATENT * f32Bytes, "hy4-output-latent");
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
    add(&Scratch::headNormed, r * hidden * activationBytes(), "hy4-head-normed");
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
    const uint64_t maxHeads = std::max(l.attentionQueryHeads, l.sparseQueryHeads);
    add(&Scratch::attendParts, uint64_t{splitAttentionRows_} * kAttendSplitsMax * maxHeads * HY4_LATENT * f32Bytes,
        "hy4-attend-parts");
    add(&Scratch::attendMaxima,uint64_t{splitAttentionRows_}*kAttendSplitsMax*maxHeads*2*f32Bytes,"attention maxima");

    add(&Scratch::combined,r*width*f32Bytes,"combined");
    uint64_t widest=std::max({uint64_t(l.intermediateSize),heads*HY4_VALUE_DIMS,heads*HY4_QUERY_HEAD});
    add(&Scratch::input,r*widest*f32Bytes,"product input");
    add(&Scratch::output,r*widest*f32Bytes,"product output");
    add(&Scratch::guessIds,r*topK*4,"ahead IDs",true);
    add(&Scratch::guessScores,r*l.experts*4,"ahead logits",true);
    add(&Scratch::guessWeights,r*topK*4,"ahead scores",true);
  }
  template <class Use>
  static void forEachSlot(const Hy4FlashLayout &l, PrefillTiles tiles, Use use) {
    const uint64_t r = tiles.rows;
    use(&Slot::indexKeys, Placed{r * kIndexKeyBytes, false, "hy4-index-keys"});
    use(&Slot::streams, Placed{r * HY4_STREAMS * l.hiddenSize * activationBytes(), false, "hy4-streams"});
    use(&Slot::rows, Placed{r * sizeof(Hy4RowInfo), true, "hy4-row-info"});
    use(&Slot::positions, Placed{r * 4, true, "hy4-positions"});
    use(&Slot::lanes, Placed{tiles.slots() * uint64_t{kLanes} * sizeof(SplashLaneRows), true, "hy4-lanes"});
    use(&Slot::tokenHistoryRows, Placed{kTokenHistoryLayers * r * kTokenHistoryRow * bf16Bytes, true, "hy4-tokenHistory-rows"});
    use(&Slot::tokenHistoryMask, Placed{kTokenHistoryLayers * r * 4, true, "hy4-tokenHistory-mask"});
    use(&Slot::embedRows, Placed{r * 24, true, "hy4-embed-rows"});
  }

  // HY4_PREP_TIMING=1 prints where a prompt command's
  // host preparation goes (ms): rows/positions, tokens, lanes, each
  // TokenHistory layer's lookup. Timing only.
  static bool prepTiming() {
    static const bool on=[]{const char *e=std::getenv("HY4_PREP_TIMING"); return e && std::string_view(e)=="1";}();
    return on;
  }
  static double prepNow() {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void preparePrefill(const Command &command) const {
    const double t0=prepTiming()?prepNow():0;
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

    auto tokens=contents<uint32_t>(command.slot.embedRows);
    for (const auto &seq:chunk.sequences) {
        if (seq.committed>seq.history.size() || seq.rows>seq.history.size()-seq.committed)
            throw std::invalid_argument("Hy4 short history");
        std::copy_n(seq.history.begin()+seq.committed,seq.rows,tokens+seq.rowBegin);
    }
    auto *lanes = contents<SplashLaneRows>(command.slot.lanes);
    for (uint32_t t = 0; t < command.tiles.count(); ++t) {
      const Tile tile = command.tiles[t];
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
    const double t1=prepTiming()?prepNow():0;
    std::string parts;
    // lazily (HY4_HISTORY_LAZY, with HY4_HISTORY_PREFETCH) a
    // prompt pass stages only the TokenHistory layers it runs; a later pass
    // of the chunk stages its own (stageHistory) from rows read ahead.
    const bool lazy=!chunk.decode && historyLazy();
    historyPending_=0;
    joinHistory();
    std::vector<Hy4TokenHistoryTables::Job> now;
    for (uint32_t e = 0, layer = 0; layer < layout_.layers; ++layer) {
      if (!layout_.tokenHistory(layer)) continue;
      if (lazy && (layer < command.firstLayer || layer >= command.endLayer)) {
        historyPending_|=uint64_t{1}<<layer;
        ++e;
        continue;
      }
      if (!historyBatch()) {
        const double a=prepTiming()?prepNow():0;
        for (const Sequence &sequence : chunk.sequences)
          tokenHistory_.rows(layer, weights_.layers[layer].tokenHistory->lookup, sequence.history,
                       sequence.committed, sequence.rows,
                       tokenHistoryRows(command.slot, e, sequence.rowBegin), tokenHistoryMask(command.slot, e, sequence.rowBegin));
        if (prepTiming()) parts+=" history"+std::to_string(layer)+" "+std::to_string(prepNow()-a);
      } else {
        // HOST 1b (i): in a decode pass every TokenHistory layer after the first is read after submit; the host
        // step before it waits for its rows (awaitHistory). (ii): the first layer's rows were read ahead (warm).
        const bool first=layer==firstHistoryLayer();
        auto jobs=historyJobs(command,layer,e,chunk.decode && first && historyWarm());
        if (historyCheck()) historyChecks_[layer].push_back(historyCheckOf(command,layer,e));
        if (chunk.decode && !first && historyFirstAhead() && historyChain()) {
          // HY4_HISTORY_CHAIN: the later layers start once the first layer's rows are in (awaitHistory).
          const std::lock_guard lock(aheadMutex_);
          for (auto &job:jobs) historyLater_.push_back(std::move(job));
        } else if (chunk.decode && (!first || historyFirstAhead()) && historyAhead()) {
          for (auto &job:jobs) {
            const std::lock_guard lock(aheadMutex_);
            historyAheadRows_[layer].push_back(tokenHistory_.rowsAsync(std::move(job)));
          }
        } else for (auto &job:jobs) now.push_back(std::move(job));
      }
      ++e;
    }
    if (!now.empty()) tokenHistory_.rowsAll(std::move(now));
    if (historyCheck()) runHistoryChecks(chunk.decode && historyAhead(),chunk.decode && historyFirstAhead());
    if (prepTiming())
      std::fprintf(stderr,"MEASURED prepare rows %u decode %d inputs_ms %.3f history_ms %.3f%s\n",chunk.rows,
                   int(chunk.decode),t1-t0,prepNow()-t1,parts.c_str());
  }
  // HOST 1a (HY4_HISTORY_BATCH, default on; 0 = one stage per layer and sequence in turn): a layer's rows of
  // every sequence of the command in one stage, and the layers at once (Hy4TokenHistoryTables::rowsAll). The
  // same rows land in the same places, so the command reads the same bytes.
  static bool historyBatch() {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_BATCH"); return !e || std::string_view(e)!="0";}();
    return on;
  }
  // HOST 1b (i) (HY4_HISTORY_AHEAD, default on; 0 = off): decode passes stage the later TokenHistory layers on the
  // tables' threads during the pass; the host step before each such layer waits for its rows.
  static bool historyAhead() {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_AHEAD"); return historyBatch() && (!e || std::string_view(e)!="0");}();
    return on;
  }
  // HY4_HISTORY_FIRST, default on; 0 = off: in a decode pass the first TokenHistory layer's rows are staged
  // after submit too, like the later layers (HY4_HISTORY_AHEAD): the host step of the layer before it (or one of
  // its own after a dense layer) waits for them, so the GPU runs the layers before it meanwhile. Same rows, same
  // places. Needs the first TokenHistory layer to be past layer 0.
  bool historyFirstAhead() const {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_FIRST"); return !e || std::string_view(e)!="0";}();
    return on && historyAhead() && firstHistoryLayer()>0 && firstHistoryLayer()<layout_.layers;
  }
  // HY4_HISTORY_CHAIN, default on, 0 = off; only with HY4_HISTORY_FIRST: the first TokenHistory layer's
  // decode rows are read alone, the later layers' reads start once they are in, so the first layer has the SSD
  // readers to itself. Same rows, same places.
  static bool historyChain() {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_CHAIN"); return !e || std::string_view(e)!="0";}();
    return on;
  }
  // HOST 1b (ii) (HY4_HISTORY_WARM, default on; 0 = off): the first TokenHistory layer's decode rows are read
  // while the drafters run (warmHistory); the stage before submit finishes those reads.
  static bool historyWarm() {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_WARM"); return historyBatch() && (!e || std::string_view(e)!="0");}();
    return on;
  }
  // HOST (HY4_HISTORY_CHECK=1, a check, not for timed runs): once a layer's rows are in place, each sequence's
  // rows are staged again the old way (one stage a sequence) into scratch and compared byte by byte.
  static bool historyCheck() {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_CHECK"); return e && std::string_view(e)=="1";}();
    return on;
  }
  struct HistoryCheck final {
    uint32_t layer;
    std::vector<std::vector<uint32_t>> histories;
    std::vector<uint32_t> committed, rows;
    std::vector<uint16_t *> to;
    std::vector<uint32_t *> mask;
  };
  HistoryCheck historyCheckOf(const Command &command,uint32_t layer,uint32_t e) const {
    HistoryCheck c{layer,{},{},{},{},{}};
    for (const Sequence &sequence : command.chunk.sequences) {
      c.histories.emplace_back(sequence.history.begin(),sequence.history.end());
      c.committed.push_back(sequence.committed);
      c.rows.push_back(sequence.rows);
      c.to.push_back(tokenHistoryRows(command.slot,e,sequence.rowBegin));
      c.mask.push_back(tokenHistoryMask(command.slot,e,sequence.rowBegin));
    }
    return c;
  }
  void runHistoryCheck(const HistoryCheck &c) const {
    uint64_t rows=0,differ=0;
    for (size_t i=0;i<c.histories.size();++i) {
      std::vector<uint16_t> want(uint64_t{c.rows[i]}*kTokenHistoryRow);
      std::vector<uint32_t> wantMask(c.rows[i]);
      tokenHistory_.rows(c.layer,weights_.layers[c.layer].tokenHistory->lookup,c.histories[i],c.committed[i],c.rows[i],
                         want.data(),wantMask.data());
      rows+=c.rows[i];
      for (uint32_t r=0;r<c.rows[i];++r)
        differ+=std::memcmp(want.data()+uint64_t{r}*kTokenHistoryRow,c.to[i]+uint64_t{r}*kTokenHistoryRow,
                            kTokenHistoryRow*sizeof(uint16_t))!=0 || wantMask[r]!=c.mask[i][r];
    }
    std::fprintf(stderr,"MEASURED history_check layer %u rows %llu differ %llu\n",c.layer,
                 (unsigned long long)rows,(unsigned long long)differ);
  }
  mutable std::array<std::vector<HistoryCheck>,64> historyChecks_;
  // The checks of the layers whose rows are in place (with `ahead`, all but the first layer wait for awaitHistory).
  void runHistoryChecks(bool ahead,bool firstAhead=false) const {
    for (uint32_t layer=0;layer<layout_.layers;++layer) {
      if (ahead && (layer!=firstHistoryLayer() || firstAhead)) continue;
      for (auto &c:historyChecks_[layer]) runHistoryCheck(c);
      historyChecks_[layer].clear();
    }
  }
  uint32_t firstHistoryLayer() const {
    for (uint32_t layer=0;layer<layout_.layers;++layer) if (layout_.tokenHistory(layer)) return layer;
    return UINT32_MAX;
  }
  // One job for the layer's rows of all of the command's sequences when their rows are contiguous (forward()
  // checks they are), else one a sequence.
  std::vector<Hy4TokenHistoryTables::Job> historyJobs(const Command &command,uint32_t layer,uint32_t e,bool adopt) const {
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
                       tokenHistoryMask(command.slot,e,sequence.rowBegin),adopt},sequence.rowBegin});
    }
    std::vector<Hy4TokenHistoryTables::Job> out;
    for (auto &j:jobs) out.push_back(std::move(j.job));
    return out;
  }
  // HOST 1b (i): the host step before `layer` (in the layer before it) waits for its rows, as for an expert miss.
  void awaitHistory(uint32_t layer) const {
    std::vector<std::shared_ptr<Hy4TokenHistoryTables::Pending>> pending;
    {
      const std::lock_guard lock(aheadMutex_);
      pending.swap(historyAheadRows_[layer]);
    }
    if (!pending.empty()) {
      const double a=prepTiming()?prepNow():0;
      for (auto &p:pending) p->wait();
      if (prepTiming())
        std::fprintf(stderr,"MEASURED history_wait layer %u ms %.3f\n",layer,prepNow()-a);
    }
    // HY4_HISTORY_CHAIN: the first layer's rows are in; the later layers' reads start now, each awaited
    // by its own host step as before.
    if (layer==firstHistoryLayer()) {
      const std::lock_guard lock(aheadMutex_);
      for (auto &job:historyLater_) {
        const uint32_t later=job.layer;
        historyAheadRows_[later].push_back(tokenHistory_.rowsAsync(std::move(job)));
      }
      historyLater_.clear();
    }
    if (pending.empty()) return;
    if (historyCheck()) {
      for (auto &c:historyChecks_[layer]) runHistoryCheck(c);
      historyChecks_[layer].clear();
    }
  }
  // Every read started ahead ends before new rows are staged (a command given up before its host step).
  void joinHistory() const {
    {
      // Reads never started (a command given up before its first TokenHistory layer): not needed any more.
      const std::lock_guard lock(aheadMutex_);
      historyLater_.clear();
    }
    for (uint32_t layer=0;layer<layout_.layers;++layer) {
      std::vector<std::shared_ptr<Hy4TokenHistoryTables::Pending>> pending;
      {
        const std::lock_guard lock(aheadMutex_);
        pending.swap(historyAheadRows_[layer]);
      }
      for (auto &p:pending) try { p->wait(); } catch (...) {}
    }
  }
  mutable std::mutex aheadMutex_;
  mutable std::vector<Hy4TokenHistoryTables::Job> historyLater_;
  mutable std::array<std::vector<std::shared_ptr<Hy4TokenHistoryTables::Pending>>,64> historyAheadRows_;
  static bool historyLazy() {
    static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_LAZY");
      return Hy4TokenHistoryTables::prefetching() && (!e || std::string_view(e)!="0");}();
    return on;
  }
  // a later pass of a prompt chunk stages the TokenHistory
  // layers it runs that the chunk's first pass left (preparePrefill, lazy).
  void stageHistory(const Command &command) const {
    if (!historyPending_) return;
    const Chunk &chunk = command.chunk;
    const double t0=prepTiming()?prepNow():0;
    std::vector<Hy4TokenHistoryTables::Job> now;
    for (uint32_t e = 0, layer = 0; layer < layout_.layers; ++layer) {
      if (!layout_.tokenHistory(layer)) continue;
      if ((historyPending_>>layer&1) && layer >= command.firstLayer && layer < command.endLayer) {
        if (historyBatch() && historyCheck()) historyChecks_[layer].push_back(historyCheckOf(command,layer,e));
        if (historyBatch()) for (auto &job:historyJobs(command,layer,e,false)) now.push_back(std::move(job));
        else for (const Sequence &sequence : chunk.sequences)
          tokenHistory_.rows(layer, weights_.layers[layer].tokenHistory->lookup, sequence.history,
                       sequence.committed, sequence.rows,
                       tokenHistoryRows(command.slot, e, sequence.rowBegin), tokenHistoryMask(command.slot, e, sequence.rowBegin));
        historyPending_&=~(uint64_t{1}<<layer);
      }
      ++e;
    }
    if (!now.empty()) tokenHistory_.rowsAll(std::move(now));
    if (historyCheck()) runHistoryChecks(false);
    if (prepTiming())
      std::fprintf(stderr,"MEASURED prepare later rows %u layers %u-%u history_ms %.3f\n",chunk.rows,
                   command.firstLayer,command.endLayer,prepNow()-t0);
  }
  mutable uint64_t historyPending_=0;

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
  [[nodiscard]] MetalBuffer streams(const Command &command, const Tile &tile) const {
    return rowsOf(command.slot.streams, tile.first, uint64_t{HY4_STREAMS} * layout_.hiddenSize);
  }
  [[nodiscard]] MetalBuffer post(const Tile &tile) const { return rowsOf(s_.post, tile.first, HY4_STREAMS, f32Bytes); }

  // ----------------------------------------------------------------------------------------- operators
  void linear(CommandGraph &graph, const Hy4Projection &w, const MetalBuffer &x, const MetalBuffer &y, uint32_t rows,
              const char *in, const char *out, uint32_t xStride = 0, uint32_t yStride = 0, uint32_t yColumn = 0) const {

    if (w.encoded) {
      if (w.bias) throw std::invalid_argument("bias on packed weight");
      MetalBuffer input=x;
      bool bf=std::strcmp(in,"bf16")==0;
      bool direct=bf && (!xStride || xStride==w.inputs) && products_.directInput(*w.encoded,rows);
      if (bf && !direct) {
        graph.add("f4s_widen",{x,s_.input},std::array<uint32_t,2>{w.inputs,xStride?xStride:w.inputs},
                  {ceilDiv(w.inputs,kThreads),rows,1});
        input=s_.input;
      }
      bool narrow=std::strcmp(out,"bf16")==0;
      bool strided=yColumn || (yStride && yStride!=w.outputs);
      products_.linear(graph,*w.encoded,input,narrow || strided?s_.output:y,rows,direct);
      if (narrow || strided)
        graph.add(narrow?"f4s_narrow":"f4s_scatter",{s_.output,y},std::array<uint32_t,4>{w.outputs,yStride?yStride:w.outputs,yColumn,0},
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
    if (p1Arithmetic() && w.inputs%128==0 && w.outputs%4==0 &&
        std::strcmp(in,"f32")==0 && std::strcmp(out,"f32")==0) {
      if (wideLinear_ && rows%projectionTile_==0 && w.outputs%projectionTile_==0) {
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
      const char *pass = rows == 1 ? "hy4_linear_dec1_" : rows <= 4 ? "hy4_linear_dec4_" : "hy4_linear_dec8_";
      if (fullPrecision()) pass="hy4_linear_dec8_";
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
    if (!types) types=fullPrecision()?"f32_f32":"bf16_bf16";
    const Hy4NormParams p{rows, width, xStride ? xStride : width * groups, yStride ? yStride : width * groups,
                          eps, weight ? 1u : 0u, groups, weightStride};
    if (p1Arithmetic()) {
      if (width>4096) throw std::invalid_argument("P1i RMS width");
      graph.add(std::string("p1_rms_")+types,{x,y,weight?weight:x},p,
                {rows,groups,1},{32*ceilDiv(width,128),1,1});
      return;
    }
    graph.add(std::string("hy4_norm_") + types, {x, y, weight ? weight : x}, p, {rows, groups, 1});
  }

  void hyperPre(CommandGraph &graph, const Hy4HyperWeights &w, uint32_t mixes, const Tile &tile,
                const MetalBuffer &x, const MetalBuffer &streamRows = {}, const MetalBuffer &postRows = {}) const {
    const Hy4HyperParams p{tile.rows, mixes, layout_.normEps, layout_.hyperEps, layout_.hyperPostMagnitude, 0, 0, 0};
    const MetalBuffer streams = streamRows ? streamRows : current_;
    if (tile.rows <= 8) {
      // The guess's own partials (it runs beside the load, maybe while the layer's mixes are in use).
      const MetalBuffer &mixPartials = postRows ? s_.guessMix : s_.mixPartials;
      graph.add("hy4_hyper_mix", {streams, w.fn, mixPartials}, p, {kMixSlices, tile.rows, 1});
      graph.add("hy4_hyper_apply", {streams, w.base, w.scale, x, postRows ? postRows : post(tile), mixPartials}, p,
                {tile.rows, 1, 1});
      return;
    }
    graph.add("hy4_hyper_pre", {streams, w.fn, w.base, w.scale, x, postRows ? postRows : post(tile)}, p, {tile.rows, 1, 1});
  }

  void mixNorm(CommandGraph &graph, const Hy4HyperWeights &w, uint32_t mixes, const Tile &tile,
               const MetalBuffer &weight, const MetalBuffer &x, const MetalBuffer &out, bool guess=false) const {
    auto streams=current_;
    auto dest=guess?s_.guessPost:post(tile);
    if (p1Arithmetic()) {
      const Hy4HyperParams p{tile.rows,mixes,layout_.normEps,layout_.hyperEps,layout_.hyperPostMagnitude,0,0,0};
      // Small batches leave a single threadgroup waiting for all
      // streams. Keep the parallel mix at one to three rows.
      if (((tile.rows>=4 && tile.rows<=16) || (tile.rows==512 && sharedMixFrom_)) && mixes==2*HY4_STREAMS && mixThreads()==1024) {
        graph.add("p1_streams",{streams,w.fn,w.base,w.scale,weight,out,dest},p,{tile.rows,1,1},{1024,1,1});
        return;
      }
      auto sums=guess?s_.guessMix:s_.mixPartials;
      if (sharedMixFrom_ && tile.rows>=sharedMixFrom_ && mixes==2*HY4_STREAMS && mixThreads()==1024)
        graph.add("p1_mix_rows",{streams,w.fn,sums},p,{tile.rows,1,1},{mixThreads(),1,1});
      else
        graph.add("p1_mix",{streams,w.fn,sums},p,{mixes,tile.rows,1},{mixThreads(),1,1});
      graph.add("p1_collapse",{streams,sums,w.base,w.scale,weight,out,dest},p,{tile.rows,1,1},{mixThreads(),1,1});
    } else {
      if (guess) hyperPre(graph,w,mixes,tile,x,streams,dest);
      else hyperPre(graph,w,mixes,tile,x);
      norm(graph,x,out,weight,tile.rows,layout_.hiddenSize,layout_.normEps);
    }
  }

  void hyperPost(CommandGraph &graph, const MetalBuffer &streamRows, const MetalBuffer &f, const Tile &tile) const {
    const Hy4HyperPostParams p{tile.rows, 0, 0, 0};
    graph.add("hy4_hyper_post", {streamRows, f, post(tile)}, p,
              {ceilDiv(layout_.hiddenSize / 4, kThreads), tile.rows, 1});
  }

  void rope(CommandGraph &graph, const MetalBuffer &positions, const MetalBuffer &x, uint32_t rows, uint32_t heads,
            uint32_t rowStride, uint32_t headStride, uint32_t offset, bool sparse, bool index=false) const {
    const Hy4RopeParams p{rows, heads, rowStride, headStride, offset, 0.0F, 0, 0};
    graph.add(index?"hy4_rope":"hy4_rope_act", {x, positions, view(s_.frequencies, sparse ? 0 : HY4_ROPE_DIMS / 2 * f32Bytes)}, p,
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
  void finishBranch(CommandGraph &graph, [[maybe_unused]] const Command &command, const Tile &tile,
                    [[maybe_unused]] uint32_t layer, [[maybe_unused]] const char *site,
                    const MetalBuffer &weight, bool routed=false) {
    const uint32_t rows=tile.rows, hidden=layout_.hiddenSize;
    const auto shared=routed ? rowsOf(s_.sharedOut,tile.first,hidden) : s_.x;
#if !defined(HY4_TAP) && !defined(HY4_COMPARE_ROWS)
    if (p1Arithmetic()) {
      const Hy4ResidualParams p{layout_.normEps,routed?1u:0u};
      graph.add("p1_residual",{routed?s_.routed:s_.x,shared,weight,post(tile),current_},p,
                {rows,1,1},{HY4_HIDDEN/4,1,1});
      return;
    }
#endif
    if (routed) {
      const Hy4AddParams p{rows,hidden,0,0};
      graph.add("hy4_add",{s_.routed,shared,s_.x},p,{ceilDiv(hidden/4,kThreads),rows,1});
    }
    norm(graph,s_.x,s_.branch,weight,rows,hidden,layout_.normEps);
    HY4_CHECK(site,s_.branch,hidden);
    hyperPost(graph,current_,s_.branch,tile);
  }

  void addTokenHistory(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4TokenHistoryWeights &e,
                 uint32_t layer) const {
    uint32_t index = 0;
    for (uint32_t l = 0; l < layer; ++l) index += layout_.tokenHistory(l);
    const uint32_t hidden = layout_.hiddenSize, rows = tile.rows;
    const float eps = layout_.tokenHistoryEps;
    const Slot &slot = command.slot;
    const MetalBuffer rowsIn =
        view(slot.tokenHistoryRows, (uint64_t{index} * slot.capacity + tile.first) * kTokenHistoryRow * bf16Bytes);
    const MetalBuffer mask = view(slot.tokenHistoryMask, (uint64_t{index} * slot.capacity + tile.first) * 4);
    norm(graph, rowsIn, s_.tokenHistoryEmbedding, e.headNorms, rows, HY4_TOKEN_HISTORY_DIM, eps, kTokenHistoryRow, kTokenHistoryRow,
         HY4_TOKEN_HISTORY_HEADS, HY4_TOKEN_HISTORY_DIM,fullPrecision()?"bf16_f32":"bf16_bf16");
    for (uint32_t i = 0; i < HY4_STREAMS; ++i) {
      linear(graph, e.keys[i], s_.tokenHistoryEmbedding, s_.tokenHistoryKeys, rows, act, act, kTokenHistoryRow,
             HY4_STREAMS * hidden, i * hidden);
      norm(graph, view(s_.tokenHistoryKeys, i * hidden * activationBytes()), view(s_.tokenHistoryKeys, i * hidden * activationBytes()),
           view(e.keyNorms, i * hidden * f32Bytes), rows, hidden, eps, HY4_STREAMS * hidden, HY4_STREAMS * hidden);
      norm(graph, view(current_, i * hidden * activationBytes()), view(s_.tokenHistoryQueries, i * hidden * activationBytes()),
           view(e.queryNorms, i * hidden * f32Bytes), rows, hidden, eps, HY4_STREAMS * hidden, HY4_STREAMS * hidden);
    }
    linear(graph, e.value, s_.tokenHistoryEmbedding, s_.tokenHistoryValue, rows, act, act, kTokenHistoryRow);
    if (p1Arithmetic()) {
      graph.add("p1_tokenHistory",{current_,s_.tokenHistoryKeys,s_.tokenHistoryQueries,s_.tokenHistoryValue,e.perHcScales,mask,e.preGamma},
                eps,{rows,HY4_STREAMS,1},{hidden/4,1,1});
      return;
    }
    norm(graph, s_.tokenHistoryValue, s_.tokenHistoryValue, e.preGamma, rows, hidden, eps);
    HY4_CHECK("embedding",s_.tokenHistoryEmbedding,kTokenHistoryRow);
    HY4_CHECK("keys",s_.tokenHistoryKeys,hidden*HY4_STREAMS);
    HY4_CHECK("queries",s_.tokenHistoryQueries,hidden*HY4_STREAMS);
    HY4_CHECK("value",s_.tokenHistoryValue,hidden);
    const Hy4TokenHistoryParams p{rows, 0, 0, 0};
    graph.add("hy4_tokenHistory_update",
              {current_, s_.tokenHistoryKeys, s_.tokenHistoryQueries, s_.tokenHistoryValue, e.perHcScales, mask}, p, {rows, 1, 1});
  }

  // HY4_INDEX_NARROW=16: the indexer's small bf16 products (token key, query, head weights) on the p1 index
  // kernels up to that many rows instead of the generic hy4_linear (9-16 rows); default 16 (8 restores the old path).
  static uint32_t indexNarrowRows() {
    static const uint32_t n=[]{const auto *e=std::getenv("HY4_INDEX_NARROW");
      const uint32_t v=e&&*e?uint32_t(std::strtoul(e,nullptr,10)):16u; return std::clamp(v,1u,16u);}();
    return n;
  }
  uint32_t shortAttentionLimit() const {
    return wideLinear_ ? 2*(shortKeyLimit+1)-1 : shortKeyLimit;
  }

  // K and V use opposite orientations of the same SPEC1 tiles. Each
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
    graph.specialize(std::array<uint32_t,4>{a.rateCode(),a.mult,a.mask,a.blockOut});
  }

  // HY4_DRAFT_LANES, default on; =0 restores one dispatch a lane: a batched draft's KV writes and int8 attention take the lane-batched
  // dispatches (one a layer over all lanes' rows) instead of one a lane; per row the same kernel and arithmetic.
  static bool draftLanes() { return draftLanesForm; }
  // Whether a stage of this command runs lane-batched (HY4_LANE_BATCH): a decode pass of several requests in one tile.
  bool laneBatched(const Command &command, uint32_t stage) const {
    return (laneBatch_ & stage) && command.chunk.decode && command.chunk.sequences.size() >= 2 &&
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
  // HY4_LANE_TABLE=1: the per-lane buffers of one or two lane tables as the last dispatch's address table
  // ([kLanes] of the first, then [kLanes] of the second), padded as laneTables pads; `writes` when it writes any.
  static void laneAddresses(CommandGraph &graph, const std::array<MetalBuffer, kLanes> &first,
                            const std::array<MetalBuffer, kLanes> *second = nullptr, bool writes = false) {
    auto list = std::make_shared<std::vector<MetalBuffer>>(first.begin(), first.end());
    if (second) list->insert(list->end(), second->begin(), second->end());
    graph.addresses(std::move(list), writes);
  }
  // the same products for up to 32 rows a dispatch on the packed tiles, one read of them (hy4cd_trunk.metal
  // kvb_mma). Rows past the live count are neither read nor written.
  static void mmaKV(CommandGraph &graph,const Projection &projection,uint32_t rows,
                    uint32_t heads,bool value,const MetalBuffer &x,const MetalBuffer &gate,
                    const MetalBuffer &out,uint32_t frag) {
    const auto &a=*projection.matrix;
    const uint32_t height=metal::WeightPolicy::kvbHeight(rows);
    const char *family=frag && height<=16 ? "trunk/t_kvb_mmd" : "trunk/t_kvb_mma";  // HY4_KVB_FRAG
    graph.add(std::string(family)+(value?"_value_":"_key_")+std::to_string(height),
              {projection.tiles,projection.suh,projection.svh,x,gate,out},
              std::array<uint32_t,2>{heads,rows},{value?3u:4u,heads,(rows+height-1)/height},{256,1,1});
    graph.specialize(std::array<uint32_t,4>{a.rateCode(),a.mult,a.mask,a.blockOut});
  }
  bool kvbMma(const Command &command,const Projection *encoded,uint32_t rows) const {
    return command.chunk.decode && encoded && kvbRows_ && rows>=kvbRows_;
  }
  // the measured kv_b code of a decode pass of `rows` rows (1 packed t_kvb_R, 2 t_kvb_mma / mmd tiles,
  // 3 the bf16 kernels), 0 where none applies (the rule then decides).
  static int16_t kvbCode(bool decode,const Hy4Projection &kvB,uint32_t rows) {
    if (!decode || !kvB.encoded) return 0;
    const int16_t v=metal::KernelTable::instance().choice(metal::KernelTable::kvbKey(),rows);
    if (v==1 && !metal::WeightPolicy::packedKV(rows)) return 0;
    if (v==3 && !kvB.weights) return 0;
    return v>=1 && v<=3 ? v : int16_t(0);
  }
  // The kv_b key product (absorb) of a layer's attention, as a pass encodes it.
  void kvbKeyProduct(CommandGraph &graph,bool decode,const Hy4AttentionWeights &a,uint32_t rows,
                     uint32_t heads,uint32_t queryWidth,bool edge) const {
      const Hy4AbsorbParams p{rows, heads, queryWidth, a.kvB.scaleOffset};
      uint32_t r=rows%absorbRows_ ? 1:absorbRows_;
      const int16_t code=kvbCode(decode,a.kvB,rows);
      if ((!code && decode && a.kvB.encoded && kvbRows_ && rows>=kvbRows_) || code==2)
        mmaKV(graph,*a.kvB.encoded,rows,heads,false,s_.query,s_.query,s_.queryLatent,kvbFrag_);
      else if (code!=3 && decode && a.kvB.encoded && metal::WeightPolicy::packedKV(rows))
        directKV(graph,*a.kvB.encoded,rows,heads,false,s_.query,s_.query,s_.queryLatent);
      else if (projectionTile_ && rows%projectionTile_==0)
        graph.add("p1_absorb64",{s_.query,a.kvB.weights,s_.queryLatent},p,
                  {HY4_LATENT/64,rows/projectionTile_,heads},{128,1,1});
      else if (edge)
        graph.add("p1_absorb_edge",{s_.query,a.kvB.weights,s_.queryLatent},p,
                  {HY4_LATENT/32,ceilDiv(rows,16),heads},{32,1,1});
      else if (const auto batch=projection_.batch(projection_.padded(rows,tileRows_,false),false)) {
        graph.add(batch==8 ? "p1_absorb_r8" : batch==6 ? "p1_absorb_r6" : "p1_absorb_r4",
                  {s_.query,a.kvB.weights,s_.queryLatent},p,
                  {HY4_LATENT/(batch==4 ? 64u : 32u),heads,projection_.padded(rows,tileRows_,false)/batch},{128,1,1});
      } else if (p1Arithmetic())
        graph.add(r==1?"p1_absorb":"p1_absorb8",{s_.query,a.kvB.weights,s_.queryLatent},p,
                  {HY4_LATENT/64,heads,rows/r},{128,1,1});
      else graph.add(r==1?"hy4_mla_absorb":"hy4_mla_absorb8",
                {s_.query, a.kvB.weights, s_.queryLatent}, p, {rows/r, heads, 1});
  }
  // The kv_b value product (expand) of a layer's attention, as a pass encodes it.
  void kvbValueProduct(CommandGraph &graph,bool decode,const Hy4AttentionWeights &a,uint32_t rows,
                       uint32_t heads,bool edge) const {
      const Hy4ExpandParams p{rows, heads, heads * HY4_VALUE_DIMS, a.kvB.scaleOffset};
      uint32_t r=rows%expandRows_ ? 1:expandRows_;
      const int16_t code=kvbCode(decode,a.kvB,rows);
      if ((!code && decode && a.kvB.encoded && kvbRows_ && rows>=kvbRows_) || code==2)
        mmaKV(graph,*a.kvB.encoded,rows,heads,true,s_.outputLatent,s_.gate,s_.heads,kvbFrag_);
      else if (code!=3 && decode && a.kvB.encoded && metal::WeightPolicy::packedKV(rows))
        directKV(graph,*a.kvB.encoded,rows,heads,true,s_.outputLatent,s_.gate,s_.heads);
      else if (projectionTile_ && rows%projectionTile_==0)
        graph.add("p1_expand64",{s_.outputLatent,a.kvB.weights,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/64,rows/projectionTile_,heads},{128,1,1});
      else if (edge)
        graph.add("p1_expand_edge",{s_.outputLatent,a.kvB.weights,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/32,ceilDiv(rows,16),heads},{32,1,1});
      else if (const auto batch=projection_.batch(projection_.padded(rows,tileRows_,true),true)) {
        graph.add(batch==4 ? "p1_expand_r4" : "p1_expand_r2",
                  {s_.outputLatent,a.kvB.weights,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/16,heads,projection_.padded(rows,tileRows_,true)/batch},{128,1,1});
      } else if (p1Arithmetic())
        graph.add(r==1?"p1_expand":"p1_expand4",{s_.outputLatent,a.kvB.weights,s_.gate,s_.heads},p,
                  {HY4_VALUE_DIMS/16,heads,rows/r},{128,1,1});
      else graph.add(r==1?"hy4_mla_expand":"hy4_mla_expand4",
                {s_.outputLatent, a.kvB.weights, s_.gate, s_.heads}, p, {rows/r, heads, 1});
  }

  void addAttention(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4AttentionWeights &a,
                    uint32_t layer, bool draft=false, uint32_t draftBegin=0) const {
    const uint32_t rows = tile.rows, heads = layout_.queryHeads(layer);
    const bool sparse = layout_.sparse(layer);
    const bool edge=projection_.matrixEdge && !command.chunk.decode && rows>=projection_.matrixEdge;
    const uint32_t kvWidth = HY4_LATENT + HY4_ROPE_DIMS, queryWidth = heads * HY4_QUERY_HEAD;
    const MetalBuffer positions = view(command.slot.positions, tile.first * 4ull);
    const MetalBuffer info = view(command.slot.rows, tile.first * uint64_t{sizeof(Hy4RowInfo)});
    // A decode step's lanes are the runtime's lane rows, which a prompt tile's are of its own.
    const MetalBuffer lanes = view(command.slot.lanes, tile.index * uint64_t{kLanes} * sizeof(SplashLaneRows));
    bool paired=fullPrecision() && rows<=8 && a.queryA.encoded && a.kvA.encoded &&
        !a.queryA.bias && !a.kvA.bias && products_.queryKV(graph,*a.queryA.encoded,*a.kvA.encoded,
                                                       s_.normed,s_.queryA,s_.kv,rows);
    if (!paired) linear(graph, a.queryA, s_.normed, s_.queryA, rows, act, act);
    HY4_CHECK("qa",s_.queryA,layout_.queryRank);
    norm(graph, s_.queryA, s_.queryNormed, a.queryNorm, rows, layout_.queryRank, layout_.normEps);
    HY4_CHECK("qnorm",s_.queryNormed,layout_.queryRank);
    linear(graph, a.queryB, s_.queryNormed, s_.query, rows, act, act);
    HY4_CHECK("qb",s_.query,queryWidth);
    if (!paired) linear(graph, a.kvA, s_.normed, s_.kv, rows, act, act);
    HY4_CHECK("kv",s_.kv,kvWidth);
    if (p1Arithmetic()) {
      const Hy4KeyParams p{heads,layout_.normEps};
      graph.add("p1_qk_ready",{s_.query,s_.kv,positions,
                view(s_.frequencies,sparse?0:HY4_ROPE_DIMS/2*f32Bytes),a.kvNorm,s_.latent},p,
                {ceilDiv(heads,4)+1,rows,1},{128,1,1});
    } else {
      norm(graph,s_.kv,s_.latent,a.kvNorm,rows,HY4_LATENT,layout_.normEps,kvWidth,HY4_LATENT);
      rope(graph,positions,s_.query,rows,heads,queryWidth,HY4_QUERY_HEAD,HY4_NOPE_DIMS,sparse);
      rope(graph,positions,s_.kv,rows,1,kvWidth,0,HY4_LATENT,sparse);
    }
    HY4_CHECK("rope",s_.query,queryWidth);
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
    // The scheduler capacity can exceed the rows present in this command.
    // Profiling splits change command topology. Do not use a split run
    // as service throughput. Bound the extra buffers for large joined work.
    const bool profile=meter_ && command.tiles.count()<=4;
    const uint32_t laneRows = rows;
    if (profile) graph.signal(meter_,++meterSerial_);
    // Lane-batched KV write (int8 pages): one dispatch over the pass's rows, each through its lane's page table.
    // HY4_DRAFT_LANES=1: a batched draft's lanes too (the same kernel per row, no KV ranges for its rows).
    const bool laneKv = (!draft || draftLanes()) && kvInt8() && laneBatched(command, kLaneKv);
    if (laneKv) {
      if (kvRanges_ && !draft)
        for (uint32_t s = 0; s < sequences.size(); ++s) {
          const Hy4KvWriteParams q{s, HY4_LATENT, kvWidth, place.extent_pages, place.offset, layer, 0, 0};
          graph.add("hy4_kv_ranges",{s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, lanes, kvRanges_},
                    q, {1, laneRows, 1}, {32, 1, 1});
        }
      const auto tables = laneTables(sequences, [](const Sequence &q) { return q.pageTable; });
      std::vector<MetalBuffer> buffers{s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, tables[0], lanes};
      if (!laneTable_) appendLanes(buffers, tables, 1);
      graph.add(laneTable_ ? "hy4_kv_int8_lanes_lt" : "hy4_kv_int8_lanes", std::move(buffers), {1, laneRows, 1},
                {HY4_KV_SLOT, 1, 1});
      graph.parameterAt(5, Hy4KvWriteParams{0, HY4_LATENT, kvWidth, place.extent_pages, place.offset, 0, laneRows, 0});
      if (laneTable_) laneAddresses(graph, tables);
    }
    for (uint32_t s = 0; s < sequences.size() && !laneKv; ++s) {
      const Hy4KvWriteParams p{s, HY4_LATENT, kvWidth, place.extent_pages, place.offset, 0, 0, 0};
      if (kvRanges_ && !draft) {
        const Hy4KvWriteParams q{s, HY4_LATENT, kvWidth, place.extent_pages, place.offset, layer, 0, 0};
        graph.add("hy4_kv_ranges",{s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, lanes, kvRanges_},
                  q, {1, laneRows, 1}, {32, 1, 1});
      }
      if (kvInt8() || kvQdq())
        graph.add(kvInt8() ? "hy4_kv_int8" : "hy4_kv_int8_dq",
                  {s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, sequences[s].pageTable, lanes},
                  p, {1, laneRows, 1}, {HY4_KV_SLOT, 1, 1});
      else
      graph.add(affineKv()?"hy4_kv_affine":"hy4_kv_write",
                {s_.latent, view(s_.kv, HY4_LATENT * activationBytes()), info, sequences[s].pageTable, lanes},
                p, {ceilDiv(affineKv()?HY4_LATENT/2:kvWidth, kThreads), laneRows, 1});
    }
    {
      if (profile) graph.signal(meter_,++meterSerial_,metal::EventStep::Mark::KvAppend);
      kvbKeyProduct(graph,command.chunk.decode,a,rows,heads,queryWidth,edge);
      if (packs)
        graph.add("hy4_kv_basis_f32", {s_.queryLatent, view(s_.queryLatent, HY4_LATENT * f32Bytes)},
                  Hy4BasisParams{heads, HY4_Q_LATENT, HY4_Q_LATENT, 1, 0, 0, 0, 0}, {heads, rows, 1}, {64, 1, 1});
    }
#ifdef HY4_TAP
    HY4_CHECK("absorbed",s_.queryLatent,heads*HY4_Q_LATENT);
    if (layer<=5 && !sequences.front().committed && rows<=8) {
        const Hy4KvWriteParams p{0, HY4_LATENT, kvWidth, place.extent_pages, place.offset, 0, 0, 0};
        graph.add(std::string("p1_read_kv")+kvSuffix(),{info,sequences.front().pageTable,s_.x},p,{1,rows,1},{HY4_LATENT/2,1,1});
        HY4_CHECK("cached",s_.x,HY4_LATENT);
    }
#endif
    if (profile) graph.signal(meter_,++meterSerial_);
    // A DSA layer's indexer: its rows' token keys, the groups they complete, and the selection of its rows past
    // the dense ones.
    const bool reuse = draft && sequences.front().draftLists;
    const bool useLists = reuse && sequences.front().committed>HY4_INDEX_LIST*HY4_INDEX_GROUP;
    bool selects = !draft && sparse && a.indexer && addIndexer(graph, command, tile, *a.indexer, layer);
    // DFly2 shares the corresponding target index and KV layer. The
    // target stores 511 complete groups plus the source's partial group.
    // The same attend kernel expands them in order, masks keys >= history
    // and appends the block's causal ancestors. No local window in F4s.
    if (useLists || (selects && sequences.front().draftLists)) {
      constexpr uint64_t bytes=HY4_INDEX_LIST*sizeof(uint32_t);
      const auto &layers=weights_.draft.layers;
      const uint64_t stride=layers.size()*bytes;
      for (size_t j=0;j<layers.size();++j) if (layers[j].target==layer) {
        if (draft && sequences.size()==1) {
          const auto &seq=sequences.front();
          auto src=view(seq.draftLists,seq.sourceRow*stride+j*bytes,bytes);
          graph.add("state_copy",{src,s_.indexSelected},StateCodecParams{0,bytes,0,bytes/16,0},
                    {1,rows,1},{bytes/16,1,1});
          selects=true;
        } else if (draft) {
          // DRAFT: a batched draft's lanes each copy their own source list to their rows.
          for (const auto &seq:sequences) {
            auto src=view(seq.draftLists,seq.sourceRow*stride+j*bytes,bytes);
            graph.add("state_copy",{src,view(s_.indexSelected,uint64_t{seq.rowBegin}*bytes)},
                      StateCodecParams{0,bytes,0,bytes/16,0},{1,seq.rows,1},{bytes/16,1,1});
          }
          selects=true;
        } else for (const auto &seq:sequences) {
          // Intersect the necessary lane rows with this tile and skip
          // dense source positions, whose lists have never been written.
          const uint32_t end=seq.rowBegin+seq.rows;
          const uint32_t dense=HY4_INDEX_LIST*HY4_INDEX_GROUP;
          const auto lo=std::max({tile.first,command.chunk.decode ? seq.rowBegin : end-1,
                                 seq.rowBegin+(dense-std::min(dense,seq.committed))});
          const auto hi=std::min(end,tile.first+rows);
          if (hi<=lo) continue;
          const auto first=command.chunk.decode ? lo-seq.rowBegin : 0u;
          auto src=view(s_.indexSelected,(lo-tile.first)*bytes);
          auto dst=view(seq.draftLists,first*stride+j*bytes);
          graph.add("state_copy",{src,dst},StateCodecParams{bytes,stride,0,bytes/16,0},
                    {1,hi-lo,1},{bytes/16,1,1});
        }
      }
      if (useLists && !selects) throw std::logic_error("missing DFly target index");
    }
    const bool decodeRows = command.chunk.decode;
    // Sushi short rows use two products and a separate sink-softmax.
    // Contiguous positions, before either eviction or index selection.
    // Benchmark-only check (HY4_KV_SIMPLE=1): every attention through hy4_mla_attend (one float reader per head).
    static const bool simpleAttention=[]{const auto *e=std::getenv("HY4_KV_SIMPLE"); return e && std::string_view(e)=="1";}();
    const bool shortRows=!packedKeys && !simpleAttention && !draftBegin && p1Arithmetic() && rows<=16 && !selects && heads%8==0 &&
        std::ranges::all_of(sequences,[&](const Sequence &seq) {
          const auto n=seq.committed+seq.rows;
          return n<=shortAttentionLimit() &&
                 (sparse || n<=layout_.slidingWindow);
        });
    // Decode passes above splitAttentionRows_ rows (several requests' verify blocks) stay on the tensor kernels, their
    // key splits capped so rows x splits fit the split scratch; they used to fall to hy4_mla_attend (+69 ms a pass
    // from 16 to 17 rows). HY4_TC_WIDE=0 restores that (A/B).
    static const bool tcWide=[]{const auto *e=std::getenv("HY4_TC_WIDE"); return !e || std::string_view(e)!="0";}();
    const bool tcAttend = !simpleAttention && !shortRows && heads % 16 == 0 &&
                          (!decodeRows || rows <= splitAttentionRows_ || tcWide);
    bool splitKeys=decodeRows && std::ranges::any_of(sequences,[](const Sequence &seq){
      return seq.committed+seq.rows>HY4_INDEX_GROUP*kAttendSplits;
    });
    uint32_t splits = splitKeys ? (sparse ? attendSplits(rows).first : attendSplits(rows).second) : 1;
    if (decodeRows && rows > splitAttentionRows_)
      splits = std::max(1u, std::min(splits, splitAttentionRows_ * kAttendSplitsMax / rows));
    // Few rows over packed pages: each group of tokens they attend is decoded once, for every row, head and use.
    const bool gathers = packedKeys && gather_ && !unpacks && tcAttend && rows <= HY4_GATHER_ROWS &&
        command.tiles.count() == 1 && !laneTable_ && sequences.size() <= kLanes && !draftBegin &&
        (!draft || sequences.size() == 1 || draftLanes()) &&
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
                {ceilDiv(std::min(capacity, most * HY4_INDEX_LIST), 128 / HY4_INDEX_GROUP), count, 1}, {128, 1, 1});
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
                              draftBegin,
                              0,
                              0};
      // The heads batched on the tensor units, 16 a threadgroup (hy4_attend_tc.metal); a decode step's rows
      // split their keys over threadgroups (hy4_mla_merge after the lanes).
      if (!packedKeys && !simpleAttention && rangeCore_ && !decodeRows && !selects && (edge || rows%projectionTile_==0) && heads%16==0) {
        graph.add(std::string("p1_range")+kvSuffix(),{s_.queryLatent,info,sequences[s].pageTable,a.sinks,s_.outputLatent,lanes},
                  p,{heads/16,laneRows,1},{HY4_LATENT,1,1});
      } else if (shortRows) {
        const auto keys=sequences[s].committed+sequences[s].rows;
        const bool tiny=!draft && decodeRows && keys<=8 && keys<=projection_.shortKeys && rows>=2 && rows<=8;
        graph.add(std::string(tiny ? "p1_short8" : keys<=projection_.shortKeys ? "p1_short16" : "p1_short")+kvSuffix(),
                  {s_.queryLatent,info,sequences[s].pageTable,a.sinks,s_.outputLatent,lanes},
                  p,{laneRows,heads/8,1},{256,1,1});
      } else if (tcAttend) {
        // The kernel's params sit at buffer(kTcAttendBuffers) (hy4_attend_tc.metal): checked with the rest.
        std::vector<MetalBuffer> buffers{s_.queryLatent, s_.query, info, sequences[s].pageTable, a.sinks,
                                         s_.outputLatent, lanes, s_.indexSelected, s_.attendParts, s_.attendMaxima};
        // Each request's dispatch covers its own rows (the kernel reads them from lanes[]); the whole pass's
        // rows, with the extra threadgroups returning at once, before HY4_TC_WIDE.
        const uint32_t tcRows = tcWide && decodeRows && sequences[s].rows ? std::min(sequences[s].rows, laneRows) : laneRows;
        checkAttendTc(p, buffers.size(), tcRows, sequences.size());
        // Dense draft history can take the page path. Index Share uses normal sparse attention.
        // Keep the short two-row path where staging is cheaper.
        // DRAFT: a batched draft chooses by each lane's own block (one lane: its rows are the tile's).
        const uint32_t blockRows = draft ? sequences[s].rows : rows;
        const bool pageKeys = !packedKeys && draft && !selects && sparse && heads == 32 && blockRows <= 6 &&
            sequences[s].committed >= (blockRows == 2 ? draftKernels_.pageKeysTwoRows :
                                                        draftKernels_.pageKeysManyRows) && p1Arithmetic();
        const char *attention=pageKeys ? "hy4_mla_draft" : sparse ? "hy4_mla_attend_tc" : "hy4_mla_attend_tcw";
        if (!draft && !sparse && !selects && decodeRows && heads==64 && p1Arithmetic() && splitKeys) {
            if (rows==1 || rows==2 || rows==3 || rows==7) attention="hy4_mla_w1";
        }
        // INT8 pages: one kernel for every case (its keys staged; hy4_attend_tc.metal).
        // INT8 pages: the q8 kernel under the BF16 choice's name (one kernel; the names separate uses in profiles).
        // O += P V from an int8 stage (measured faster than in place); HY4_KV8_PV=direct (benchmark A/B) reads
        // whole dense chunks in place.
        static const bool directPv=[]{const auto *e=std::getenv("HY4_KV8_PV"); return e && std::string_view(e)=="direct";}();
        std::string q8name;
        if (kvInt8()) {
          q8name=std::string(attention)+"_q8"+(directPv?"d":"");
          if (q8name.rfind("hy4_mla_w1",0)!=0 && q8name.rfind("hy4_mla_draft",0)!=0)
            q8name=std::string("hy4_mla_attend_tc_q8")+(directPv?"d":"");
          const bool windowName=!sparse && q8name.rfind("hy4_mla_attend_tc",0)==0;
          static const char *diag=std::getenv("HY4_KV8_DIAG");
          if (diag && *diag && !directPv && q8name.find("draft")==std::string::npos) q8name+=std::string("x")+diag;
          // Default "l": fp32 queries, half probabilities written over the scores, one 32-code stage, 13.9 KB of
          // threadgroup memory (below the BF16 kernel's 16.5 KB); at parity with BF16 on 2-6 row passes in the pass
          // ledger, where the larger-memory variants (h, hq) lost 0.5-1.1 ms on verify blocks (KV8_K.md). HY4_KV8_P=float|half|halfq|mixed|low|lnoskip (benchmark A/B).
          static const std::string pick=[]{const auto *e=std::getenv("HY4_KV8_P"); return std::string(e?e:"");}();
          if (!directPv && !(diag && *diag)) {
            if (pick=="half") q8name+="h";
            else if (pick=="halfq") q8name+="hq";
            else if (pick=="low") q8name+="l";
            else if (pick=="lnoskip") q8name=windowName ? "hy4_mla_attend_tcw_q8ln" : q8name+"ln";
            else if (pick=="mixed") q8name+=q8name.rfind("hy4_mla_attend_tc",0)==0 && sparse ? "hq" : "h";
            else if (pick!="float") q8name=windowName ? "hy4_mla_attend_tcw_q8l" : q8name+"l";
          }
          if (packedKeys) q8name=unpacks && chunkPages<=unpackCapacity ? "hy4_mla_attend_tc_q8l" : "hy4_mla_attend_tc_q8lp";
          attention=q8name.c_str();
        }
        // HY4_ATTEND_G32=1 (A/B): 32 heads a threadgroup and a product (hy4_mla_attend_g32), both formats.
        static const bool g32=[]{const auto *e=std::getenv("HY4_ATTEND_G32"); return e && std::string_view(e)=="1";}();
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
        // Lane-batched (HY4_LANE_BATCH): the default int8 kernels take every request's rows in one dispatch, each row
        // through its lane's page table; the grid is the pass's rows, as the per-request dispatches' sum.
        const std::string_view chosenName(attention);
        if (!unpacks && (!draft || draftLanes()) && !(g32 && heads % 32 == 0) && s == 0 && laneBatched(command, kLaneAttend) &&
            (chosenName == "hy4_mla_attend_tc_q8l" || chosenName == "hy4_mla_attend_tc_q8lp" || chosenName == "hy4_mla_attend_tcw_q8l" ||
             chosenName == "hy4_mla_w1_q8l")) {
          if (uint64_t{laneRows} * splits > uint64_t{splitAttentionRows_} * kAttendSplitsMax)
            throw std::logic_error("Hy4FlashTarget: lane-batched attention past the split scratch");
          Hy4AttendParams q = p;
          q.lane = 0;
          q.rows = laneRows;
          const auto tables = laneTables(sequences, [](const Sequence &x) { return x.pageTable; });
          buffers[3] = tables[0];
          if (!laneTable_) appendLanes(buffers, tables, 1);
          graph.add(std::string(attention) + (laneTable_ ? "_lanes_lt" : "_lanes"), std::move(buffers),
                    {laneRows, heads / 16, splits}, {128, 1, 1});
          graph.parameterAt(kTcAttendBuffers, q);
          if (laneTable_) laneAddresses(graph, tables);
          break;
        }
        if (unpacks) {
          // The request's own table is bound too, for the memory its other pages lie in.
          buffers[3] = unpackedTable_;
          buffers.push_back(sequences[s].pageTable);
          graph.add(attention, std::move(buffers), {tcRows, heads / 16, splits}, {128, 1, 1});
          graph.parameterAt(kTcAttendBuffers, p);
        } else if (!packedKeys && g32 && heads % 32 == 0) {
          graph.add(kvInt8() ? "hy4_mla_g32_q8" : "hy4_mla_g32", std::move(buffers), p,
                    {tcRows, heads / 32, splits}, {256, 1, 1});
        } else
        graph.add(attention, std::move(buffers), p,
                  {tcRows, heads / 16, splits}, {128, 1, 1});
      }
      else if (packs)
        throw std::logic_error("Hy4FlashTarget: a packing layer has no reader for these rows");
      else
        graph.add(std::string("hy4_mla_attend")+kvSuffix(),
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
    static const bool verifyPrefix=[] {
      const auto *value=std::getenv("HY4_EXACT_VERIFY_PREFIX");
      return value && std::string_view(value)=="1";
    }();
    if (!simpleAttention && !draftBegin && (verifyPrefix || sequences.size()>1) && p1Arithmetic() && decodeRows && !shortRows && (rows<=splitAttentionRows_ || tcAttend) && heads%8==0) {
      const uint32_t limit=sparse ? shortAttentionLimit() : std::min(shortAttentionLimit(),layout_.slidingWindow);
      for (uint32_t s=0;s<sequences.size();++s) {
        const auto &seq=sequences[s];
        if (seq.committed>=limit || pastWindow(seq)) continue;
        auto prefix=std::min(seq.rows,limit-static_cast<uint32_t>(seq.committed));
        const Hy4AttendParams p{s,heads,queryWidth,sparse ? 0u : layout_.slidingWindow,
                                place.extent_pages,place.offset,1.0F/std::sqrt(static_cast<float>(HY4_QUERY_HEAD)),
                                0,1,0,0,0};
        graph.add(std::string(seq.committed+prefix<=projection_.shortKeys ? "p1_short16" : "p1_short")+kvSuffix(),
                  {s_.queryLatent,info,seq.pageTable,a.sinks,s_.outputLatent,lanes},
                  p,{prefix,heads/8,1},{256,1,1});
      }
    }
    if (profile) graph.signal(meter_,++meterSerial_,metal::EventStep::Mark::Attention);
    linear(graph, a.gate, s_.normed, s_.gate, rows, act, act);
    HY4_CHECK("gate",s_.gate,heads*HY4_VALUE_DIMS);
    HY4_CHECK("attend",s_.outputLatent,heads*HY4_LATENT);
    if (packs)
      graph.add("hy4_kv_basis_f32", {s_.outputLatent, s_.outputLatent},
                Hy4BasisParams{heads, HY4_LATENT, 0, 0, 1, 0, 0, 0}, {heads, rows, 1}, {64, 1, 1});
    {
      kvbValueProduct(graph,command.chunk.decode,a,rows,heads,edge);
    }
    linear(graph, a.output, s_.heads, s_.x, rows, act, act);
    HY4_CHECK("heads",s_.heads,heads*HY4_VALUE_DIMS);
  }

  // HY4_LANE_BATCH, indexer: a decode pass of several requests in one tile, its rows within the lane score rows, on the
  // decode step kernels (p1_index_step_*).
  bool laneIndex(const Command &command) const {
    return laneBatched(command, kLaneIndex) && command.slot.laneItems && command.chunk.rows <= kLaneScoreRows &&
           matrixIndex_;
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
      if (!laneTable_) {
        appendLanes(b, pendingIn);
        appendLanes(b, tables);
      }
      graph.add(laneTable_ ? "hy4_index_pool_lanes_lt" : "hy4_index_pool_lanes", std::move(b),
                {static_cast<uint32_t>(poolCount), 1, 1}, {HY4_INDEX_DIM, 1, 1});
      graph.parameterAt(4, Hy4LaneIndexParams{static_cast<uint32_t>(poolCount), indexOffset, layout_.normEps, 0});
      if (laneTable_) laneAddresses(graph, pendingIn, &tables);
    }
    if (pendingCount) {
      const auto pendingOut = laneTables(sequences, [&](const Sequence &q) { return view(q.auxiliaryOut, place * pendingBytes); });
      std::vector<MetalBuffer> b{slot.indexKeys, lanes, view(slot.laneItems, poolCount * 16)};
      if (!laneTable_) {
        appendLanes(b, pendingIn);
        appendLanes(b, pendingOut);
      }
      graph.add(laneTable_ ? "hy4_index_pending_lanes_lt" : "hy4_index_pending_lanes", std::move(b),
                {static_cast<uint32_t>(pendingCount), 1, 1}, {HY4_INDEX_DIM, 1, 1});
      graph.parameterAt(3, Hy4LaneIndexParams{static_cast<uint32_t>(pendingCount), 0, 0.0F,
                                              static_cast<uint32_t>(layout_.indexPendingBytes() / 2)});
      if (laneTable_) laneAddresses(graph, pendingIn, &pendingOut, true);
    }
    if (l.batches.empty()) return false;
    const MetalBuffer positions = view(slot.positions, tile.first * 4ull);
    const bool narrow = p1Arithmetic() && rows <= indexNarrowRows();
    if (narrow && !x.query.encoded && !x.query.bias && x.query.inputs == 1024 &&
        x.query.outputs == HY4_INDEX_HEADS * HY4_INDEX_DIM) {
      // p1_index_query1/2/3/4/5/7 exist; 9-16 rows (HY4_INDEX_NARROW) take groups of 4, 2 or 1.
      const uint32_t reuse = rows>1 && rows<=8 && rows%2 ? rows : rows % 4 == 0 ? 4 : rows % 2 == 0 ? 2 : 1;
      graph.add("p1_index_query" + std::to_string(reuse), {x.query.weights, s_.queryNormed, s_.indexQuery},
                {x.query.outputs, rows / reuse, 1}, {32, 1, 1});
    } else linear(graph, x.query, s_.queryNormed, s_.indexQuery, rows, act, "bf16");
    rope(graph, positions, s_.indexQuery, rows, HY4_INDEX_HEADS, HY4_INDEX_HEADS * HY4_INDEX_DIM, HY4_INDEX_DIM,
         HY4_INDEX_DIM - HY4_ROPE_DIMS, true,true);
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
      if (!laneTable_) appendLanes(b, tables, 1);
      graph.add("p1_index_step_" + std::to_string(r) + (laneTable_ ? "_lanes_lt" : "_lanes"), std::move(b),
                {ceilDiv(groups, 64), l.count[r], 1}, {128, 1, 1});
      graph.parameterAt(6, Hy4IndexScoreParams{0, 0, stride, indexOffset, HY4_INDEX_TOP, scale, 0, 0});
      if (laneTable_) laneAddresses(graph, tables);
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
  // lane their scores and selections. Whether it selected (the attention of its rows past the dense ones reads
  // their selections).
  bool addIndexer(CommandGraph &graph, const Command &command, const Tile &tile, const Hy4IndexerWeights &x,
                  uint32_t layer) const {
    const Slot &slot = command.slot;
    const auto &sequences = command.chunk.sequences;
    const uint32_t rows = tile.rows, place = layout_.sparseIndex(layer);
    const uint32_t indexOffset = command.kv.indexOffset(layer);
    const uint64_t poolBytes = uint64_t{HY4_INDEX_POOL_FLOATS} * f32Bytes;
    const MetalBuffer pool = view(s_.indexPool, place * poolBytes, poolBytes);
    const MetalBuffer chunkKeys = slot.indexKeys;
    const MetalBuffer keys = view(chunkKeys, uint64_t{tile.first} * kIndexKeyBytes);
    if (p1Arithmetic() && rows<=indexNarrowRows() && !x.tokenKey.encoded && !x.tokenKey.bias &&
        x.tokenKey.inputs==HY4_HIDDEN && x.tokenKey.outputs==HY4_INDEX_DIM) {
      graph.add("p1_index_key",{x.tokenKey.weights,s_.normed,keys},
                {HY4_INDEX_DIM,rows,1},{32,1,1});
    } else linear(graph, x.tokenKey, s_.normed, keys, rows, act, "bf16");
    norm(graph, keys, keys, x.tokenKeyNorm, rows, HY4_INDEX_DIM, layout_.normEps,0,0,1,0,"bf16_bf16");
    if (laneIndex(command)) return addIndexerLanes(graph, command, tile, x, layer, pool);
    const uint64_t pendingBytes = uint64_t{HY4_INDEX_GROUP} * kIndexKeyBytes;
    // A batch: a lane's rows from row0 of its rows of the tile, the furthest one's own group.
    struct Batch final {
      uint32_t lane, row0, groups, live;
    };
    std::vector<Batch> batches;
    for (uint32_t s = 0; s < sequences.size(); ++s) {
      const Sequence &sequence = sequences[s];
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
      // Its k-th row of the tile sits at first + k; those before group HY4_INDEX_TOP + 1 attend densely.
      const uint32_t count = end - begin, denseEnd = (HY4_INDEX_TOP + 1) * HY4_INDEX_GROUP;
      if (past <= denseEnd) continue;
      for (uint32_t row0 = first >= denseEnd ? 0 : denseEnd - first; row0 < count; row0 += HY4_INDEX_SCORE_ROWS)
        batches.push_back({s, row0, (first + std::min(row0 + HY4_INDEX_SCORE_ROWS, count) - 1) / HY4_INDEX_GROUP,
                           std::min(count - row0, HY4_INDEX_SCORE_ROWS)});
    }
    if (batches.empty()) return false;
    const MetalBuffer positions = view(slot.positions, tile.first * 4ull);
    const MetalBuffer info = view(slot.rows, tile.first * uint64_t{sizeof(Hy4RowInfo)});
    const MetalBuffer lanes = view(slot.lanes, tile.index * uint64_t{kLanes} * sizeof(SplashLaneRows));
    const bool narrow = p1Arithmetic() && rows <= indexNarrowRows();
    if (narrow && !x.query.encoded && !x.query.bias && x.query.inputs == 1024 &&
        x.query.outputs == HY4_INDEX_HEADS * HY4_INDEX_DIM) {
      const uint32_t reuse = command.chunk.decode && rows>1 && rows<=8 && rows%2 ? rows :
                             rows % 4 == 0 ? 4 : rows % 2 == 0 ? 2 : 1;
      graph.add("p1_index_query" + std::to_string(reuse), {x.query.weights, s_.queryNormed, s_.indexQuery},
                {x.query.outputs, rows / reuse, 1}, {32, 1, 1});
    } else linear(graph, x.query, s_.queryNormed, s_.indexQuery, rows, act, "bf16");
    rope(graph, positions, s_.indexQuery, rows, HY4_INDEX_HEADS, HY4_INDEX_HEADS * HY4_INDEX_DIM, HY4_INDEX_DIM,
         HY4_INDEX_DIM - HY4_ROPE_DIMS, true,true);
    if (narrow && !x.headWeight.encoded && !x.headWeight.bias && x.headWeight.inputs == HY4_HIDDEN &&
        x.headWeight.outputs == HY4_INDEX_HEADS) {
      graph.add("p1_index_heads", {x.headWeight.weights, s_.normed, s_.indexWeights},
                {HY4_INDEX_HEADS, rows, 1}, {32, 1, 1});
    } else linear(graph, x.headWeight, s_.normed, s_.indexWeights, rows, act, "bf16");
    // heads^-0.5 x dim^-0.5.
    const float scale = 1.0F / std::sqrt(static_cast<float>(HY4_INDEX_HEADS * HY4_INDEX_DIM));
    const uint32_t stride = indexScoreStride(layout_);
    for (const Batch &b : batches) {
      const MetalBuffer &table = sequences[b.lane].indexTable;
      if (!table) throw std::invalid_argument("a Hy4 lane without its index table");
      if (b.groups > stride) throw std::invalid_argument("a Hy4 row past the indexer's native context");
      const Hy4IndexScoreParams sp{b.lane, b.row0, stride, indexOffset, HY4_INDEX_TOP, scale, 0, 0};
      // Only whole, live row tiles (no padded query reads). A batch belongs
      // to one lane and starts after the dense prefix of that lane.
      const bool matrix = matrixIndex_ && !command.chunk.decode && b.live == HY4_INDEX_SCORE_ROWS;
      const bool step = matrixIndex_ && command.chunk.decode &&
                        (b.live >= 1 && b.live <= 8);
      const auto name = step ? "p1_index_step_" + std::to_string(b.live)
                             : matrix ? "hy4_index_score_prefill" : "hy4_index_score";
      const uint32_t groups = step ? 64u : matrix ? HY4_INDEX_TILE_GROUPS : 32u;
      graph.add(name, {s_.indexQuery, s_.indexWeights, info, lanes, table, s_.indexScores}, sp,
                {ceilDiv(b.groups, groups), step || matrix ? 1u : HY4_INDEX_SCORE_ROWS / 4, 1}, {128, 1, 1});
      const Hy4IndexSelectParams lp{b.lane, b.row0, stride, HY4_INDEX_TOP};
      graph.add("hy4_index_select", {s_.indexScores, info, lanes, s_.indexSelected}, lp,
                {HY4_INDEX_SCORE_ROWS, 1, 1}, {1024, 1, 1});
    }
    return true;
  }

  void addDense(CommandGraph &graph, const Hy4FfnWeights &f, uint32_t rows) const {
    const uint32_t width = f.gate.outputs;
    linear(graph, f.gate, s_.normed, s_.denseGateUp, rows, act, act, 0, 2 * width, 0);
    linear(graph, f.up, s_.normed, s_.denseGateUp, rows, act, act, 0, 2 * width, width);
    const Hy4SwigluParams p{rows, width, 2 * width, 0.0F};
    graph.add("hy4_swiglu", {s_.denseGateUp, s_.denseActivation}, p, {ceilDiv(width, kThreads), rows, 1});
    linear(graph, f.down, s_.denseActivation, s_.x, rows, act, act);
  }

  // The shared expert, unclamped: into branch (layer 1, nothing routed) or the command's shared rows.
  void addShared(CommandGraph &graph, const Hy4FfnWeights &f, const Tile &tile, bool routes, bool withLatent=false) const {
    const uint32_t width = layout_.expertIntermediateSize, rows = tile.rows;
    bool together=withLatent && fullPrecision() && rows<=8 && f.gate.encoded && f.up.encoded &&
        f.routedDown.encoded && !f.gate.bias && !f.up.bias && !f.routedDown.bias &&
        products_.shared(graph,*f.gate.encoded,*f.up.encoded,*f.routedDown.encoded,
                         s_.normed,s_.sharedGateUp,rowsOf(s_.latentRows,tile.first,width,4),rows);
    if (!together) {
      linear(graph, f.gate, s_.normed, s_.sharedGateUp, rows, act, act, 0, 2 * width, 0);
      linear(graph, f.up, s_.normed, s_.sharedGateUp, rows, act, act, 0, 2 * width, width);
    }
    const Hy4SwigluParams p{rows, width, 2 * width, 0.0F};
    graph.add("hy4_swiglu", {s_.sharedGateUp, s_.sharedActivation}, p, {ceilDiv(width, kThreads), rows, 1});
    linear(graph, f.down, s_.sharedActivation,
           routes ? rowsOf(s_.sharedOut, tile.first, layout_.hiddenSize) : s_.branch, rows, act, act);
    if (withLatent && !together) addLatentDown(graph,f,tile);
  }

  // A tile's routes (its rows of the command's chosen experts and weights) and routed latent rows.
  // Routing penalty: whether this command's routes of `layer` take the expert-cache penalty.
  bool biased(const Command &command, uint32_t layer) const {
    return expertBias()>0 && command.chunk.decode && command.chunk.rows<=prefetch::ExpertStore::cycleRows &&
           command.tiles.count()==1 && store_.buffers(layer).addresses;
  }

  void addRouting(CommandGraph &graph, const Hy4FfnWeights &f, const Tile &tile, bool latentDown = true,
                  bool bias = false, uint32_t layer = 0) const {
    const uint32_t rows = tile.rows, topK = layout_.expertsPerToken;
    linear(graph, f.router, s_.normed, s_.routerLogits, rows, act, "f32");
    if (bias) {
      const Hy4RouteBiasParams b{rows, layout_.experts, topK, layout_.expertRoutedScale, expertBias()};
      graph.add("hy4_route_bias",
                {s_.routerLogits, f.routerBias, rowsOf(s_.chosen, tile.first, topK, 4),
                 rowsOf(s_.routeWeights, tile.first, topK, f32Bytes), store_.buffers(layer).addresses,
                 rowsOf(s_.present, layer, layout_.experts, 4), rowsOf(s_.exactChosen, tile.first, topK, 4)},
                b, {rows, 1, 1}, {layout_.experts, 1, 1});
      if (latentDown) addLatentDown(graph, f, tile);
      return;
    }
    const Hy4RouteParams p{rows, layout_.experts, topK, layout_.expertRoutedScale};
    graph.add("hy4_route",
              {s_.routerLogits, f.routerBias, rowsOf(s_.chosen, tile.first, topK, 4),
               rowsOf(s_.routeWeights, tile.first, topK, f32Bytes)},
              p, {rows, 1, 1}, {layout_.experts, 1, 1});
    if (latentDown) addLatentDown(graph, f, tile);
  }

  // A tile's routed latent rows (routed_down of its FFN input).
  void addLatentDown(CommandGraph &graph, const Hy4FfnWeights &f, const Tile &tile) const {
    linear(graph, f.routedDown, s_.normed, rowsOf(s_.latentRows, tile.first, layout_.expertIntermediateSize, 4), tile.rows,
           act, "f32");
  }


#ifdef HY4_TAP
  void capture(CommandGraph &graph,const Command &command,uint32_t layer,std::string_view name,
               MetalBuffer buffer,uint32_t width) const {
    const auto *path=std::getenv("HY4_CAPTURE_SPOTS");
    const auto pos=command.chunk.sequences.front().committed;
    const uint32_t n=command.chunk.rows;
    if (!path) return;
    if (std::getenv("HY4_WIDE_DIAG")) {
        if (pos || n!=128 || n>tileRows_ || layer>1) return;
    } else if (pos>8 || n>8) return;
    if (layer>5 && name!="entry" && name!="ffn" && name!="latent" &&
        name!="combined" && name!="choices" && name!="weights") return;
    constexpr std::string_view stages[]={"entry","streams","norm","qnorm","rope","post","mid","ffn",
                                         "absorbed","attend","gate","heads","cached",
                                         "latent","weights","combined","choices"};
    auto it=std::ranges::find(stages,name);
    if (it==std::end(stages)) return;
    uint32_t stage=uint32_t(it-std::begin(stages));
    graph.host([=]{
        auto file=std::fopen(path,"ab");
        if (!file) throw std::runtime_error("cannot append stage tap");
        const uint32_t hdr[]={layer,n,pos,stage,n*width,mixThreads(),affineKv()?8u:0u};
        bool ok=buffer.contents() && buffer.sizeBytes()>=4ull*n*width &&
                std::fwrite(hdr,4,7,file)==7 && std::fwrite(buffer.contents(),4,n*width,file)==n*width;
        if (std::fclose(file) || !ok) throw std::runtime_error("short stage tap");
    });
  }
#endif

  void layerPass(CommandGraph &graph,const Command &command,uint32_t layer) {
    auto &w=weights_.layers[layer];
    auto &f=w.ffn;
    // On the final tile s_.normed remains live. Routing can leave the
    // independent shared MLP and latent projection for the read interval.
    const bool beside=beside_ && !f.dense;
    [[maybe_unused]] const auto hidden=layout_.hiddenSize;
    const auto k=layout_.expertIntermediateSize, picks=layout_.expertsPerToken;
    for (uint32_t t=0;t<command.tiles.count();++t) {
      auto tile=command.tiles[t];
      current_=streams(command,tile);
      HY4_CHECK("entry",current_,hidden*HY4_STREAMS);
      // HOST 1b (i): after a dense layer no host step waits for this layer's rows; one of its own does.
      if (w.tokenHistory && !t && command.chunk.decode && historyAhead() && layer &&
          (layer!=firstHistoryLayer() || historyFirstAhead()) &&
          weights_.layers[layer-1].ffn.dense)
        graph.host([this,layer]{awaitHistory(layer);});
      if (w.tokenHistory) addTokenHistory(graph,command,tile,*w.tokenHistory,layer);
      HY4_CHECK("streams",current_,hidden*HY4_STREAMS);
      mixNorm(graph,w.attentionHyper,2*HY4_STREAMS,tile,w.inputNorm,s_.x,s_.normed);
      HY4_CHECK("post",post(tile),HY4_STREAMS);
      HY4_CHECK("norm",s_.normed,hidden);
      addAttention(graph,command,tile,w.attention,layer);
      finishBranch(graph,command,tile,layer,"attention",w.attention.postNorm);
      HY4_CHECK("mid",current_,hidden*HY4_STREAMS);
      mixNorm(graph,w.ffnHyper,2*HY4_STREAMS,tile,w.postAttentionNorm,s_.x,s_.normed);
      HY4_CHECK("ffn",s_.normed,hidden);
      if (f.dense) {
        addDense(graph,f,tile.rows);
        finishBranch(graph,command,tile,layer,"dense",f.postNorm);
      } else {
        bool defer=beside && t+1==command.tiles.count();
        if (!defer) addShared(graph,f,tile,true);
        addRouting(graph,f,tile,!defer,biased(command,layer),layer);
      }
    }
    if (f.dense) return;

    // Predict the next router from this layer's streams with the next
    // layer's own mix, normalization, bias and router. No KV writes.
    const auto n=command.chunk.rows;
    const bool cycle=n<=prefetch::ExpertStore::cycleRows;
    // The last layer of a pass forecasts or reads ahead the next pass's
    // first: the store keeps it for that pass and drops it for a decode.
    const bool longChunk=promptAhead_ && !command.chunk.decode && layer+1<layout_.layers &&
        uint64_t(n)*picks>=3ull*layout_.experts;
    // The last tile's residual is still live. Optionally use its router
    // nominations to filter the broad next-layer prompt scan. Nothing
    // about the next strip or its future tokens is assumed known.
    const bool filter=longChunk && promptRouter_;
    const bool speculate=filter || (cycle && (command.chunk.decode?(ahead_ && command.chunk.forecast):promptAhead_) &&
        command.tiles.count()==1 && layer+1<layout_.layers);
    const uint32_t guessRows=filter?command.tiles[command.tiles.count()-1].rows:n;
    const auto wait=speculate && forecast_?++serial_:0;
    auto predict=[&] {
      const auto &future=weights_.layers[layer+1];
      mixNorm(graph,future.ffnHyper,2*HY4_STREAMS,Tile{0,0,guessRows},future.postAttentionNorm,s_.guessX,s_.guessNormed,true);
      linear(graph,future.ffn.router,s_.guessNormed,s_.guessScores,guessRows,act,"f32");
      graph.add("hy4_route",{s_.guessScores,future.ffn.routerBias,s_.guessIds,s_.guessWeights},
                Hy4RouteParams{guessRows,layout_.experts,picks,layout_.expertRoutedScale},{guessRows,1,1},{layout_.experts,1,1});
    };
    if (speculate && !wait) predict();
    // A held command executes only at a partial miss, after addShared.
    // It has no KV or TokenHistory writes. Only the original unweighted
    // resident slots survive into the exact target reduction.
    auto held=runAhead_ && speculate && command.chunk.decode && products_.canSplit(layer,n)
        ?std::make_shared<metal::HeldBuffer>():nullptr;
    const uint32_t stepLayer=std::max(command.firstLayer,1u);
    // HOST 1b (i): the next layer's TokenHistory rows, read since submit, are awaited at the end of this step.
    const uint32_t historyNext=command.chunk.decode && historyAhead() && layer+1<layout_.layers &&
        layout_.tokenHistory(layer+1) ? layer+1 : 0;
    auto load=[this,layer,n,picks,speculate,wait,longChunk,held,guessRows,decode=command.chunk.decode,
                boundary=command.chunk.newPrompt,warm=command.chunk.warmup,stepLayer,historyNext,bias=biased(command,layer)]{
      if (layer==stepLayer) store_.beginStep(decode,boundary,n,warm,stepLayer);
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
      }
#ifdef HY4_TAP
      if (!std::getenv("HY4_WIDE_DIAG")) {
        if (!fullPrecision() || n>8 || !std::getenv("HY4_CAPTURE_ROUTES")) throw std::runtime_error("tap only supports narrow FP32");
        auto file=std::fopen(std::getenv("HY4_CAPTURE_ROUTES"),"ab");
        if (!file) throw std::runtime_error("cannot append route tap");
        uint32_t rec[]={layer,n*picks,n*layout_.hiddenSize};
        bool ok=std::fwrite(rec,4,3,file)==3 && std::fwrite(s_.chosen.contents(),4,rec[1],file)==rec[1] &&
                std::fwrite(s_.normed.contents(),4,rec[2],file)==rec[2];
        if (std::fclose(file) || !ok) throw std::runtime_error("short route tap");
      }
#endif
      auto selected=std::span(contents<uint32_t>(s_.chosen),n*picks);
      auto name=[&](bool sure) {
        if (wait && forecast_.value()<wait) {
          const auto limit=AwakeClock::now()+std::chrono::seconds(2);
          while (forecast_.value()<wait) {
            if (AwakeClock::now()>=limit) throw std::runtime_error("forecast signal timed out");
            std::this_thread::yield();
          }
        }
        store_.predict(layer+1,{contents<uint32_t>(s_.guessIds),guessRows*picks},
                       {contents<float>(s_.guessWeights),guessRows*picks},
                       {contents<float>(s_.guessScores),guessRows*layout_.experts},
                       {contents<float>(weights_.layers[layer+1].ffn.routerBias),layout_.experts},sure);
      };
      bool ran=false;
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
          // STALL: a wide split part groups on the host like the missing part.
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
          name(true);
          ran=true;
        });
        if (!ran) held->discard();
        selected={late,selected.size()};
      } else store_.route(layer,selected);
      if (products_.hostGroups(n)) products_.groupRoutes(store_,layer,selected);
      if (speculate && !ran) name(false);
      if (longChunk && !speculate) store_.readBlockAhead(layer+1);
      if (historyNext) awaitHistory(historyNext);
    };
    std::function<void(const metal::HostStepTiming &)> timed;
    if (store_.ledger) timed=[this,layer](const auto &t){store_.annotate(layer,t);};
    const auto mode=cycle && awake_?metal::HostStepGpu::Awake:metal::HostStepGpu::Idle;
    if (beside || wait) {
      auto writes=store_.writes();
      if (products_.hostGroups(n)) writes.push_back(products_.routeGroups());
      if (held) { writes.push_back(s_.earlyIds); writes.push_back(s_.lateIds); }
      graph.host(load,timed,mode,{},[&] {
        if (wait) {
          predict();
          graph.besideSignal(forecast_,wait);
        }
        if (beside) addShared(graph,f,command.tiles[command.tiles.count()-1],true,true);
      },std::move(writes));
    } else graph.host(load,timed,mode);
    if (held) graph.held(held,[&] {
      const auto tile=command.tiles[0];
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
      predict();
      current_=original;
    });
    for (uint32_t t=0;t<command.tiles.count();++t) {
      auto tile=command.tiles[t];
      current_=streams(command,tile);
#ifdef HY4_TAP
      HY4_CHECK("latent",s_.latentRows,k);
      HY4_CHECK("weights",s_.routeWeights,picks);
      HY4_CHECK("choices",s_.chosen,picks);
#endif
      products_.experts(graph,store_,layer,held?s_.lateIds:rowsOf(s_.chosen,tile.first,picks,4),
                        rowsOf(s_.routeWeights,tile.first,picks,4),rowsOf(s_.latentRows,tile.first,k,4),
                        s_.combined,tile.rows,products_.hostGroups(n),{},
                        held?s_.earlySlots:MetalBuffer{});
      HY4_CHECK("combined",s_.combined,k);
      linear(graph,f.routedUp,s_.combined,s_.routed,tile.rows,"f32",act);
      finishBranch(graph,command,tile,layer,"routed",f.postNorm,true);
    }
  }

  // gather (HY4_DRAFT_EMBED default on: a batched draft's rows): the block gather below at any row count and stream
  // count, each distinct 128-token block decoded once (p1_embed_column) and every row selected from it
  // (p1_embed_select: p1_embed_row's sum, in its order).
  void embed(CommandGraph &graph,const MetalBuffer &ids,const MetalBuffer &dst,uint32_t rows,uint32_t streams,
             bool gather=false) {
    const auto &w=*weights_.embedding.encoded;
    const auto &a=*w.matrix;
    if (p1Arithmetic()) {
      // Reuse a product buffer before the layer loop. The two passes
      // handle the same columns at any chunk size, with no extra claim.
      uint32_t capacity=s_.output.sizeBytes()/(4ull*a.blockIn*a.in);
      if (!capacity || a.blockIn!=128 || a.in%a.blockIn)
        throw std::invalid_argument("P1i embedding geometry");
      const std::array<uint32_t,6> p{a.in,a.out,a.n,a.mult,a.mask,streams};
      if (((gather && rows<=slot_.capacity) || (gatherFrom_ && rows>=gatherFrom_ && streams==HY4_STREAMS)) &&
          a.blockOut==a.blockIn) {
        // Only host-submitted token IDs are available before submission.
        // The column transform depends on the embedding block alone.
        // Group the input, materialize each block once, then scatter rows
        // directly into the streams in their original request order.
        using Select=std::array<uint32_t,4>;
        auto *tokens=contents<uint32_t>(ids);
        auto *blocks=tokens+slot_.capacity;
        const uint32_t selections=2*slot_.capacity*4;
        auto *pick=reinterpret_cast<Select *>(tokens+slot_.capacity*2);
        for (uint32_t j=0;j<rows;++j) {
          if (tokens[j]>=a.out) throw std::invalid_argument("invalid embedding ID");
          pick[j]={tokens[j]/a.blockOut,tokens[j],j,0};
        }
        std::sort(pick,pick+rows);
        for (uint32_t first=0,b=0;first<rows;) {
          uint32_t start=b,end=first;
          while (end<rows && b-start<capacity) {
            const uint32_t block=pick[end][0];
            blocks[b]=pick[end][1];
            do pick[end++][3]=b-start; while (end<rows && pick[end][0]==block);
            ++b;
          }
          graph.add("p1_embed_column",{view(ids,4ull*(slot_.capacity+start)),w.tiles,s_.output},p,
                    {a.in/a.blockIn,a.blockIn,b-start},{a.blockIn,1,1});
          graph.add("p1_embed_select",{view(ids,selections+sizeof(Select)*first),s_.output,w.suh,w.svh,dst},p,
                    {a.in/a.blockIn,end-first,1},{a.blockIn,1,1});
          first=end;
        }
        return;
      }
      for (uint32_t j=0;j<rows;j+=capacity) {
        uint32_t r=std::min(rows-j,capacity);
        auto sel=view(ids,j*4ull);
        graph.add("p1_embed_column",{sel,w.tiles,s_.output},p,
                  {a.in/a.blockIn,a.blockIn,r},{a.blockIn,1,1});
        graph.add("p1_embed_row",{sel,s_.output,w.suh,w.svh,rowsOf(dst,j,a.in*streams)},p,
                  {a.in/a.blockIn,r,1},{a.blockIn,1,1});
      }
      return;
    }
    graph.add("f4s_embed",{ids,w.tiles,w.suh,w.svh,dst},
              std::array<uint32_t,6>{a.in,a.out,a.n,a.mult,a.mask,streams},
              {a.in/a.blockIn,rows,1},{a.blockIn,1,1});
  }

  // DFly2 reads the selected target layers. Its local keys are in the
  // uncommitted tail of those pages, overwritten by the verifier.
  void draft(CommandGraph &graph,const kv::PageStorage &kv,const Sequence &seq,
             uint32_t anchor,const MetalBuffer &previous,const MetalBuffer &predictions,
             const MetalBuffer &logits,bool retainDraftLogits) {
    // The cap applies to committed keys only. All causal rows from this
    // proposal block remain visible. Keep absolute positions and KV writes.
    // Sharing takes precedence over the independent recency experiment
    // (including any trial window requested by the online chooser).
    const uint32_t width=seq.draftLists ? 0 : model::StepCosts::draftWindow();
    const uint32_t draftBegin=width && width<seq.committed ? seq.committed-width : 0;
    const auto mode=draftMode(backend_.capabilities());
    const auto &d=weights_.draft;
    uint32_t n=seq.rows,h=layout_.hiddenSize;
    if (n<2 || n>d.block || n>SPLASH_TARGET_VERIFY_ROWS || n>tileRows_ ||
        predictions.sizeBytes()<8ull*(n-1) ||
        (retainDraftLogits && logits.sizeBytes()<4ull*layout_.vocabularySize*(n-1)))
        throw std::invalid_argument("DFly2 rows");
    auto *ids=contents<uint32_t>(slot_.embedRows);
    ids[0]=anchor;
    std::fill_n(ids+1,n-1,d.mask);
    const float eps=layout_.normEps;
    auto add=[&](MetalBuffer a,MetalBuffer b,MetalBuffer dst,uint32_t rows) {
        graph.add("hy4_add",{a,b,dst},Hy4AddParams{rows,h,0,0},{ceilDiv(h/4,kThreads),rows,1});
    };
    auto swiglu=[&](const Hy4FfnWeights &f,MetalBuffer input,uint32_t rows) {
        auto width=f.gate.outputs;
        linear(graph,f.gate,input,s_.denseGateUp,rows,act,act,0,2*width,0);
        linear(graph,f.up,input,s_.denseGateUp,rows,act,act,0,2*width,width);
        Hy4SwigluParams p{rows,width,2*width,0.f};
        graph.add("hy4_swiglu",{s_.denseGateUp,s_.denseActivation},p,{ceilDiv(width,kThreads),rows,1});
        linear(graph,f.down,s_.denseActivation,s_.x,rows,act,act);
    };
    graph.add("hy4_dfly_rows",{slot_.rows,slot_.positions,slot_.lanes},
              Hy4AddParams{seq.committed,n,0,0},{1,1,1},{32,1,1});
    auto x=slot_.streams;
    // DFly has exactly one anchor and n-1 identical masks. Construct the
    // mask once and let the existing row transform replicate it. Keep the
    // unmodified anchor for the first hidden correction.
    const bool draftFast = p1Arithmetic() && fullPrecision() && draftKernels_.reuseMask;
    if (draftFast && n > 2) {
        embed(graph,slot_.embedRows,x,1,1);
        embed(graph,view(slot_.embedRows,4),rowsOf(x,1,h),1,n-1);
        const uint64_t bytes=uint64_t(h)*activationBytes();
        const StateCodecParams p{bytes,bytes,0,uint32_t(bytes/16),0};
        graph.add("state_copy",{x,s_.guessNormed},p,
                  {ceilDiv(p.threads_per_layer,kThreads),1,1},{kThreads,1,1});
    } else {
        embed(graph,slot_.embedRows,x,n,1);
        embed(graph,slot_.embedRows,s_.guessNormed,1,1);
    }
    auto right=rowsOf(s_.guessX,1,h);
    norm(graph,x,s_.guessX,d.eNorm,1,h,eps);
    norm(graph,previous,right,d.hNorm,1,h,eps);
    linear(graph,d.fusion,s_.guessX,s_.x,1,act,act);
    graph.add("hy4_gated_add",{x,s_.x,d.gate,x},Hy4AddParams{1,h,0,0},{ceilDiv(h/4,kThreads),1,1});
    Chunk chunk{{&seq,1},n,true};
    Command command{chunk,slot_,kv,{n,tileRows_,stripRows_}};
    for (auto &layer:d.layers) {
        norm(graph,x,s_.normed,layer.inputNorm,n,h,eps);
        addAttention(graph,command,{0,0,n},layer.attention,layer.target,true,draftBegin);
        norm(graph,s_.x,s_.branch,layer.attention.postNorm,n,h,layout_.normEps);
        add(x,s_.branch,x,n);
        norm(graph,x,s_.normed,layer.postNorm,n,h,eps);
        swiglu(layer.mlp,s_.normed,n);
        add(x,s_.x,x,n);
    }
    norm(graph,rowsOf(x,1,h),s_.headNormed,d.finalNorm,n-1,h,eps);
    // Experimental DFly2-only shortlist. A zero limit preserves the full path.
    constexpr uint32_t panels=944,stride=4724;
    constexpr uint32_t counters=5*stride*4,winnerOffset=counters+24*4;
    const char *setting=std::getenv("HY4_DRAFT_SHORTLIST");
    const char *units=std::getenv("HY4_DRAFT_SHORTLIST_UNIT");
    uint32_t keep=0,unit=1;
    if (!retainDraftLogits && setting && *setting && std::string_view(setting)!="0" && n>2) {
        if (units && *units && std::string_view(units)!="1") {
            if (std::string_view(units)=="32") unit=32;
            else if (std::string_view(units)=="128") unit=128;
            else throw std::invalid_argument("DFly shortlist ranking unit");
        }
        for(uint32_t k:{8u,16u,32u,64u,128u,256u,288u,352u,512u,1024u,2048u,4096u,8192u})
            if(std::to_string(k)==setting)keep=k;
        if (!keep || keep>layout_.vocabularySize/unit)
            throw std::invalid_argument("DFly shortlist size");
        if (!p1Arithmetic() || !fullPrecision() || n>6 || h!=3072 ||
            layout_.vocabularySize!=128*panels || !weights_.lmHead.encoded ||
            weights_.lmHead.encoded->matrix->blockOut!=128 ||
            weights_.lmHead.encoded->matrix->n!=64 ||
            logits.sizeBytes()<4ull*(n-1)*layout_.vocabularySize ||
            s_.output.sizeBytes()<4ull*h*128 || s_.normed.sizeBytes()<winnerOffset+panels*8)
            throw std::invalid_argument("DFly shortlist requires F4s P1 and block logits");
        const auto &w=*weights_.lmHead.encoded;
        const auto &a=*w.matrix;
        constexpr uint32_t chunk[]{0,3072,1536,1024,1024,768};
        graph.add("trunk/draft_batch_"+std::to_string(n-1),
                  {s_.headNormed,w.tiles,w.suh,w.svh,logits,s_.denseActivation,s_.queryNormed},
                  std::array<uint32_t,8>{h,a.out,h,1,chunk[n-1],4,unit,n-1},
                  {panels,1,1},{256,1,1});
        graph.specialize(std::array<uint32_t,4>{a.rateCode(),a.mult,a.mask,a.blockOut});
        graph.add("trunk/draft_pick",{logits,s_.normed},
                  std::array<uint32_t,4>{a.out,keep,unit,stride},{n-1,1,1},{1024,1,1});
    }
    for (uint32_t j=0;j<n-1;++j) {
        auto hj=rowsOf(s_.headNormed,j,h);
        norm(graph,hj,s_.guessX,d.hiddenNorm,1,h,eps);
        norm(graph,s_.guessNormed,right,d.embedNorm,1,h,eps);
        swiglu(d.correction,s_.guessX,1);
        add(hj,s_.x,s_.x,1);
        if (keep) {
            const auto &w=*weights_.lmHead.encoded;
            const auto &a=*w.matrix;
            const auto &e=*weights_.embedding.encoded;
            const auto &b=*e.matrix;
            auto list=view(s_.normed,4*stride*j,4*stride);
            auto winners=view(s_.normed,winnerOffset,8*panels);
            const bool more=j+2<n;
            graph.add("trunk/draft_gather",
                      {s_.x,w.tiles,w.suh,w.svh,logits,s_.denseActivation,s_.queryNormed,list,winners},
                      std::array<uint32_t,8>{h,a.out,h,1,h,4,unit,1},
                      {std::min(panels,keep),1,1},{256,1,1});
            graph.specialize(std::array<uint32_t,4>{a.rateCode(),a.mult,a.mask,a.blockOut});
            graph.add("draft_feedback",{list,winners,view(predictions,8ull*j,8),e.tiles,e.suh,e.svh,
                                         s_.output,s_.guessNormed,view(s_.normed,counters,96)},
                      std::array<uint32_t,6>{b.in,b.out,b.n,b.mult,b.mask,uint32_t(more)},
                      {more?24u:1u,more?128u:1u,1},{128,1,1});
            if (usesConfidence(mode))
                linear(graph,d.confidence,s_.x,view(predictions,8ull*j+4,4),1,act,"f32");
            continue;
        }
        // A serial check can retain each corrected projection until the
        // host has measured its distribution. The verifier overwrites it.
        auto scores=retainDraftLogits ? rowsOf(logits,j,layout_.vocabularySize,4) : logits;
        linear(graph,weights_.lmHead,s_.x,scores,1,act,"f32");
        auto id=view(predictions,8ull*j,8);
        const uint32_t blocks=ceilDiv(layout_.vocabularySize,512);
        if (draftFast && mode!=DraftMode::Full && uint64_t(blocks)*8<=s_.output.sizeBytes()) {
            graph.add("hy4_best_blocks",{scores,s_.output},Hy4AddParams{1,layout_.vocabularySize,0,0},
                      {blocks,1,1},{32,1,1});
            graph.add("hy4_best_finish",{s_.output,id},Hy4AddParams{1,blocks,0,0},{1,1,1},{32,1,1});
        } else {
            graph.add(mode==DraftMode::Full?"hy4_argmax":"hy4_best_id",
                      {scores,id},Hy4AddParams{1,layout_.vocabularySize,0,0},{1,1,1});
        }
        // The next correction reads only the first word (draft ID).
        // Reuse the second word for the file's conditional confidence.
        if (usesConfidence(mode))
            linear(graph,d.confidence,s_.x,view(predictions,8ull*j+4,4),1,act,"f32");
        if (j+2<n) embed(graph,id,s_.guessNormed,1,1);
    }
  }

  // DRAFT (HY4_DRAFT_BATCH=1): the DFly2 blocks of several lanes in one forward. Rows of all lanes go through
  // the embedding, the drafter layers (each lane's rows tagged by the lane table: own positions, KV pages and
  // index lists, as a target decode pass) and the final norm together; the slot-0 fusion and each correction
  // step run all lanes that still have a proposal at that step as the rows of one product, so the correction
  // and head weights are read once a step instead of once a lane. Per row the arithmetic is the one-lane
  // draft's; only the row count of each product changes. Lanes are ordered by block length (longest first) so
  // the lanes of a step are a prefix. Returns false, leaving the graph untouched, when the lanes cannot share
  // one forward (then the caller drafts lane by lane).
  bool draftBatch(CommandGraph &graph,const kv::PageStorage &kv,std::span<DraftLane> lanes,
                  const MetalBuffer &logits,bool retain) {
    const auto &d=weights_.draft;
    const uint32_t h=layout_.hiddenSize,v=layout_.vocabularySize;
    const uint32_t count=uint32_t(lanes.size());
    if (count<2 || count>kLanes) return false;
    if (const char *e=std::getenv("HY4_DRAFT_SHORTLIST"); e && *e && std::string_view(e)!="0") return false;
    std::vector<uint32_t> order(count);
    for (uint32_t k=0;k<count;++k) order[k]=k;
    std::stable_sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b) {
      return lanes[a].window->rows>lanes[b].window->rows;
    });
    std::vector<Sequence> seqs;
    seqs.reserve(count);
    uint32_t total=0,proposals=0;
    const bool lists=bool(lanes[0].window->draftLists);
    const uint32_t dense=HY4_INDEX_LIST*HY4_INDEX_GROUP;
    const bool useLists=lists && lanes[0].window->committed>dense;
    for (uint32_t k=0;k<count;++k) {
      const DraftLane &lane=lanes[order[k]];
      Sequence q=*lane.window;
      const uint32_t n=q.rows;
      if (n<2 || n>d.block || n>SPLASH_TARGET_VERIFY_ROWS || lane.predictions.sizeBytes()<8ull*(n-1))
        throw std::invalid_argument("DFly2 rows");
      // One attention form for the whole forward: every lane shares or none does, all on the same side of the
      // dense prefix, and no recency window (whose first key differs by lane).
      if (bool(q.draftLists)!=lists || (lists && (q.committed>dense)!=useLists)) return false;
      const uint32_t width=q.draftLists ? 0 : model::StepCosts::draftWindow();
      if (width && width<q.committed) return false;
      q.rowBegin=total;
      total+=n;
      proposals+=n-1;
      seqs.push_back(q);
    }
    if (total>tileRows_ || 2*count>tileRows_ || (retain && logits.sizeBytes()<4ull*v*proposals) ||
        logits.sizeBytes()<4ull*v*count)
      return false;
    const auto mode=draftMode(backend_.capabilities());
    const float eps=layout_.normEps;
    // Host inputs (the slot is idle: the previous pass and any earlier proposal have completed). Each row as
    // hy4_dfly_rows writes it for one lane: position and slot anchor + j, keys before the anchor and the
    // block's rows up to itself; the anchors' IDs again after the rows for the first correction's embedding.
    auto *info=contents<Hy4RowInfo>(slot_.rows);
    auto *positions=contents<uint32_t>(slot_.positions);
    auto *ids=contents<uint32_t>(slot_.embedRows);
    auto *laneRows=contents<SplashLaneRows>(slot_.lanes);
    for (uint32_t k=0;k<count;++k) {
      const Sequence &q=seqs[k];
      const uint32_t anchor=uint32_t(q.committed);
      for (uint32_t j=0;j<q.rows;++j) {
        // lane: the row's sequence (HY4_DRAFT_LANES: lane-batched kernels pick its page table by it).
        info[q.rowBegin+j]={anchor+j,anchor+j,anchor,anchor,(2u<<j)-1,k,0,0};
        positions[q.rowBegin+j]=anchor+j;
        ids[q.rowBegin+j]=j ? d.mask : lanes[order[k]].anchor;
      }
      ids[total+k]=lanes[order[k]].anchor;
    }
    for (uint32_t s=0;s<kLanes;++s)
      laneRows[s]=s<count ? SplashLaneRows{seqs[s].rowBegin,seqs[s].rows} : SplashLaneRows{0,0};
    auto add=[&](MetalBuffer a,MetalBuffer b,MetalBuffer dst,uint32_t rows) {
      graph.add("hy4_add",{a,b,dst},Hy4AddParams{rows,h,0,0},{ceilDiv(h/4,kThreads),rows,1});
    };
    auto swiglu=[&](const Hy4FfnWeights &f,MetalBuffer input,uint32_t rows) {
      auto width=f.gate.outputs;
      linear(graph,f.gate,input,s_.denseGateUp,rows,act,act,0,2*width,0);
      linear(graph,f.up,input,s_.denseGateUp,rows,act,act,0,2*width,width);
      Hy4SwigluParams p{rows,width,2*width,0.f};
      graph.add("hy4_swiglu",{s_.denseGateUp,s_.denseActivation},p,{ceilDiv(width,kThreads),rows,1});
      linear(graph,f.down,s_.denseActivation,s_.x,rows,act,act);
    };
    auto x=slot_.streams;
    if (draftEmbedForm && p1Arithmetic() && total+count<=slot_.capacity) {
      // HY4_DRAFT_EMBED, default on: rows and anchors in one gather (rows past `total` of the streams are free
      // scratch here), then the anchors' rows copied to the first correction's input.
      embed(graph,slot_.embedRows,x,total+count,1,true);
      const uint64_t bytes=uint64_t(h)*count*activationBytes();
      const StateCodecParams p{bytes,bytes,0,uint32_t(bytes/16),0};
      graph.add("state_copy",{rowsOf(x,total,h),s_.guessNormed},p,
                {ceilDiv(p.threads_per_layer,kThreads),1,1},{kThreads,1,1});
    } else {
      embed(graph,slot_.embedRows,x,total,1);
      embed(graph,view(slot_.embedRows,4ull*total),s_.guessNormed,count,1);
    }
    // Slot-0 fusion: lane k's [eNorm(anchor row), hNorm(previous)] is row k of guessX (2h wide).
    for (uint32_t k=0;k<count;++k) {
      norm(graph,rowsOf(x,seqs[k].rowBegin,h),rowsOf(s_.guessX,2*k,h),d.eNorm,1,h,eps);
      norm(graph,lanes[order[k]].previous,rowsOf(s_.guessX,2*k+1,h),d.hNorm,1,h,eps);
    }
    linear(graph,d.fusion,s_.guessX,s_.x,count,act,act);
    for (uint32_t k=0;k<count;++k) {
      auto row=rowsOf(x,seqs[k].rowBegin,h);
      graph.add("hy4_gated_add",{row,rowsOf(s_.x,k,h),d.gate,row},Hy4AddParams{1,h,0,0},{ceilDiv(h/4,kThreads),1,1});
    }
    Chunk chunk{seqs,total,true};
    Command command{chunk,slot_,kv,{total,tileRows_,stripRows_}};
    for (auto &layer:d.layers) {
      norm(graph,x,s_.normed,layer.inputNorm,total,h,eps);
      addAttention(graph,command,{0,0,total},layer.attention,layer.target,true,0);
      norm(graph,s_.x,s_.branch,layer.attention.postNorm,total,h,layout_.normEps);
      add(x,s_.branch,x,total);
      norm(graph,x,s_.normed,layer.postNorm,total,h,eps);
      swiglu(layer.mlp,s_.normed,total);
      add(x,s_.x,x,total);
    }
    // Every row's final norm (the anchors' are unused); headNormed row = x row.
    norm(graph,x,s_.headNormed,d.finalNorm,total,h,eps);
    for (auto &lane:lanes) lane.logitRows.clear();
    const uint32_t steps=seqs[0].rows-1;
    const uint32_t blocks=ceilDiv(v,512);
    const bool draftFast=p1Arithmetic() && fullPrecision() && draftKernels_.reuseMask;
    for (uint32_t j=0,base=0;j<steps;++j) {
      uint32_t live=0;
      while (live<count && seqs[live].rows-1>j) ++live;
      for (uint32_t k=0;k<live;++k)
        norm(graph,rowsOf(s_.headNormed,seqs[k].rowBegin+1+j,h),rowsOf(s_.guessX,2*k,h),d.hiddenNorm,1,h,eps);
      norm(graph,s_.guessNormed,rowsOf(s_.guessX,1,h),d.embedNorm,live,h,eps,0,2*h);
      swiglu(d.correction,s_.guessX,live);
      for (uint32_t k=0;k<live;++k) {
        auto row=rowsOf(s_.x,k,h);
        add(rowsOf(s_.headNormed,seqs[k].rowBegin+1+j,h),row,row,1);
      }
      auto scores=retain ? rowsOf(logits,base,v,4) : logits;
      linear(graph,weights_.lmHead,s_.x,scores,live,act,"f32");
      for (uint32_t k=0;k<live;++k) {
        DraftLane &lane=lanes[order[k]];
        if (retain) lane.logitRows.push_back(base+k);
        auto rowScores=rowsOf(scores,k,v,4);
        auto id=view(lane.predictions,8ull*j,8);
        auto tmp=view(s_.output,8ull*blocks*k);
        if (draftFast && mode!=DraftMode::Full && uint64_t(blocks)*8*count<=s_.output.sizeBytes()) {
          graph.add("hy4_best_blocks",{rowScores,tmp},Hy4AddParams{1,v,0,0},{blocks,1,1},{32,1,1});
          graph.add("hy4_best_finish",{tmp,id},Hy4AddParams{1,blocks,0,0},{1,1,1},{32,1,1});
        } else {
          graph.add(mode==DraftMode::Full?"hy4_argmax":"hy4_best_id",
                    {rowScores,id},Hy4AddParams{1,v,0,0},{1,1,1});
        }
        if (usesConfidence(mode))
          linear(graph,d.confidence,rowsOf(s_.x,k,h),view(lane.predictions,8ull*j+4,4),1,act,"f32");
        if (j+2<seqs[k].rows) embed(graph,id,rowsOf(s_.guessNormed,k,h),1,1);
      }
      base+=live;
    }
    return true;
  }

  // Layers [first, end) of the chunk. A prompt command may run in passes
  // (Splash's Runtime::prefillAsync): the first pass embeds its rows, the
  // last collapses them into hidden and logits, and the rows' streams and
  // inputs stay in prefill memory between passes.
  void forward(CommandGraph &graph,const Chunk &chunk,const kv::PageStorage &kv,
               const MetalBuffer &hidden,const MetalBuffer &logits,bool all,bool deferInputs=false,
               uint32_t first=0,uint32_t last=UINT32_MAX) {
    const uint32_t stop=std::min(last,layout_.layers);
    if (first>=stop || (chunk.decode && (first || stop!=layout_.layers)))
      throw std::invalid_argument("Hy4 pass layers");
    Slot &slot=chunk.decode ? slot_ : prefill_;
    if (!chunk.rows || chunk.rows>slot.capacity || chunk.sequences.empty() ||
        chunk.sequences.size()>kLanes) throw std::invalid_argument("Hy4 chunk dimensions");
    uint32_t end=0;
    for (auto &seq:chunk.sequences) {
      if (seq.rowBegin!=end || !seq.rows || seq.rows>chunk.rows-end ||
          seq.committed>layout_.nativeContextTokens || seq.rows>layout_.nativeContextTokens-seq.committed)
        throw std::invalid_argument("Hy4 chunk interval");
      end+=seq.rows;
    }
    auto h=layout_.hiddenSize,v=layout_.vocabularySize;
    uint32_t count=all?chunk.rows:chunk.sequences.size();
    if (end!=chunk.rows || hidden.sizeBytes()<uint64_t(activationBytes())*h*count || logits.sizeBytes()<4ull*v*count)
      throw std::invalid_argument("Hy4 chunk storage");
    Command command{chunk,slot,kv,{chunk.rows,tileRows_,stripRows_},first,stop};
    if (!first) {
#ifdef HY4_COMPARE_ROWS
      check_.begin(chunk);
#endif
      if (!deferInputs) preparePrefill(command);
      embed(graph,slot.embedRows,slot.streams,chunk.rows,HY4_STREAMS);
    } else if (!chunk.decode) stageHistory(command);
    const double encodeStart=prepTiming()?prepNow():0;
    for (uint32_t i=first;i<stop;++i) layerPass(graph,command,i);
    if (prepTiming() && !chunk.decode)
      std::fprintf(stderr,"MEASURED prepare encode rows %u layers %u-%u ms %.3f\n",chunk.rows,first,stop,prepNow()-encodeStart);
    if (stop!=layout_.layers) return;
    auto collapse=[&](uint32_t first,uint32_t rows,uint32_t output) {
      Tile tile{0,first,rows};
      current_=streams(command,tile);
      auto normed=rowsOf(hidden,output,h);
      mixNorm(graph,weights_.head,HY4_STREAMS,tile,weights_.finalNorm,s_.x,normed);
      linear(graph,weights_.lmHead,normed,rowsOf(logits,output,v,4),rows,act,"f32");
    };
    if (all) {
      for (uint32_t i=0;i<command.tiles.count();++i) {
        auto tile=command.tiles[i];
        collapse(tile.first,tile.rows,tile.first);
      }
    } else {
      uint32_t j=0;
      for (auto &seq:chunk.sequences) collapse(seq.rowBegin+seq.rows-1,1,j++);
    }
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
    const auto envNumber=[](const char *name,uint32_t fallback) {
      const char *v=std::getenv(name);
      return v && *v ? uint32_t(std::strtoul(v,nullptr,10)) : fallback;
    };
    // HY4_CALIB_MAX_ROWS bounds the measured range (check runs); rows past it keep the rule.
    const uint32_t R=std::min<uint32_t>({maxRows,KT::kMaxRows,tileRows_,envNumber("HY4_CALIB_MAX_ROWS",KT::kMaxRows)});
    const uint32_t reps=std::max(1u,envNumber("HY4_CALIB_REPS",3));
    const uint32_t samples=std::max(1u,envNumber("HY4_CALIB_SAMPLES",2));
    // A timed run repeats its work until it holds about HY4_CALIB_RUN_US of GPU time (default 300, at most 16
    // repeats): the GPU stays busy across the run and the submit cost is shared.
    const double runMs=envNumber("HY4_CALIB_RUN_US",300)/1000.0;
    // The rows measured: every count to 16 (the common range), then every 4 to 32 and every 8 past it, and the
    // largest; a count between two measured ones takes the lower one's choice (checked again where it is used).
    std::vector<uint32_t> ladder;
    for (uint32_t r=1;r<=R;r+=r<16?1:r<32?4:8) ladder.push_back(r);
    if (ladder.empty() || ladder.back()!=R) ladder.push_back(R);
    uint32_t inner=1;
    const bool log=envNumber("HY4_CALIB_LOG",1)!=0;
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
    forEachScratch(layout_,tileRows_,[&](MetalBuffer Scratch::*field,Placed){ if (s_.*field) planned.push_back(&(s_.*field)); });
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
      if (log && c.size()>1) {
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
              products_.linear(g,*w.encoded,x,dst,rows,false);
              return true;
            };
            if (u.site==1) {
              if (!(fullPrecision() && rows<=8 && products_.queryKV(g,*u.pair->encoded,*u.w->encoded,x,y,y2,rows)))
                if (!lin(*u.pair,y) || !lin(*u.w,y2)) return false;
            } else if (u.site==2) {
              if (!(fullPrecision() && rows<=8 && products_.shared(g,*u.w->encoded,*u.pair->encoded,*u.third->encoded,x,y2,y,rows)))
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
            products_.linear(work.back(),*u.w->encoded,x,y,rows,false);
          }
          return true;
        };
        record(key,rows,decide(key,rows,{0,1,2,3},build,0,submitAll(build),true));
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
          record(KT::kvbKey(),rows,decide(KT::kvbKey(),rows,{0,1,2,3},build,0,submitAll(build),true));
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
      const uint32_t pool=std::min<uint32_t>(envNumber("HY4_CALIB_EXPERT_POOL",128),layout_.experts);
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
void Target::draft(CommandGraph &g,const kv::PageStorage &kv,const Sequence &seq,uint32_t anchor,
                   const MetalBuffer &previous,const MetalBuffer &predictions,const MetalBuffer &logits,
                   bool retainDraftLogits) {
  impl_->draft(g,kv,seq,anchor,previous,predictions,logits,retainDraftLogits);
}
bool Target::draftBatch(CommandGraph &g,const kv::PageStorage &kv,std::span<DraftLane> lanes,
                        const MetalBuffer &logits,bool retainDraftLogits) {
  return impl_->draftBatch(g,kv,lanes,logits,retainDraftLogits);
}
void Target::forward(CommandGraph &graph,const Chunk &chunk,const kv::PageStorage &kv,
                     const MetalBuffer &hidden,const MetalBuffer &logits,bool allRows,
                     uint32_t firstLayer,uint32_t endLayer) {
  impl_->forward(graph,chunk,kv,hidden,logits,allRows,false,firstLayer,endLayer);
}
metal::EncodedCommand Target::encodeNext(const Chunk &chunk,const kv::PageStorage &kv,
                                         const MetalBuffer &hidden,const MetalBuffer &logits) {
#if defined(HY4_COMPARE_ROWS) || defined(HY4_TAP)
  return {};
#else
  // HY4_ENCODE_AHEAD_LANES=1: also a pass of several lanes, one row each (Runtime::submit).
  static const bool lanes=[]{const char *e=std::getenv("HY4_ENCODE_AHEAD_LANES"); return e && std::string_view(e)=="1";}();
  if (!chunk.decode || (chunk.sequences.size()!=1 && !(lanes && chunk.rows==chunk.sequences.size())) ||
      (impl_->gatherFrom_ && chunk.rows>=impl_->gatherFrom_)) return {};
  CommandGraph graph;
  impl_->forward(graph,chunk,kv,hidden,logits,true,true);
  return impl_->backend_.encodeNext(graph.command());
#endif
}
void Target::prepareInputs(const Chunk &chunk,const kv::PageStorage &kv) {
  impl_->preparePrefill({chunk,impl_->slot_,kv,{chunk.rows,impl_->tileRows_,impl_->stripRows_}});
}
void Target::prefetchHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const {
  for (uint32_t layer=0;layer<impl_->layout_.layers;++layer)
    if (impl_->layout_.tokenHistory(layer))
      impl_->tokenHistory_.prefetch(layer,impl_->weights_.layers[layer].tokenHistory->lookup,tokens,first,count);
}
void Target::warmHistory(std::span<const uint32_t> tokens,uint64_t first,uint32_t count) const {
  if (!Impl::historyWarm() || !count) return;
  const uint32_t layer=impl_->firstHistoryLayer();
  if (layer>=impl_->layout_.layers) return;
  impl_->tokenHistory_.prefetch(layer,impl_->weights_.layers[layer].tokenHistory->lookup,tokens,first,count);
}
} // namespace splash::hy4
