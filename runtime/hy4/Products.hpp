#pragma once
#include <functional>
#include <optional>
#include "hy4/NeuralExperts.hpp"
#include "hy4/PrefillTiles.hpp"
#include "hy4/UnitExperts.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/kernels/hy4/hy4_abi.h"
#include "store/ExpertStore.hpp"

namespace splash::hy4 {
using metal::MetalBackend;
using metal::MetalBuffer;
using metal::CommandGraph;

struct Projection {
    const format::Matrix *matrix{};
    MetalBuffer tiles, suh, svh, signs, permutation, hadamard;
    Projection()=default;
    Projection(MetalBackend &,const format::Matrix &);
};

// Scratch is shared by sequential dispatches. Expert tiles can be smaller
// than the enclosing prompt chunk. Cache admission happens once per layer.
class Products {
public:
    Products(MetalBackend &,const format::Manifest &,uint32_t tileRows,uint32_t maxReadoutRows=0);
    // The rings of expanded keys and values (hy4/window.h) that take a kv_b product of tokens: row r at slot (slot + r) & mask.
    struct Ring { MetalBuffer keys,values,steps; uint32_t slot{},mask{}; };
    void linear(CommandGraph &,const Projection &,MetalBuffer x,MetalBuffer y,uint32_t rows,
                uint32_t outputStride=0) const;
    bool queryKV(CommandGraph &,const Projection &q,const Projection &kv,
                 MetalBuffer x,MetalBuffer query,MetalBuffer keys,uint32_t rows) const;
    bool shared(CommandGraph &,const Projection &gate,const Projection &up,const Projection &latent,
                MetalBuffer x,MetalBuffer gateUp,MetalBuffer routed,uint32_t rows) const;
    bool hostGroups(uint32_t rows) const;
    bool canSplit(uint32_t layer,uint32_t rows) const {
        (void)layer;
        return rows<=splitRows();
    }
    // As the fork (Hy4FlashTarget addLayer: split = routes && store && decode && tiles == 1, user 12-21): every
    // decode pass up to the store's staging round (ExpertStore::cycleRows = 32) is split, whatever its product
    // tile: the resident experts run while the misses are read. Same grouping per expert in both parts, same
    // reduction order. Larger passes have no forecast or staging round.
    static constexpr uint32_t splitRows() { return prefetch::ExpertStore::cycleRows; }
    // A wide split part takes its groups from the host (groupRoutes), as the
    // missing part does, so both parts group each expert's slots identically.
    // by the layer's tile where the table chose it (wide = host groups), else the rule (past narrowLate).
    bool hostSplitGroups(uint32_t layer,uint32_t rows) const {
        if (policy.expertChoice(layer,rows)) return !policy.expert(layer,rows).narrow && hostGroups(rows);
        return rows>policy.narrowLate && hostGroups(rows);
    }
    // whether linear() fits this projection at `rows` with the policy's current tile.
    bool fitsLinear(const Projection &,uint32_t rows) const;
    const metal::WeightPolicy &weightPolicy() const { return policy; }
    uint32_t narrowLate() const { return policy.narrowLate; }
    // Between expert products this allocation is idle, except that a
    // projection uses its prefix for split results. Keep that prefix
    // clear for a projection's own output (including narrow/scatter).
    MetalBuffer betweenExperts(MetalBackend &gpu,uint64_t bytes,bool projecting) const {
        const uint64_t offset=projecting?partial.sizeBytes():0;
        if (offset+bytes>room.sizeBytes()) return {};
        return gpu.view(room,offset,bytes);
    }
    MetalBuffer routeGroups() const { return groups; }
    void groupRoutes(const prefetch::ExpertStore &,uint32_t layer,std::span<const uint32_t> ids) const;
    void experts(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,MetalBuffer ids,
                 MetalBuffer scores,MetalBuffer x,MetalBuffer out,uint32_t rows,bool grouped=false,
                 MetalBuffer saveSlots={},MetalBuffer priorSlots={}) const;
    // The expert products of a prompt pass over all its rows at once, in two parts: the experts resident when the pass's
    // picks are known, while the others are read (ExpertStore::routeBegin), then those (routeEnd). On the host, planPass
    // sorts a part's picks by expert and cuts each expert's into tiles of 32, 16 or 8 rows that decode the weights
    // once, in batches: below 32 rows a tile takes up to kSingles more, and a tail of up to tailRows picks the scalar
    // product. passProducts encodes every batch against the plan's grids: its inputs, gate and up through to the
    // activation, the activation's transform, and the down product, which leaves every pick's output in a place of its
    // own. passSums adds up the picks of each row, in the order of its picks.
    // With `points`, the first part's experts that most rows picked go to the Neural Engine (NeuralExperts). The GPU's own batches are then
    // smaller and more, one for each group of steps, and take what the steps around the Neural Engine's products leave of a group's time.
    static constexpr uint32_t kPassRows=SPLASH_PREFILL_TOKEN_BUDGET;
    using Points=std::shared_ptr<const NeuralExperts::Points>;
    // Steps of other work among the first part's: `step` adds dispatches that may run beside those of the group, after the points that `wait` waits
    // for; `then` follows the group's end.
    struct Amid {uint32_t group; std::function<void()> wait,step,then;};
    bool passFits(uint32_t rows) const {return rows>splitRows() && rows<=kPassRows;}
    // The processor's matrix units take a share of the first part too, with points of theirs.
    using UnitPoints=std::optional<UnitExperts::Points>;
    void planPass(const prefetch::ExpertStore &,uint32_t layer,std::span<const uint32_t> picks,uint32_t firstRow,bool late,const Points &points={},
                  const UnitPoints &unitPoints={},const MetalBuffer &latents={}) const;
    void passProducts(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,MetalBuffer x,uint32_t firstRow,uint32_t rows,bool late,
                      const Amid &amid={},const Points &points={}) const;
    void passNeural(NeuralExperts *experts) {neural=experts;}
    void passUnits(UnitExperts *experts) {units=experts;}
    // The slot buffers of the two batches under way, for passBytes() each: scratch of other steps that is idle meanwhile. With points the first
    // two hold those of four small ones.
    void passScratch(std::array<MetalBuffer,4> slots) {passSlots=std::move(slots);}
    uint64_t passBytes() const {return 2ull*kPassRoom*hidden;}
    // out: [row][hidden] from the pass's row 0 on. The outputs lie in the products' scratch, so this precedes any projection.
    void passSums(CommandGraph &,uint32_t layer,MetalBuffer weights,MetalBuffer out,uint32_t firstRow,uint32_t rows) const;
    // What planPass writes for a part.
    std::vector<MetalBuffer> passTables(bool late) const {
        const auto &p=passParts[late];
        std::vector<MetalBuffer> all{p.tiles,p.picks,p.grids};
        if (!late) all.push_back(passLive);
        if (!late && neural) for (auto &t:neural->tables()) all.push_back(t);
        return all;
    }
    uint64_t scratchBytes() const { return total; }
private:
    // A batch of the pass takes up to kPassRoom slots, one between the Neural Engine's waves kGroupRoom. Its tiles by class: 32, 16, 8 rows, tails.
    static constexpr uint32_t kGroupRoom=2144,kPassRoom=4*kGroupRoom,kPassClasses=4,kPassSteps=4,kPassSgs=metal::WeightPolicy::passConstants[2],kTail=kPassClasses-1,
                              kSingles=2;
    static constexpr std::array<uint32_t,kPassClasses> kTileRows{32,16,8,0};
    // The slots of a tile of class c: one more for the factors of the packed inputs of 16 rows on (hy4/pack.h).
    static constexpr uint32_t tileSlots(uint32_t c) {return kTileRows[c]+(kTileRows[c]>8);}
    // The batches of a part: their number, the slots of each, and the most tiles one has (only the last two tiles of an expert are not full ones).
    struct Batches {
        uint32_t count,room;
        constexpr uint32_t tiles() const {return room/kTileRows[0]+2*HY4_EXPERTS;}
    };
    // Those of `rows` rows at most: n picks of an expert take up to n, 9/16 n + 7/4 and n/32 + 99/8 slots more than n (the worst are 4 picks in
    // 8 slots, 20 in 33 and tiles of 32 past those), and a tile that does not fit starts the next batch.
    static constexpr uint32_t batchesOf(uint32_t rows,uint32_t room) {
        const uint32_t picks=rows*HY4_TOP_K,slots=picks+std::min({picks,picks*9/16+HY4_EXPERTS*7/4,picks/32+HY4_EXPERTS*99/8});
        return (slots+room-tileSlots(0))/(room-tileSlots(0)+1);
    }
    static constexpr Batches passBatches(uint32_t rows) {return {batchesOf(rows,kPassRoom),kPassRoom};}
    static constexpr Batches groupBatches(uint32_t groups) {return {groups-(kPassSteps-1),kGroupRoom};}
    enum PassStep : uint32_t { Inputs, Activations, Transform, Outputs };
    void passStep(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,bool late,const Batches &,uint32_t batch,PassStep,const MetalBuffer &x,
                  const MetalBuffer &in,const MetalBuffer &act) const;
    // One run of a tile's slots through their experts' products: where the picks, their addresses and inputs are, where
    // the partial and the final outputs go, whether the host wrote the groups, and the grids it counted (else their bounds).
    struct Run {
        MetalBuffer ids,addresses,x,partials,outputs;
        bool grouped=false;
        metal::IndirectGrid gateGrid{},downGrid{};
    };
    void slots(CommandGraph &,const std::string &prefix,const prefetch::LayerBuffers &,uint32_t layer,uint32_t rows,
               const Run &) const;
    void sums(CommandGraph &,const std::string &prefix,const prefetch::LayerBuffers &,uint32_t layer,uint32_t rows,
              const Run &,MetalBuffer scores,MetalBuffer out,bool save,MetalBuffer prior) const;
    MetalBackend *backend;
    struct PassPart { MetalBuffer tiles,picks,grids; };
    std::array<PassPart,2> passParts;
    MetalBuffer passLive;
    NeuralExperts *neural{};
    UnitExperts *units{};
    std::array<MetalBuffer,4> passSlots;
    metal::WeightPolicy policy;
    uint32_t capacity,hidden,readoutCapacity,vocabulary;
    uint64_t total{};
    MetalBuffer mix,xp,partial,counter,groups,act,product;
    MetalBuffer room;   // of partial and product (betweenExperts)
};
} // namespace splash::hy4
