#pragma once
#include "hy4/PrefillTiles.hpp"
#include "metal/CommandGraph.hpp"
#include "store/ExpertStore.hpp"
#include <optional>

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
    // The window ring of expanded keys and values (hy4/window.metal) a kv_b product of tokens writes: row r at slot
    // (slot + r) & 1023.
    struct Ring { MetalBuffer keys,values; uint32_t slot{}; };
    void linear(CommandGraph &,const Projection &,MetalBuffer x,MetalBuffer y,uint32_t rows,
                uint32_t outputStride=0,const Ring *ring=nullptr) const;
    // whether linear() writes this projection's `rows` rows into a ring: a matrix tile (its output stage, or the one-split
    // kernel that finishes its own outputs).
    bool fitsRing(const Projection &p,uint32_t rows) const {
        auto &a=*p.matrix;
        if (a.scaleGroup || !fitsLinear(p,rows)) return false;
        const auto tile=policy.trunk(a.in,a.out,a.blockOut,rows,a.readout,a.rateCode());
        return tile.rows>1 && (!tile.fused || tile.function=="tf16_64_16");
    }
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
        if (offset+bytes>product.sizeBytes()) return {};
        return gpu.view(product,offset,bytes);
    }
    MetalBuffer routeGroups() const { return groups; }
    void groupRoutes(const prefetch::ExpertStore &,uint32_t layer,std::span<const uint32_t> ids) const;
    void experts(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,MetalBuffer ids,
                 MetalBuffer scores,MetalBuffer x,MetalBuffer out,uint32_t rows,bool grouped=false,
                 MetalBuffer saveSlots={},MetalBuffer priorSlots={}) const;
    // The expert products of a prompt command whose tiles stay live, in two parts: the slots whose experts are
    // resident, while the missing ones are read (ExpertStore::routeBegin), then the rest (routeEnd). The outputs of both
    // stay in the product buffer until the sums, which take a row's slots in the order of its picks: the rows' results
    // are those of one part, as every expert's slots go through its products together.
    struct Parts {
        struct Tile { uint32_t first,rows; uint64_t outputs; };
        std::vector<Tile> tiles;
        uint64_t partials{}; // of the tile at work
    };
    // The places of the tiles' outputs at a layer; none where the product buffer does not hold them.
    std::optional<Parts> parts(uint32_t layer,std::span<const PrefillTiles::Tile> tiles) const;
    // HOST, between the halves of the load: the part each slot of the command's picks goes in, and the grids of both.
    void divide(const prefetch::ExpertStore &,uint32_t layer,const Parts &,const uint32_t *ids) const;
    std::vector<MetalBuffer> divided() const { return {earlyIds,lateIds,lateSlots,partGrids}; }
    void partProducts(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,const Parts &,uint32_t tile,bool late,
                      MetalBuffer x) const;
    void partSums(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,const Parts &,uint32_t tile,
                  MetalBuffer ids,MetalBuffer scores,MetalBuffer out) const;
    uint64_t scratchBytes() const { return total; }
private:
    // One run of a tile's slots through their experts' products: where the picks, their addresses and inputs are, where
    // the partial and the final outputs go, whether the host wrote the groups, the slots it listed (else all) and the
    // grids it counted (else their bounds).
    struct Run {
        MetalBuffer ids,addresses,x,partials,outputs;
        bool grouped=false;
        MetalBuffer listed{};
        metal::IndirectGrid listGrid{},gateGrid{},downGrid{};
    };
    void slots(CommandGraph &,const std::string &prefix,const prefetch::LayerBuffers &,uint32_t layer,uint32_t rows,
               const Run &) const;
    void sums(CommandGraph &,const std::string &prefix,const prefetch::LayerBuffers &,uint32_t layer,uint32_t rows,
              const Run &,MetalBuffer scores,MetalBuffer out,bool save,MetalBuffer prior) const;
    static constexpr uint32_t kPartTiles=8,kGridWords=9;
    MetalBackend *backend;
    MetalBuffer earlyIds,lateIds,lateSlots,partGrids;
    metal::WeightPolicy policy;
    uint32_t capacity,hidden,readoutCapacity,vocabulary;
    uint64_t total{};
    MetalBuffer mix,xp,partial,counter,groups,act,product;
};
} // namespace splash::hy4
