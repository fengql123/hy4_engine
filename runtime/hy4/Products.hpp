#pragma once
#include "metal/CommandGraph.hpp"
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
    Products(MetalBackend &,const format::Manifest &,uint32_t tileRows,bool integer=false,uint32_t maxReadoutRows=0);
    void linear(CommandGraph &,const Projection &,MetalBuffer x,MetalBuffer y,uint32_t rows,bool bf16=false) const;
    bool directInput(const Projection &p,uint32_t rows) const {
        // a bf16 input only feeds a vector tile (the tile the policy gives, measured or the rule).
        return direct_ && !p.matrix->mixGroup &&
               (p.matrix->scaleGroup || (rows<=8 && policy.trunk(p.matrix->in,p.matrix->out,p.matrix->blockOut,rows,
                                                                  p.matrix->readout,p.matrix->rateCode()).rows==1));
    }
    bool queryKV(CommandGraph &,const Projection &q,const Projection &kv,
                 MetalBuffer x,MetalBuffer query,MetalBuffer keys,uint32_t rows) const;
    bool shared(CommandGraph &,const Projection &gate,const Projection &up,const Projection &latent,
                MetalBuffer x,MetalBuffer gateUp,MetalBuffer routed,uint32_t rows) const;
    bool hostGroups(uint32_t rows) const;
    bool canSplit(uint32_t layer,uint32_t rows) const {
        if (policy.foldExpert) return false;
        (void)layer;
        return rows<=splitRows();
    }
    // As the fork (Hy4FlashTarget addLayer: split = routes && store && decode && tiles == 1, user 12-21): every
    // decode pass up to the store's staging round (ExpertStore::cycleRows = 32) is split, whatever its product
    // tile: the resident experts run while the misses are read. Same grouping per expert in both parts, same
    // reduction order. HY4_SPLIT_ROWS is removed. Bounds left: foldExpert (its fused narrow path has no
    // saved-slot reduction) and passes above cycleRows (no forecast / staging round beyond 32 rows).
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
    MetalBuffer routeGroups() const { return groups; }
    void groupRoutes(const prefetch::ExpertStore &,uint32_t layer,std::span<const uint32_t> ids) const;
    void experts(CommandGraph &,const prefetch::ExpertStore &,uint32_t layer,MetalBuffer ids,
                 MetalBuffer scores,MetalBuffer x,MetalBuffer out,uint32_t rows,bool grouped=false,
                 MetalBuffer saveSlots={},MetalBuffer priorSlots={}) const;
    uint64_t scratchBytes() const { return total; }
private:
    bool direct_=false;
    metal::WeightPolicy policy;
    uint32_t capacity,hidden,modelWidth{},widestGate{},readoutCapacity,vocabulary;
    MetalBuffer byteWeights,digits,scales,digitProduct;
    uint64_t total{};
    MetalBuffer mix,xp,partial,counter,groups,act,product,mid,joins;
};
} // namespace splash::hy4
