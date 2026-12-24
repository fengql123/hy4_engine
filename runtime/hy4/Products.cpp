#include "hy4/Products.hpp"
#include "metal/kernels/hy4/hy4_abi.h"
#include <bit>
#include <cmath>

namespace splash::hy4 {
using metal::BufferStorage;
using metal::DispatchSize;
using U4=std::array<uint32_t,4>;
namespace {
constexpr uint32_t groupWords=10; // GW in hy4cd_experts.metal
uint32_t vectorChunk(uint32_t k,uint32_t splits,uint32_t templateRows) {
    if (!splits || k%splits) return 0;
    uint32_t chunk=0;
    for (uint32_t c=128;c<=k/splits;c+=128)
        if ((k/splits)%c==0 && templateRows*c<=4096) chunk=c;
    return chunk;
}
uint32_t up(uint32_t n,uint32_t d) {return (n+d-1)/d;}
void fits(const MetalBuffer &b,uint64_t bytes) {
    if (b.sizeBytes()<bytes) throw std::out_of_range("short matrix input, output or scratch");
}
}

Projection::Projection(MetalBackend &gpu,const format::Matrix &m):matrix(&m) {
    auto load=[&](const format::Tensor &t) {
        if (!t.file) return MetalBuffer{};
        auto b=gpu.allocateBuffer(t.bytes,BufferStorage::Shared,m.group);
        t.read(0,{static_cast<uint8_t *>(b.contents()),size_t(t.bytes)});
        t.file->checkUnchanged();
        return b;
    };
    tiles=load(m.data); suh=load(m.inputScale); svh=load(m.outputScale);
    if (m.mixGroup) {
        signs=gpu.allocateBuffer(4ull*m.in,BufferStorage::Shared,"input signs");
        auto *v=static_cast<float *>(signs.contents());
        std::copy(m.signs.begin(),m.signs.end(),v);
        permutation=gpu.allocateBuffer(4*m.permutation.size(),BufferStorage::Shared,"input permutation");
        std::memcpy(permutation.contents(),m.permutation.data(),4*m.permutation.size());
        auto g=m.mixGroup;
        if (g>32) throw std::invalid_argument("unsupported input mix group");
        hadamard=gpu.allocateBuffer(4ull*g*g,BufferStorage::Shared,"input mix");
        auto *h=static_cast<float *>(hadamard.contents());
        for (uint32_t i=0;i<g;++i) for (uint32_t j=0;j<g;++j)
            h[i*g+j]=(std::popcount(i&j)%2?-1.f:1.f)/std::sqrt(float(g));
    }
}

Products::Products(MetalBackend &gpu,const format::Manifest &m,uint32_t tileRows,uint32_t maxReadoutRows)
    :backend(&gpu),policy(metal::WeightPolicy::select(gpu.capabilities())),
     capacity(tileRows),hidden(m.descriptor.routedWidth),
     readoutCapacity(maxReadoutRows?std::min(tileRows,maxReadoutRows):tileRows),
     vocabulary(m.descriptor.vocabulary) {
    if (!tileRows || tileRows>512 || hidden%128!=0 || m.descriptor.experts!=HY4_EXPERTS)
        throw std::invalid_argument("incompatible Hy4 projection geometry");
    auto alloc=[&](uint64_t n,const char *label) {
        auto b=gpu.allocateBuffer(n,BufferStorage::Shared,label);
        total+=b.allocatedBytes();
        return b;
    };
    uint64_t mixSize=0,xpSize=0,partSize=0,counters=0;
    for (auto &[name,a]:m.matrices) if (a.scaleGroup)
        for (uint32_t rows=1;rows<=capacity;++rows)
            partSize=std::max<uint64_t>(partSize,4ull*rows*a.out*policy.router(rows,a.in,a.out).splits);
    for (auto &[name,a]:m.matrices) if (a.n) {
        // The embedding happens to have the readout's shape. It is
        // gathered by tile and never submitted as a dense projection.
        if (maxReadoutRows && name=="model.embed_tokens.weight") continue;
        if (a.mixGroup) mixSize=std::max<uint64_t>(mixSize,4ull*capacity*a.in);
        counters=std::max<uint64_t>(counters,4ull*a.out/a.blockOut);
        for (uint32_t n=1;n<=(a.out==m.descriptor.vocabulary?readoutCapacity:capacity);++n) {
            auto tile=policy.trunk(a.in,a.out,a.blockOut,n,a.readout);
            auto r=tile.rows==1?policy.vectorRows(n):up(n,tile.rows)*tile.rows;
            xpSize=std::max<uint64_t>(xpSize,2ull*r*a.in);
            if (!tile.fused) partSize=std::max<uint64_t>(partSize,4ull*r*a.out*tile.splits);
        }
    }
    mix=alloc(mixSize,"premix");
    // Expert products and trunk projections are serial, including the
    // resident and pending halves. Only the saved slots span a projection.
    // Keep the original view lengths for the kernel selector's fit checks.
    const uint64_t slots=uint64_t(capacity)*HY4_TOP_K;
    const auto reuse=[&](MetalBuffer &a,uint64_t na,MetalBuffer &b,uint64_t nb,const char *label){
        auto storage=alloc(std::max(na,nb),label);
        a=gpu.view(storage,0,na);
        b=gpu.view(storage,0,nb);
    };
    reuse(xp,xpSize,act,slots*hidden*2,"prepared rows / expert activation");
    reuse(partial,partSize,product,slots*hidden*8,"projection splits / expert products");
    counter=alloc(counters,"projection counters");
    std::memset(counter.contents(),0,counters);
    groups=alloc(slots*groupWords*4,"route groups");
    earlyIds=alloc(slots*4,"resident prompt picks");
    lateIds=alloc(slots*4,"pending prompt picks");
    lateSlots=alloc(slots*4,"pending prompt slots");
    partGrids=alloc(2ull*kPartTiles*kGridWords*4,"prompt product grids");

}

void Products::linear(CommandGraph &graph,const Projection &p,MetalBuffer x,MetalBuffer y,uint32_t rows,
                      uint32_t outputStride,const Ring *ring) const {
    auto &a=*p.matrix;
    auto k=a.in,n=a.out;
    if (!rows || rows>(n==vocabulary?readoutCapacity:capacity)) throw std::out_of_range("linear tile rows");
    fits(x,4ull*k*rows);
    const uint32_t stride=outputStride?outputStride:n;
    if (stride<n || (stride!=n && (a.scaleGroup || rows>32))) throw std::invalid_argument("invalid projection stride");
    if (ring && !fitsRing(p,rows)) throw std::invalid_argument("no ring output for this projection");
    if (!ring) fits(y,4ull*((rows-1ull)*stride+n));
    if (a.scaleGroup) {
        if (a.scaleGroup!=128 || n%8) throw std::invalid_argument("router groups");
        auto tile=policy.router(rows,k,n);
        if (tile.splits) {
            fits(partial,4ull*rows*n*tile.splits);
            U4 shape{k,n,rows,tile.splits};
            graph.add(tile.function,{x,p.tiles,p.svh,partial},shape,
                      {n/tile.columns,up(rows,tile.rows),tile.splits},{tile.threads,1,1});
            graph.add("trunk/r10sum",{partial,y},shape,{up(rows*n/4,128),1,1},{128,1,1});
            return;
        }
        graph.add(tile.function,{x,p.tiles,p.svh,y},U4{k,n,rows,0},
                  {n/tile.columns,up(rows,tile.rows),1},{tile.threads,1,1});
        graph.specialize(U4{0,0,0,0});
        return;
    }
    if (a.mixGroup) {
        graph.add("trunk/t3_premix",{x,p.signs,p.permutation,p.hadamard,mix},
                  std::array<uint32_t,2>{k,128},{k/(128*a.mixGroup),rows,1},{128,1,1});
        graph.specialize(std::span(&a.mixGroup,1));
        x=mix;
    }
    auto tile=policy.trunk(k,n,a.blockOut,rows,a.readout,a.rateCode());
    // the tile's own kernel says whether the input is staged (the rule's stagedVector or a measured choice).
    const bool staged=tile.rows==1 && tile.function.rfind("t_staged_",0)==0;
    uint32_t ns=tile.splits,cg=tile.columnGroups, r=up(rows,tile.rows)*tile.rows;
    std::array<uint32_t,8> tp{k,n,r,ns,k/(16*ns),0,stride,rows};
    auto fc=a.constants();
    if (tile.rows==1) {
        auto ch=vectorChunk(k,ns,policy.vectorRows(rows));
        if (!ch) throw std::invalid_argument("unsupported GEMV split");
        tp={k,n,k/ns,ns,ch,cg,stride,rows};
        if (staged) {
            graph.add("trunk/t_stage",{x,p.suh,xp},DispatchSize{k/128,policy.vectorRows(rows),1},DispatchSize{32,1,1});
            graph.parameterAt(2,tp);
            graph.specialize(fc);
            x=xp;
        }
        graph.add("trunk/"+tile.function,{x,p.tiles,p.suh,p.svh,y,partial,counter},
                  DispatchSize{n/(32*cg),ns,1},DispatchSize{64*cg,1,1});
        graph.parameterAt(6,tp);
        graph.specialize(fc);
    } else {
        graph.add("trunk/t_xprep",{x,p.suh,xp},DispatchSize{k/128,r,1},DispatchSize{32,1,1});
        graph.parameterAt(2,tp); graph.specialize(fc);
        const bool fusedRing=ring && tile.fused;
        if (fusedRing) tp[6]=ring->slot;
        std::vector<MetalBuffer> args{xp,p.tiles,fusedRing?ring->keys:tile.fused?y:partial};
        if (tile.fused) args.push_back(p.svh);
        if (fusedRing) args.push_back(ring->values);
        graph.add(fusedRing?"trunk/tf16_ring_64_16":"trunk/"+tile.function,std::move(args),
                  DispatchSize{tile.fused?n/128:n/tile.width,r/tile.rows,ns},DispatchSize{tile.fused?256u:32u,1,1});
        graph.parameterAt(2,tp); graph.specialize(fc);
        if (!tile.fused) {
            if (ring) tp[6]=ring->slot;
            graph.add(ring?"trunk/t_xout_ring":"trunk/t_xout",
                      ring?std::vector<MetalBuffer>{partial,p.svh,ring->keys,ring->values}:std::vector<MetalBuffer>{partial,p.svh,y},
                      DispatchSize{n/a.blockOut,rows,1},DispatchSize{32,1,1});
            graph.parameterAt(2,tp); graph.specialize(fc);
        }
    }
}

bool Products::queryKV(CommandGraph &graph,const Projection &q,const Projection &kv,
                      MetalBuffer x,MetalBuffer query,MetalBuffer keys,uint32_t rows) const {
    auto &a=*q.matrix;
    auto &b=*kv.matrix;
    if (!rows || rows>8 || rows>capacity || a.mixGroup || b.mixGroup || a.scaleGroup || b.scaleGroup ||
        a.in!=3072 || b.in!=a.in || a.out!=1024 || b.out!=576 || a.blockOut!=128 || b.blockOut!=64 ||
        !a.sameDecoder(b)) return false;
    auto tile=policy.trunk(b.in,b.out,b.blockOut,rows,false,b.rateCode());
    auto r=policy.vectorRows(rows),ns=tile.splits,cg=tile.columnGroups;
    if (tile.rows!=1 || ns!=4 || 4ull*(a.out+b.out)*r*ns>partial.sizeBytes() ||
        4ull*(a.out/a.blockOut+b.out/b.blockOut)>counter.sizeBytes()) return false;
    auto ch=vectorChunk(a.in,ns,r);
    if (!ch) return false;
    fits(x,4ull*a.in*rows); fits(query,4ull*a.out*rows); fits(keys,4ull*b.out*rows);
    graph.add("trunk/t_qkv_"+std::to_string(r),
              {x,q.tiles,q.suh,q.svh,query,partial,counter,kv.tiles,kv.suh,kv.svh,keys},
              DispatchSize{(a.out+b.out)/(32*cg),ns,1},DispatchSize{64*cg,1,1});
    graph.parameterAt(6,std::array<uint32_t,8>{a.in,a.out,a.in/ns,ns,ch,cg,0,rows});
    graph.specialize(a.constants());
    return true;
}

bool Products::shared(CommandGraph &graph,const Projection &gate,const Projection &u,const Projection &latent,
                      MetalBuffer x,MetalBuffer gateUp,MetalBuffer routed,uint32_t rows) const {
    auto &a=*gate.matrix;
    auto k=a.in,n=a.out;
    auto same=[&](const format::Matrix &m) {
        return !m.mixGroup && !m.scaleGroup && m.in==k && m.out==n && m.blockOut==a.blockOut &&
               m.sameDecoder(a);
    };
    if (!rows || rows>8 || rows>capacity || !same(a) || !same(*u.matrix)) return false;
    // The third plane needs the same decoder. Gate and up can still
    // run as a pair when the latent matrix has its own code.
    const bool trio=same(*latent.matrix);
    const uint32_t planes=trio?3u:2u;
    auto tile=policy.trunk(k,n,a.blockOut,rows,false,a.rateCode());
    auto r=policy.vectorRows(rows),ns=tile.splits,cg=tile.columnGroups;
    if (tile.rows!=1 || 4ull*planes*r*ns*n>partial.sizeBytes() || 4ull*planes*n/a.blockOut>counter.sizeBytes()) return false;
    auto ch=vectorChunk(k,ns,r);
    if (!ch) return false;
    fits(x,4ull*k*rows); fits(gateUp,8ull*n*rows); fits(routed,4ull*n*rows);
    graph.add("trunk/t_shared_"+std::to_string(r),
              {x,gate.tiles,gate.suh,gate.svh,gateUp,partial,counter,u.tiles,u.suh,u.svh,
               latent.tiles,latent.suh,latent.svh,routed},
              DispatchSize{n/(32*cg),ns,planes},DispatchSize{64*cg,1,1});
    graph.parameterAt(6,std::array<uint32_t,8>{k,n,k/ns,ns,ch,cg,0,rows});
    graph.specialize(a.constants());
    if (!trio) linear(graph,latent,x,routed,rows);
    return true;
}

// The router already hands the host every selected slot. Prepare the
// group records for one staging round in that interval. Insertion order within
// each expert is essential for a mixed matrix/scalar tail in wide tiles.
bool Products::hostGroups(uint32_t rows) const {
    return rows>=2 && rows<=splitRows() && rows<capacity;
}
void Products::groupRoutes(const prefetch::ExpertStore &store,uint32_t layer,
                           std::span<const uint32_t> ids) const {
    const uint32_t rows=ids.size()/HY4_TOP_K;
    if (!hostGroups(rows) || ids.size()!=rows*HY4_TOP_K)
        throw std::invalid_argument("invalid host route tile");
    auto tile=policy.expert(layer,rows);
    auto &b=store.buffers(layer);
    const auto *desc=static_cast<const format::ExpertDescriptor *>(b.descriptors.contents());
    auto *dst=static_cast<uint32_t *>(groups.contents());
    constexpr auto stride=groupWords;
    std::array<uint16_t,HY4_EXPERTS> last{};
    uint32_t count=0;
    for (uint32_t slot=0;slot<ids.size();++slot) {
        uint32_t e=ids[slot];
        if (e>=HY4_EXPERTS || !desc[e][1]) continue;
        auto &end=last[e];
        if (!end || dst[(end-1)*stride+1]==tile.group) {
            dst[count*stride]=e;
            dst[count*stride+1]=0;
            end=++count;
        }
        auto *p=dst+(end-1)*stride;
        p[2+p[1]]=slot;
        ++p[1];
    }
    // The regular strip has at least one spare token of group records.
    // Put both indirect grid descriptors after the last possible group.
    if (!count) { dst[1]=0; count=1; }
    auto *grid=dst+stride*ids.size();
    auto &fc=tile.constants;
    const auto items=fc[3]?1u:fc[2];
    grid[0]=up(hidden/16,items);
    grid[1]=count;
    grid[2]=fc[0];
    grid[3]=up(hidden/32,items);
    grid[4]=count;
    grid[5]=fc[1];
}

void Products::experts(CommandGraph &graph,const prefetch::ExpertStore &store,uint32_t layer,MetalBuffer ids,
                       MetalBuffer scores,MetalBuffer x,MetalBuffer out,uint32_t rows,bool grouped,
                       MetalBuffer saveSlots,MetalBuffer priorSlots) const {
    if (!rows || rows>capacity || (layer>=18 && rows>256 && rows!=512))
        throw std::out_of_range("expert tile rows");
    uint32_t slots=rows*HY4_TOP_K;
    fits(ids,4ull*slots); fits(scores,4ull*slots);
    fits(x,4ull*rows*hidden); fits(out,4ull*rows*hidden);
    if (saveSlots || priorSlots) {
        if (!canSplit(layer,rows) || (saveSlots && priorSlots))
            throw std::invalid_argument("unsupported split reduction");
        fits(saveSlots?saveSlots:priorSlots,4ull*slots*hidden);
    }
    auto &b=store.buffers(layer);
    const auto prefix="experts/"+std::to_string(layer)+"/";
    Run run{.ids=ids,.addresses=b.addresses,.x=x,.partials=product,.outputs=product,.grouped=grouped};
    if (grouped) {
        run.gateGrid={groups,4ull*groupWords*slots};
        run.downGrid={groups,4ull*(groupWords*slots+3)};
    }
    this->slots(graph,prefix,b,layer,rows,run);
    // The original e_reduce ABI can save each unweighted slot before
    // reduction. Replaying those slots at the original pick index avoids
    // a different sum order when only a subset waited for storage.
    if (saveSlots) sums(graph,prefix,b,layer,rows,run,scores,saveSlots,true,priorSlots);
    sums(graph,prefix,b,layer,rows,run,scores,out,false,priorSlots);
}

namespace {
// Records of a tile's groups: a bound for one bin of its slots, without reading the histogram back.
uint32_t groupStride(const metal::ExpertTile &tile,uint32_t window) {
    return (window+std::min(window,HY4_EXPERTS)*(tile.group-1))/tile.group;
}
}

void Products::slots(CommandGraph &graph,const std::string &prefix,const prefetch::LayerBuffers &b,uint32_t layer,
                     uint32_t rows,const Run &run) const {
    const auto tile=policy.expert(layer,rows);
    const auto &fc=tile.constants;
    const uint32_t slots=rows*HY4_TOP_K,window=slots/tile.bins,stride=groupStride(tile,window);
    // Empty groups return before touching either the input vector or the expert's address.
    if (!tile.direct && !run.grouped) {
        graph.add(prefix+(tile.narrow?"e_group":"e_wide"),{run.ids,b.descriptors,groups},
                  U4{window,tile.group,0,stride},{tile.bins,1,1},{tile.narrow?256u:512u,1,1});
        graph.specialize(fc);
    }
    auto prep=[&](const std::string &name,const MetalBuffer &src) {
        std::vector<MetalBuffer> args{src,run.ids,b.descriptors,run.addresses,act};
        if (run.listed) args.push_back(run.listed);
        graph.add(prefix+name+(run.listed?"_at":""),std::move(args),DispatchSize{hidden/128,slots,1},DispatchSize{32,1,1});
        graph.specialize(fc);
        if (run.listGrid.buffer) graph.indirect(run.listGrid);
    };
    auto multiply=[&](bool down) {
        auto op=prefix+(down?"e_down_":"e_gu_")+policy.product(tile);
        uint32_t sgs=fc[2],columns=down?hidden/32:hidden/16;
        graph.add(op,{run.addresses,tile.direct?run.ids:groups,act,down?run.outputs:run.partials,b.descriptors,b.items},
                  DispatchSize{up(columns,fc[3]?1:sgs),stride*tile.bins,fc[down?1:0]},
                  DispatchSize{32*sgs,1,1});
        if (layer<18 && rows>=3 && tile.shortProduct)
            graph.specialize(std::array<uint32_t,5>{fc[0],fc[1],fc[2],fc[3],1});
        else graph.specialize(fc);
        if (const auto &grid=down?run.downGrid:run.gateGrid; grid.buffer) graph.indirect(grid);
        graph.scratch(fc[3]?32*16*sgs*tile.group:16);
    };
    prep("e_prep",run.x);
    multiply(false);
    prep("e_mid",run.partials);
    multiply(true);
}

void Products::sums(CommandGraph &graph,const std::string &prefix,const prefetch::LayerBuffers &b,uint32_t layer,
                    uint32_t rows,const Run &run,MetalBuffer scores,MetalBuffer out,bool save,MetalBuffer prior) const {
    const auto tile=policy.expert(layer,rows);
    const uint32_t slots=rows*HY4_TOP_K;
    graph.add(prefix+"e_reduce",{run.outputs,run.ids,b.descriptors,run.addresses,scores,out,prior?prior:run.x},
              DispatchSize{hidden/128,rows,1},DispatchSize{32*HY4_TOP_K,1,1});
    graph.parameterAt(6,std::array<uint32_t,5>{slots,tile.group,uint32_t(save),groupStride(tile,slots/tile.bins),
                                               uint32_t(bool(prior))});
    graph.specialize(tile.constants);
}

std::optional<Products::Parts> Products::parts(uint32_t layer,std::span<const PrefillTiles::Tile> tiles) const {
    if (tiles.empty() || tiles.size()>kPartTiles) return std::nullopt;
    Parts result;
    uint64_t widest=0;
    for (const auto &t:tiles) {
        const auto tile=policy.expert(layer,t.rows);
        const uint64_t slot=4ull*hidden*t.rows*HY4_TOP_K;
        result.tiles.push_back({t.first,t.rows,result.partials});
        result.partials+=slot*tile.constants[1];
        widest=std::max(widest,2*slot*tile.constants[0]);
    }
    if (result.partials+widest>product.sizeBytes()) return std::nullopt;
    return result;
}

void Products::divide(const prefetch::ExpertStore &store,uint32_t layer,const Parts &parts,const uint32_t *ids) const {
    const auto &b=store.buffers(layer);
    const auto *desc=static_cast<const format::ExpertDescriptor *>(b.descriptors.contents());
    const auto *address=static_cast<const uint64_t *>(b.addresses.contents());
    auto *early=static_cast<uint32_t *>(earlyIds.contents()),*late=static_cast<uint32_t *>(lateIds.contents());
    auto *listed=static_cast<uint32_t *>(lateSlots.contents()),*grid=static_cast<uint32_t *>(partGrids.contents());
    for (const auto &part:parts.tiles) {
        const auto tile=policy.expert(layer,part.rows);
        const uint32_t base=part.first*HY4_TOP_K,window=part.rows*HY4_TOP_K/tile.bins,stride=groupStride(tile,window);
        // A part without a slot keeps one group and one slot in its grids, both empty.
        uint32_t count=0;
        std::array<uint32_t,2> made{1,1};
        for (uint32_t bin=0;bin<tile.bins;++bin) {
            std::array<uint16_t,HY4_EXPERTS> picked{};
            std::array<uint32_t,2> in{};
            for (uint32_t slot=bin*window;slot<(bin+1)*window;++slot) {
                const uint32_t e=ids[base+slot];
                const bool live=e<HY4_EXPERTS && desc[e][1],resident=live && address[e];
                early[base+slot]=resident?e:UINT32_MAX;
                late[base+slot]=live && !resident?e:UINT32_MAX;
                if (!live) continue;
                if (!resident) listed[base+count++]=slot;
                if (picked[e]++%tile.group==0) ++in[!resident];
            }
            for (uint32_t k=0;k<2;++k) if (in[k]) made[k]=bin*stride+in[k];
        }
        if (!count) listed[base+count++]=0;
        const auto &fc=tile.constants;
        const uint32_t items=fc[3]?1u:fc[2];
        for (uint32_t k=0;k<2;++k,grid+=kGridWords) {
            const std::array<uint32_t,kGridWords> words{hidden/128,count,1,up(hidden/16,items),made[k],fc[0],
                                                        up(hidden/32,items),made[k],fc[1]};
            std::copy(words.begin(),words.end(),grid);
        }
    }
}

void Products::partProducts(CommandGraph &graph,const prefetch::ExpertStore &store,uint32_t layer,const Parts &parts,
                            uint32_t index,bool late,MetalBuffer x) const {
    const auto &part=parts.tiles.at(index);
    const auto &b=store.buffers(layer);
    const auto tile=policy.expert(layer,part.rows);
    const uint32_t slots=part.rows*HY4_TOP_K;
    const uint64_t at=4ull*part.first*HY4_TOP_K,grids=4ull*kGridWords*(2*index+late);
    fits(x,4ull*part.rows*hidden);
    Run run{.ids=backend->view(late?lateIds:earlyIds,at,4ull*slots),.addresses=late?store.loadAddresses():b.addresses,.x=x,
            .partials=backend->view(product,parts.partials,8ull*slots*hidden*tile.constants[0]),
            .outputs=backend->view(product,part.outputs,4ull*slots*hidden*tile.constants[1])};
    if (late) {
        run.listed=backend->view(lateSlots,at,4ull*slots);
        run.listGrid={partGrids,grids};
    }
    // A product without groups takes its slots one by one.
    if (!tile.direct) {
        run.gateGrid={partGrids,grids+12};
        run.downGrid={partGrids,grids+24};
    }
    this->slots(graph,"experts/"+std::to_string(layer)+"/",b,layer,part.rows,run);
}

void Products::partSums(CommandGraph &graph,const prefetch::ExpertStore &store,uint32_t layer,const Parts &parts,
                        uint32_t index,MetalBuffer ids,MetalBuffer scores,MetalBuffer out) const {
    const auto &part=parts.tiles.at(index);
    const auto tile=policy.expert(layer,part.rows);
    const uint32_t slots=part.rows*HY4_TOP_K;
    fits(ids,4ull*slots); fits(scores,4ull*slots); fits(out,4ull*part.rows*hidden);
    const Run run{.ids=ids,.addresses=store.loadAddresses(),.x=ids,.partials={},
                  .outputs=backend->view(product,part.outputs,4ull*slots*hidden*tile.constants[1])};
    sums(graph,"experts/"+std::to_string(layer)+"/",store.buffers(layer),layer,part.rows,run,scores,out,false,{});
}
// whether linear() can run this projection at `rows` with the tile the policy gives now (its scratch is
// sized by the rule's tiles; a measured alternative must fit the same buffers, so the memory plan is unchanged).
bool Products::fitsLinear(const Projection &p,uint32_t rows) const {
    auto &a=*p.matrix;
    const auto k=a.in,n=a.out;
    if (!rows || rows>(n==vocabulary?readoutCapacity:capacity)) return false;
    if (a.scaleGroup) {
        auto tile=policy.router(rows,k,n);
        return !tile.splits || 4ull*rows*n*tile.splits<=partial.sizeBytes();
    }
    auto tile=policy.trunk(k,n,a.blockOut,rows,a.readout,a.rateCode());
    if (tile.fused) return true;
    if (tile.rows==1) {
        auto r=policy.vectorRows(rows);
        return vectorChunk(k,tile.splits,r) && 4ull*r*n*tile.splits<=partial.sizeBytes() &&
               2ull*r*k<=xp.sizeBytes() && 4ull*n/a.blockOut<=counter.sizeBytes();
    }
    const uint64_t r=up(rows,tile.rows)*tile.rows;
    return 4ull*r*n*tile.splits<=partial.sizeBytes() && 2ull*r*k<=xp.sizeBytes();
}
} // namespace splash::hy4
