#include "hy4/Products.hpp"
#include "metal/kernels/hy4/hy4_abi.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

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
    uint64_t mixSize=0,xpSize=0,partSize=0,counters=0,widest=0;
    for (auto &[name,a]:m.matrices) if (a.scaleGroup)
        for (uint32_t rows=1;rows<=capacity;++rows)
            partSize=std::max<uint64_t>(partSize,4ull*rows*a.out*policy.router(rows,a.in,a.out).splits);
    for (auto &[name,a]:m.matrices) if (a.n) {
        // The embedding happens to have the readout's shape. It is
        // gathered by tile and never submitted as a dense projection.
        if (maxReadoutRows && name=="model.embed_tokens.weight") continue;
        if (a.mixGroup) mixSize=std::max<uint64_t>(mixSize,4ull*capacity*a.in);
        counters=std::max<uint64_t>(counters,4ull*a.out/a.blockOut);
        widest=std::max<uint64_t>(widest,a.in);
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
    // Between the experts a prompt pass has the two halves of its widest gated inputs there, in half precision (betweenExperts).
    room=alloc(std::max<uint64_t>({partSize,slots*hidden*8,4ull*kPassRows*widest}),"projection splits / expert products");
    partial=gpu.view(room,0,partSize);
    product=gpu.view(room,0,slots*hidden*8);
    counter=alloc(counters,"projection counters");
    std::memset(counter.contents(),0,counters);
    groups=alloc(slots*groupWords*4,"route groups");
    for (const bool late:{false,true}) {
        uint64_t batches=0,tiles=0,picks=0;
        for (const Batches &b:{passBatches(kPassRows),groupBatches(NeuralExperts::kGroups)}) {
            if (late && b.room==kGroupRoom) continue;
            batches=std::max<uint64_t>(batches,b.count);
            tiles=std::max(tiles,uint64_t{b.count}*b.tiles());
            picks=std::max(picks,uint64_t{b.count}*b.room);
        }
        passParts[late]={alloc(16*tiles,"prompt pass tiles"),alloc(4*picks,"prompt pass picks"),alloc(12*batches*kPassSteps,"prompt pass grids")};
    }
    passLive=alloc(4ull*kPassRows,"prompt pass live picks");
}

void Products::linear(CommandGraph &graph,const Projection &p,MetalBuffer x,MetalBuffer y,uint32_t rows,
                      uint32_t outputStride) const {
    auto &a=*p.matrix;
    auto k=a.in,n=a.out;
    if (!rows || rows>(n==vocabulary?readoutCapacity:capacity)) throw std::out_of_range("linear tile rows");
    fits(x,4ull*k*rows);
    const uint32_t stride=outputStride?outputStride:n;
    if (stride<n || (stride!=n && (a.scaleGroup || rows>32))) throw std::invalid_argument("invalid projection stride");
    fits(y,4ull*((rows-1ull)*stride+n));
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
        std::vector<MetalBuffer> args{xp,p.tiles,tile.fused?y:partial};
        if (tile.fused) args.push_back(p.svh);
        graph.add("trunk/"+tile.function,std::move(args),
                  DispatchSize{tile.fused?n/128:n/tile.width,r/tile.rows,ns},DispatchSize{tile.fused?256u:32u,1,1});
        graph.parameterAt(2,tp); graph.specialize(fc);
        if (!tile.fused) {
            graph.add("trunk/t_xout",{partial,p.svh,y},DispatchSize{n/a.blockOut,rows,1},DispatchSize{32,1,1});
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
        graph.add(prefix+name,{src,run.ids,b.descriptors,run.addresses,act},DispatchSize{hidden/128,slots,1},DispatchSize{32,1,1});
        graph.specialize(fc);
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

namespace {
// How an expert's `left` picks go on: the class of the next tile, the picks it takes and the slots it needs.
struct Cut { uint32_t c,take,need; };
// The GPU's seconds for a tile of an expert (MEASURED on an M4 Pro of 20 cores, a product with 1,536 x 1,536 weights): by class without and with
// rows beside it, and tails of 1 to 4 rows.
constexpr double kTileTimes[3][2]{{11.95e-6,11.95e-6},{6.30e-6,7.64e-6},{5.28e-6,6.06e-6}},kTailTimes[4]{2.88e-6,3.00e-6,3.24e-6,3.75e-6};
double tileSeconds(const Cut &t,uint32_t rows,uint32_t channels,uint32_t width) {
    return (rows ? kTileTimes[t.c][t.take>rows] : kTailTimes[std::min(t.take,4u)-1])*3*width*channels/(1536.*1536);
}
}

void Products::planPass(const prefetch::ExpertStore &store,uint32_t layer,std::span<const uint32_t> picks,
                        uint32_t firstRow,bool late,const Points &points,const UnitPoints &unitPoints,const MetalBuffer &latents) const {
    const uint32_t rows=picks.size()/HY4_TOP_K;
    if (!rows || picks.size()%HY4_TOP_K || firstRow+rows>kPassRows) throw std::invalid_argument("invalid prompt pass");
    const Batches form=points ? groupBatches(points->waves+NeuralExperts::kToOutputs) : passBatches(rows);
    static_assert([] {
        for (uint32_t r=NeuralExperts::kFewest;r<=kPassRows;++r) if (groupBatches(NeuralExperts::groups(r)).count<batchesOf(r,kGroupRoom)) return false;
        return true;
    }(),"the batches between the Neural Engine's waves hold whatever the rows pick, should all of it stay with the GPU");
    const auto *desc=static_cast<const format::ExpertDescriptor *>(store.buffers(layer).descriptors.contents());
    // The layer's table holds the experts resident when the load began, up to the next layer's.
    const auto *resident=static_cast<const uint64_t *>(store.buffers(layer).addresses.contents());
    std::array<uint32_t,HY4_EXPERTS> live{},ours{};   // 1 for the experts that there are, and for those that this half computes
    for (uint32_t e=0;e<HY4_EXPERTS;++e) {
        live[e]=desc[e][1]!=0;
        ours[e]=live[e] && (resident[e]==0)==late;
    }
    // The picks in expert order, each expert's in row order (a counting sort).
    std::array<uint32_t,HY4_EXPERTS+1> from{};
    std::array<uint32_t,HY4_EXPERTS> counts{};
    auto *masks=late ? nullptr : static_cast<uint32_t *>(passLive.contents())+firstRow;
    for (uint32_t r=0;r<rows;++r) {
        uint32_t mask=0;
        for (uint32_t k=0;k<HY4_TOP_K;++k) if (const uint32_t e=picks[r*HY4_TOP_K+k];e<HY4_EXPERTS) {
            mask|=live[e]<<k;
            counts[e]+=ours[e];
        }
        if (masks) masks[r]=mask;
    }
    for (uint32_t e=0;e<HY4_EXPERTS;++e) from[e+1]=from[e]+counts[e];
    thread_local std::vector<uint32_t> own;
    if (!points) own.resize(from[HY4_EXPERTS]);
    const auto sorted=points ? neural->sorted() : std::span<uint32_t>(own);
    if (from[HY4_EXPERTS]) {
        auto next=from;
        for (uint32_t i=0;i<picks.size();++i) if (const uint32_t e=picks[i];e<HY4_EXPERTS && ours[e]) sorted[next[e]++]=firstRow*HY4_TOP_K+i;
    }

    const auto cut=[tailMost=policy.tailRows(layer)](uint32_t left) -> Cut {
        if (left<=tailMost) return {kTail,left,left};
        // By measured times: 16 rows take 0.53 of the time of 32, 8 rows 0.44, two more beside them 0.11 and 0.07, a tail 0.24 to 0.31.
        const uint32_t take=left>18 && left<=16+tailMost ? 16 : std::min(left,kTileRows[0]),c=take>18 ? 0 : take>10 ? 1 : 2;
        return {c,take,tileSlots(c)+(take>kTileRows[c] ? kSingles : 0)};
    };
    const auto seconds=[&](uint32_t e,const Cut &t) {return tileSeconds(t,kTileRows[t.c],desc[e][1],hidden);};
    const auto alone=[&](uint32_t e,uint32_t n) {
        const uint32_t full=n/kTileRows[0];
        double sum=full*seconds(e,{0,kTileRows[0],0});
        for (uint32_t left=n-full*kTileRows[0];left;) {const Cut t=cut(left); sum+=seconds(e,t); left-=t.take;}
        return sum;
    };
    NeuralExperts::Share share;
    const auto first=std::span<const uint32_t>(from).first(HY4_EXPERTS);
    if (points) share=neural->plan(*points,layer,rows,counts,first,alone,unitPoints ? UnitExperts::kSaves : 0);
    if (unitPoints) {
        double gpu=0;
        for (const double s:share.seconds) gpu+=s;
        for (uint32_t e=0;e<HY4_EXPERTS;++e) if (counts[e]>share.taken[e]) gpu+=alone(e,counts[e]-share.taken[e]);
        units->plan(*unitPoints,store,layer,counts,first,sorted,share.taken,gpu,alone,static_cast<const float *>(latents.contents()),
                    static_cast<_Float16 *>(product.contents()));
    }
    uint32_t all=0;
    double spent=0;
    for (uint32_t e=0;e<HY4_EXPERTS;++e) {
        const uint32_t left=counts[e]-share.taken[e];
        if (!left) continue;
        spent+=alone(e,left);
        for (uint32_t n=left;n;) {const Cut t=cut(n); all+=t.need; n-=t.take;}
    }
    // Even batches; one that a tile does not fit leaves some slots. Between the Neural Engine's waves a group of steps takes as long as the Neural Engine
    // for the evaluations that start with it, so that neither waits, but for a quarter of the time, which is spread evenly: two thirds of a batch's time
    // go to group b + 1, for gate and up, and one to group b + 3, beside the steps for the waves.
    constexpr uint32_t left=tileSlots(0)-1;
    const uint32_t even=std::clamp(up(all,form.room-left),1u,form.count),room=points ? form.room : std::min(form.room,up(all,even)+left);
    std::array<double,NeuralExperts::kGroups> until;
    until.fill(std::numeric_limits<double>::infinity());
    if (points && all) {
        const double most=spent*(form.room-left)/all;
        std::array<double,NeuralExperts::kGroups> part{};
        double even=0;
        for (const double s:share.beside) even+=s/(form.count+kPassSteps-1);
        const auto level=[&](double time) {
            double sum=0;
            for (uint32_t b=0;b<form.count;++b) {
                const double group=even>0 ? .75*share.beside[b+1]/even+.25 : 1;
                part[b]=std::clamp(1.5*(time*group-share.seconds[b+1]-(b>=2 ? part[b-2]/3 : 0)),0.0,most);
                sum+=part[b];
            }
            return sum;
        };
        double low=0,high=4*(2*spent+*std::ranges::max_element(share.seconds));
        for (uint32_t i=0;i<40;++i) {const double time=(low+high)/2; (level(time)<spent ? low : high)=time;}
        level(high);
        double sum=0;
        for (uint32_t b=0;b+1<form.count;++b) until[b]=sum+=part[b];
    }

    const auto &part=passParts[late];
    auto *tiles=static_cast<uint32_t *>(part.tiles.contents()),*slots=static_cast<uint32_t *>(part.picks.contents()),
         *grids=static_cast<uint32_t *>(part.grids.contents());
    struct Tile { uint32_t expert,slot,rows,height; };
    static_assert(sizeof(Tile)==16);
    thread_local std::array<std::vector<Tile>,kPassClasses> cuts;
    for (auto &some:cuts) some.clear();
    uint32_t batch=0,used=0;
    // The batch's tiles, every class spread evenly, the tails over all of the batch, taller tiles over ever less of it: what runs last,
    // while cores fall idle, is short.
    const auto close=[&] {
        if (batch>=form.count) throw std::logic_error("prompt pass batches");
        auto *to=reinterpret_cast<Tile *>(tiles)+uint64_t{batch}*form.tiles();
        std::array<uint32_t,kPassClasses> taken{},step{},due{};
        uint32_t count=0;
        for (uint32_t c=0;c<kPassClasses;++c) {
            count+=cuts[c].size();
            step[c]=cuts[c].empty() ? 0 : (1u<<30)/10*(10-kTail+c)/cuts[c].size();
            due[c]=cuts[c].empty() ? UINT32_MAX : step[c]/2;
        }
        if (count>form.tiles()) throw std::logic_error("prompt pass tiles");
        for (uint32_t i=0;i<count;++i) {
            const uint32_t c=std::min_element(due.begin(),due.end())-due.begin();
            to[i]=cuts[c][taken[c]++];
            due[c]=taken[c]<cuts[c].size() ? due[c]+step[c] : UINT32_MAX;
        }
        // A batch without tiles keeps a record without rows, at which its threadgroups return.
        if (!count) to[0]={};
        const uint32_t units=hidden/32;   // a SIMD group takes 32 outputs
        for (uint32_t s=0;s<kPassSteps;++s) {
            auto *g=grids+3ull*(uint64_t{batch}*kPassSteps+s);
            g[0]=!count ? 1 : s%2 ? up(units,kPassSgs) : hidden/128; g[1]=std::max(count,1u); g[2]=1;
        }
        ++batch;
        used=0;
        for (auto &some:cuts) some.clear();
    };
    // A batch ends when it is full, or its time is up and the later ones have room for the rest.
    double sum=0;
    for (uint32_t e=0;e<HY4_EXPERTS;++e)
        for (uint32_t at=from[e]+share.taken[e];at<from[e+1];) {
            const Cut t=cut(from[e+1]-at);
            const double cost=points ? seconds(e,t) : 0;
            while (batch+1<form.count && sum+cost/2>until[batch] && all<=uint64_t{form.count-batch-1}*(form.room-left)) close();
            if (used+t.need>room) close();
            std::copy_n(sorted.begin()+at,t.take,slots+uint64_t{batch}*form.room+used);
            cuts[t.c].push_back({e,used,t.take,kTileRows[t.c]});
            used+=t.need;
            all-=t.need;
            sum+=cost;
            at+=t.take;
        }
    close();
    while (batch<form.count) close();
}
void Products::passStep(CommandGraph &graph,const prefetch::ExpertStore &store,uint32_t layer,bool late,const Batches &form,uint32_t batch,PassStep step,
                        const MetalBuffer &x,const MetalBuffer &in,const MetalBuffer &act) const {
    static constexpr std::array<const char *,kPassSteps> names{"e_in","e_act","e_had","e_out"};
    const auto &b=store.buffers(layer);
    const auto &addresses=late ? store.loadAddresses() : b.addresses;
    const auto &part=passParts[late];
    const auto name="experts/"+std::to_string(layer)+"/"+names[step];
    const auto tiles=backend->view(part.tiles,16ull*batch*form.tiles(),16ull*form.tiles());
    const auto picks=backend->view(part.picks,4ull*batch*form.room,4ull*form.room);
    const DispatchSize moves{128,1,1},products{32*kPassSgs,1,1},grid{1,1,1};
    if (step==Inputs) graph.add(name,{addresses,tiles,x,in,b.descriptors,picks},grid,moves);
    else if (step==Activations) graph.add(name,{addresses,tiles,in,act,b.descriptors,b.items},grid,products);
    else if (step==Transform) graph.add(name,{tiles,act,in,b.descriptors},grid,moves);
    else graph.add(name,{addresses,tiles,in,product,b.descriptors,b.items,picks},grid,products);
    graph.specialize(policy.passConstants);
    graph.indirect(metal::IndirectGrid{part.grids,12ull*(uint64_t{batch}*kPassSteps+step)});
}
void Products::passProducts(CommandGraph &graph,const prefetch::ExpertStore &store,uint32_t layer,MetalBuffer x,
                            uint32_t firstRow,uint32_t rows,bool late,const Amid &amid,const Points &points) const {
    if (!rows || firstRow+rows>kPassRows) throw std::out_of_range("prompt pass rows");   // the last layer may go on with few
    fits(x,4ull*(firstRow+rows)*hidden); fits(product,2ull*(firstRow+rows)*HY4_TOP_K*hidden);
    for (const auto &a:passSlots) fits(a,passBytes());
    if (points) {
        // Batch b's steps run in groups b to b + 3, beside those of three others and of the Neural Engine's waves.
        const uint32_t groups=points->waves+NeuralExperts::kToOutputs;
        const Batches form=groupBatches(groups);
        const auto &b=store.buffers(layer);
        const auto slot=[&](const MetalBuffer &buffer,uint32_t batch) {
            const uint64_t bytes=2ull*kGroupRoom*hidden;
            return backend->view(buffer,batch%kPassSteps*bytes,bytes);
        };
        for (uint32_t g=0;g<groups;++g) {
            neural->wait(graph,*points,g);
            if (amid.wait && g==amid.group) amid.wait();
            graph.together([&] {
                for (const PassStep step:{Activations,Outputs,Inputs,Transform})
                    if (g>=step && g-step<form.count) passStep(graph,store,layer,late,form,g-step,step,x,slot(passSlots[0],g-step),slot(passSlots[1],g-step));
                neural->steps(graph,*points,g,layer,b,x,product);
                if (amid.step && g==amid.group) amid.step();
            });
            NeuralExperts::end(graph,*points,g);
            if (amid.then && g==amid.group) amid.then();
        }
        return;
    }
    // Batches 2 i and 2 i + 1 are under way together, one step apart, so that a step that moves data runs beside the products
    // of the other batch: between those it takes next to no time.
    const Batches form=passBatches(rows);
    const uint32_t batches=form.count,groups=(batches-1)/2*4+(batches-1)%2+kPassSteps;
    for (uint32_t g=0;g<groups;++g) {
        std::array<std::pair<uint32_t,PassStep>,3> now;
        uint32_t steps=0;
        for (uint32_t batch=0;batch<batches;++batch) {
            const uint32_t from=batch/2*4+batch%2;
            if (g>=from && g<from+kPassSteps) now.at(steps++)={batch,PassStep(g-from)};
        }
        std::sort(now.begin(),now.begin()+steps,[](auto &a,auto &b) {return a.second%2>b.second%2;});
        graph.together([&] {
            for (uint32_t k=0;k<steps;++k)
                passStep(graph,store,layer,late,form,now[k].first,now[k].second,x,passSlots[2*(now[k].first%2)],passSlots[2*(now[k].first%2)+1]);
        });
        if (g!=amid.group) continue;
        if (amid.wait) amid.wait();
        if (amid.step) amid.step();
        if (amid.then) amid.then();
    }
}
void Products::passSums(CommandGraph &graph,uint32_t layer,MetalBuffer weights,MetalBuffer out,uint32_t firstRow,uint32_t rows) const {
    fits(weights,4ull*(firstRow+rows)*HY4_TOP_K); fits(out,4ull*(firstRow+rows)*hidden);
    graph.add("experts/"+std::to_string(layer)+"/e_rows",{product,weights,passLive,backend->view(out,4ull*firstRow*hidden,4ull*rows*hidden)},
              firstRow,DispatchSize{hidden/128,rows,1},DispatchSize{32,1,1});
    graph.specialize(policy.passConstants);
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
