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

Products::Products(MetalBackend &gpu,const format::Manifest &m,uint32_t tileRows,bool integer,uint32_t maxReadoutRows)
    :policy(metal::WeightPolicy::select(gpu.capabilities(),integer)),
     capacity(tileRows),hidden(m.descriptor.routedWidth),
     readoutCapacity(maxReadoutRows?std::min(tileRows,maxReadoutRows):tileRows),
     vocabulary(m.descriptor.vocabulary) {
    if (!tileRows || tileRows>512 || hidden%128!=0 || m.descriptor.experts!=HY4_EXPERTS)
        throw std::invalid_argument("incompatible Hy4 projection geometry");
    if (auto opt=std::getenv("HY4_DIRECT_BF16")) direct_=std::string_view(opt)=="1";
    auto alloc=[&](uint64_t n,const char *label) {
        auto b=gpu.allocateBuffer(n,BufferStorage::Shared,label);
        total+=b.allocatedBytes();
        return b;
    };
    modelWidth=m.descriptor.hidden;
    for (auto &[name,a]:m.matrices) if (a.group=="linear_gate")
        widestGate=std::max(widestGate,a.out);
    if (policy.integerPrefill) {
        byteWeights=alloc(uint64_t(modelWidth)*widestGate,"byte weights");
        digits=alloc(3ull*modelWidth*capacity,"activation digits");
        scales=alloc(4ull*capacity,"digit scales");
        digitProduct=alloc(12ull*widestGate*capacity,"digit products");
    }
    uint64_t mixSize=0,xpSize=0,partSize=0,counters=0;
    if (policy.matrixRouter)
        for (auto &[name,a]:m.matrices) if (a.scaleGroup)
            for (uint32_t rows=1;rows<=capacity;++rows)
                partSize=std::max<uint64_t>(partSize,4ull*rows*a.out*policy.router(rows,false,a.in,a.out).splits);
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
    xp=alloc(xpSize,"prepared rows");
    partial=alloc(partSize,"projection splits");
    counter=alloc(counters,"projection counters");
    std::memset(counter.contents(),0,counters);
    uint64_t slots=uint64_t(capacity)*HY4_TOP_K;
    groups=alloc(slots*groupWords*4,"route groups");
    act=alloc(slots*hidden*2,"expert activation");
    product=alloc(slots*hidden*8,"expert products");
    if (policy.foldExpert) {
        mid=alloc(256ull*hidden*2,"expert intermediate");
        joins=alloc(256*4,"expert completion counters");
        std::memset(joins.contents(),0,joins.sizeBytes());
    }
}

void Products::linear(CommandGraph &graph,const Projection &p,MetalBuffer x,MetalBuffer y,uint32_t rows,bool bf16) const {
    auto &a=*p.matrix;
    auto k=a.in,n=a.out;
    if (!rows || rows>(n==vocabulary?readoutCapacity:capacity)) throw std::out_of_range("linear tile rows");
    if (bf16 && !directInput(p,rows)) throw std::invalid_argument("invalid direct input");
    fits(x,(bf16?2ull:4ull)*k*rows); fits(y,4ull*n*rows);
    if (a.scaleGroup) {
        if (a.scaleGroup!=128 || n%8) throw std::invalid_argument("router groups");
        auto tile=policy.router(rows,bf16,k,n);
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
        if (bf16) graph.specialize(std::array<uint32_t,5>{0,0,0,0,1});
        else graph.specialize(U4{0,0,0,0});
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
    bool staged=tile.rows==1 && tile.function.rfind("t_staged_",0)==0;
    if (!policy.trunkChoice(k,n,a.blockOut,rows,a.readout,a.rateCode()) &&
        policy.exactOddRows && k==3072 && a.rateCode()==304 && a.group=="linear_gate" &&
        a.blockOut==128 && (n==8192 || n==16384) && tile.rows==1) {
        if (rows==3) { staged=true; tile.columnGroups=1; tile.function="t_staged_3"; }
    }
    uint32_t ns=tile.splits,cg=tile.columnGroups, r=up(rows,tile.rows)*tile.rows;
    std::array<uint32_t,8> tp{k,n,r,ns,k/(16*ns),0,0,rows};
    U4 fc{a.rateCode(),a.mult,a.mask,a.blockOut};
    if (tile.rows==1) {
        auto ch=vectorChunk(k,ns,policy.vectorRows(rows));
        if (!ch) throw std::invalid_argument("unsupported GEMV split");
        tp={k,n,k/ns,ns,ch,cg,0,rows};
        if (staged) {
            graph.add("trunk/t_stage",{x,p.suh,xp},DispatchSize{k/128,policy.vectorRows(rows),1},DispatchSize{32,1,1});
            graph.parameterAt(2,tp);
            if (bf16) graph.specialize(std::array<uint32_t,5>{a.rateCode(),a.mult,a.mask,a.blockOut,1});
            else graph.specialize(fc);
            x=xp;
        }
        graph.add("trunk/"+tile.function,{x,p.tiles,p.suh,p.svh,y,partial,counter},
                  DispatchSize{n/(32*cg),ns,1},DispatchSize{64*cg,1,1});
        graph.parameterAt(6,tp);
        if (bf16) graph.specialize(std::array<uint32_t,5>{a.rateCode(),a.mult,a.mask,a.blockOut,1});
        else graph.specialize(fc);
    } else {
        graph.add("trunk/t_xprep",{x,p.suh,xp},DispatchSize{k/128,r,1},DispatchSize{32,1,1});
        graph.parameterAt(2,tp); graph.specialize(fc);
        if (tile.fused && a.group=="linear_gate" &&
            policy.integerTile(a.byteGrid,rows,k,n,a.blockOut,modelWidth,widestGate)) {
            tp={k,n,rows,1,k/16,3,0,rows};
            graph.add("trunk/x16_bytes",{p.tiles,byteWeights},DispatchSize{k/128,n/16,1},DispatchSize{256,1,1});
            graph.parameterAt(1,tp); graph.specialize(fc);
            graph.add("trunk/x16_digits",{xp,digits,scales},DispatchSize{rows,1,1},DispatchSize{256,1,1});
            graph.parameterAt(1,tp); graph.specialize(fc);
            graph.add("trunk/x16_product",{digits,byteWeights,digitProduct},DispatchSize{n/64,3*rows/64,1},
                      DispatchSize{128,1,1});
            graph.parameterAt(2,U4{3*rows,n,k,0});
            graph.add("trunk/x16_combine",{digitProduct,p.svh,y,scales},
                      DispatchSize{n/128,rows,1},DispatchSize{32,1,1});
            graph.parameterAt(2,tp); graph.specialize(fc);
            return;
        }
        std::vector<MetalBuffer> args{xp,p.tiles,tile.fused?y:partial};
        if (tile.fused) args.push_back(p.svh);
        graph.add("trunk/"+tile.function,std::move(args),DispatchSize{tile.fused?n/128:n/tile.width,r/tile.rows,ns},
                  DispatchSize{tile.fused?256u:32u,1,1});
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
        a.rateCode()!=b.rateCode() || a.mult!=b.mult || a.mask!=b.mask) return false;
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
    graph.specialize(U4{a.rateCode(),a.mult,a.mask,a.blockOut});
    return true;
}

bool Products::shared(CommandGraph &graph,const Projection &gate,const Projection &u,const Projection &latent,
                      MetalBuffer x,MetalBuffer gateUp,MetalBuffer routed,uint32_t rows) const {
    auto &a=*gate.matrix;
    auto k=a.in,n=a.out;
    auto same=[&](const format::Matrix &m) {
        return !m.mixGroup && !m.scaleGroup && m.in==k && m.out==n && m.blockOut==a.blockOut &&
               m.rateCode()==a.rateCode() && m.mult==a.mult && m.mask==a.mask;
    };
    if (!rows || rows>8 || rows>capacity || !same(a) || !same(*u.matrix) || !same(*latent.matrix)) return false;
    auto tile=policy.trunk(k,n,a.blockOut,rows,false,a.rateCode());
    auto r=policy.vectorRows(rows),ns=tile.splits,cg=tile.columnGroups;
    if (tile.rows!=1 || 3ull*r*ns*n*4>partial.sizeBytes() || 3ull*n/a.blockOut*4>counter.sizeBytes()) return false;
    auto ch=vectorChunk(k,ns,r);
    if (!ch) return false;
    fits(x,4ull*k*rows); fits(gateUp,8ull*n*rows); fits(routed,4ull*n*rows);
    graph.add("trunk/t_shared_"+std::to_string(r),
              {x,gate.tiles,gate.suh,gate.svh,gateUp,partial,counter,u.tiles,u.suh,u.svh,
               latent.tiles,latent.suh,latent.svh,routed},
              DispatchSize{n/(32*cg),ns,3},DispatchSize{64*cg,1,1});
    graph.parameterAt(6,std::array<uint32_t,8>{k,n,k/ns,ns,ch,cg,0,rows});
    graph.specialize(U4{a.rateCode(),a.mult,a.mask,a.blockOut});
    return true;
}

// The router already hands the host every selected slot. Prepare the
// narrow group records in that idle-GPU interval. Insertion order within
// each expert is essential for a mixed matrix/scalar tail at sixteen rows.
bool Products::hostGroups(uint32_t rows) const {
    return rows>=2 && rows<=16 && rows<capacity && !policy.foldExpert;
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
    auto tile=policy.expert(layer,rows);
    auto &fc=tile.constants;
    auto prefix="experts/"+std::to_string(layer)+"/";
    // A single group per slot is an upper bound. Empty groups take part
    // in the final reduction barrier, even for absent records.
    if (policy.foldExpert && tile.narrow && slots<=256 && hidden/128<=256) {
        auto blocks=hidden/128;
        graph.add(prefix+"e_gprep",{x,ids,b.descriptors,b.descriptors,b.addresses,groups,act},
                  DispatchSize{1+up(blocks*slots,8),1,1},DispatchSize{256,1,1});
        graph.parameterAt(5,std::array<uint32_t,2>{slots,tile.group});
        graph.specialize(fc);
        for (bool down:{false,true}) {
            uint32_t columns=hidden/(down?32:16);
            auto op=prefix+(down?"e_downr_rg":"e_gum_rg")+std::to_string(tile.group);
            std::vector<MetalBuffer> args{b.descriptors,b.addresses,groups,down?mid:act,product,b.descriptors,b.items};
            if (down) args.insert(args.end(),{ids,scores,out,joins});
            else args.insert(args.end(),{mid,joins});
            graph.add(op,std::move(args),DispatchSize{columns/(fc[3]?1:fc[2]),slots,fc[down?1:0]},
                      DispatchSize{32*fc[2],1,1});
            graph.specialize(fc);
            graph.scratch(fc[3]?32*16*fc[2]*tile.group:16);
        }
        return;
    }
    // Bound the histogram without reading it back. Empty groups return
    // before touching either the input vector or the expert's address.
    uint32_t window=slots/tile.bins;
    uint32_t stride=(window+std::min(window,HY4_EXPERTS)*(tile.group-1))/tile.group;
    if (!tile.direct && !grouped) {
        graph.add(prefix+(tile.narrow?"e_group":"e_wide"),{ids,b.descriptors,groups},
                  U4{window,tile.group,0,stride},{tile.bins,1,1},{tile.narrow?256u:512u,1,1});
        graph.specialize(fc);
    }
    // In addressed mode the first legacy source argument is unused.
    auto prep=[&](const std::string &name,MetalBuffer src) {
        graph.add(prefix+name,{src,ids,b.descriptors,b.descriptors,b.addresses,act},
                  DispatchSize{hidden/128,slots,1},DispatchSize{32,1,1});
        graph.specialize(fc);
    };
    auto multiply=[&](bool down) {
        auto op=prefix+(down?"e_down_":"e_gu_")+policy.product(tile,rows);
        uint32_t sgs=fc[2],columns=down?hidden/32:hidden/16;
        graph.add(op,{b.descriptors,b.addresses,tile.direct?ids:groups,act,product,b.descriptors,b.items},
                  DispatchSize{up(columns,fc[3]?1:sgs),stride*tile.bins,fc[down?1:0]},
                  DispatchSize{32*sgs,1,1});
        if (policy.exactOddRows && layer<18 && rows>=3 && rows<=5 && tile.shortProduct)
            graph.specialize(std::array<uint32_t,5>{fc[0],fc[1],fc[2],fc[3],1});
        else graph.specialize(fc);
        if (grouped) graph.indirect({groups,4ull*(groupWords*slots+(down?3u:0u))});
        graph.scratch(fc[3]?32*16*sgs*tile.group:16);
    };
    prep("e_prep",x);
    multiply(false);
    prep("e_mid",product);
    multiply(true);
    // The original e_reduce ABI can save each unweighted slot before
    // reduction. Replaying those slots at the original pick index avoids
    // a different sum order when only a subset waited for storage.
    auto reduce=[&](MetalBuffer dst,bool save) {
        graph.add(prefix+"e_reduce",{product,ids,b.descriptors,b.descriptors,b.addresses,scores,
                                     dst,priorSlots?priorSlots:x},
                  DispatchSize{hidden/128,rows,1},DispatchSize{32*HY4_TOP_K,1,1});
        graph.parameterAt(7,std::array<uint32_t,5>{slots,tile.group,uint32_t(save),stride,uint32_t(bool(priorSlots))});
        graph.specialize(fc);
    };
    if (saveSlots) reduce(saveSlots,true);
    reduce(out,false);
}
// whether linear() can run this projection at `rows` with the tile the policy gives now (its scratch is
// sized by the rule's tiles; a measured alternative must fit the same buffers, so the memory plan is unchanged).
bool Products::fitsLinear(const Projection &p,uint32_t rows) const {
    auto &a=*p.matrix;
    const auto k=a.in,n=a.out;
    if (!rows || rows>(n==vocabulary?readoutCapacity:capacity)) return false;
    if (a.scaleGroup) {
        auto tile=policy.router(rows,false,k,n);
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
