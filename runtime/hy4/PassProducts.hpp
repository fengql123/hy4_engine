#pragma once
#include "hy4/Products.hpp"
#include <initializer_list>
#include <utility>

// The dense products of a prompt pass, each of their steps on its own, so that the pass can put steps that wait for the memory beside
// others that compute. They take two rows of inputs in one FP32 operand, prepared for it (kernels/hy4/pack.h). The live rows are padded
// with zeros to whole SIMD groups of 32.
namespace splash::hy4::pass {
using metal::DispatchSize;

inline constexpr uint32_t kRows=32, kSum=16;   // the rows of a tile, the inputs of a sum
inline constexpr uint32_t padded(uint32_t rows) {return (rows+kRows-1)/kRows*kRows;}

// A product's prepared inputs, 2 bytes each, and the factors, 2 bytes for kSum of them, that take its sums back.
struct Inputs {
    MetalBuffer x,factors;
    operator const MetalBuffer &() const {return x;}
};

inline std::array<uint32_t,8> parameters(const format::Matrix &a,uint32_t rows,uint32_t splits=1,uint32_t apart=0) {
    return {a.in,a.out,8,splits,a.in/(16*splits),apart,a.out,rows};
}
inline void finish(CommandGraph &graph,const format::Matrix &a,uint32_t index,const std::array<uint32_t,8> &p) {
    graph.parameterAt(index,p);
    graph.specialize(a.constants());
}

// The inputs of up to three products of the same rows, x float [rows][inputs], or half.
inline void prepare(CommandGraph &graph,const MetalBuffer &x,uint32_t rows,
                    std::initializer_list<std::pair<const Projection *,Inputs>> to,bool half=false) {
    const auto &first=*to.begin();
    std::vector<MetalBuffer> buffers{x};
    for (uint32_t i=0;i<3;++i) buffers.push_back(i<to.size() ? (to.begin()+i)->first->suh : first.first->suh);
    for (uint32_t i=0;i<3;++i) buffers.push_back(i<to.size() ? (to.begin()+i)->second.x : first.second.x);
    for (uint32_t i=0;i<3;++i) buffers.push_back(i<to.size() ? (to.begin()+i)->second.factors : first.second.factors);
    const auto &a=*first.first->matrix;
    graph.add(half ? "trunk/t_prep_half" : "trunk/t_prep",std::move(buffers),{a.in/128,padded(rows)/8,1},{32,1,1});
    finish(graph,a,10,parameters(a,rows,uint32_t(to.size())));
}
// Those of a gated block's down product from half rows of its gate and up.
inline void prepareGated(CommandGraph &graph,const Projection &p,const MetalBuffer &gate,const MetalBuffer &up,
                         const Inputs &to,uint32_t rows) {
    const auto &a=*p.matrix;
    graph.add("trunk/t_gateprep",{gate,up,p.suh,to.x,to.factors},DispatchSize{a.in/128,padded(rows)/8,1},DispatchSize{32,1,1});
    finish(graph,a,5,parameters(a,rows));
}
// Those of a matrix whose blocks of inputs are mixed first, from half rows.
inline void prepareMixed(CommandGraph &graph,const Projection &p,const MetalBuffer &x,const Inputs &to,uint32_t rows) {
    const auto &a=*p.matrix;
    graph.add("trunk/t_mixprep_"+std::to_string(a.mixGroup),{x,p.signs,p.permutation,p.suh,to.x,to.factors},
              DispatchSize{padded(rows)/8,a.in/(128*a.mixGroup),1},DispatchSize{1024,1,1});
    finish(graph,a,6,parameters(a,rows));
}

// The product with its output step inside: half rows.
inline void product(CommandGraph &graph,const Projection &p,const Inputs &x,const MetalBuffer &y,uint32_t rows) {
    const auto &a=*p.matrix;
    graph.add("trunk/t_pass_half",{x.x,p.tiles,y,p.svh,x.factors},DispatchSize{a.out/128,padded(rows)/kRows,1},DispatchSize{128,1,1});
    finish(graph,a,2,parameters(a,rows));
}

// The product in parts of its inputs, whose sums the output step adds up into float rows, or half ones. Small threadgroups leave few cores idle at
// the end of a dispatch, so few rows take more parts.
inline uint32_t splits(const Projection &p,uint32_t rows) {
    uint32_t n=1;
    while (n<8 && 2*n*padded(rows)<=Products::kPassRows && p.matrix->in%(256*n)==0) n*=2;
    return n;
}
inline uint64_t partialBytes(const Projection &p,uint32_t rows) {return 4ull*splits(p,rows)*padded(rows)*p.matrix->out;}
inline void splitProduct(CommandGraph &graph,const Projection &p,const Inputs &x,const MetalBuffer &partial,uint32_t rows) {
    const auto &a=*p.matrix;
    const uint32_t n=splits(p,rows);
    graph.add("trunk/t_pass_part",{x.x,p.tiles,partial,x.factors},DispatchSize{a.out/32,padded(rows)/kRows,n},DispatchSize{32,1,1});
    finish(graph,a,2,parameters(a,rows,n,padded(rows)));
}
inline void sumSplits(CommandGraph &graph,const Projection &p,const MetalBuffer &partial,const MetalBuffer &y,uint32_t rows,bool half=false) {
    const auto &a=*p.matrix;
    graph.add(half ? "trunk/t_xout_half" : "trunk/t_xout",{partial,p.svh,y},DispatchSize{a.out/a.blockOut,rows,1},DispatchSize{32,1,1});
    finish(graph,a,2,parameters(a,rows,splits(p,rows),padded(rows)));
}

} // namespace splash::hy4::pass
