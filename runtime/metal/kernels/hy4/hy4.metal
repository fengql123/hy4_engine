// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
#include "activation.h"
#include "hy4_abi.h"
#include "draw.h"
#include <metal_stdlib>
using namespace metal;

kernel void hy4_narrow(device const float *src,device bfloat *dst,constant uint4 &p,
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x<p.x) dst[g.y*p.y+p.z+g.x]=bfloat(src[g.y*p.x+g.x]);
}
// Trellis position of tile element (r = input offset, c = output offset): the inverse of Sushi's tensorCorePerm.
static inline uint trellis_pos(uint r, uint c) {
  const uint th = (c & 7u) * 4u + ((r & 7u) >> 1);
  const uint k = (c >> 3) * 4u + (r >> 3) * 2u + (r & 1u);
  return th * 8u + k;
}

// The 16 stream bits ending at bit `end` (exclusive), tail-biting over `nw` words; the oldest bit is the MSB.
static inline uint window16(device const uint* w, uint nw, uint end) {
  const uint total = nw * 32u;
  const uint p = (end + total - 16u) % total;
  const uint wi = p >> 5;
  const ulong hi = (ulong)w[wi];
  const ulong lo = (ulong)w[(wi + 1u == nw) ? 0u : wi + 1u];
  const ulong both = (hi << 32) | lo;
  return (uint)((both >> (48u - (p & 31u))) & 0xFFFFul);
}

// f16(f16(half(lo v) + half(hi v)) x 4096), v = ((c & 0x7FFF) * mult) & mask.
static inline float spec1_value(uint win, uint mult, uint mask) {
  const uint v = ((win & 0x7FFFu) * mult) & mask;
  const float a = float(as_type<half>(ushort(v & 0xFFFFu)));
  const float b = float(as_type<half>(ushort(v >> 16)));
  const half s = half(a + b);
  return float(half(float(s) * 4096.0f));
}

// One column of a token's row, i = 128 block + lane: the transpose of the STQ linear applied to a one-hot vector. Only one
// output Hadamard block contributes to a row; its transform comes first, then the input transform over the 128 lanes.
inline float embedded(device const uint *tiles,device const half *su,device const half *sv,constant uint *p,
                      uint token,uint block,uint lane,threadgroup float *shared) {
    uint n=p[1],words=p[2]/2,i=block*128+lane;
    float x=0;
    for(uint c=0;c<128;++c) {
        uint o=(token&~127u)+c;
        device const uint *tile=tiles+((i/16)*(n/16)+o/16)*words;
        uint j=trellis_pos(i%16,o%16);
        float value=spec1_value(window16(tile,words,(j+1)*p[2]/16),p[3],p[4]);
        x+=(popcount(c&token)&1)?-value:value;
    }
    for(uint step=1;step<128;step*=2) {
        shared[lane]=x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float other=shared[lane^step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x=lane&step?other-x:x+other;
    }
    return x*(1.0f/128)*float(su[i])*float(sv[token]);
}

kernel void hy4_embed(device const uint *ids [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                     device const half *su [[buffer(2)]], device const half *sv [[buffer(3)]],
                     device Hy4Act *out [[buffer(4)]],constant uint *p [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float shared[128];
    uint token=ids[group.y];
    if(token>=p[1]) return;
    Hy4Act value=Hy4Act(embedded(tiles,su,sv,p,token,group.x,lane,shared));
    for(uint stream=0;stream<p[5];++stream) out[(group.y*p[5]+stream)*p[0]+group.x*128+lane]=value;
}

kernel void hy4_scatter(device const float *src,device float *dst,constant uint4 &p,
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x<p.x) dst[g.y*p.y+p.z+g.x]=src[g.y*p.x+g.x];
}

// The best token of every block of each row's vocabulary, (score bits, token), by the row's draw (draw.h); the host takes
// the best block. A block is every HY4_CHOICE_BLOCKS-th panel of 128 tokens, a SIMD group's. p: the panels.
kernel void hy4_choose(device const float *logits [[buffer(0)]],device const Hy4Draw *draws [[buffer(1)]],
                       device uint2 *best [[buffer(2)]],constant uint &panels [[buffer(3)]],
                       uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                       uint groups [[simdgroups_per_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint block=g.x*groups+sg;
    const Hy4Draw d=draws[g.y];
    device const float *row=logits+size_t(g.y)*panels*128+lane;
    float top=-INFINITY;uint token=~0u;
    for(uint panel=block;panel<panels;panel+=HY4_CHOICE_BLOCKS) {
        device const float *l=row+panel*128;
        uint first;
        const float m=bestOf(drawScores(float4(l[0],l[32],l[64],l[96]),panel,lane,d),panel,lane,first);
        if(m>top){top=m;token=first;}
    }
    const float m=simd_max(top);
    token=simd_min(top==m?token:~0u);
    if(!lane)best[g.y*HY4_CHOICE_BLOCKS+block]=uint2(as_type<uint>(m),token);
}

// ------------------------------------------------------------------ the drafter (Target::draft)
// The rows of every lane's block: its anchor's embedding with the gated fusion of the target's last hidden row, then mask
// tokens. embed: the lanes' anchors, then the mask. p: columns / 4, lanes. A thread per (4 columns, row).
kernel void draft_spread(device const float4 *embed [[buffer(0)]],device const float4 *fused [[buffer(1)]],
                         device const float4 *gate [[buffer(2)]],device const Hy4RowInfo *info [[buffer(3)]],
                         device float4 *x [[buffer(4)]],constant uint2 &p [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
    const uint lane=info[g.y].lane;
    const bool anchor=info[g.y].slot==info[g.y].history;
    float4 v=embed[(anchor?lane:p.y)*p.x+g.x];
    if(anchor)v+=gate[g.x]*fused[lane*p.x+g.x];
    x[g.y*p.x+g.x]=v;
}

// 1 / RMS of a row of 128 n values, four a thread over n SIMD groups.
inline float inverseRms(float4 v,uint n,float eps,uint sg,uint lane,threadgroup float *partial) {
    const float a=simd_sum(dot(v,v));
    if(!lane)partial[sg]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum=simd_sum(lane<n?partial[lane]:0.0f);
    return precise::rsqrt(sum/float(128*n)+eps);
}

// The rows that make proposals, step by step (rows: their row of x): normed for the vocabulary, and normed again as the
// left half of the correction's input. One threadgroup a row.
kernel void draft_norms(device const float4 *x [[buffer(0)]],device const uint *rows [[buffer(1)]],
                        device const float4 *last [[buffer(2)]],device const float4 *again [[buffer(3)]],
                        device float4 *hidden [[buffer(4)]],device float4 *input [[buffer(5)]],
                        constant float &eps [[buffer(6)]],uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width=HY4_HIDDEN/4,groups=width/32;
    threadgroup float partial[groups];
    float4 v=x[rows[row]*width+t];
    v=last[t]*(v*inverseRms(v,groups,eps,sg,lane,partial));
    hidden[row*width+t]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    input[2*row*width+t]=again[t]*(v*inverseRms(v,groups,eps,sg,lane,partial));
}

// A step's rows: each lane's hidden state and its correction by the proposal before (x, replaced by the sum), and the
// logit of the chance that the target takes this step's proposal. p: step, proposals a lane. One threadgroup a lane.
kernel void draft_correct(device const float4 *hidden [[buffer(0)]],device float4 *x [[buffer(1)]],
                          device const bfloat4 *w [[buffer(2)]],device const bfloat *bias [[buffer(3)]],
                          device float *proposals [[buffer(4)]],constant uint2 &p [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width=HY4_HIDDEN/4,groups=width/32;
    threadgroup float partial[groups];
    const float4 v=hidden[row*width+t]+x[row*width+t];
    x[row*width+t]=v;
    const float a=simd_sum(dot(float4(w[t]),v));
    if(!lane)partial[sg]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum=simd_sum(lane<groups?partial[lane]:0.0f);
    if(!t)proposals[2*(row*p.y+p.x)+1]=sum+float(bias[0]);
}

// Each lane's proposal, the best of its panels' winners, and its embedding for the next step. Every group finds the
// proposal itself, so none waits for another to publish it. p: the embedding's five numbers (hy4_embed), panels a lane,
// step, proposals a lane. A threadgroup per (128 columns, lane); one a lane after the last step, which needs no embedding.
kernel void draft_feedback(device const uint2 *winners [[buffer(0)]],device uint *proposals [[buffer(1)]],
                           device const uint *tiles [[buffer(2)]],device const half *su [[buffer(3)]],
                           device const half *sv [[buffer(4)]],device float *out [[buffer(5)]],
                           constant uint *p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
                           uint2 groups [[threadgroups_per_grid]],uint t [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared[128];
    float m=-INFINITY;uint pick=~0u;
    for(uint j=lane;j<p[5];j+=32) {
        const uint2 pair=winners[g.y*p[5]+j];
        const float v=as_type<float>(pair.x);
        if(v>m || (v==m && pair.y<pick)){m=v;pick=pair.y;}
    }
    const float best=simd_max(m);
    const uint token=simd_min(m==best?pick:~0u);
    if(!g.x && !t)proposals[2*(g.y*p[7]+p[6])]=token;
    if(groups.x==1 || token>=p[1])return;
    out[g.y*p[0]+g.x*128+t]=embedded(tiles,su,sv,p,token,g.x,t,shared);
}
