// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
#include "activation.h"
#include <metal_stdlib>
using namespace metal;

// Projected representations shared by Splash's bf16 attention and the
// fp32 activation interface of the F4s products.
kernel void f4s_widen(device const bfloat *src, device float *dst, constant uint2 &p,
                     uint2 g [[thread_position_in_grid]]) {
    if (g.x<p.x) dst[g.y*p.x+g.x]=float(src[g.y*p.y+g.x]);
}
kernel void f4s_narrow(device const float *src,device bfloat *dst,constant uint4 &p,
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x<p.x) dst[g.y*p.y+p.z+g.x]=bfloat(src[g.y*p.x+g.x]);
}
kernel void f4s_transpose(device const float *src,device bfloat *dst,constant uint4 &p,
                         uint2 g [[thread_position_in_grid]]) {
    if (g.x<p.x) dst[g.x*p.y+p.z+g.y]=bfloat(src[g.y*p.x+g.x]);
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

// A lookup is the transpose of the STQ linear applied to a one-hot
// vector. Only one output Hadamard block contributes to a selected row.
kernel void f4s_embed(device const uint *ids [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                     device const half *su [[buffer(2)]], device const half *sv [[buffer(3)]],
                     device Hy4Act *out [[buffer(4)]],constant uint *p [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint k=p[0], n=p[1], words=p[2]/2, mult=p[3], mask=p[4], streams=p[5];
    uint token=ids[group.y], i=group.x*128+lane;
    if(token>=n) return;
    float x=0;
    for(uint c=0;c<128;++c) {
        uint o=(token&~127u)+c;
        device const uint *tile=tiles+((i/16)*(n/16)+o/16)*words;
        uint j=trellis_pos(i%16,o%16);
        float value=spec1_value(window16(tile,words,(j+1)*p[2]/16),mult,mask);
        x+=(popcount(c&token)&1)?-value:value;
    }
    threadgroup float shared[128];
    for(uint step=1;step<128;step*=2) {
        shared[lane]=x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float other=shared[lane^step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x=lane&step?other-x:x+other;
    }
    Hy4Act value=Hy4Act(x*(1.0f/128)*float(su[i])*float(sv[token]));
    for(uint stream=0;stream<streams;++stream) out[(group.y*streams+stream)*k+i]=value;
}

kernel void f4s_scatter(device const float *src,device float *dst,constant uint4 &p,
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x<p.x) dst[g.y*p.y+p.z+g.x]=src[g.y*p.x+g.x];
}

// Match hy4_embed.cols and .rows. Changing the order of these two
// transforms, or applying a single scale at the end, changes FP32 bits.
inline float p1_had(uint i,uint j) {
    constexpr float scale=0.08838834764831845f;
    return popcount(i&j)&1?-scale:scale;
}

kernel void p1_embed_column(device const uint *ids [[buffer(0)]], device const uint *tiles [[buffer(1)]],
                            device float *columns [[buffer(2)]],constant uint *p [[buffer(3)]],
                            uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    uint k=p[0], n=p[1], words=p[2]/2, token=ids[g.z];
    uint i=g.x*128+lane,o=(token&~127u)+g.y;
    device const uint *tile=tiles+((i/16)*(n/16)+o/16)*words;
    uint j=trellis_pos(i%16,o%16);
    threadgroup float col[128];
    col[lane]=spec1_value(window16(tile,words,(j+1)*p[2]/16),p[3],p[4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a=0;
    for (uint u=0;u<128;++u) a+=p1_had(u,lane)*col[u];
    columns[(g.z*128+g.y)*k+i]=a;
}

kernel void p1_embed_row(device const uint *ids [[buffer(0)]],device const float *columns [[buffer(1)]],
                         device const half *su [[buffer(2)]],device const half *sv [[buffer(3)]],
                         device float *out [[buffer(4)]],constant uint *p [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    uint k=p[0],streams=p[5],token=ids[g.y];
    float a=0;
    for (uint u=0;u<128;++u) a+=p1_had(u,token)*columns[(g.y*128+u)*k+g.x];
    float v=a*(float(su[g.x])*float(sv[token]));
    for (uint i=0;i<streams;++i) out[(g.y*streams+i)*k+g.x]=v;
}

kernel void p1_embed_select(device const uint4 *ids [[buffer(0)]],device const float *columns [[buffer(1)]],
                         device const half *su [[buffer(2)]],device const half *sv [[buffer(3)]],
                         device float *out [[buffer(4)]],constant uint *p [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    uint k=p[0],streams=p[5],token=ids[g.y].y;
    float a=0;
    for (uint u=0;u<128;++u) a+=p1_had(u,token)*columns[(ids[g.y].w*128+u)*k+g.x];
    float v=a*(float(su[g.x])*float(sv[token]));
    for (uint i=0;i<streams;++i) out[(ids[g.y].z*streams+i)*k+g.x]=v;
}

// Selection and feedback embedding in one dispatch. Each column recomputes
// the cheap local maximum so no group waits for another to publish the ID.
// Only the last column finishes the row transform, in the original order.
kernel void draft_feedback(device const uint *list [[buffer(0)]], device const uint2 *winners [[buffer(1)]],
                           device uint *id [[buffer(2)]],device const uint *tiles [[buffer(3)]],
                           device const half *su [[buffer(4)]],device const half *sv [[buffer(5)]],
                           device float *columns [[buffer(6)]],device float *out [[buffer(7)]],
                           device atomic_uint *done [[buffer(8)]],constant uint *p [[buffer(9)]],
                           uint2 g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
    float m=-INFINITY;uint pick=~0u;
    for(uint j=lane;j<list[0];j+=32){
        uint2 pair=winners[j];
        float v=as_type<float>(pair.x);
        if(v>m || (v==m && pair.y<pick)){m=v;pick=pair.y;}
    }
    uint token=simd_min(simd_max(m)==m?pick:~0u);
    if(!g.x && !g.y && !t)id[0]=token;
    if(!p[5])return;
    uint k=p[0],n=p[1],words=p[2]/2,i=g.x*128+t,o=(token&~127u)+g.y;
    device const uint *tile=tiles+((i/16)*(n/16)+o/16)*words;
    uint pos=trellis_pos(i%16,o%16);
    threadgroup float col[128];threadgroup uint last;
    col[t]=spec1_value(window16(tile,words,(pos+1)*p[2]/16),p[3],p[4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a=0;
    for(uint u=0;u<128;u++)a+=p1_had(u,t)*col[u];
    device atomic_float *ptr=(device atomic_float*)(columns+i);
    atomic_store_explicit(ptr+g.y*k,a,memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if(!t)last=atomic_fetch_add_explicit(done+g.x,1u,memory_order_relaxed)==127u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!last)return;
    atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
    float b=0;
    for(uint u=0;u<128;u++)b+=p1_had(u,token)*atomic_load_explicit(ptr+u*k,memory_order_relaxed);
    out[i]=b*(float(su[i])*float(sv[token]));
    if(!t)atomic_store_explicit(done+g.x,0u,memory_order_relaxed);
}
