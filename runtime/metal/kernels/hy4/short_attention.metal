// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// Sushi short causal path. Split the score's latent dot exactly as in the
// non-NAX Steel product. The rope dot remains separate until softmax.
// A threadgroup holds only eight heads of scores, never the KV history.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "kv_slot.h"
using namespace metal;

template <class Pages>
inline float2 keypair(thread const Pages &pages, device const SplashKvPage *table,
                      uint t,uint c,uint length) {
    if (t>=length) return 0;
    return pages.pair(table,t,c);
}

inline simdgroup_float8x8 shortTile(float2 v) {
    simdgroup_float8x8 result;
    result.thread_elements()[0]=v.x;
    result.thread_elements()[1]=v.y;
    return result;
}
inline float2 pairOf(simdgroup_float8x8 m) {
    return {m.thread_elements()[0],m.thread_elements()[1]};
}
// With one visible key, tensor/matmul.zig selects GEMV. The 512
// latent columns use four partials at 32 heads, one at 64 heads. The
// rotary tail uses four lanes with a stride of sixteen elements.
template <class Pages>
inline float firstScore(device const float *query, thread const Pages &pages,
                        device const SplashKvPage *table, uint lane, uint heads) {
    float latent=0,partial=0;
    bool split=HY4_LATENT>=heads*16;
    for (uint offset=0;offset<HY4_LATENT;offset+=128) {
        uint j=offset+4*lane;
        float4 x=*reinterpret_cast<device const float4 *>(query+j);
        float4 w=float4(keypair(pages,table,0,j,1),keypair(pages,table,0,j+2,1));
        if (split) partial=0;
        for (uint k=0;k<4;++k) partial=fma(x[k],w[k],partial);
        if (split || offset+128==HY4_LATENT) {
            for (ushort d=16;d>0;d/=2) partial+=simd_shuffle_down(partial,d);
            latent+=partial;
        }
    }
    float rope=0;
    for (uint j=HY4_LATENT+4*(lane%4);j<HY4_Q_LATENT;j+=16) {
        float4 x=*reinterpret_cast<device const float4 *>(query+j);
        float4 w=float4(keypair(pages,table,0,j,1),keypair(pages,table,0,j+2,1));
        for (uint k=0;k<4;++k) rope=fma(x[k],w[k],rope);
    }
    rope+=simd_shuffle_down(rope,2);
    rope+=simd_shuffle_down(rope,1);
    return latent+rope;
}
// Causal blocks with at most sixteen visible keys. Distribute the
// existing latent splits across all eight SIMD groups. Sum their
// fragments in the same order, with the rotary fragment last.
template<bool Small, bool Tiny=false, bool Q8=false>
kernel void p1_score(device const float *q [[buffer(0)]],device const Hy4RowInfo *rows [[buffer(1)]],
                     device const SplashKvPage *table [[buffer(2)]],device const float *sink [[buffer(3)]],
                     device float *out [[buffer(4)]],device const SplashLaneRows *lanes [[buffer(5)]],
                     constant Hy4AttendParams &p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const auto mine=lanes[p.lane];
    if (g.x>=mine.rows) return;
    const uint row=mine.first+g.x,h=8*g.y,n=rows[row].position+1;
    const Hy4Slot<Q8> pages(SplashKvLayer{p.extent_pages,p.layer_offset});
    constexpr uint stride=Tiny ? 12 : Small ? 20 : 132;
    threadgroup float s[8*stride];
    // The two entries owned by a SIMD lane are adjacent in a matrix row.
    uint rr=((lane/4)&4)+(lane/2)%4,cc=((lane/4)&2)*2+lane%2*2;
    q+=(row*p.heads+h)*HY4_Q_LATENT;
    out+=(row*p.heads+h)*HY4_LATENT;
    const uint per=(HY4_LATENT/16)/(((p.heads+31)/32)*((n+31)/32));
    uint splits=2;
    while (splits<per && splits<32) splits*=2;
    uint step=HY4_LATENT/splits;
    threadgroup float2 partials[Tiny ? 33*32 : Small ? 2*33*32 : 1];
    if (n==1) {
        float score=firstScore(q+sg*HY4_Q_LATENT,pages,table,lane,p.heads);
        if (!lane) s[sg*stride]=score*p.scale;
    } else if constexpr (Small) {
        const uint blocks=Tiny ? 1u : (n+7)/8;
        for (uint i=sg;i<blocks*(splits+1);i+=8) {
            const uint part=i/blocks,start=8*(i%blocks);
            auto a=shortTile(float2(0));
            uint end=part==splits ? HY4_Q_LATENT : (part+1)*step;
            for (uint d=part*step;d<end;d+=8) {
                simdgroup_float8x8 qa;
                simdgroup_load(qa,q+d,HY4_Q_LATENT);
                auto k0=keypair(pages,table,start+cc,d+(rr&~1u),n);
                auto k1=keypair(pages,table,start+cc+1,d+(rr&~1u),n);
                auto b=shortTile(float2(k0[rr%2],k1[rr%2]));
                simdgroup_multiply_accumulate(a,qa,b,a);
            }
            partials[i*32+lane]=pairOf(a);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg<blocks) {
            float2 total=0;
            for (uint part=0;part<=splits;++part)
                total+=partials[(part*blocks+sg)*32+lane];
            simdgroup_store(shortTile(total*p.scale),s+sg*8,stride);
        }
    } else for (uint start=sg*8;start<n;start+=64) {
        float2 total=0;
        for (uint d=0;d<HY4_Q_LATENT;) {
            uint end=d<HY4_LATENT?d+step:HY4_Q_LATENT;
            auto a=shortTile(float2(0));
            for (;d<end;d+=8) {
                simdgroup_float8x8 qa;
                simdgroup_load(qa,q+d,HY4_Q_LATENT);
                auto k0=keypair(pages,table,start+cc,d+(rr&~1u),n);
                auto k1=keypair(pages,table,start+cc+1,d+(rr&~1u),n);
                auto b=shortTile(float2(k0[rr%2],k1[rr%2]));
                simdgroup_multiply_accumulate(a,qa,b,a);
            }
            total+=pairOf(a);
        }
        simdgroup_store(shortTile(total*p.scale),s+start,stride);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Sink is the last column of a four-value-per-lane row reduction.
    float4 logits;
    for (uint j=0;j<4;++j) {
        uint k=4*lane+j;
        logits[j]=k<n?s[sg*stride+k]:k==n?sink[h+sg]:-INFINITY;
    }
    float m=simd_max(max(max(logits.x,logits.y),max(logits.z,logits.w)));
    float4 weights=fast::exp(logits-m);
    float sum=0;
    for (uint j=0;j<4;++j) sum+=weights[j];
    float inv=1.f/simd_sum(sum);
    for (uint j=0;j<4;++j) {
        uint k=4*lane+j;
        if (!Small || k<(Tiny?8u:16u)) s[sg*stride+k]=k<n?weights[j]*inv:0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col=sg*8;col<HY4_LATENT;col+=64) {
        auto a=shortTile(float2(0));
        // Steel's non-transposed FP32 product accumulates the unaligned
        // remainder first, then the complete 16-column blocks in order.
        uint aligned=Tiny ? 0u : n&~15u, tail=Tiny ? 8u : (n-aligned+7u)&~7u;
        for (uint offset=0;offset<aligned+tail;offset+=8) {
            uint k=offset<tail?aligned+offset:offset-tail;
            simdgroup_float8x8 prob;
            simdgroup_load(prob,s+k,stride);
            auto b=shortTile(keypair(pages,table,k+rr,col+cc,n));
            simdgroup_multiply_accumulate(a,prob,b,a);
        }
        simdgroup_store(a,out+col,HY4_LATENT);
    }
}


template <bool Q8>
kernel void p1_short_t(device const float *q [[buffer(0)]],device const Hy4RowInfo *rows [[buffer(1)]],
                     device const SplashKvPage *table [[buffer(2)]],device const float *sink [[buffer(3)]],
                     device float *out [[buffer(4)]],device const SplashLaneRows *lanes [[buffer(5)]],
                     constant Hy4AttendParams &p [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const auto mine=lanes[p.lane];
    if (g.x>=mine.rows) return;
    const uint row=mine.first+g.x,h=8*g.y,n=rows[row].position+1;
    const Hy4Slot<Q8> pages(SplashKvLayer{p.extent_pages,p.layer_offset});
    constexpr uint stride=260;
    threadgroup float s[8*stride];
    // The two entries owned by a SIMD lane are adjacent in a matrix row.
    uint rr=((lane/4)&4)+(lane/2)%4,cc=((lane/4)&2)*2+lane%2*2;
    q+=(row*p.heads+h)*HY4_Q_LATENT;
    out+=(row*p.heads+h)*HY4_LATENT;
    const uint per=(HY4_LATENT/16)/(((p.heads+31)/32)*((n+31)/32));
    uint splits=2;
    while (splits<per && splits<32) splits*=2;
    uint step=HY4_LATENT/splits;
    if (n==1) {
        float score=firstScore(q+sg*HY4_Q_LATENT,pages,table,lane,p.heads);
        if (!lane) s[sg*stride]=score*p.scale;
    } else for (uint start=sg*8;start<n;start+=64) {
        float2 total=0;
        for (uint d=0;d<HY4_Q_LATENT;) {
            uint end=d<HY4_LATENT?d+step:HY4_Q_LATENT;
            auto a=shortTile(float2(0));
            for (;d<end;d+=8) {
                simdgroup_float8x8 qa;
                simdgroup_load(qa,q+d,HY4_Q_LATENT);
                auto k0=keypair(pages,table,start+cc,d+(rr&~1u),n);
                auto k1=keypair(pages,table,start+cc+1,d+(rr&~1u),n);
                auto b=shortTile(float2(k0[rr%2],k1[rr%2]));
                simdgroup_multiply_accumulate(a,qa,b,a);
            }
            total+=pairOf(a);
        }
        simdgroup_store(shortTile(total*p.scale),s+start,stride);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Sink is the last column of a four-value-per-lane row reduction.
    float4 logits,second;
    for (uint j=0;j<4;++j) {
        uint k=4*lane+j;
        logits[j]=k<n?s[sg*stride+k]:k==n?sink[h+sg]:-INFINITY;
        k+=128;
        second[j]=k<n?s[sg*stride+k]:k==n?sink[h+sg]:-INFINITY;
    }
    float m=simd_max(max(max(logits.x,logits.y),max(logits.z,logits.w)));
    // Sushi assigns four consecutive columns to each thread. For the
    // second SIMD group the same lanes handle the next 128 columns.
    // Keep both partial sums separate until the final reduction.
    if (n>=128) m=max(m,simd_max(max(max(second.x,second.y),max(second.z,second.w))));
    float4 weights=fast::exp(logits-m);
    float sum=0;
    for (uint j=0;j<4;++j) sum+=weights[j];
    sum=simd_sum(sum);
    if (n>=128) {
        second=fast::exp(second-m);
        float partial=0;
        for (uint j=0;j<4;++j) partial+=second[j];
        sum+=simd_sum(partial);
    }
    float inv=1.f/sum;
    for (uint j=0;j<4;++j) {
        uint k=4*lane+j;
        s[sg*stride+k]=k<n?weights[j]*inv:0;
        if (n>=128) s[sg*stride+k+128]=k+128<n?second[j]*inv:0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col=sg*8;col<HY4_LATENT;col+=64) {
        auto a=shortTile(float2(0));
        // Steel's non-transposed FP32 product accumulates the unaligned
        // remainder first, then the complete 16-column blocks in order.
        uint aligned=n&~15u, tail=(n-aligned+7u)&~7u;
        for (uint offset=0;offset<aligned+tail;offset+=8) {
            uint k=offset<tail?aligned+offset:offset-tail;
            simdgroup_float8x8 prob;
            simdgroup_load(prob,s+k,stride);
            auto b=shortTile(keypair(pages,table,k+rr,col+cc,n));
            simdgroup_multiply_accumulate(a,prob,b,a);
        }
        simdgroup_store(a,out+col,HY4_LATENT);
    }
}

// Used only by the numerical probe to check the dequantized pages.
template <bool Q8>
kernel void p1_read_kv_t(device const Hy4RowInfo *rows [[buffer(0)]],
                       device const SplashKvPage *table [[buffer(1)]],
                       device float2 *out [[buffer(2)]],
                       constant Hy4KvWriteParams &p [[buffer(3)]],
                       uint2 id [[thread_position_in_grid]]) {
    const Hy4Slot<Q8> pages(SplashKvLayer{p.extent_pages,p.layer_offset});
    out[id.y*(HY4_LATENT/2)+id.x]=keypair(pages,table,rows[id.y].slot,id.x*2,~0u);
}

template [[host_name("p1_short16")]] kernel void p1_score<true>(
    device const float *,device const Hy4RowInfo *,device const SplashKvPage *,device const float *,
    device float *,device const SplashLaneRows *,constant Hy4AttendParams &,uint2,uint,uint);
template [[host_name("p1_short8")]] kernel void p1_score<true,true>(
    device const float *,device const Hy4RowInfo *,device const SplashKvPage *,device const float *,
    device float *,device const SplashLaneRows *,constant Hy4AttendParams &,uint2,uint,uint);
template [[host_name("p1_short")]] kernel void p1_short_t<false>(
    device const float *,device const Hy4RowInfo *,device const SplashKvPage *,device const float *,
    device float *,device const SplashLaneRows *,constant Hy4AttendParams &,uint2,uint,uint);
template [[host_name("p1_short16_q8")]] kernel void p1_score<true,false,true>(
    device const float *,device const Hy4RowInfo *,device const SplashKvPage *,device const float *,
    device float *,device const SplashLaneRows *,constant Hy4AttendParams &,uint2,uint,uint);
template [[host_name("p1_short8_q8")]] kernel void p1_score<true,true,true>(
    device const float *,device const Hy4RowInfo *,device const SplashKvPage *,device const float *,
    device float *,device const SplashLaneRows *,constant Hy4AttendParams &,uint2,uint,uint);
template [[host_name("p1_short_q8")]] kernel void p1_short_t<true>(
    device const float *,device const Hy4RowInfo *,device const SplashKvPage *,device const float *,
    device float *,device const SplashLaneRows *,constant Hy4AttendParams &,uint2,uint,uint);
template [[host_name("p1_read_kv")]] kernel void p1_read_kv_t<false>(device const Hy4RowInfo *,device const SplashKvPage *,device float2 *,constant Hy4KvWriteParams &,uint2);
template [[host_name("p1_read_kv_q8")]] kernel void p1_read_kv_t<true>(device const Hy4RowInfo *,device const SplashKvPage *,device float2 *,constant Hy4KvWriteParams &,uint2);
