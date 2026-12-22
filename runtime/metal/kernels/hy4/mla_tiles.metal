#include "activation.h"
// Project several queries with the same weights. Keep the inner products,
// the SIMD reduction and the two gate roundings from hy4_core.metal.
#include <metal_stdlib>
#include "hy4_abi.h"
using namespace metal;

kernel void hy4_mla_absorb8(device const Hy4Act *q [[buffer(0)]],
                            device const bfloat *kv [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant Hy4AbsorbParams &p [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint head=group.y, first=8*group.x, j=tid*2;
    threadgroup float x[HY4_NOPE_DIMS][8];
    // Each of the eight SIMD groups stages a different input row.
    uint row=first+tid/32, lane=tid%32;
    const device Hy4Act *input=q+size_t(row)*p.q_stride+head*HY4_QUERY_HEAD;
    for (uint d=lane;d<HY4_NOPE_DIMS;d+=32)
        x[d][tid/32]=float(input[d]);
    device float *rot=out+(row*p.heads+head)*HY4_Q_LATENT+HY4_LATENT;
    rot[lane]=float(input[HY4_NOPE_DIMS+lane]);
    rot[lane+32]=float(input[HY4_NOPE_DIMS+lane+32]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 acc[8]={};
    for (uint d=0;d<HY4_NOPE_DIMS;++d) {
        auto b=float2(*reinterpret_cast<device const bfloat2*>(kv+
                       (head*HY4_KV_B_ROWS+d)*HY4_LATENT+j));
        #pragma unroll
        for (uint i=0;i<8;++i) acc[i]+=x[d][i]*b;
    }
    #pragma unroll
    for (uint i=0;i<8;++i)
        *reinterpret_cast<device float2*>(out+((first+i)*p.heads+head)*HY4_Q_LATENT+j)=acc[i];
}

kernel void hy4_mla_expand4(device const float *o_latent [[buffer(0)]],
                            device const bfloat *kv [[buffer(1)]],
                            device const Hy4Act *gate [[buffer(2)]],
                            device Hy4Act *out [[buffer(3)]],
                            constant Hy4ExpandParams &p [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint head=group.y, first=4*group.x;
    float4 lv[4][4];
    #pragma unroll
    for (uint i=0;i<4;++i) {
        auto ol=reinterpret_cast<device const float4*>(o_latent+
                   ((first+i)*p.heads+head)*HY4_LATENT+lane*16);
        for (uint j=0;j<4;++j) lv[i][j]=ol[j];
    }
    for (uint k=0;k<32;++k) {
        const uint v=simd*32+k;
        const uint w=head*HY4_KV_B_ROWS+HY4_NOPE_DIMS+v;
        auto codes=reinterpret_cast<device const bfloat4*>(kv+w*HY4_LATENT+lane*16);
        float4 sum=0;
        #pragma unroll
        for (uint j=0;j<4;++j) {
            float4 b=float4(codes[j]);
            for (uint i=0;i<4;++i) sum[i]+=dot(b,lv[i][j]);
        }
        sum=simd_sum(sum);
        if (lane==k) {
            #pragma unroll
            for (uint i=0;i<4;++i) {
                float g=float(gate[(first+i)*p.gate_stride+head*HY4_VALUE_DIMS+v]);
                out[((first+i)*p.heads+head)*HY4_VALUE_DIMS+v]=
                   Hy4Act(float(Hy4Act(sum[i]))*float(Hy4Act(hy4Sigmoid(g))));
            }
        }
    }
}
