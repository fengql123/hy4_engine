// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// Full Sushi prefill tiles from hy4_absorb.zig q_sg_source / v_sg_gated_source.
// Both products walk K in steps of eight. Keep two 16-wide panels of
// widened KV-B in threadgroup memory, leaving queries in their source layout.
#include <metal_simdgroup_matrix>
#include "activation.h"
#include "hy4_abi.h"

template<bool expand, bool linear=false>
inline void wideProject(device const float *x,device const bfloat *kv,device const float *gate,
                       device float *out,uint heads,uint stride,uint3 g,uint tid,
                       threadgroup float *sm,uint inputs=0,uint outStride=0,uint offset=0,
                       device const bfloat *bias=nullptr) {
    const uint inner=linear?inputs:(expand?HY4_LATENT:HY4_NOPE_DIMS);
    constexpr uint pitch=expand?20:68;
    constexpr uint panel=expand?64*pitch:16*pitch;
    constexpr uint output=expand?HY4_VALUE_DIMS:HY4_Q_LATENT;
    uint sg=tid/32,lane=tid%32;
    uint r=g.y*64+(sg/2)*32,col=g.x*64+(sg%2)*32,h=g.z;
    uint n=expand?tid/2:(tid%8)*8,k=expand?(tid%2)*8:tid/8;
    uint kc=expand?HY4_NOPE_DIMS+g.x*64+n:k;
    uint nc=expand?k:g.x*64+n;
    kv+=linear?(g.x*64+n)*inner+k:(h*HY4_KV_B_ROWS+kc)*HY4_LATENT+nc;
    x+=r*stride+h*(expand?HY4_LATENT:HY4_QUERY_HEAD);
    uint at=(expand?n:k)*pitch+(expand?k:n);
    uint jump=expand?16:16*HY4_LATENT;
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i=0;i<4;++i)
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;++j) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint u=0;u<2;++u)
        *reinterpret_cast<threadgroup float4 *>(sm+at+4*u)=float4(*reinterpret_cast<device const bfloat4 *>(kv+4*u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b=0;b<inner/16;++b) {
        threadgroup float *src=sm+(b%2)*panel;
        if (b+1<inner/16) {
            kv+=jump;
            for (uint u=0;u<2;++u)
                *reinterpret_cast<threadgroup float4 *>(sm+((b+1)%2)*panel+at+4*u)=
                    float4(*reinterpret_cast<device const bfloat4 *>(kv+4*u));
        }
        #pragma clang loop unroll(full)
        for (uint kk=0;kk<16;kk+=8) {
            simdgroup_float8x8 a[4],w[4];
            #pragma clang loop unroll(full)
            for (uint i=0;i<4;++i) {
                simdgroup_load(a[i],x+i*8*stride+b*16+kk,stride);
                uint c=sg%2*32+i*8;
                simdgroup_load(w[i],src+(expand?c*pitch+kk:kk*pitch+c),pitch,ulong2(0),expand);
            }
            #pragma clang loop unroll(full)
            for (uint i=0;i<4;++i)
                #pragma clang loop unroll(full)
                for (uint j=0;j<4;++j)
                    simdgroup_multiply_accumulate(acc[i][j],a[i],w[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row=lane/4&4u;
    row+=r+(lane/2)%4;
    col+=((lane/4)&2)*2+lane%2*2;
    #pragma clang loop unroll(full)
    for (uint i=0;i<4;++i) {
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;++j) {
            uint dst=((row+8*i)*heads+h)*output+col+8*j;
            float2 v={acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]};
            if (linear) {
                uint c=col+8*j;
                dst=(row+8*i)*outStride+offset+c;
                if (bias) v+=float2(bias[c],bias[c+1]);
            } else if (expand) v*=float2(hy4Sigmoid(gate[dst]),hy4Sigmoid(gate[dst+1]));
            *reinterpret_cast<device float2 *>(out+dst)=v;
        }
    }
}

// For wide TokenHistory and router rows linearF32As uses a widened FP32
// matrix product. The short path uses a simd reduction per output.
kernel void p1_linear64(device const bfloat *w [[buffer(0)]],device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],device const bfloat *b [[buffer(3)]],
                        constant Hy4LinearParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[2*64*20];
    wideProject<true,true>(x,w,x,y,1,p.x_stride,g,tid,sm,p.inputs,p.y_stride,p.y_column,p.has_bias?b:nullptr);
}

kernel void p1_absorb64(device const float *q [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                        device float *y [[buffer(2)]],constant Hy4AbsorbParams &p [[buffer(3)]],
                        uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[2*16*68];
    wideProject<false>(q,kv,q,y,p.heads,p.q_stride,g,tid,sm);
    // Distribute the separate rotary tail over the latent output tiles.
    uint c=g.x*8+tid%2*4,r=g.y*64+tid/2;
    *reinterpret_cast<device float4 *>(y+(r*p.heads+g.z)*HY4_Q_LATENT+HY4_LATENT+c)=
        *reinterpret_cast<device const float4 *>(q+r*p.q_stride+g.z*HY4_QUERY_HEAD+HY4_NOPE_DIMS+c);
}

kernel void p1_expand64(device const float *x [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                        device const float *gate [[buffer(2)]],device float *y [[buffer(3)]],
                        constant Hy4ExpandParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[2*64*20];
    wideProject<true>(x,kv,gate,y,p.heads,p.heads*HY4_LATENT,g,tid,sm);
}

// For a partial prefill tile use a 16 by 32 output per simdgroup.
// The matrix instructions see the same FP32 operands in the same K order
// as wideProject. Only the loads and stores on the M edge are masked.
template<bool expand, bool linear=false>
inline void edgeProject(device const float *x,device const bfloat *w,device const float *gate,
                        device float *out,uint rows,uint heads,uint stride,uint3 g,uint lane,
                        uint inputs=0,uint outStride=0,uint offset=0,device const bfloat *bias=nullptr) {
    uint inner=linear?inputs:(expand?HY4_LATENT:HY4_NOPE_DIMS);
    uint h=g.z;
    uint row=((lane/4)&4)+(lane/2)%4;
    uint pair=((lane/4)&2)*2+lane%2*2;
    uint m=g.y*16+row,n=g.x*32+pair;
    x+=h*(expand?HY4_LATENT:HY4_QUERY_HEAD);
    w+=h*HY4_KV_B_ROWS*HY4_LATENT;
    simdgroup_float8x8 acc[2][4];
    #pragma clang loop unroll(full)
    for (uint i=0;i<2;++i)
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;++j) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0;k<inner;k+=8) {
        simdgroup_float8x8 a[2];
        #pragma clang loop unroll(full)
        for (uint i=0;i<2;++i) {
            uint t=m+8*i;
            float2 v=t<rows?*reinterpret_cast<device const float2 *>(x+t*stride+k+pair):float2(0);
            a[i].thread_elements()[0]=v.x;
            a[i].thread_elements()[1]=v.y;
        }
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;++j) {
            uint col=n+j*8;
            simdgroup_float8x8 b;
            if (expand) {
                uint at=(col+(linear?0u:HY4_NOPE_DIMS))*inner+k+row;
                b.thread_elements()[0]=float(w[at]);
                b.thread_elements()[1]=float(w[at+inner]);
            } else {
                uint at=(k+row)*HY4_LATENT+col;
                float2 v=float2(*reinterpret_cast<device const bfloat2 *>(w+at));
                b.thread_elements()[0]=v.x;
                b.thread_elements()[1]=v.y;
            }
            #pragma clang loop unroll(full)
            for (uint i=0;i<2;++i)
                simdgroup_multiply_accumulate(acc[i][j],a[i],b,acc[i][j]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i=0;i<2;++i) {
        uint t=m+i*8;
        if (t>=rows) continue;
        #pragma clang loop unroll(full)
        for (uint j=0;j<4;++j) {
            uint col=n+j*8;
            uint at=(t*heads+h)*(expand?HY4_VALUE_DIMS:HY4_Q_LATENT)+col;
            float2 v={acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]};
            if (linear) {
                at=t*outStride+offset+col;
                if (bias) v+=float2(bias[col],bias[col+1]);
            } else if (expand) v*=float2(hy4Sigmoid(gate[at]),hy4Sigmoid(gate[at+1]));
            *reinterpret_cast<device float2 *>(out+at)=v;
        }
    }
}

kernel void p1_absorb_edge(device const float *q [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                          device float *y [[buffer(2)]],constant Hy4AbsorbParams &p [[buffer(3)]],
                          uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    edgeProject<false>(q,kv,q,y,p.rows,p.heads,p.q_stride,g,lane);
    uint c=g.x*4+(lane%2)*2,t=g.y*16+lane/2;
    if (t<p.rows)
        *reinterpret_cast<device float2 *>(y+(t*p.heads+g.z)*HY4_Q_LATENT+HY4_LATENT+c)=
            *reinterpret_cast<device const float2 *>(q+t*p.q_stride+g.z*HY4_QUERY_HEAD+HY4_NOPE_DIMS+c);
}

kernel void p1_expand_edge(device const float *x [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                          device const float *gate [[buffer(2)]],device float *y [[buffer(3)]],
                          constant Hy4ExpandParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    edgeProject<true>(x,kv,gate,y,p.rows,p.heads,p.heads*HY4_LATENT,g,lane);
}

kernel void p1_linear_edge(device const bfloat *w [[buffer(0)]],device const float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],device const bfloat *bias [[buffer(3)]],
                          constant Hy4LinearParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    edgeProject<true,true>(x,w,x,y,p.rows,1,p.x_stride,g,lane,p.inputs,p.y_stride,p.y_column,p.has_bias?bias:nullptr);
}
