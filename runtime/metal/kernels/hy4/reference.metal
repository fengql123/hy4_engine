// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// Adapted from Sushi hy4_norm.zig, hy4_hc.zig, hc_kernels.zig and hy4_row.zig.
// Keep arithmetic independent of Splash's row packing and lane schedule.
#include "activation.h"
#include "hy4_abi.h"

template<class T, class U>
inline void rms(device const T *x, device U *y, device const float *w,
                constant Hy4NormParams &p, uint2 g, uint t, uint lane, uint sg,
                threadgroup float *partial) {
    x+=ulong(g.x)*p.x_stride+g.y*p.width;
    y+=ulong(g.x)*p.y_stride+g.y*p.width;
    float v[4], a=0;
    for (int i=0;i<4;++i) {
        uint c=4*t+i;
        v[i]=c<p.width?float(x[c]):0;
        a=fma(v[i],v[i],a);
    }
    a=simd_sum(a);
    if (!lane) partial[sg]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=simd_sum(lane<(p.width+127)/128 ? partial[lane] : 0.0f);
    float inv=precise::rsqrt(sum/float(p.width)+p.eps);
    for (int i=0;i<4;++i) {
        uint c=4*t+i;
        if (c<p.width) y[c]=U((p.has_weight?w[g.y*p.weight_stride+c]:1.f)*(v[i]*inv));
    }
}

#define RMS(NAME,T,U) \
kernel void NAME(device const T *x [[buffer(0)]], device U *y [[buffer(1)]], \
                 device const float *w [[buffer(2)]], constant Hy4NormParams &p [[buffer(3)]], \
                 uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float partial[32]; \
    rms(x,y,w,p,g,t,lane,sg,partial); \
}
RMS(p1_rms_f32_f32,float,float)
RMS(p1_rms_bf16_f32,bfloat,float)
RMS(p1_rms_f32_bf16,float,bfloat)
RMS(p1_rms_bf16_bf16,bfloat,bfloat)

// A whole row fits in 24 SIMD groups. Repeat the same padded SIMD
// reduction in each group, so only the partial sums need a barrier.
kernel void p1_residual(device const float4 *x [[buffer(0)]], device const float4 *sharedRow [[buffer(1)]],
                        device const float4 *w [[buffer(2)]], device const float *post [[buffer(3)]],
                        device float4 *h [[buffer(4)]], constant Hy4ResidualParams &p [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint stride=HY4_HIDDEN/4, groups=stride/32;
    threadgroup float partial[groups];
    float4 v=x[row*stride+t];
    if (p.add_shared) v+=sharedRow[row*stride+t];
    float a=0;
    for (uint j=0;j<4;++j) a=fma(v[j],v[j],a);
    a=simd_sum(a);
    if (!lane) partial[sg]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=simd_sum(lane<groups ? partial[lane] : 0.0f);
    float inv=precise::rsqrt(sum/float(HY4_HIDDEN)+p.eps);
    float4 y=w[t]*(v*inv);
    for (uint i=0;i<HY4_STREAMS;++i) {
        uint stream=row*HY4_STREAMS+i;
        h[stream*stride+t]=post[stream]*y+h[stream*stride+t];
    }
}

// A group per mix. Each dot keeps the original lane order and FMA,
// then joins the SIMD sums in ascending order, explicitly unfused.
kernel void p1_mix(device const float *h [[buffer(0)]],device const float *fn [[buffer(1)]],
                   device float *z [[buffer(2)]],constant Hy4HyperParams &p [[buffer(3)]],
                   uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint2 groupSize [[threads_per_threadgroup]]) {
#pragma clang fp contract(off)
    const uint nt=groupSize.x;
    constexpr uint n=HY4_HIDDEN*HY4_STREAMS;
    threadgroup float2 parts[32];
    float a=0,b=0;
    for (uint k=t;k<n;k+=nt) {
        float v=h[g.y*n+k];
        a=fma(v,fn[g.x*n+k],a);
        b=fma(v,v,b);
    }
    a=simd_sum(a);
    b=simd_sum(b);
    if (!lane) parts[sg]=float2(a,b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        float2 sum=0;
        for (uint i=0;i<nt/32;++i) sum+=parts[i];
        z[g.y*p.mixes+g.x]=sum.x*precise::rsqrt(sum.y/float(n)+p.norm_eps);
    }
}

// The wide prompt path has enough independent rows to share each
// activation and its norm across all gate columns. Preserve the original
// per-thread dot, SIMD reduction, and ordered sum of threadgroup partials.
inline float row_mix(device const float *h, device const float *fn, constant Hy4HyperParams &p,
                     uint row, uint t, uint lane, uint sg, threadgroup float *partial) {
#pragma clang fp contract(off)
    constexpr uint n=HY4_STREAMS*HY4_HIDDEN,m=2*HY4_STREAMS,nt=1024,groups=nt/32;
    float a[m]={},b=0;
    for (uint k=t;k<n;k+=nt) {
        float x=h[row*n+k];
        b=fma(x,x,b);
        #pragma clang loop unroll(full)
        for (uint j=0;j<m;++j) a[j]=fma(x,fn[j*n+k],a[j]);
    }
    b=simd_sum(b);
    if (!lane) partial[m*groups+sg]=b;
    #pragma clang loop unroll(full)
    for (uint j=0;j<m;++j) {
        float value=simd_sum(a[j]);
        if (!lane) partial[j*groups+sg]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<m) {
        float2 sum=0;
        for (uint i=0;i<groups;++i) sum+=float2(partial[t*groups+i],partial[m*groups+i]);
        return sum.x*precise::rsqrt(sum.y/float(n)+p.norm_eps);
    }
    return 0;
}

kernel void p1_mix_rows(device const float *h [[buffer(0)]],device const float *fn [[buffer(1)]],
                        device float *z [[buffer(2)]],constant Hy4HyperParams &p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[(2*HY4_STREAMS+1)*32];
    float mix=row_mix(h,fn,p,row,t,lane,sg,partial);
    if (t<p.mixes) z[row*p.mixes+t]=mix;
}

// With enough independent rows, collapse in the same group. Each
// thread retains three hidden values through the ordered reduction.
kernel void p1_streams(device const float *h [[buffer(0)]], device const float *fn [[buffer(1)]],
                        device const float *base [[buffer(2)]],device const float *scale [[buffer(3)]],
                        device const float *norm [[buffer(4)]],device float *y [[buffer(5)]],
                        device float *post [[buffer(6)]],constant Hy4HyperParams &p [[buffer(7)]],
                        uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint nt=1024;
    threadgroup float partial[(2*HY4_STREAMS+1)*32];
    float mix=row_mix(h,fn,p,row,t,lane,sg,partial);
    threadgroup float pre[HY4_STREAMS], parts[32];
    if (t<p.mixes) {
        float a=mix*scale[t/HY4_STREAMS]+base[t];
        float gate=1.f/(1.f+precise::exp(-a));
        if (t<HY4_STREAMS) pre[t]=gate+p.hc_eps;
        else post[row*HY4_STREAMS+t-HY4_STREAMS]=gate*p.post_magnitude+p.hc_eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    float values[3];
    for (uint c=t;c<HY4_HIDDEN;c+=nt) {
        float v=0;
        for (uint k=0;k<HY4_STREAMS;++k) v+=pre[k]*h[(row*HY4_STREAMS+k)*HY4_HIDDEN+c];
        values[c/nt]=v;
        sum+=v*v;
    }
    sum=simd_sum(sum);
    if (!lane) parts[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0;
    for (uint i=0;i<nt/32;++i) total+=parts[i];
    float inv=precise::rsqrt(total/float(HY4_HIDDEN)+p.norm_eps);
    for (uint c=t;c<HY4_HIDDEN;c+=nt) y[row*HY4_HIDDEN+c]=norm[c]*(values[c/nt]*inv);
}

kernel void p1_collapse(device const float *h [[buffer(0)]], device const float *z [[buffer(1)]],
                        device const float *base [[buffer(2)]],device const float *scale [[buffer(3)]],
                        device const float *norm [[buffer(4)]],device float *y [[buffer(5)]],
                        device float *post [[buffer(6)]],constant Hy4HyperParams &p [[buffer(7)]],
                        uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float pre[HY4_STREAMS], parts[32];
    if (t<p.mixes) {
        float a=z[row*p.mixes+t]*scale[t/HY4_STREAMS]+base[t];
        float gate=1.f/(1.f+precise::exp(-a));
        if (t<HY4_STREAMS) pre[t]=gate+p.hc_eps;
        else post[row*HY4_STREAMS+t-HY4_STREAMS]=gate*p.post_magnitude+p.hc_eps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for (uint c=t;c<HY4_HIDDEN;c+=nt) {
        float v=0;
        for (uint k=0;k<HY4_STREAMS;++k) v+=pre[k]*h[(row*HY4_STREAMS+k)*HY4_HIDDEN+c];
        y[row*HY4_HIDDEN+c]=v;
        sum+=v*v;
    }
    sum=simd_sum(sum);
    if (!lane) parts[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0;
    for (uint i=0;i<nt/32;++i) total+=parts[i];
    float inv=precise::rsqrt(total/float(HY4_HIDDEN)+p.norm_eps);
    for (uint c=t;c<HY4_HIDDEN;c+=nt) y[row*HY4_HIDDEN+c]=norm[c]*(y[row*HY4_HIDDEN+c]*inv);
}

// MLX gemv_t, SM=8, SN=4, TM=TN=4. Keep the rope tail adjacent
// to the projected query for the paged attention implementation.
kernel void p1_absorb(device const float *q [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                      device float *y [[buffer(2)]],constant Hy4AbsorbParams &p [[buffer(3)]],
                      uint3 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint head=g.y,row=g.z;
    q+=row*p.q_stride+head*HY4_QUERY_HEAD;
    kv+=head*HY4_KV_B_ROWS*HY4_LATENT;
    y+=(row*p.heads+head)*HY4_Q_LATENT;
    uint col=g.x*64+16*sg+(lane%4)*4;
    float4 v=0;
    for (uint k=lane/4*4;k<HY4_NOPE_DIMS;k+=32) {
        float4 x=*reinterpret_cast<device const float4 *>(q+k);
        for (uint i=0;i<4;++i) {
            auto w=*reinterpret_cast<device const bfloat4 *>(kv+(k+i)*HY4_LATENT+col);
            v=fma(float4(x[i]),float4(w),v);
        }
    }
    for (ushort s=16;s>=4;s/=2) v+=simd_shuffle_down(v,s);
    if (lane<4) *reinterpret_cast<device float4 *>(y+col)=v;
    if (!g.x && sg<2) y[HY4_LATENT+sg*32+lane]=q[HY4_NOPE_DIMS+sg*32+lane];
}

// Reuse each KV-B load across queries without changing any row's
// lane ownership, FMA sequence or cross-lane reduction.
kernel void p1_absorb8(device const float *q [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                       device float *y [[buffer(2)]],constant Hy4AbsorbParams &p [[buffer(3)]],
                       uint3 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint head=g.y,row=8*g.z,col=g.x*64+16*sg+(lane%4)*4;
    q+=row*p.q_stride+head*HY4_QUERY_HEAD;
    kv+=head*HY4_KV_B_ROWS*HY4_LATENT;
    y+=(row*p.heads+head)*HY4_Q_LATENT;
    float4 v[8]={};
    for (uint k=lane/4*4;k<HY4_NOPE_DIMS;k+=32) {
        float4 w[4];
        for (uint i=0;i<4;++i)
            w[i]=float4(*reinterpret_cast<device const bfloat4 *>(kv+(k+i)*HY4_LATENT+col));
        for (uint j=0;j<8;++j) {
            auto x=*reinterpret_cast<device const float4 *>(q+j*p.q_stride+k);
            for (uint i=0;i<4;++i) v[j]=fma(float4(x[i]),w[i],v[j]);
        }
    }
    for (uint j=0;j<8;++j) {
        for (ushort s=16;s>=4;s/=2) v[j]+=simd_shuffle_down(v[j],s);
        auto dst=y+j*p.heads*HY4_Q_LATENT;
        if (lane<4) *reinterpret_cast<device float4 *>(dst+col)=v[j];
        if (!g.x && sg<2) dst[HY4_LATENT+sg*32+lane]=q[j*p.q_stride+HY4_NOPE_DIMS+sg*32+lane];
    }
}

inline float4 p1_dot4(device const bfloat *matrix,device const float *x,uint width,uint lane) {
    float4 a=0;
    for (uint k=lane*4;k<width;k+=128) {
        auto v=*reinterpret_cast<device const float4 *>(x+k);
        for (uint r=0;r<4;++r) {
            auto w=*reinterpret_cast<device const bfloat4 *>(matrix+r*width+k);
            for (uint i=0;i<4;++i) a[r]=fma(float(w[i]),v[i],a[r]);
        }
    }
    for (ushort step=16;step;step/=2) a+=simd_shuffle_down(a,step);
    return a;
}

kernel void p1_expand(device const float *x [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                      device const float *gate [[buffer(2)]],device float *y [[buffer(3)]],
                      constant Hy4ExpandParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint head=g.y,row=g.z,col=16*g.x+sg*4;
    kv+=(head*HY4_KV_B_ROWS+HY4_NOPE_DIMS+col)*HY4_LATENT;
    x+=(row*p.heads+head)*HY4_LATENT;
    float4 v=p1_dot4(kv,x,HY4_LATENT,lane);
    if (!lane) {
        uint at=row*p.gate_stride+head*HY4_VALUE_DIMS+col;
        for (uint r=0;r<4;++r) y[at+r]=v[r]*hy4Sigmoid(gate[at+r]);
    }
}

kernel void p1_expand4(device const float *x [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                       device const float *gate [[buffer(2)]],device float *y [[buffer(3)]],
                       constant Hy4ExpandParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint head=g.y,row=4*g.z,col=16*g.x+sg*4;
    kv+=(head*HY4_KV_B_ROWS+HY4_NOPE_DIMS+col)*HY4_LATENT;
    x+=(row*p.heads+head)*HY4_LATENT;
    float4 a[4]={};
    for (uint k=lane*4;k<HY4_LATENT;k+=128) {
        float4 v[4];
        for (uint j=0;j<4;++j)
            v[j]=*reinterpret_cast<device const float4 *>(x+j*p.heads*HY4_LATENT+k);
        for (uint r=0;r<4;++r) {
            auto w=float4(*reinterpret_cast<device const bfloat4 *>(kv+r*HY4_LATENT+k));
            for (uint j=0;j<4;++j)
                for (uint i=0;i<4;++i) a[j][r]=fma(w[i],v[j][i],a[j][r]);
        }
    }
    for (uint j=0;j<4;++j) {
        for (ushort s=16;s;s/=2) a[j]+=simd_shuffle_down(a[j],s);
        if (!lane) {
            uint at=(row+j)*p.gate_stride+head*HY4_VALUE_DIMS+col;
            for (uint r=0;r<4;++r) y[at+r]=a[j][r]*hy4Sigmoid(gate[at+r]);
        }
    }
}


// Small batches share a BF16 KV-B load across queries. Retain each
// column's K order and the same three cross-lane additions as p1_absorb.
template<uint R,class B,class V>
kernel void p1_absorb_rows(device const float *q [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                            device float *y [[buffer(2)]],constant Hy4AbsorbParams &p [[buffer(3)]],
                            uint3 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint C=sizeof(V)/sizeof(float);
    uint head=g.y,row=R*g.z,col=(g.x*16+sg*4+lane%4)*C;
    q+=row*p.q_stride+head*HY4_QUERY_HEAD;
    kv+=head*HY4_KV_B_ROWS*HY4_LATENT;
    y+=(row*p.heads+head)*HY4_Q_LATENT;
    V v[R]={};
    #pragma clang loop unroll(full)
    for (uint k=lane/4*4;k<HY4_NOPE_DIMS;k+=32) {
        float4 x[R];
        for (uint j=0;j<R;++j)
            x[j]=*reinterpret_cast<device const float4 *>(q+j*p.q_stride+k);
        for (uint i=0;i<4;++i) {
            auto w=V(*reinterpret_cast<device const B *>(kv+(k+i)*HY4_LATENT+col));
            for (uint j=0;j<R;++j) v[j]=fma(V(x[j][i]),w,v[j]);
        }
    }
    for (uint j=0;j<R;++j) {
        for (ushort d=16;d>=4;d/=2) v[j]+=simd_shuffle_down(v[j],d);
        auto dst=y+j*p.heads*HY4_Q_LATENT;
        if (lane<4) *reinterpret_cast<device V *>(dst+col)=v[j];
        if (!g.x && sg<2) dst[HY4_LATENT+sg*32+lane]=q[j*p.q_stride+HY4_NOPE_DIMS+sg*32+lane];
    }
}

template [[host_name("p1_absorb_r4")]] kernel void p1_absorb_rows<4,bfloat4,float4>(
    device const float *,device const bfloat *,device float *,constant Hy4AbsorbParams &,uint3,uint,uint);
template [[host_name("p1_absorb_r6")]] kernel void p1_absorb_rows<6,bfloat2,float2>(
    device const float *,device const bfloat *,device float *,constant Hy4AbsorbParams &,uint3,uint,uint);
template [[host_name("p1_absorb_r8")]] kernel void p1_absorb_rows<8,bfloat2,float2>(
    device const float *,device const bfloat *,device float *,constant Hy4AbsorbParams &,uint3,uint,uint);

// Keep the accumulator vector
// for the rows of one output column. Loop over columns in each shuffle.
template<uint R,class V>
kernel void p1_expand_rows(device const float *x [[buffer(0)]],device const bfloat *kv [[buffer(1)]],
                            device const float *gate [[buffer(2)]],device float *y [[buffer(3)]],
                            constant Hy4ExpandParams &p [[buffer(4)]],uint3 g [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint head=g.y,row=R*g.z,col=g.x*16+sg*4;
    kv+=(head*HY4_KV_B_ROWS+HY4_NOPE_DIMS+col)*HY4_LATENT;
    x+=(row*p.heads+head)*HY4_LATENT;
    V a[4]={};
    #pragma clang loop unroll(full)
    for (uint k=lane*4;k<HY4_LATENT;k+=128) {
        float4 v[R];
        for (uint j=0;j<R;++j)
            v[j]=*reinterpret_cast<device const float4 *>(x+j*p.heads*HY4_LATENT+k);
        for (uint r=0;r<4;++r) {
            auto w=float4(*reinterpret_cast<device const bfloat4 *>(kv+r*HY4_LATENT+k));
            for (uint j=0;j<R;++j)
                for (uint i=0;i<4;++i) a[r][j]=fma(w[i],v[j][i],a[r][j]);
        }
    }
    for (ushort s=16;s;s/=2)
        for (uint r=0;r<4;++r) a[r]+=simd_shuffle_down(a[r],s);
    if (!lane) for (uint j=0;j<R;++j) {
        uint at=(row+j)*p.gate_stride+head*HY4_VALUE_DIMS+col;
        for (uint r=0;r<4;++r) y[at+r]=a[r][j]*hy4Sigmoid(gate[at+r]);
    }
}

template [[host_name("p1_expand_r2")]] kernel void p1_expand_rows<2,float2>(
    device const float *,device const bfloat *,device const float *,device float *,constant Hy4ExpandParams &,uint3,uint,uint);
template [[host_name("p1_expand_r4")]] kernel void p1_expand_rows<4,float4>(
    device const float *,device const bfloat *,device const float *,device float *,constant Hy4ExpandParams &,uint3,uint,uint);

kernel void p1_linear(device const bfloat *w [[buffer(0)]],device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]],device const bfloat *b [[buffer(3)]],
                      constant Hy4LinearParams &p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint col=16*g.x+sg*4;
    if (col>=p.outputs) return;
    float4 v=p1_dot4(w+col*p.inputs,x+g.y*p.x_stride,p.inputs,lane);
    if (!lane) for (uint r=0;r<4;++r)
        y[g.y*p.y_stride+p.y_column+col+r]=v[r]+(p.has_bias?float(b[col+r]):0.f);
}

// Sushi's TokenHistory reduction materializes the product before summing it.
// One group handles a stream, with four adjacent columns per lane.
kernel void p1_tokenHistory(device float *h [[buffer(0)]],device const float *keys [[buffer(1)]],
                      device const float *query [[buffer(2)]],device const float *v [[buffer(3)]],
                      device const float *scales [[buffer(4)]],device const uint *mask [[buffer(5)]],
                      device const float *gamma [[buffer(6)]],constant float &eps [[buffer(7)]],
                      uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    if (!mask[g.x]) return;
    constexpr uint D=HY4_HIDDEN;
    static_assert(D%128==0 && D<=4096);
    uint c=tid*4,at=(g.x*HY4_STREAMS+g.y)*D+c;
    float ds=0,vs=0;
    float val[4];
    for (uint i=0;i<4;++i) {
        val[i]=v[g.x*D+c+i];
        ds+=keys[at+i]*query[at+i];
        vs+=val[i]*val[i];
    }
    threadgroup float2 sums[32];
    if (!sg) sums[lane]=0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds=simd_sum(ds);
    vs=simd_sum(vs);
    if (!lane) sums[sg]=float2(ds,vs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float dp=simd_sum(sums[lane].x)*(1.f/precise::sqrt(float(D)));
        float mean=simd_sum(sums[lane].y)*(1.f/float(D));
        float gate=hy4Sigmoid(sign(dp)*precise::sqrt(max(abs(dp),1.e-6f)));
        if (!lane) sums[0]=float2(gate,precise::rsqrt(mean+eps));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=0;i<4;++i) {
        float value=(val[i]*sums[0].y)*gamma[c+i];
        h[at+i]+=(sums[0].x+scales[g.y*D+c+i])*value;
    }
}
