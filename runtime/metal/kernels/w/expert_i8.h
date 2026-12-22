#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
static inline bool byte_panel(uint key) {
#define BYTE_CASE(ID,F,N,W,M,R,K0,K1,RM,RC,RP,CF) case ID: return RM==1u;
    switch (key) { HY4CD_CASES(BYTE_CASE) default: return false; }
#undef BYTE_CASE
}
template<uint F,uint N,uint WB,uint M,uint R,uint K0,uint K1,uint RC,uint RP>
static inline char4 panel_quad(const device uint *t,uint g,uint k) {
    constexpr uint W=N/2u, mask=(1u<<WB)-1u;
    const uint end=(g+1u)*W, last=(end-1u)>>5u, shift=(0u-end)&31u;
    const uint prev=last?last-1u:W-1u, prev2=prev?prev-1u:W-1u;
    ulong window=ulong(funnel(t[last],t[prev],shift))|(ulong(funnel(t[prev],t[prev2],shift))<<32u);
    const uint code=uint(window>>dk<N,4u>(k));
    const uint gap=dk<N,2u>(2u*k)-dk<N,2u>(2u*k+1u);
    return char4(dec<F,M,R,K0,K1,1u,RC,RP,true>(F?(code>>gap)&mask:code&mask,F?code&mask:0));
}
static inline char4 read_quad(uint key,const device uint *t,uint g,uint k) {
#define IQ_CASE(ID,F,N,W,M,R,K0,K1,RM,RC,RP,CF) case ID: if constexpr (RM==1u) return panel_quad<F,N,W,M,R,K0,K1,RC,RP>(t,g,k); else return char4(0);
    switch (key) { HY4CD_CASES(IQ_CASE) default: return char4(0); }
#undef IQ_CASE
}
static inline void integer_group(const device uint *eb,const device uint *gr,const device half *in,
                                 device float *dst,uint ka,uint kb,uint it,uint first,uint count,
                                 uint stride,uint lane) {
    using namespace mpp::tensor_ops;
    constexpr auto shape=matmul2d_descriptor(16,32,16,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<shape,execution_simdgroup> op;
    auto a=op.template get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    auto b=op.template get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    auto c=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),int32_t>();
    const uint group=((lane>>2)&2u)|(lane&1u), row=((lane>>2)&4u)|((lane>>1)&3u);
    const uint slot=gr[2+min(row,gr[1]-1u)], wa=case_w(ka),wb=case_w(kb);
    float4 lo(0),hi(0);
    for (uint j=first;j<first+count;++j) {
        const device half4 *v=(const device half4 *)(in+slot*HID+16*j);
        const float4 x=float4(v[group]);
        float4 m=abs(x);
        float peak=max(max(m.x,m.y),max(m.z,m.w));
        peak=max(peak,simd_shuffle_xor(peak,1));
        peak=max(peak,simd_shuffle_xor(peak,8));
        float scale=precise::divide(peak,127.0f);
        float4 z=peak==0?float4(0):precise::divide(x,float4(scale));
        float4 q=clamp(rint(z),-127.0f,127.0f), r=rint((z-q)*128.0f);
        for(uint i=0;i<4;++i) { a[i]=char(q[i]); a[4+i]=char(r[i]); }
        for(uint h=0;h<2;++h) {
            uint offset=ka==kb?(2*j+h)*wa:h?it*wa+j*wb:j*wa;
            for(uint k=0;k<2;++k) {
                char4 w=read_quad(h?kb:ka,eb+offset,4*row+group,k);
                for(uint i=0;i<4;++i) b[8*h+4*k+i]=w[i];
            }
        }
        op.run(a,b,c);
        for(uint i=0;i<4;++i) {
            lo[i]+=(float(c[i])+float(c[i+4])/128.0f)*scale;
            hi[i]+=(float(c[i+8])+float(c[i+12])/128.0f)*scale;
        }
    }
    if (row>=gr[1]) return;
    device float4 *y=(device float4 *)(dst+slot*stride);
    y[group]=lo*case_cf(ka);
    y[group+4]=hi*case_cf(kb);
}
