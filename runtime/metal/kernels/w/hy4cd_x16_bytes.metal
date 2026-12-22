// Append to hy4cd_trunk.metal. MPP x16_product is compiled separately.
// A dense temporary lets one unpack feed all rows and digits.
// The TP field CG here is the number of signed activation digits.
kernel void x16_bytes(const device uint *tiles [[buffer(0)]], constant TP& P [[buffer(1)]],
                      device char *w [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lid [[thread_index_in_threadgroup]]) {
  threadgroup char2 tile[8*128];
  const uint g=lid%32u, kt=lid/32u;
  const uint t=((tg.x*8u+kt)*(P.N/16u)+tg.y);
  half2 p[4];
  decode3(load3(tiles+size_t(t)*TW,g),g,p);
  for(uint j=0;j<4;j++) {
    uint i=(g>>2)+8*(j>>1);
    tile[i*64+8*kt+(g&3u)+4*(j&1u)] = char2(float2(p[j])*131072.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device char2 *dst=(device char2*)w;
  for(uint i=lid;i<1024;i+=256) dst[(tg.y*16+i/64)*(P.K/2)+64*tg.x+(i&63)] = tile[i];
}
// One scale per input row. This scale never depends on other rows.
kernel void x16_digits(const device half *xp [[buffer(0)]], constant TP& P [[buffer(1)]],
                       device char *a [[buffer(2)]], device float *scale [[buffer(3)]],
                       uint r [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float ms[8];
  float m=0;
  for(uint j=lid;j<P.K;j+=256) m=max(m,abs(float(xp[j*P.KS+r])));
  m=simd_max(m);
  if (!(lid%32)) ms[lid/32]=m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float peak=simd_max(ms[lid%8]);
  const float s=precise::divide(peak,127.0f);
  if(!lid)scale[r]=s*(1.0f/131072.0f);
  for(uint j=lid;j<P.K;j+=256) {
    float z=peak>0 ? precise::divide(float(xp[j*P.KS+r]),s):0;
    for(uint h=0;h<P.CG;h++){
      const float digit=clamp(rint(z),-127.0f,127.0f);
      a[(h*P.rows+r)*P.K+j]=char(digit);
      z=(z-digit)*254.0f;
    }
  }
}
kernel void x16_combine(const device float *prod [[buffer(0)]],const device half *svh [[buffer(1)]],
                        constant TP& P [[buffer(2)]],device float *y [[buffer(3)]],
                        const device float *scale [[buffer(4)]],uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint c=tg.x*128u+lane, r=tg.y;
  float4 v=0;
  for(uint j=P.CG;j>0;j--){
    const device float *p=prod+((j-1)*P.rows+r)*P.N+c;
    v=v*(1.0f/254.0f)+float4(p[0],p[32],p[64],p[96]);
  }
  v=h128(v*scale[r],lane)*(PSC*4096.0f);
  for(uint j=0;j<4;j++) y[r*P.N+c+32*j]=v[j]*float(svh[c+32*j]);
}
