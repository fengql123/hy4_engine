// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// hy4cd_trunk.metal: trunk GEMV for the packed weights (FORMAT.md of the published weights) and the
// int8 router, rows T = 1..16, f32 in / f32 out. Per-tensor code row (n, mult, mask) and output Hadamard block as FUNCTION CONSTANTS, f32 x / y,
// a runtime row count <= the template R (rows past it are zero inputs, not written), no resident / counted variants.
//   y[r][o] = sum_i x[r][i] W[o][i],  W^T = H_ob_cols( suh * H128_rows( Y ) ) * svh
//   computed as  y = svh * H_ob( Y^T . half( H128(x * suh) / sqrt128 ) ) / sqrt(ob) * CODE_SCALE
// o_proj ('heads') and lm_head ('out_chunk') use the same kernel: their storage and per-column math are unchanged.
#include "metal/kernels/hy4/draw.h"
#include <metal_stdlib>
using namespace metal;

constant uint FC_N [[function_constant(0)]];       // n = 16 x bits, plus optional code id
constant uint FC_MULT [[function_constant(1)]];    // spec1_mult
constant uint FC_MASK [[function_constant(2)]];    // spec1_mask
constant uint FC_OB [[function_constant(3)]];      // out_had_block: 128 or 64
// The low byte holds n. The next two bits select SPEC1, PAIR or QUAD.
constant uint FC_LAYOUT [[function_constant(4)]]; // low byte window, high byte rotation
constant uint FC_MASK1 [[function_constant(5)]];
constant uint FC_FACTOR [[function_constant(6)]]; // binary32 bits
constant uint RATE_CODE = is_function_constant_defined(FC_N) ? FC_N : 80u;
constant uint NHW = RATE_CODE & 255u;
constant uint FAMILY = RATE_CODE >> 8u;
constant uint LAYOUT = is_function_constant_defined(FC_LAYOUT) ? FC_LAYOUT : 16u;
constant uint WINDOW = LAYOUT & 255u;
constant uint ROT = LAYOUT >> 8u;
constant uint MASK1 = is_function_constant_defined(FC_MASK1) ? FC_MASK1 : 0u;
constant float CODE_SCALE = is_function_constant_defined(FC_FACTOR) ? as_type<float>(FC_FACTOR)
                                                                   : 4096.0f;
constant uint HMULT = is_function_constant_defined(FC_MULT) ? FC_MULT : 0x80040719u;
constant uint HMASK = is_function_constant_defined(FC_MASK) ? FC_MASK : 0x8ff08ff8u;
constant uint OB = is_function_constant_defined(FC_OB) ? FC_OB : 128u;
constant uint TW = NHW / 2u;                       // u32 words per 16x16 tile
constant uint WMASK = 0xFFFFu;
constant constexpr float PSC = 0.08838834764831845f;

// fin is the dense output stride in floats, or the draft ranking unit for draft_batch.
struct TP { uint K; uint N; uint KS; uint nsplit; uint CH; uint CG; uint fin; uint rows; };
static inline float ldx(const device uchar* x, size_t i) {
  return ((const device float*)x)[i];
}

static inline uint funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
static inline float4 h128(float4 v, uint lane) {
  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    const float4 p = simd_shuffle_xor(v, bit);
    v = (lane & bit) == 0u ? v + p : p - v;
  }
  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
  return float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
}
static inline float2 h64(float2 v, uint lane) {
  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    const float2 p = simd_shuffle_xor(v, bit);
    v = (lane & bit) == 0u ? v + p : p - v;
  }
  return float2(v.x + v.y, v.x - v.y);
}
// one OB-column block: values at pr[32 i] (i < OB/32) -> y (H_ob / sqrt(ob) * 4096 * svh)
static inline void out_block(const threadgroup float* pr, uint lane, uint ob, device float* yr, const device half* svh) {
  if (OB == 64u) {
    const float2 v = h64(float2(pr[0], pr[32]), lane) * (0.125f * CODE_SCALE);
    yr[0] = v.x * float(svh[ob]); yr[32] = v.y * float(svh[ob + 32u]);
  } else {
    const float4 v = h128(float4(pr[0], pr[32], pr[64], pr[96]), lane) * (PSC * CODE_SCALE);
    yr[0] = v.x * float(svh[ob]); yr[32] = v.y * float(svh[ob + 32u]);
    yr[64] = v.z * float(svh[ob + 64u]); yr[96] = v.w * float(svh[ob + 96u]);
  }
}

struct W3 { uint a; uint b; uint c; };
static inline W3 load3(const device uint* t, uint lane) {
  W3 w;
  const uint E = TW * (lane + 1u);
  const uint last = (E - 1u) >> 5u;
  const uint p1 = last == 0u ? TW - 1u : last - 1u;
  const uint p2 = p1 == 0u ? TW - 1u : p1 - 1u;
  w.a = t[last]; w.b = t[p1]; w.c = t[p2];
  return w;
}
// the lane's 8 weights of a tile (f16 half-sums; PERM positions 8 lane .. 8 lane + 7) as four half2:
// d[0] = rows r0, r0+1 col c0; d[1] = rows r0+8, r0+9 col c0; d[2], d[3] the same at col c0+8
static inline void decode3(W3 w, uint lane, thread half2* d) {
  const uint s = (0u - TW * (lane + 1u)) & 31u;
  if (FAMILY >= 2u) {
    const uint dim = FAMILY == 2u ? 2u : 4u;
    const uint span = TW - (NHW * dim / 16u) + WINDOW;
    const uint mask = 0xffffffffu >> (32u - WINDOW);
    // Aligned ends can use two words. Otherwise align both 32-bit halves.
    const ulong v = span <= 32u + (TW & (0u-TW))
        ? ((ulong(w.b) << 32u) | w.a) >> s
        : (ulong(funnel(w.b,w.c,s)) << 32u) | funnel(w.a,w.b,s);
    #pragma clang loop unroll(full)
    for (uint j=0; j<8u/dim; ++j) {
      const uint offset = TW - ((j+1u)*dim*NHW/16u);
      const uint c = uint(v >> offset);
      const uint p = (c & mask) * HMULT;
      const uint b = FAMILY == 2u ? p << 3u : rotate(p,ROT);
      const half4 h = as_type<half4>(uint2(p & HMASK,b & MASK1));
      if (FAMILY == 2u) d[j] = h.xz + h.yw;
      else { d[2u*j] = h.xy; d[2u*j+1u] = h.zw; }
    }
    return;
  }
  // QTIP uses a 16-bit window at five or six bits per weight.
  uint cw[8];
  const ulong v = (ulong(funnel(w.b, w.c, s)) << 32u) | ulong(funnel(w.a, w.b, s));
  for (uint j = 0u; j < 8u; ++j) cw[j] = uint(v >> (TW - (((j + 1u) * NHW) >> 4u))) & WMASK;
  for (uint j = 0u; j < 4u; ++j) {
    const half4 h = as_type<half4>(uint2(cw[2*j],cw[2*j+1])*HMULT & HMASK);
    d[j] = h.xz + h.yw;
  }
}

constant constexpr uint PREPH = 4096;
template <uint R, uint KPH, bool STAGED=false>
static inline void counted(const device uchar* x, const device uint* trel,
                           const device half* suh, const device half* svh,
                           device float* y, device float* part, constant TP& P, device atomic_uint* ctr,
                           uint3 tgp, uint sg, uint lane, uint lid, uint yStride, uint N, uint block,
                           threadgroup float* tgm, threadgroup uint* last) {
  // CG divides block/32 (1, 2 or 4). Use the power-of-two mapping
  // directly. Each 128-element slice still sees exactly the same h128.
  const uint CG = P.CG, SGS = CG * KPH, NQ = (block / 32u) >> ctz(CG);
  threadgroup half* prep = (threadgroup half*)tgm;
  const uint cb = tgp.x >> ctz(NQ), cq = tgp.x & (NQ-1u), split = tgp.y;
  const uint KS = P.KS, K = P.K, CH = STAGED ? KS : P.CH, rows = P.rows;
  const uint k0 = split * KS;
  const uint cg = sg & (CG-1u), ph = sg >> ctz(CG);
  const uint OT = N >> 4u;
  const uint lcol = (cq * CG + cg) * 32u;
  const uint ot = cb * (block / 16u) + (lcol >> 4u);
  float acc[R][4];
  for (uint r = 0u; r < R; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  const threadgroup half* pp = prep + (lane & 3u) * 4u;
  const uint nb = CH >> 7u;
  for (uint c0 = k0; c0 < k0 + KS; c0 += CH) {
    if constexpr (!STAGED) {
      if (c0 != k0) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint item = sg; item < R * nb; item += SGS) {
        const uint r = item % R, b = (item / R) << 7u;
        const uint k = c0 + b;
        float4 v = 0.0f;
        if (r < rows) {
          const size_t xr = (size_t)r * K + k;
          v = h128(float4(ldx(x, xr + lane) * float(suh[k + lane]), ldx(x, xr + lane + 32u) * float(suh[k + lane + 32u]),
                          ldx(x, xr + lane + 64u) * float(suh[k + lane + 64u]), ldx(x, xr + lane + 96u) * float(suh[k + lane + 96u])), lane) * PSC;
        }
        threadgroup half* pw = prep + r * CH + b + ((lane & 16u) + ((lane & 7u) >> 1u) * 4u + ((lane & 15u) >> 3u) * 2u + (lane & 1u));
        pw[0] = half(v.x); pw[32] = half(v.y); pw[64] = half(v.z); pw[96] = half(v.w);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint kt0 = c0 >> 4u, kt1 = kt0 + (CH >> 4u);
    // N7 (12-15): tile pointer advanced per iteration (no 64-bit index multiply per tile); same loads, same math: bit-identical
    // (TG9: qa exact config 36.9 -> 34.1 us, sh 44.8 -> 42.8, o_proj 315.1 -> 306.0).
    const device uint* wp = trel + ((size_t)(kt0 + ph) * OT + ot) * TW;
    const uint kstep = KPH * OT * TW;
    // CH is a multiple of 128. With two phases, each has at least
    // four consecutive iterations. Use spare registers at one row.
    constexpr uint STEP = (R == 1u && KPH == 2u) ? 4u : 2u;
    for (uint kt = kt0 + ph; kt < kt1; kt += STEP * KPH, wp += STEP * kstep) {
      W3 w[STEP][2];
      #pragma clang loop unroll(full)
      for (uint u = 0u; u < STEP; ++u) {
        if (KPH == 2u || kt + u * KPH < kt1) {
          w[u][0] = load3(wp + u*kstep, lane);
          w[u][1] = load3(wp + u*kstep + TW, lane);
        }
      }
      #pragma clang loop unroll(full)
      for (uint u = 0u; u < STEP; ++u) {
        if (KPH != 2u && kt + u * KPH >= kt1) break;
        half2 da[4], db[4];
        decode3(w[u][0], lane, da);
        decode3(w[u][1], lane, db);
        const uint ko = (kt + u * KPH - kt0) << 4u;
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = STAGED ?
              float4(*(const device half4*)((const device half*)x + r*K + c0 + ko + (lane&3u)*4u)) :
              float4(*(const threadgroup half4*)(pp + r * CH + ko));
          acc[r][0] = fma(xv.x, float(da[0].x), fma(xv.y, float(da[0].y), fma(xv.z, float(da[1].x), fma(xv.w, float(da[1].y), acc[r][0]))));
          acc[r][1] = fma(xv.x, float(da[2].x), fma(xv.y, float(da[2].y), fma(xv.z, float(da[3].x), fma(xv.w, float(da[3].y), acc[r][1]))));
          acc[r][2] = fma(xv.x, float(db[0].x), fma(xv.y, float(db[0].y), fma(xv.z, float(db[1].x), fma(xv.w, float(db[1].y), acc[r][2]))));
          acc[r][3] = fma(xv.x, float(db[2].x), fma(xv.y, float(db[2].y), fma(xv.z, float(db[3].x), fma(xv.w, float(db[3].y), acc[r][3]))));
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = tgm;
  for (uint r = 0u; r < R; ++r) {
    for (uint i = 0u; i < 4u; ++i) {
      float v = acc[r][i];
      v += simd_shuffle_xor(v, 1u);
      v += simd_shuffle_xor(v, 2u);
      acc[r][i] = v;
    }
    // The two XORs leave four copies of each component. Every lane
    // writes a different component, keeping the original column order.
    red[(r*KPH+ph)*128u + lcol + (lane>>2u) + 8u*(lane&3u)] = acc[r][lane&3u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A single contributor finishes in place. Otherwise the last contributor
  // sums partials in split order, applies the output transform and clears
  // the block counter for the next dispatch.
  const uint W32 = CG * 32u;
  const bool solo = P.nsplit == 1u && NQ == 1u;
  if (KPH==2u && !solo) {
    // Each phase owns alternating output rows after the barrier.
    const uint cc = lcol + lane;
    for(uint r=ph; r<R; r+=2u) {
      const uint ix = r * 256u + cc;
      part[((size_t)split * R + r)*N+cb*block+cc] = red[ix]+red[ix+128u];
    }
  } else {
    for (uint i = lid; i < R * W32; i += SGS * 32u) {
      const uint r = i >> ctz(W32), cc = lcol - cg * 32u + (i & (W32-1u));
      float s = 0.0f;
      for (uint k = 0u; k < KPH; ++k) s += red[(r * KPH + k) * 128u + cc];
      if (solo) red[(r * KPH) * 128u + cc] = s;
      else part[((size_t)split * R + r) * N + cb * block + cc] = s;
    }
  }
  if (!solo) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (lid == 0u) last[0] = atomic_fetch_add_explicit(ctr + cb, 1u, memory_order_relaxed) == P.nsplit * NQ - 1u ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    // One SIMD group per row. Fold the four splits in the original
    // order straight into registers and apply the final transform.
    for (uint r=sg;r<rows;r+=SGS) {
      float4 a=0.0f;
      const uint ob=cb*block+lane;
      if(P.nsplit==4u) {
        #pragma clang loop unroll(full)
        for(uint sp=0;sp<4;sp++) {
          device atomic_float* v=(device atomic_float*)(part+((size_t)sp*R+r)*N+ob);
          for(uint i=0;i<block/32u;i++) a[i]+=atomic_load_explicit(v+32u*i,memory_order_relaxed);
        }
      } else {
        for (uint sp=0u;sp<P.nsplit;sp++) {
          device atomic_float* v=(device atomic_float*)(part+((size_t)sp*R+r)*N+ob);
          for(uint i=0;i<block/32u;i++) a[i]+=atomic_load_explicit(v+32u*i,memory_order_relaxed);
        }
      }
      const float4 z=block==64u ? float4(h64(a.xy,lane)*(0.125f*CODE_SCALE),0.0f,0.0f) : h128(a,lane)*(PSC*CODE_SCALE);
      for(uint i=0;i<block/32u;i++) y[(size_t)r*yStride+ob+32u*i]=z[i]*float(svh[ob+32u*i]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lid == 0u) atomic_store_explicit(ctr + cb, 0u, memory_order_relaxed);
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < rows; r += SGS) {
    const uint ob = cb * block + lane;
    out_block(red + (r * KPH) * 128u + lane, lane, ob, y + (size_t)r * yStride + ob, svh);
  }
}
template <uint R, uint KPH, bool STAGED=false>
kernel void t_gemvc(const device uchar* x [[buffer(0)]], const device uint* trel [[buffer(1)]],
                   const device half* suh [[buffer(2)]], const device half* svh [[buffer(3)]],
                   device float* y [[buffer(4)]], device float* part [[buffer(5)]], constant TP& P [[buffer(6)]], device atomic_uint* ctr [[buffer(7)]],
                   uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint REDF = R * KPH * 128u;
  constexpr uint PRF = STAGED ? 0u : PREPH / 2u;
  constexpr uint TGF = (REDF > PRF ? REDF : PRF) + 4u;
  threadgroup float tgm[TGF];
  threadgroup uint last[1];
  counted<R,KPH,STAGED>(x,trel,suh,svh,y,part,P,ctr,tgp,sg,lane,lid,P.fin?P.fin:P.N,P.N,OB,tgm,last);
}

// Independent gate, up and latent projections of a single normalized input.
// Each plane retains its own scales, partials and completion counters. Gate
// and up go directly to the two halves of the activation input.
template <uint R>
kernel void t_shared(const device uchar* x [[buffer(0)]],
                     const device uint* w0 [[buffer(1)]], const device half* u0 [[buffer(2)]],
                     const device half* v0 [[buffer(3)]], device float* gu [[buffer(4)]],
                     device float* part [[buffer(5)]], constant TP& P [[buffer(6)]],
                     device atomic_uint* ctr [[buffer(7)]],
                     const device uint* w1 [[buffer(8)]], const device half* u1 [[buffer(9)]],
                     const device half* v1 [[buffer(10)]], const device uint* w2 [[buffer(11)]],
                     const device half* u2 [[buffer(12)]], const device half* v2 [[buffer(13)]],
                     device float* latent [[buffer(14)]], uint3 pos [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint lid [[thread_index_in_threadgroup]]) {
  const uint z=pos.z;
  constexpr uint REDF=R*2u*128u;
  threadgroup float tgm[(REDF>PREPH/2u?REDF:PREPH/2u)+4u];
  threadgroup uint last[1];
  counted<R,2>(x,z==0?w0:z==1?w1:w2,z==0?u0:z==1?u1:u2,z==0?v0:z==1?v1:v2,
                 z==2?latent:gu+z*P.N,part+z*R*P.nsplit*P.N,P,ctr+z*(P.N/OB),
                 pos,sg,lane,lid,z==2?P.N:2u*P.N,P.N,OB,tgm,last);
}
#define SHARED_PROJECTIONS(R) template [[host_name("t_shared_" #R)]] kernel void t_shared<R>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, const device uint*, const device half*, const device half*, \
  const device uint*, const device half*, const device half*, device float*, uint3, uint, uint, uint);
SHARED_PROJECTIONS(1) SHARED_PROJECTIONS(2) SHARED_PROJECTIONS(3)
SHARED_PROJECTIONS(4) SHARED_PROJECTIONS(5) SHARED_PROJECTIONS(6) SHARED_PROJECTIONS(7) SHARED_PROJECTIONS(8)
#undef SHARED_PROJECTIONS

// The low-rank query and KV branches use different output Hadamards.
// Their independent grids fit side by side. Never combine the reductions.
template <uint R>
kernel void t_qkv(const device uchar* x [[buffer(0)]],
                  const device uint* qw [[buffer(1)]], const device half* qu [[buffer(2)]],
                  const device half* qv [[buffer(3)]], device float* q [[buffer(4)]],
                  device float* part [[buffer(5)]], constant TP& P [[buffer(6)]],
                  device atomic_uint* ctr [[buffer(7)]],
                  const device uint* kw [[buffer(8)]], const device half* ku [[buffer(9)]],
                  const device half* kv [[buffer(10)]], device float* k [[buffer(11)]],
                  uint3 pos [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint REDF=R*2u*128u;
  threadgroup float tgm[(REDF>PREPH/2u?REDF:PREPH/2u)+4u];
  threadgroup uint last[1];
  const uint boundary=1024u/(32u*P.CG);
  const bool second=pos.x>=boundary;
  if (second) pos.x-=boundary;
  const uint n=second?576u:1024u;
  counted<R,2>(x,second?kw:qw,second?ku:qu,second?kv:qv,second?k:q,
                 second?part+1024u*R*P.nsplit:part,P,second?ctr+8u:ctr,
                 pos,sg,lane,lid,n,n,second?64u:128u,tgm,last);
}
#define QKV_PROJECTIONS(R) template [[host_name("t_qkv_" #R)]] kernel void t_qkv<R>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, const device uint*, const device half*, const device half*, device float*, \
  uint3, uint, uint, uint);
QKV_PROJECTIONS(1) QKV_PROJECTIONS(2) QKV_PROJECTIONS(3)
QKV_PROJECTIONS(4) QKV_PROJECTIONS(5) QKV_PROJECTIONS(6) QKV_PROJECTIONS(7) QKV_PROJECTIONS(8)
#undef QKV_PROJECTIONS

// Prepare a counted projection once for all output columns.
kernel void t_stage(const device uchar* x [[buffer(0)]],const device half* suh [[buffer(1)]],
                    constant TP& P [[buffer(2)]],device half* xp [[buffer(3)]],
                    uint2 grid [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  const uint r=grid.y, k=grid.x*128u;
  float4 v=0.0f;
  if(r<P.rows) {
    const size_t xr=(size_t)r*P.K+k;
    v=h128(float4(ldx(x,xr+lane)*float(suh[k+lane]),ldx(x,xr+lane+32u)*float(suh[k+lane+32u]),
                  ldx(x,xr+lane+64u)*float(suh[k+lane+64u]),ldx(x,xr+lane+96u)*float(suh[k+lane+96u])),lane)*PSC;
  }
  const uint dst= (lane & 16u) + ((lane & 7u) >> 1u) * 4u + ((lane & 15u) >> 3u) * 2u + (lane & 1u);
  device half *z=xp+r*P.K+k+dst;
  z[0]=half(v.x); z[32]=half(v.y); z[64]=half(v.z); z[96]=half(v.w);
}

#define STAGED_GEMV(R) template [[host_name("t_staged_" #R)]] kernel void t_gemvc<R,2,true>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, uint3, uint, uint, uint);
STAGED_GEMV(3) STAGED_GEMV(4) STAGED_GEMV(5) STAGED_GEMV(6) STAGED_GEMV(7) STAGED_GEMV(8)
#undef STAGED_GEMV

#define HY4CD_TQC(R) template [[host_name("t_gemvc_" #R "_2")]] kernel void t_gemvc<R, 2, false>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, uint3, uint, uint, uint);
HY4CD_TQC(1) HY4CD_TQC(2) HY4CD_TQC(3) HY4CD_TQC(4) HY4CD_TQC(5)
HY4CD_TQC(6) HY4CD_TQC(7) HY4CD_TQC(8) HY4CD_TQC(16)

// ------------------------------------------------------------------ int8 router, f32 scale per (output row, 128 inputs)
// q [N][K] int8 row-major (as stored), s [N][K/128] f32, x f32 [rows][K] -> y f32 [rows][N].
// grid (N / (RPS * NSG)) x (32 * NSG); lane takes 16-byte chunks c = lane, lane + 32, ... (16 weights, group c / 8).
struct GP { uint K; uint N; uint rows; uint pad; };
template <uint R, uint RPS, uint NSG>
kernel void r_gemv(const device uchar* x [[buffer(0)]], const device char* q [[buffer(1)]], const device float* sc [[buffer(2)]],
                   device float* y [[buffer(3)]], constant GP& P [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const uint K = P.K, N = P.N, C = K >> 4u, G = K >> 7u, rows = min(R, P.rows - tg.y*R);
  const uint n0 = (tg.x * NSG + sg) * RPS;
  if (n0 >= N) return;
  float acc[R][RPS];
  for (uint r = 0u; r < R; ++r) for (uint i = 0u; i < RPS; ++i) acc[r][i] = 0.0f;
  for (uint c = lane; c < C; c += 32u) {
    float4 w[RPS][4]; float s[RPS];
    for (uint i = 0u; i < RPS; ++i) {
      const uint4 u = *((const device uint4*)(q + (size_t)(n0 + i) * K) + c);
      w[i][0] = float4(as_type<char4>(u.x)); w[i][1] = float4(as_type<char4>(u.y));
      w[i][2] = float4(as_type<char4>(u.z)); w[i][3] = float4(as_type<char4>(u.w));
      s[i] = sc[(size_t)(n0 + i) * G + (c >> 3u)];
    }
    for (uint r = 0u; r < R; ++r) {
      if (r >= rows) break;
      float4 x0, x1, x2, x3;
      const size_t xo = (size_t)(tg.y*R+r) * K + (c << 4u);
      const device float4* xp = (const device float4*)((const device float*)x + xo);
      x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
      for (uint i = 0u; i < RPS; ++i) {
        const float d = dot(x0, w[i][0]) + dot(x1, w[i][1]) + dot(x2, w[i][2]) + dot(x3, w[i][3]);
        acc[r][i] = fma(d, s[i], acc[r][i]);
      }
    }
  }
  for (uint r = 0u; r < R; ++r) {
    if (r >= rows) break;
    for (uint i = 0u; i < RPS; ++i) {
      const float v = simd_sum(acc[r][i]);
      if (lane == 0u) y[(size_t)(tg.y*R+r) * N + n0 + i] = v;
    }
  }
}
#define HY4CD_RT(R, RPS, NSG) template [[host_name("r_gemv_" #R "_" #RPS "_" #NSG)]] kernel void r_gemv<R, RPS, NSG>( \
  const device uchar*, const device char*, const device float*, device float*, constant GP&, uint2, uint, uint);
HY4CD_RT(1, 2, 4) HY4CD_RT(2, 2, 4) HY4CD_RT(4, 2, 4)

// X8 >8 rows. Layout of xp is [K, padded_rows] so each lane can load
// adjacent row pairs. One preparation per input, irrespective of N or splits.
// TP.KS here is the padded row stride, TP.CH is the number of K tiles per split.
#include <metal_simdgroup_matrix>
kernel void t_xprep(const device float *x [[buffer(0)]], const device half *suh [[buffer(1)]],
                    constant TP& P [[buffer(2)]], device half *xp [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint r = tg.y, k = tg.x * 128u + lane;
  float4 v = 0.0f;
  if (r < P.rows) {
    const device float *p = x + size_t(r) * P.K + k;
    v = h128(float4(p[0] * float(suh[k]), p[32] * float(suh[k+32]),
                    p[64] * float(suh[k+64]), p[96] * float(suh[k+96])), lane) * PSC;
  }
  for (uint i = 0; i < 4; i++) xp[(k + 32u*i)*P.KS + r] = half(v[i]);
}

// W^T * X^T using the M4 fragment coordinates in exl3/project_rows.zig.
// A simdgroup owns a 32-output stripe and R rows. Each 16x16 code tile
// produces four half8x8 fragments, reused for every 8-row block in registers.
// R need not be a multiple of 8. The last R%8 rows of the tile (at
// most 6) are a vector tail: each lane multiplies the two weights of each
// fragment it already holds by the same rows' inputs and the four lanes of
// one output add their parts (simd shuffles). Same products and inputs as
// an 8-row block, other summation order; tail rows past P.rows are skipped.
template<uint R>
kernel void t_xmma(const device half *xp [[buffer(0)]], const device uint *trel [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *part [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint M = R/8;
  constexpr uint T = R%8u;
  static_assert(M >= 1u && T <= 6u, "t_xmma height");
  const uint fm = ((lane>>2u)&4u) + ((lane>>1u)&3u);
  const uint fn = ((lane>>2u)&2u)*2u + (lane&1u)*2u;
  const uint g = 4u*fm + fn/2u;
  const uint r0 = tg.y*R + fn, c0 = tg.x*32u;
  const uint kt0 = tg.z * P.CH;
  const uint stride = (P.N/16u)*TW;
  const device uint *w = trel + size_t(kt0)*stride + tg.x*2u*TW;
  const device half *b = xp + (kt0*16u+fm)*P.KS + r0;
  simdgroup_matrix<float,8,8> acc[4][M];
  for (uint i=0; i<4; i++) for (uint m=0; m<M; m++)
    acc[i][m] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
  // Tail: rows tg.y*R + M*8 + t, the live ones only (uniform over the simdgroup).
  constexpr uint TT = T ? T : 1u;
  const uint tail0 = tg.y*R + M*8u;
  const uint live = T && P.rows > tail0 ? min(T, P.rows - tail0) : 0u;
  float tacc[4][TT];
  #pragma clang loop unroll(full)
  for (uint i=0; i<4; i++)
    #pragma clang loop unroll(full)
    for (uint t=0; t<TT; t++) tacc[i][t] = 0.0f;
  const device half *bt = xp + (kt0*16u+fn)*P.KS + tail0;
  for (uint kt=0; kt<P.CH; kt++, w+=stride, b+=16u*P.KS, bt+=16u*P.KS) {
    W3 words[2] = {load3(w,g), load3(w+TW,g)};
    half2 pair[2][4];
    decode3(words[0],g,pair[0]);
    decode3(words[1],g,pair[1]);
    #pragma clang loop unroll(full)
    for (uint kk=0; kk<2; kk++) {
      if (T) {
        #pragma clang loop unroll(full)
        for (uint t=0; t<TT; t++) {
          if (t < live) {
            const float x0 = float(bt[kk*8u*P.KS + t]), x1 = float(bt[(kk*8u+1u)*P.KS + t]);
            #pragma clang loop unroll(full)
            for (uint i=0; i<4; i++) {
              const half2 vals = pair[i>>1][2*(i&1)+kk];
              tacc[i][t] = fma(float(vals.x), x0, fma(float(vals.y), x1, tacc[i][t]));
            }
          }
        }
      }
      simdgroup_matrix<half,8,8> a[4];
      #pragma clang loop unroll(full)
      for (uint i=0; i<4; i++) {
        const half2 vals = pair[i>>1][2*(i&1)+kk];
        a[i].thread_elements()[0] = vals.x;
        a[i].thread_elements()[1] = vals.y;
      }
      #pragma clang loop unroll(full)
      for (uint m=0; m<M; m++) {
        simdgroup_matrix<half,8,8> bx;
        const device half *bp = b + kk*8u*P.KS + m*8u;
        bx.thread_elements()[0] = bp[0];
        bx.thread_elements()[1] = bp[1];
        #pragma clang loop unroll(full)
        for (uint i=0; i<4; i++) simdgroup_multiply_accumulate(acc[i][m],a[i],bx,acc[i][m]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint m=0; m<M; m++) {
    uint r = r0 + m*8u;
    device float *p = part + (size_t(tg.z)*P.KS + r)*P.N + c0 + fm;
    #pragma clang loop unroll(full)
    for (uint i=0; i<4; i++) {
      p[8*i] = acc[i][m].thread_elements()[0];
      p[P.N+8*i] = acc[i][m].thread_elements()[1];
    }
  }
  if (T) {
    // The four lanes of one output (fm) differ in lane bits 0 and 3 (fn).
    #pragma clang loop unroll(full)
    for (uint t=0; t<TT; t++) {
      if (t < live) {
        device float *p = part + (size_t(tg.z)*P.KS + tail0 + t)*P.N + c0 + fm;
        #pragma clang loop unroll(full)
        for (uint i=0; i<4; i++) {
          float v = tacc[i][t];
          v += simd_shuffle_xor(v, 1u);
          v += simd_shuffle_xor(v, 8u);
          if ((lane & 9u) == 0u) p[8*i] = v;
        }
      }
    }
  }
}
// One SIMD group owns one 16-column tile. Load U tiles and aligned input
// pairs ahead of the products. Each output still uses the same K split and
// S accumulator sets (one, alternating halves, or alternating tile and half).
// P.CH is divisible by U. Merge sets in ascending order.
template<uint R, uint S, uint U>
kernel void t_xmmb(const device half *xp [[buffer(0)]], const device uint *trel [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *part [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint M = R/8;
  static_assert(R%8u == 0u && M >= 1u && (S == 1u || S == 2u || (S == 4u && U%2u == 0u)), "t_xmmb shape");
  const uint fm = ((lane>>2u)&4u) + ((lane>>1u)&3u);
  const uint fn = ((lane>>2u)&2u)*2u + (lane&1u)*2u;
  const uint g = 4u*fm + fn/2u;
  const uint r0 = tg.y*R + fn, c0 = tg.x*16u;
  const uint kt0 = tg.z * P.CH;
  const uint stride = (P.N/16u)*TW;
  const device uint *w = trel + size_t(kt0)*stride + tg.x*TW;
  const device half *b = xp + (kt0*16u+fm)*P.KS + r0;
  simdgroup_matrix<float,8,8> acc[S][2][M];
  for (uint s=0; s<S; s++) for (uint i=0; i<2; i++) for (uint m=0; m<M; m++)
    acc[s][i][m] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
  for (uint kt=0; kt<P.CH; kt+=U, w+=U*stride, b+=U*16u*P.KS) {
    W3 words[U];
    half2 xin[U][2][M];
    #pragma clang loop unroll(full)
    for (uint u=0; u<U; u++) {
      words[u] = load3(w+u*stride,g);
      #pragma clang loop unroll(full)
      for (uint kk=0; kk<2; kk++)
        #pragma clang loop unroll(full)
        for (uint m=0; m<M; m++) {
          const device half *bp = b + (u*16u + kk*8u)*P.KS + m*8u;
          xin[u][kk][m] = *(const device half2*)bp;
        }
    }
    #pragma clang loop unroll(full)
    for (uint u=0; u<U; u++) {
      half2 pair[4];
      decode3(words[u],g,pair);
      #pragma clang loop unroll(full)
      for (uint kk=0; kk<2; kk++) {
        const uint s = S == 1u ? 0u : S == 2u ? kk : kk + 2u*(u&1u);
        simdgroup_matrix<half,8,8> a[2];
        #pragma clang loop unroll(full)
        for (uint i=0; i<2; i++) {
          const half2 vals = pair[2*i+kk];
          a[i].thread_elements()[0] = vals.x;
          a[i].thread_elements()[1] = vals.y;
        }
        #pragma clang loop unroll(full)
        for (uint m=0; m<M; m++) {
          simdgroup_matrix<half,8,8> bx;
          bx.thread_elements()[0] = xin[u][kk][m].x;
          bx.thread_elements()[1] = xin[u][kk][m].y;
          #pragma clang loop unroll(full)
          for (uint i=0; i<2; i++) simdgroup_multiply_accumulate(acc[s][i][m],a[i],bx,acc[s][i][m]);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint m=0; m<M; m++) {
    uint r = r0 + m*8u;
    device float *p = part + (size_t(tg.z)*P.KS + r)*P.N + c0 + fm;
    #pragma clang loop unroll(full)
    for (uint i=0; i<2; i++) {
      float e0 = acc[0][i][m].thread_elements()[0], e1 = acc[0][i][m].thread_elements()[1];
      #pragma clang loop unroll(full)
      for (uint s=1; s<S; s++) { e0 += acc[s][i][m].thread_elements()[0]; e1 += acc[s][i][m].thread_elements()[1]; }
      p[8*i] = e0;
      p[P.N+8*i] = e1;
    }
  }
}
#define X8_CH(R,S,U) template [[host_name("t_xmmb_" #R "_" #S "_" #U)]] kernel void t_xmmb<R,S,U>(const device half*, const device uint*, constant TP&, device float*, uint3, uint);
#define X8_CHS(R) X8_CH(R,1,2) X8_CH(R,2,1) X8_CH(R,2,2) X8_CH(R,4,2) X8_CH(R,2,4) X8_CH(R,1,4)
X8_CHS(8) X8_CHS(16) X8_CHS(24) X8_CHS(32) X8_CH(8,1,8) X8_CH(16,1,8)

#define X8_TR(R) template [[host_name("t_xmma_" #R)]] kernel void t_xmma<R>(const device half*, const device uint*, constant TP&, device float*, uint3, uint);
X8_TR(8) X8_TR(10) X8_TR(12) X8_TR(14) X8_TR(16) X8_TR(18) X8_TR(20) X8_TR(22) X8_TR(24) X8_TR(26) X8_TR(28)
X8_TR(30) X8_TR(32)

// One simdgroup owns a complete output Hadamard, after f32 split reduction.
kernel void t_xout(const device float *part [[buffer(0)]], const device half *svh [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *y [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint c = tg.x*OB + lane, r = tg.y;
  const device float *p = part + size_t(r)*P.N + c;
  float4 v = 0.0f;
  for (uint s=0; s<P.nsplit; s++,p+=P.KS*P.N) {
    v.x += p[0]; v.y += p[32];
    if (OB == 128u) { v.z += p[64]; v.w += p[96]; }
  }
  if (OB == 128u) v = h128(v,lane) * (PSC * CODE_SCALE);
  else v.xy = h64(v.xy,lane) * (0.125f * CODE_SCALE);
  for (uint i=0; i<OB/32u; i++) y[size_t(r)*(P.fin?P.fin:P.N) + c+32*i] = v[i]*float(svh[c+32*i]);
}
// t_xout of the kv_b product of tokens' cached latents, into the window ring (hy4/window.metal): a head's 448 outputs are a
// token's 192 key and 256 value components, row r is ring slot (P.fin + r) & 1023. keys [heads][1024][192], values [heads][1024][256].
kernel void t_xout_ring(const device float *part [[buffer(0)]], const device half *svh [[buffer(1)]],
                        constant TP& P [[buffer(2)]], device half *keys [[buffer(3)]], device half *values [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint c = tg.x*OB + lane, r = tg.y;
  const device float *p = part + size_t(r)*P.N + c;
  float4 v = 0.0f;
  for (uint s=0; s<P.nsplit; s++,p+=P.KS*P.N) {
    v.x += p[0]; v.y += p[32];
    if (OB == 128u) { v.z += p[64]; v.w += p[96]; }
  }
  if (OB == 128u) v = h128(v,lane) * (PSC * CODE_SCALE);
  else v.xy = h64(v.xy,lane) * (0.125f * CODE_SCALE);
  const size_t slot = (P.fin + r) & 1023u;
  for (uint i=0; i<OB/32u; i++) {
    const uint o = c+32*i, h = o/448u, j = o%448u;
    const half y = half(v[i]*float(svh[o]));
    if (j < 192u) keys[(size_t(h)*1024u + slot)*192u + j] = y;
    else values[(size_t(h)*1024u + slot)*256u + j-192u] = y;
  }
}

template <uint M, uint N>
kernel void r10mma(const device float* x [[buffer(0)]], const device char* q [[buffer(1)]], const device float* sc [[buffer(2)]],
                     device float* y [[buffer(3)]], constant GP& P [[buffer(4)]],
                     uint3 t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  // X10. Raw signed bytes, F32 scales and X, no widened weight cache.
  // Short variants guard both rows of each fragment separately.
  // The 32x16 variant is used only on complete row tiles.
  const uint K=P.K, E=P.N, groups=K/128;
  const uint fm=((lane>>2u)&4u)+((lane>>1u)&3u);
  const uint fn=((lane>>2u)&2u)*2u+(lane&1u)*2u;
  const uint n0=t.x*N, r0=t.y*M;
  using Mat=simdgroup_matrix<float,8,8>;
  Mat acc[N/8][M/8];
  for (uint i=0;i<N/8;i++) for(uint j=0;j<M/8;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
  const uint L=groups/P.pad;
  for(uint g=t.z*L;g<(t.z+1)*L;g++) {
    float s[N/8];
    for(uint i=0;i<N/8;i++) s[i]=sc[(n0+fm+i*8)*groups+g];
    #pragma clang loop unroll(disable)
    for(uint k=g*128;k<g*128+128;k+=32) {
      char2 w[4][N/8];
      for(uint i=0;i<N/8;i++) for(uint h=0;h<4;h++)
        w[h][i]=*(const device char2*)(q+(n0+fm+i*8)*K+k+fn+8*h);
      #pragma clang loop unroll(full)
      for(uint h=0;h<4;h++) {
        Mat a[N/8];
        for(uint i=0;i<N/8;i++) {
          float2 v=float2(w[h][i])*s[i];
          a[i].thread_elements()[0]=v.x;
          a[i].thread_elements()[1]=v.y;
        }
        for(uint j=0;j<M/8;j++) {
          Mat b;
          const uint row = M==32 ? r0+8*j+fn : min(r0+8*j+fn,P.rows-1u);
          b.thread_elements()[0]=x[row*K+k+8*h+fm];
          b.thread_elements()[1]=x[(M==32 ? row+1 : min(row+1,P.rows-1u))*K+k+8*h+fm];
          for(uint i=0;i<N/8;i++) simdgroup_multiply_accumulate(acc[i][j],a[i],b,acc[i][j]);
        }
      }
    }
  }
  for(uint i=0;i<N/8;i++) for(uint j=0;j<M/8;j++)
    if(M<32){
      const uint r=r0+8*j+fn;
      if(r<P.rows) y[(t.z*P.rows+r)*E+n0+i*8+fm]=acc[i][j].thread_elements()[0];
      if(r+1<P.rows) y[(t.z*P.rows+r+1)*E+n0+i*8+fm]=acc[i][j].thread_elements()[1];
    }else simdgroup_store(acc[i][j],y+((t.z*P.rows+r0+j*8)*E+n0+i*8),E,ulong2(0),true);
}
#define X10R(M,N) template [[host_name("r10mma_" #M "_" #N)]] kernel void r10mma<M,N>(const device float*, const device char*, const device float*, device float*, constant GP&, uint3, uint);
X10R(8,16) X10R(16,16) X10R(24,16) X10R(32,16)
kernel void r10sum(const device float4* p [[buffer(0)]], device float4* y [[buffer(1)]], constant GP& P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint stride=P.rows*(P.N/4);
  if (i>=stride) return;
  float4 v=0.0f;
  for(uint j=0;j<P.pad;j++) v+=p[i+j*stride];
  y[i]=v;
}

template<uint R>
kernel void t_strip(const device half *xp [[buffer(0)]], const device uint *trel [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *part [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint M = R/8;
  const uint fm = ((lane>>2u)&4u) + ((lane>>1u)&3u);
  const uint fn = ((lane>>2u)&2u)*2u + (lane&1u)*2u;
  const uint g = 4u*fm + fn/2u;
  const uint r0 = tg.y*R + fn, c0 = tg.x*16u;
  const uint kt0 = tg.z * P.CH;
  const uint stride = (P.N/16u)*TW;
  const device uint *w = trel + size_t(kt0)*stride + tg.x*TW;
  const device half *b = xp + (kt0*16u+fm)*P.KS + r0;
  simdgroup_matrix<float,8,8> acc[2][M];
  for (uint i=0; i<2; i++) for (uint m=0; m<M; m++)
    acc[i][m] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
  for (uint kt=0; kt<P.CH; kt++, w+=stride, b+=16u*P.KS) {
    W3 words[1] = {load3(w,g)};
    half2 pair[1][4];
    decode3(words[0],g,pair[0]);

    #pragma clang loop unroll(full)
    for (uint kk=0; kk<2; kk++) {
      simdgroup_matrix<half,8,8> a[2];
      #pragma clang loop unroll(full)
      for (uint i=0; i<2; i++) {
        const half2 vals = pair[i>>1][2*(i&1)+kk];
        a[i].thread_elements()[0] = vals.x;
        a[i].thread_elements()[1] = vals.y;
      }
      #pragma clang loop unroll(full)
      for (uint m=0; m<M; m++) {
        simdgroup_matrix<half,8,8> bx;
        const device half *bp = b + kk*8u*P.KS + m*8u;
        bx.thread_elements()[0] = bp[0];
        bx.thread_elements()[1] = bp[1];
        #pragma clang loop unroll(full)
        for (uint i=0; i<2; i++) simdgroup_multiply_accumulate(acc[i][m],a[i],bx,acc[i][m]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint m=0; m<M; m++) {
    uint r = r0 + m*8u;
    device float *p = part + (size_t(tg.z)*P.KS + r)*P.N + c0 + fm;
    #pragma clang loop unroll(full)
    for (uint i=0; i<2; i++) {
      p[8*i] = acc[i][m].thread_elements()[0];
      p[P.N+8*i] = acc[i][m].thread_elements()[1];
    }
  }
}
#define X14_STRIP(R) template [[host_name("t_strip_" #R)]] kernel void t_strip<R>(const device half*, const device uint*, constant TP&, device float*, uint3, uint);
X14_STRIP(32) X14_STRIP(64)

// X16. 8 adjacent 16-column stripes rendezvous in threadgroup memory.
// Only the one-split path has all contributions available for h128.
// RING: the kv_b product of tokens' cached latents into the window ring (hy4/window.metal) instead of dense rows: `part` is the
// keys half [heads][1024][192], `values` half [heads][1024][256]; a head's 448 outputs are a token's 192 key and 256 value
// components, row r is ring slot (P.fin + r) & 1023.
template<uint R,uint T,bool RING>
kernel void tf16(const device half *xp [[buffer(0)]], const device uint *trel [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *part [[buffer(3)]],
                   const device half *svh [[buffer(4)]], device half *values [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint M = R/8;
  const uint fm = ((lane>>2u)&4u) + ((lane>>1u)&3u);
  const uint fn = ((lane>>2u)&2u)*2u + (lane&1u)*2u;
  const uint g = 4u*fm + fn/2u;
  const uint r0 = tg.y*R + fn, c0 = tg.x*128u;
  const uint kt0 = tg.z * P.CH;
  const uint stride = (P.N/16u)*TW;
  const device uint *w = trel + size_t(kt0)*stride + (tg.x*8u+sg)*TW;
  const device half *b = xp + (kt0*16u+fm)*P.KS + r0;
  simdgroup_matrix<float,8,8> acc[2][M];
  for (uint i=0; i<2; i++) for (uint m=0; m<M; m++)
    acc[i][m] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
  for (uint kt=0; kt<P.CH; kt++, w+=stride, b+=16u*P.KS) {
    W3 words[1] = {load3(w,g)};
    half2 pair[1][4];
    decode3(words[0],g,pair[0]);

    #pragma clang loop unroll(full)
    for (uint kk=0; kk<2; kk++) {
      simdgroup_matrix<half,8,8> a[2];
      #pragma clang loop unroll(full)
      for (uint i=0; i<2; i++) {
        const half2 vals = pair[i>>1][2*(i&1)+kk];
        a[i].thread_elements()[0] = vals.x;
        a[i].thread_elements()[1] = vals.y;
      }
      #pragma clang loop unroll(full)
      for (uint m=0; m<M; m++) {
        simdgroup_matrix<half,8,8> bx;
        const device half *bp = b + kk*8u*P.KS + m*8u;
        bx.thread_elements()[0] = bp[0];
        bx.thread_elements()[1] = bp[1];
        #pragma clang loop unroll(full)
        for (uint i=0; i<2; i++) simdgroup_multiply_accumulate(acc[i][m],a[i],bx,acc[i][m]);
      }
    }
  }

  threadgroup float tmp[T*128];
  #pragma clang loop unroll(full)
  for(uint j=0;j<R;j+=T){
    if(j) threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<T/8;i++) {
      uint q=sg*16+fm+(i*8+fn)*128;
      for(uint a=0;a<2;a++) {
        tmp[q+8*a]=acc[a][j/8+i].thread_elements()[0];
        tmp[q+128+8*a]=acc[a][j/8+i].thread_elements()[1];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=sg;i<T;i+=8) {
      uint rr=tg.y*R+j+i;
      float4 v=float4(tmp[i*128+lane],tmp[i*128+lane+32],tmp[i*128+lane+64],tmp[i*128+lane+96]);
      // Finish exactly as in t_xout. Preserve the separate f32 scale rounding.
      volatile float4 scaled=h128(v,lane)*(PSC*CODE_SCALE);
      v=scaled;
      if (!RING) {
        for(uint a=0;a<4;a++) part[rr*P.N+c0+lane+32*a]=v[a]*float(svh[c0+lane+32*a]);
      } else {
        device half *keys=reinterpret_cast<device half *>(part);
        const size_t slot=(P.fin+rr)&1023u;
        for(uint a=0;a<4;a++) {
          const uint o=c0+lane+32*a, h=o/448u, c=o%448u;
          const half y=half(v[a]*float(svh[o]));
          if (c<192u) keys[(size_t(h)*1024u+slot)*192u+c]=y;
          else values[(size_t(h)*1024u+slot)*256u+c-192u]=y;
        }
      }
    }
  }
}
template [[host_name("tf16_64_16")]] kernel void tf16<64,16,false>(const device half*,const device uint*,constant TP&,device float*,const device half*,device half*,uint3,uint,uint);
template [[host_name("tf16_ring_64_16")]] kernel void tf16<64,16,true>(const device half*,const device uint*,constant TP&,device float*,const device half*,device half*,uint3,uint,uint);

// Work one head and a complete 128-element output block per group.
// No change to packed storage. No reconstruction into dense BF16 weights.
// V consumes Q directly, K consumes its transpose. Distinct directions use
// different input activations and have to zero-pad opposite half-panels.
template<uint R, bool Key>
inline void kvb_tile(const device uint *tiles, threadgroup float *u, thread float4 *acc,
                     uint t, uint heads, uint kt0, uint ot0, uint lane, uint co, uint ki) {
        constexpr uint W=Key?256:512;
        uint tile=(Key?kt0:t)*(heads*28)+ot0+(Key?t:kt0);
        half2 c[4];
        decode3(load3(tiles+tile*TW,lane),lane,c);
        for(uint j=0;j<R;++j) {
            auto x=u+W*j+16*t;
            if (Key) {
                acc[j]=fma(float4(float2(c[0]),float2(c[1])),float4(x[co]),acc[j]);
                acc[j]=fma(float4(float2(c[2]),float2(c[3])),float4(x[co+8]),acc[j]);
            } else {
                auto first=*((threadgroup float2 *)(x+ki));
                auto second=*((threadgroup float2 *)(x+ki+8));
                float4 a=float4(float2(c[0]),float2(c[2])),b=float4(float2(c[1]),float2(c[3]));
                acc[j]=fma(a,first.xyxy,acc[j]);
                acc[j]=fma(b,second.xyxy,acc[j]);
            }
        }
}
template<uint R, bool Key>
kernel void kvb_product(const device uint *tiles [[buffer(0)]],const device half *su [[buffer(1)]],
                     const device half *sv [[buffer(2)]],const device float *src [[buffer(3)]],
                     const device float *gate [[buffer(4)]],device float *dst [[buffer(5)]],
                     constant uint &heads [[buffer(6)]],
                     uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    // The even head's V starts halfway through its second panel, so
    // three panels contribute. The odd head's V is two aligned panels.
    uint h=g.y;
    if (!Key && (h&1) && g.x==2) return;
    constexpr uint W=Key?256:512;
    uint q0=h*448u, v0=q0+192u;
    uint o0=(Key?q0:v0)&~127u;
    threadgroup float u[W*R], z[128*R];
    for(uint l=sg;l<(W/128)*R;l+=8) {
        uint b=l%(W/128)*128, j=l/(W/128);
        uint head=(g.z*R+j)*heads+h;
        float4 v;
        for (uint i=0;i<4;++i) {
            uint t=b+lane+32*i;
            if (Key) {
                uint at=o0+t-q0;
                v[i]=at<192?src[head*256+at]*float(sv[o0+t]):0;
            } else v[i]=src[head*512+t]*(float(su[t])*PSC);
        }
        v=h128(v,lane);
        for(uint i=0;i<4;++i) u[j*W+b+lane+32*i]=v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // An entire decoded 16x16 tile is reused for all R inputs.
    float4 acc[R];
    for(uint j=0;j<R;++j)acc[j]=0;
    uint kt0=g.x*8+sg,ot0=o0/16;
    uint co=lane/4,ki=2*(lane%4);
    if constexpr (R>=5 && R<=7) {
        #pragma clang loop unroll_count(2)
        for(uint t=0;t<W/16;++t) kvb_tile<R,Key>(tiles,u,acc,t,heads,kt0,ot0,lane,co,ki);
    } else {
        for(uint t=0;t<W/16;++t) kvb_tile<R,Key>(tiles,u,acc,t,heads,kt0,ot0,lane,co,ki);
    }
    for(uint j=0;j<R;++j) {
        auto y=z+j*128+sg*16;
        float4 a=acc[j];
        if (Key) {
            for (ushort bit=16;bit>=4;bit>>=1)a+=simd_shuffle_down(a,bit);
            if(lane<4) {
                *((threadgroup float2 *)(y+ki))=a.xy;
                *((threadgroup float2 *)(y+ki+8))=a.zw;
            }
        } else {
            float2 t=a.xz+a.yw;
            t+=simd_shuffle_down(t,2);t+=simd_shuffle_down(t,1);
            if(!ki){y[co]=t.x;y[co+8]=t.y;}
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Both direction scales use the mathematical 1/sqrt(128).
    // The basis stays float and the weights skip BF16 expansion.
    if(sg<R) {
        uint head=(g.z*R+sg)*heads+h;
        auto y=z+sg*128+lane;
        float4 v=h128(float4(y[0],y[32],y[64],y[96]),lane)*(PSC*CODE_SCALE);
        for(uint i=0;i<4;++i) {
            uint t=g.x*128+lane+i*32;
            if(Key)dst[head*576+t]=v[i]*(float(su[t])*PSC);
            else if(o0+t-v0<256) {
                uint at=head*256+o0+t-v0;
                float sig=1.0f/(1.0f+precise::exp(abs(gate[at])));
                dst[at]=v[i]*float(sv[o0+t])*(gate[at]<0.0f?sig:1.0f-sig);
            }
        }
        if(Key && !g.x) {
            for(uint j=0;j<64;j+=32) dst[head*576+512+lane+j]=src[head*256+192+lane+j];
        }
    }
}
#define HY4CD_KVB(R,K,N) template [[host_name(N)]] kernel void kvb_product<R,K>(const device uint*,const device half*,const device half*,const device float*,const device float*,device float*,constant uint&,uint3,uint,uint);
HY4CD_KVB(1,true,"t_kvb_key_1")
HY4CD_KVB(2,true,"t_kvb_key_2")
HY4CD_KVB(4,true,"t_kvb_key_4")
HY4CD_KVB(8,true,"t_kvb_key_8")
HY4CD_KVB(1,false,"t_kvb_value_1")
HY4CD_KVB(2,false,"t_kvb_value_2")
HY4CD_KVB(4,false,"t_kvb_value_4")
HY4CD_KVB(8,false,"t_kvb_value_8")
HY4CD_KVB(5,true,"t_kvb_key_5")
HY4CD_KVB(5,false,"t_kvb_value_5")
HY4CD_KVB(6,true,"t_kvb_key_6")
HY4CD_KVB(6,false,"t_kvb_value_6")
HY4CD_KVB(7,true,"t_kvb_key_7")
HY4CD_KVB(7,false,"t_kvb_value_7")
#undef HY4CD_KVB

// the kv_b products of up to R = 8/16/24/32 rows in ONE read of the packed tiles (kvb_product reads them once
// per R <= 8 rows and multiplies with scalar FMAs; the bf16 copy past 8 rows is read once per 4-8 rows). The same
// staging, tile decode and finish as kvb_product; each decoded 16x16 tile feeds 8x8 simdgroup products with f32
// operands (the f16 weights and the staged f32 inputs are exact in f32), so only the summation order differs. Inputs
// are staged one 128-wide panel at a time (R x KVM_S floats, padded rows), and the finish reuses that memory.
// hr = {heads, live rows}; rows past the live count are zero inputs and are not written.
constant constexpr uint KVM_S = 136;
template<uint R, bool Key>
kernel void kvb_mma(const device uint *tiles [[buffer(0)]],const device half *su [[buffer(1)]],
                    const device half *sv [[buffer(2)]],const device float *src [[buffer(3)]],
                    const device float *gate [[buffer(4)]],device float *dst [[buffer(5)]],
                    constant uint2 &hr [[buffer(6)]],
                    uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint h=g.y, heads=hr.x, live=hr.y;
    if (!Key && (h&1) && g.x==2) return;
    constexpr uint W=Key?256:512, MB=R/8;
    const uint q0=h*448u, v0=q0+192u;
    const uint o0=(Key?q0:v0)&~127u;
    threadgroup float u[R*KVM_S];
    simdgroup_float8x8 acc[MB][2];
    #pragma clang loop unroll(full)
    for (uint m=0;m<MB;++m) {
        acc[m][0]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        acc[m][1]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    const uint kt0=g.x*8+sg, ot0=o0/16;
    // Lane l of an 8x8 simdgroup matrix holds (row mr, columns mc and mc+1).
    const uint mr=((lane/4)&4)+(lane/2)%4, mc=((lane/4)&2)*2+lane%2*2;
    // decode3: d[rb + 2 cb] holds S[8 rb + 2 (l%4) + {0,1}][8 cb + l/4] of the stored tile S (Key: S[output][input],
    // value: S[input][output]). B[k][n] = weight of input k for output n.
    const ushort kSrc=ushort(4*mr+mc/2), vSrc0=ushort(4*mc+mr/2), vSrc1=ushort(4*(mc+1)+mr/2);
    for (uint pnl=0;pnl<W/128;++pnl) {
        if (pnl) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=sg;j<R;j+=8) {
            const uint row=g.z*R+j, head=row*heads+h, b=pnl*128;
            float4 v=0;
            if (row<live) {
                for (uint i=0;i<4;++i) {
                    uint t=b+lane+32*i;
                    if (Key) {
                        uint at=o0+t-q0;
                        v[i]=at<192?src[head*256+at]*float(sv[o0+t]):0;
                    } else v[i]=src[head*512+t]*(float(su[t])*PSC);
                }
                v=h128(v,lane);
            }
            for (uint i=0;i<4;++i) u[j*KVM_S+lane+32*i]=v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tt=0;tt<8;++tt) {
            const uint t=pnl*8+tt;
            const uint tile=(Key?kt0:t)*(heads*28)+ot0+(Key?t:kt0);
            half2 c[4];
            decode3(load3(tiles+tile*TW,lane),lane,c);
            simdgroup_float8x8 bm[2][2];
            #pragma clang loop unroll(full)
            for (uint kb=0;kb<2;++kb)
                #pragma clang loop unroll(full)
                for (uint nb=0;nb<2;++nb) {
                    float2 e;
                    if (Key) e=float2(simd_shuffle(c[nb+2*kb],kSrc));
                    else {
                        const half2 a0=simd_shuffle(c[kb+2*nb],vSrc0), a1=simd_shuffle(c[kb+2*nb],vSrc1);
                        e=(mr&1)?float2(a0.y,a1.y):float2(a0.x,a1.x);
                    }
                    bm[kb][nb].thread_elements()[0]=e.x;
                    bm[kb][nb].thread_elements()[1]=e.y;
                }
            #pragma clang loop unroll(full)
            for (uint m=0;m<MB;++m)
                #pragma clang loop unroll(full)
                for (uint kb=0;kb<2;++kb) {
                    simdgroup_float8x8 a;
                    simdgroup_load(a,u+(8*m)*KVM_S+tt*16+8*kb,KVM_S);
                    simdgroup_multiply_accumulate(acc[m][0],a,bm[kb][0],acc[m][0]);
                    simdgroup_multiply_accumulate(acc[m][1],a,bm[kb][1],acc[m][1]);
                }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint m=0;m<MB;++m) {
        simdgroup_store(acc[m][0],u+(8*m)*KVM_S+sg*16,KVM_S);
        simdgroup_store(acc[m][1],u+(8*m)*KVM_S+sg*16+8,KVM_S);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // As kvb_product: both direction scales use the mathematical 1/sqrt(128).
    for (uint j=sg;j<R;j+=8) {
        const uint row=g.z*R+j;
        if (row>=live) break;
        const uint head=row*heads+h;
        auto y=u+j*KVM_S+lane;
        float4 v=h128(float4(y[0],y[32],y[64],y[96]),lane)*(PSC*CODE_SCALE);
        for(uint i=0;i<4;++i) {
            uint t=g.x*128+lane+i*32;
            if(Key)dst[head*576+t]=v[i]*(float(su[t])*PSC);
            else if(o0+t-v0<256) {
                uint at=head*256+o0+t-v0;
                float sig=1.0f/(1.0f+precise::exp(abs(gate[at])));
                dst[at]=v[i]*float(sv[o0+t])*(gate[at]<0.0f?sig:1.0f-sig);
            }
        }
        if(Key && !g.x) {
            for(uint i=0;i<64;i+=32) dst[head*576+512+lane+i]=src[head*256+192+lane+i];
        }
    }
}
#define HY4CD_KVM(R,K,N) template [[host_name(N)]] kernel void kvb_mma<R,K>(const device uint*,const device half*,const device half*,const device float*,const device float*,device float*,constant uint2&,uint3,uint,uint);
HY4CD_KVM(24,true,"t_kvb_mma_key_24")
HY4CD_KVM(24,false,"t_kvb_mma_value_24")
HY4CD_KVM(32,true,"t_kvb_mma_key_32")
HY4CD_KVM(32,false,"t_kvb_mma_value_32")
#undef HY4CD_KVM

// kvb_mma with the weight fragments decoded in place, as t_xmma does: the tile words are
// loaded and decoded at lane g = 4 mr + mc/2 instead of at the lane itself, so each lane holds its fragment elements
// directly and the 4 (key) / 8 (value) simd_shuffles a tile and the value side's selects go away. Key: the decoded
// pairs are the B fragments of kvb_mma (bit-identical). Value: the decoded pairs are fragments of the transposed
// block, so the weights become the A operand (output x input) and the inputs the B operand (loaded transposed from
// the same staging), the result is stored transposed: the same products summed in the same k order per output.
template<uint R, bool Key>
kernel void kvb_mmd(const device uint *tiles [[buffer(0)]],const device half *su [[buffer(1)]],
                    const device half *sv [[buffer(2)]],const device float *src [[buffer(3)]],
                    const device float *gate [[buffer(4)]],device float *dst [[buffer(5)]],
                    constant uint2 &hr [[buffer(6)]],
                    uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    typedef simdgroup_float8x8 M8;
    const uint h=g.y, heads=hr.x, live=hr.y;
    if (!Key && (h&1) && g.x==2) return;
    constexpr uint W=Key?256:512, MB=R/8;
    const uint q0=h*448u, v0=q0+192u;
    const uint o0=(Key?q0:v0)&~127u;
    // Stage the complete input except for 16-row values, where each
    // half uses the same space as a 16-row key. Reuse it for the output.
    constexpr uint panels = Key || R == 16 ? 2 : 4;
    constexpr uint stride = panels * 128;
    static_assert(stride >= KVM_S && W % stride == 0);
    threadgroup float u[R*stride];
    simdgroup_float8x8 acc[MB][2];
    #pragma clang loop unroll(full)
    for (uint m=0;m<MB;++m) {
        acc[m][0]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        acc[m][1]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    const uint kt0=g.x*8+sg, ot0=o0/16;
    const uint mr=((lane/4)&4)+(lane/2)%4, mc=((lane/4)&2)*2+lane%2*2;
    const uint gl=4*mr+mc/2;
    for (uint first=0;first<W/128;first+=panels) {
        if (first) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pnl=0;pnl<panels;++pnl) {
            for (uint j=sg;j<R;j+=8) {
                const uint row=g.z*R+j, head=row*heads+h, b=(first+pnl)*128;
                float4 v=0;
                if (row<live) {
                    for (uint i=0;i<4;++i) {
                        uint t=b+lane+32*i;
                        if (Key) {
                            uint at=o0+t-q0;
                            v[i]=at<192?src[head*256+at]*float(sv[o0+t]):0;
                        } else v[i]=src[head*512+t]*(float(su[t])*PSC);
                    }
                    v=h128(v,lane);
                }
                for (uint i=0;i<4;++i) u[j*stride+pnl*128+lane+32*i]=v[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tt=0;tt<panels*8;++tt) {
            const uint t=first*8+tt;
            half2 c[4];
            decode3(load3(tiles+((Key?kt0:t)*(heads*28)+ot0+(Key?t:kt0))*TW,gl),gl,c);
            M8 wm[2][2];
            #pragma clang loop unroll(full)
            for (uint kb=0;kb<2;++kb)
                #pragma clang loop unroll(full)
                for (uint nb=0;nb<2;++nb) {
                    const half2 e=Key?c[nb+2*kb]:c[kb+2*nb];
                    wm[kb][nb].thread_elements()[0]=float(e.x);
                    wm[kb][nb].thread_elements()[1]=float(e.y);
                }
            #pragma clang loop unroll(full)
            for (uint m=0;m<MB;++m)
                #pragma clang loop unroll(full)
                for (uint kb=0;kb<2;++kb) {
                    M8 x;
                    simdgroup_load(x,u+(8*m)*stride+tt*16+8*kb,stride,ulong2(0,0),!Key);
                    if (Key) {
                        simdgroup_multiply_accumulate(acc[m][0],x,wm[kb][0],acc[m][0]);
                        simdgroup_multiply_accumulate(acc[m][1],x,wm[kb][1],acc[m][1]);
                    } else {
                        simdgroup_multiply_accumulate(acc[m][0],wm[kb][0],x,acc[m][0]);
                        simdgroup_multiply_accumulate(acc[m][1],wm[kb][1],x,acc[m][1]);
                    }
                }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint m=0;m<MB;++m) {
        simdgroup_store(acc[m][0],u+(8*m)*KVM_S+sg*16,KVM_S,ulong2(0,0),!Key);
        simdgroup_store(acc[m][1],u+(8*m)*KVM_S+sg*16+8,KVM_S,ulong2(0,0),!Key);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=sg;j<R;j+=8) {
        const uint row=g.z*R+j;
        if (row>=live) break;
        const uint head=row*heads+h;
        auto y=u+j*KVM_S+lane;
        float4 v=h128(float4(y[0],y[32],y[64],y[96]),lane)*(PSC*CODE_SCALE);
        for(uint i=0;i<4;++i) {
            uint t=g.x*128+lane+i*32;
            if(Key)dst[head*576+t]=v[i]*(float(su[t])*PSC);
            else if(o0+t-v0<256) {
                uint at=head*256+o0+t-v0;
                float sig=1.0f/(1.0f+precise::exp(abs(gate[at])));
                dst[at]=v[i]*float(sv[o0+t])*(gate[at]<0.0f?sig:1.0f-sig);
            }
        }
        if(Key && !g.x) {
            for(uint i=0;i<64;i+=32) dst[head*576+512+lane+i]=src[head*256+192+lane+i];
        }
    }
}
#define HY4CD_KVD(R,K,N) template [[host_name(N)]] kernel void kvb_mmd<R,K>(const device uint*,const device half*,const device half*,const device float*,const device float*,device float*,constant uint2&,uint3,uint,uint);
HY4CD_KVD(8,true,"t_kvb_mmd_key_8") HY4CD_KVD(8,false,"t_kvb_mmd_value_8")
HY4CD_KVD(16,true,"t_kvb_mmd_key_16") HY4CD_KVD(16,false,"t_kvb_mmd_value_16")
#undef HY4CD_KVD

// ------------------------------------------------------------------ the drafter's vocabulary (Target::draft)
// The best score (draw.h) of each panel of 128 tokens for up to R rows, staged as t_stage writes them. One threadgroup a
// panel. p: inputs, tokens, rows.
template<uint R>
kernel void draft_sketch(const device half4* x [[buffer(0)]],const device uint* tiles [[buffer(1)]],
                         const device half* sv [[buffer(2)]],device float* best [[buffer(3)]],
                         const device Hy4Draw* draws [[buffer(4)]],constant uint4& p [[buffer(5)]],
                         uint2 g [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[R*2u*128u];
  const uint OT=p.y>>4u, first=g.y*R, column=(sg&3u)*32u, phase=sg>>2u;
  const device half4* xr=x+first*(p.x>>2u)+(lane&3u);
  const device uint* panel=tiles+size_t(g.x*8u+(column>>4u))*TW;
  float4 acc[R];
  for (uint r=0u;r<R;++r) acc[r]=0.0f;
  for (uint kt=phase;kt<p.x>>4u;kt+=2u) {
    const device uint* w=panel+size_t(kt)*OT*TW;
    half2 a[4],b[4];
    decode3(load3(w,lane),lane,a);
    decode3(load3(w+TW,lane),lane,b);
    for (uint r=0u;r<R;++r) {
      const float4 v=float4(xr[r*(p.x>>2u)+kt*4u]);
      acc[r]+=float4(dot(v,float4(float2(a[0]),float2(a[1]))),dot(v,float4(float2(a[2]),float2(a[3]))),
                     dot(v,float4(float2(b[0]),float2(b[1]))),dot(v,float4(float2(b[2]),float2(b[3]))));
    }
  }
  for (uint r=0u;r<R;++r) {
    float4 v=acc[r];
    v+=simd_shuffle_xor(v,1u);
    v+=simd_shuffle_xor(v,2u);
    sums[(r*2u+phase)*128u+column+(lane>>2u)+8u*(lane&3u)]=v[lane&3u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r=sg;r<R;r+=8u) {
    if (first+r>=p.z) break;
    float4 v=0.0f;
    for (uint h=0u;h<2u;++h) {
      const threadgroup float* s=sums+(r*2u+h)*128u+lane;
      v+=float4(s[0],s[32],s[64],s[96]);
    }
    const device half* scale=sv+g.x*128u+lane;
    v=h128(v,lane)*(PSC*CODE_SCALE)*float4(scale[0],scale[32],scale[64],scale[96]);
    v=drawScores(v,g.x,lane,draws[first+r]);
    const float m=simd_max(max(max(v.x,v.y),max(v.z,v.w)));
    if (!lane) best[(first+r)*(p.y>>7u)+g.x]=m;
  }
}
#define DRAFT_SKETCH(R) template [[host_name("draft_sketch_" #R)]] kernel void draft_sketch<R>( \
  const device half4*,const device uint*,const device half*,device float*,const device Hy4Draw*,constant uint4&,uint2, \
  uint,uint);
DRAFT_SKETCH(1) DRAFT_SKETCH(2) DRAFT_SKETCH(3) DRAFT_SKETCH(4)
DRAFT_SKETCH(5) DRAFT_SKETCH(6) DRAFT_SKETCH(7) DRAFT_SKETCH(8)
#undef DRAFT_SKETCH

inline uint draft_order(float f) {
    uint x=as_type<uint>(f==0?0.f:f);
    return x^((x>>31)?~0u:0x80000000u);
}
// Exclusive scan over a 1024-thread group in increasing panel order.
inline uint draft_offset(uint n,uint sg,uint lane,threadgroup uint *s) {
    uint within=simd_prefix_exclusive_sum(n),total=simd_sum(n);
    if(!lane)s[sg]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint groups=simd_prefix_exclusive_sum(s[lane]);
    uint begin=simd_shuffle(groups,ushort(sg));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return begin+within;
}

// Each row's p.y best panels of p.x, in panel order: the threshold among the scores' leading 16 bits by two radix
// digits, then the panels above it and the first of those on it. One threadgroup of 1,024 a row.
kernel void draft_pick(device const float *best [[buffer(0)]],device uint *lists [[buffer(1)]],
                       constant uint2 &p [[buffer(2)]],uint row [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                       uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint threshold,left,sums[32];
    const bool live=t<p.x;
    const uint key=live?draft_order(best[row*p.x+t])>>16u:0u;
    if(!t){threshold=0;left=p.y;}
    for(uint digit=0;digit<2;++digit){
        if(t<256)atomic_store_explicit(hist+t,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(live && (!digit || key>>8u==threshold))
            atomic_fetch_add_explicit(hist+(digit?key&255u:key>>8u),1u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!t){
            uint d=255,n=left;
            for(;d;--d){
                const uint c=atomic_load_explicit(hist+d,memory_order_relaxed);
                if(c>=n)break;
                n-=c;
            }
            left=n;
            threshold=digit?threshold<<8u|d:d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool on=live && key==threshold;
    const uint before=draft_offset(on,sg,lane,sums);
    const bool taken=live && (key>threshold || (on && before<left));
    const uint at=draft_offset(taken,sg,lane,sums);
    if(taken && at<p.y)lists[row*p.y+at]=t;
}

// The scores (draw.h) of each lane's listed panels against its corrected row, and each panel's best token: (score bits,
// token). One threadgroup a (listed panel, lane). TP.fin is the length of a list.
kernel void draft_gather(const device uchar* x [[buffer(0)]],const device uint* tiles [[buffer(1)]],
                         const device half* su [[buffer(2)]],const device half* sv [[buffer(3)]],
                         device float* y [[buffer(4)]],device const uint *lists [[buffer(5)]],
                         device uint2 *winners [[buffer(6)]],device const Hy4Draw *draws [[buffer(7)]],
                         constant TP& p [[buffer(8)]],
                         uint2 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],uint id [[thread_index_in_threadgroup]]) {
    const uint at=g.y*p.fin+g.x,panel=lists[at];
    threadgroup float tmp[PREPH/2+4];threadgroup uint last[1];
    device float* out=y+at*128u;
    // One threadgroup holds the whole product of its panel: no partial sums, no counter.
    counted<1,2>(x+size_t(g.y)*p.K*4u,tiles,su,sv,out-size_t(panel)*128u,nullptr,p,nullptr,uint3(panel,0,0),sg,lane,id,
                 p.N,p.N,128,tmp,last);
    if(sg)return;
    out+=lane;
    uint token;
    const float m=bestOf(drawScores(float4(out[0],out[32],out[64],out[96]),panel,lane,draws[g.y]),panel,lane,token);
    const float v=simd_max(m);
    token=simd_min(m==v?token:~0u);
    if(!lane)winners[at]=uint2(as_type<uint>(v),token);
}

// The two 128-point sign transforms of one kv_b panel, with the same
// rounded input scales, 8-wide accumulation order and BF16 store as prefill.
kernel void t_kvb_unpack(const device uint *tiles [[buffer(0)]],
                         const device half *su [[buffer(1)]], const device half *sv [[buffer(2)]],
                         device bfloat *dst [[buffer(3)]], constant uint &n [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint fm=((lane>>2)&4)+((lane>>1)&3), fn=((lane>>2)&2)*2+(lane&1)*2;
    const uint gl=fm*4+fn/2, c=tg.x*128, r=tg.y*16;
    using Mat=simdgroup_matrix<half,8,8>;
    simdgroup_matrix<float,8,8> acc[2][2];
    half2 scale[2];
    for (uint m=0;m<2;++m) {
        for (uint i=0;i<2;++i) acc[i][m]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        scale[m]=half2(float2(*(const device half2 *)(su+r+fn+m*8))*PSC);
    }
    // At most one input panel contributes to any column. The signs of
    // consecutive columns differ in bit zero of the inner coordinate.
    for (uint t=0;t<8;++t) {
        half2 pair[4];
        decode3(load3(tiles+(((r/128*8+t)*(n/16))+tg.x*8+sg)*TW,gl),gl,pair);
        for (uint j=0;j<2;++j) {
            Mat a[2];
            for (uint i=0;i<2;++i) {
                a[i].thread_elements()[0]=pair[i*2+j].x;
                a[i].thread_elements()[1]=pair[i*2+j].y;
            }
            uint k=t*16+j*8+fm;
            for (uint m=0;m<2;++m) {
                Mat b;
                bool neg=(popcount(k&(r+fn+m*8))&1u)!=0;
                b.thread_elements()[0]=neg?-scale[m].x:scale[m].x;
                b.thread_elements()[1]=(neg!=bool(k&1u))?-scale[m].y:scale[m].y;
                for(uint i=0;i<2;++i) simdgroup_multiply_accumulate(acc[i][m],a[i],b,acc[i][m]);
            }
        }
    }
    threadgroup float tmp[16*128];
    for (uint m=0;m<2;++m) for (uint i=0;i<2;++i) {
        uint q=sg*16+fm+i*8+(m*8+fn)*128;
        tmp[q]=acc[i][m].thread_elements()[0];
        tmp[q+128]=acc[i][m].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 result[2];
    for (uint j=0;j<2;++j) {
        threadgroup float *p=tmp+(sg*2+j)*128+lane;
        volatile float4 scaled=h128(float4(p[0],p[32],p[64],p[96]),lane)*(PSC*CODE_SCALE);
        result[j]=scaled;
    }
    for (uint i=0;i<4;++i) {
        uint out=c+lane+i*32;
        float2 t;
        for(uint j=0;j<2;++j) t[j]=result[j][i];
        *(device bfloat2 *)(dst+out*512+r+sg*2)=bfloat2(t*float(sv[out]));
    }
}
