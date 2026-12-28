// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// The codes of the packed matrices with fixed weights (FORMAT.md of the published weights): their constants, a tile's decoder and the
// Hadamard transforms around a product.
#pragma once
#include "metal/kernels/hy4/hadamard.h"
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
constant uint WMASK = FAMILY == 0u ? (1u << WINDOW) - 1u : 0xFFFFu;
constant constexpr float PSC = 0.08838834764831845f;

// fin is the dense output stride in floats, or the draft ranking unit for draft_batch.
struct TP { uint K; uint N; uint KS; uint nsplit; uint CH; uint CG; uint fin; uint rows; };
static inline float ldx(const device uchar* x, size_t i) {
  return ((const device float*)x)[i];
}

static inline uint funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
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
