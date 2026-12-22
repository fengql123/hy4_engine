// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// hy4cd_trunk.metal: trunk GEMV for our T1 files (FORMAT.md of the published weights) and the
// int8 router, rows T = 1..16, f32 in / f32 out. Per-tensor code row (n, mult, mask) and output Hadamard block as FUNCTION CONSTANTS, f32 x / y,
// a runtime row count <= the template R (rows past it are zero inputs, not written), no resident / counted variants.
//   y[r][o] = sum_i x[r][i] W[o][i],  W^T = H_ob_cols( suh * H128_rows( Y ) ) * svh   (trunk_codec.decode_tensor)
//   computed as  y = svh * H_ob( Y^T . half( H128(x * suh) / sqrt128 ) ) / sqrt(ob) * CODE_SCALE
// o_proj ('heads') and lm_head ('out_chunk') use the same kernel: their storage and per-column math are unchanged.
#include <metal_stdlib>
using namespace metal;

constant uint FC_N [[function_constant(0)]];       // n = 16 x bits, plus optional code id
constant uint FC_MULT [[function_constant(1)]];    // spec1_mult
constant uint FC_MASK [[function_constant(2)]];    // spec1_mask
constant uint FC_OB [[function_constant(3)]];      // out_had_block: 128 or 64
constant bool FC_XBF [[function_constant(4)]];     // x is bf16 (default f32)
constant bool XBF = is_function_constant_defined(FC_XBF) ? FC_XBF : false;
// Low eight bits are n (uint16 words per tile). Bit 8 is the stagger
// code id. Ordinary matrices retain their original specialization keys.
constant uint RATE_CODE = is_function_constant_defined(FC_N) ? FC_N : 80u;
constant uint NHW = RATE_CODE & 255u;
constant bool STAGGER = (RATE_CODE & 256u) != 0u;
constant float CODE_SCALE = STAGGER ? 8192.0f : 4096.0f;
constant uint HMULT = is_function_constant_defined(FC_MULT) ? FC_MULT : 0x8000387Bu;
constant uint HMASK = is_function_constant_defined(FC_MASK) ? FC_MASK : 0x8FE08FF7u;
constant uint OB = is_function_constant_defined(FC_OB) ? FC_OB : 128u;
constant uint TW = NHW / 2u;                       // u32 words per 16x16 tile
constant constexpr uint WMASK = 0x7FFFu;           // SPEC1 window 15 (low 15 bits of the 16-bit window)
constant constexpr float PSC = 0.08838834764831845f;

struct TP { uint K; uint N; uint KS; uint nsplit; uint CH; uint CG; uint fin; uint rows; };
static inline float ldx(const device uchar* x, size_t i) {
  return XBF ? float(((const device bfloat*)x)[i]) : ((const device float*)x)[i];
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
  if (STAGGER) {
    // Pair windows end at 6,12,18,24 or 8,16,24,32 bits in a lane.
    // The longest span plus alignment is 36+24 bits, so two circular
    // words suffice even when a pair straddles the tile boundary.
    const uint mask=NHW==48u ? 0x3ffffu : 0xffffu;
    const ulong v=((ulong(w.b)<<32u)|ulong(w.a))>>s;
    #pragma clang loop unroll(full)
    for (uint j=0;j<4u;++j) {
      const uint cw=uint(v>>((3u-j)*(NHW/8u))) & mask;
      d[j]=as_type<half2>((cw*HMULT+0x9e3779b9u)&HMASK);
    }
    return;
  }
  // At 3 and 4 bits the last required bit is within the first two words.
  uint cw[8];
  if (NHW==48u || NHW==64u) {
    const ulong pack=(ulong(w.b)<<32u)|ulong(w.a);
    const uint lo=uint(pack>>s);
    const uint hi=uint(pack>>(s+4u*(NHW/16u)));
    for(uint j=0;j<8;j++) cw[j]=((j<4 ? hi:lo)>>((3u-j%4u)*(NHW/16u)))&WMASK;
  } else {
    const ulong v = (ulong(funnel(w.b, w.c, s)) << 32u) | ulong(funnel(w.a, w.b, s));
    for (uint j = 0u; j < 8u; ++j) cw[j] = uint(v >> (TW - (((j + 1u) * NHW) >> 4u))) & WMASK;
  }
  for (uint j = 0u; j < 4u; ++j) {
    const half4 h = as_type<half4>(uint2(cw[2*j],cw[2*j+1])*HMULT & HMASK);
    d[j] = h.xz + h.yw;
  }
}

// ------------------------------------------------------------------ t_gemv
// grid (N / OB * (OB / 32 / CG), nsplit) x (32 * CG * KPH). Simdgroup sg: column group cg = sg % CG (32 columns =
// output tiles ot, ot+1), k phase ph = sg / CG. The threadgroup's K slice [split * KS, +KS) is prepared CH inputs at a time
// for all R rows (x * suh, H128, / sqrt128, f16, lane order) into threadgroup memory (R * CH <= 4096 halves).
// In place (nsplit == 1 and CG * 32 == OB, P.fin == 0): the threadgroup owns whole OB blocks and writes y.
// Else (P.fin == 1): f32 partial sums to part[split][R][N]; t_finish (second dispatch) sums the splits, H_ob, svh.
constant constexpr uint PREPH = 4096;
template <uint R, uint KPH>
kernel void t_gemv(const device uchar* x [[buffer(0)]], const device uint* trel [[buffer(1)]],
                   const device half* suh [[buffer(2)]], const device half* svh [[buffer(3)]],
                   device float* y [[buffer(4)]], device float* part [[buffer(5)]], constant TP& P [[buffer(6)]],
                   uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
  const uint CG = P.CG, SGS = CG * KPH, NQ = (OB / 32u) / CG;
  constexpr uint REDF = R * KPH * 128u;
  constexpr uint TGF = (REDF > PREPH / 2u ? REDF : PREPH / 2u) + 4u;
  threadgroup float tgm[TGF];
  threadgroup half* prep = (threadgroup half*)tgm;
  const uint cb = tgp.x / NQ, cq = tgp.x - cb * NQ, split = tgp.y;
  const uint KS = P.KS, K = P.K, N = P.N, CH = P.CH, rows = P.rows;
  const uint k0 = split * KS;
  const uint cg = sg % CG, ph = sg / CG;
  const uint OT = N >> 4u;
  const uint lcol = (cq * CG + cg) * 32u;
  const uint ot = cb * (OB / 16u) + (lcol >> 4u);
  float acc[R][4];
  for (uint r = 0u; r < R; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  const threadgroup half* pp = prep + (lane & 3u) * 4u;
  const uint nb = CH >> 7u;
  for (uint c0 = k0; c0 < k0 + KS; c0 += CH) {
    if (c0 != k0) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint item = sg; item < R * nb; item += SGS) {
      const uint r = item / nb, b = (item - r * nb) << 7u;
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
    const uint kt0 = c0 >> 4u, kt1 = kt0 + (CH >> 4u);
    for (uint kt = kt0 + ph; kt < kt1; kt += 2u * KPH) {
      const bool two = kt + KPH < kt1;
      W3 w[2][2];
      w[0][0] = load3(trel + (size_t)(kt * OT + ot) * TW, lane);
      w[0][1] = load3(trel + (size_t)(kt * OT + ot + 1u) * TW, lane);
      if (two) {
        w[1][0] = load3(trel + (size_t)((kt + KPH) * OT + ot) * TW, lane);
        w[1][1] = load3(trel + (size_t)((kt + KPH) * OT + ot + 1u) * TW, lane);
      }
      for (uint u = 0u; u < 2u; ++u) {
        if (u == 1u && !two) break;
        half2 da[4], db[4];
        decode3(w[u][0], lane, da);
        decode3(w[u][1], lane, db);
        const uint ko = (kt + u * KPH - kt0) << 4u;
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = float4(*(const threadgroup half4*)(pp + r * CH + ko));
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
    if ((lane & 3u) == 0u) {
      threadgroup float* pr = red + (r * KPH + ph) * 128u + lcol + (lane >> 2u);
      pr[0] = acc[r][0]; pr[8] = acc[r][1]; pr[16] = acc[r][2]; pr[24] = acc[r][3];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint W32 = CG * 32u;
  if (P.fin == 0u) {      // host guarantees nsplit == 1 and CG * 32 == OB
    for (uint i = lid; i < R * OB; i += SGS * 32u) {
      const uint r = i / OB, c = i - r * OB;
      float s = 0.0f;
      for (uint k = 0u; k < KPH; ++k) s += red[(r * KPH + k) * 128u + c];
      red[(r * KPH) * 128u + c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < rows; r += SGS) {
      const uint ob = cb * OB + lane;
      out_block(red + (r * KPH) * 128u + lane, lane, ob, y + (size_t)r * N + ob, svh);
    }
    return;
  }
  for (uint i = lid; i < R * W32; i += SGS * 32u) {
    const uint r = i / W32, c = cq * W32 + (i - r * W32);
    float s = 0.0f;
    for (uint k = 0u; k < KPH; ++k) s += red[(r * KPH + k) * 128u + c];
    part[((size_t)split * R + r) * N + cb * OB + c] = s;
  }
}
#define HY4CD_TQ(R, KPH) template [[host_name("t_gemv_" #R "_" #KPH)]] kernel void t_gemv<R, KPH>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, uint3, uint, uint, uint);
HY4CD_TQ(1, 1) HY4CD_TQ(1, 2) HY4CD_TQ(1, 4) HY4CD_TQ(2, 1) HY4CD_TQ(2, 2) HY4CD_TQ(2, 4) HY4CD_TQ(4, 1) HY4CD_TQ(4, 2)
HY4CD_TQ(4, 4) HY4CD_TQ(8, 1) HY4CD_TQ(8, 2) HY4CD_TQ(16, 1) HY4CD_TQ(16, 2)

// ------------------------------------------------------------------ t_gemvc (N6): t_gemv with a counted split-K / column-split finish
template <uint R, uint KPH, uint XF, bool STAGED=false>
static inline void counted(const device uchar* x, const device uint* trel,
                           const device half* suh, const device half* svh,
                           device float* y, device float* part, constant TP& P, device atomic_uint* ctr,
                           uint3 tgp, uint sg, uint lane, uint lid, uint yStride, uint N, uint block,
                           threadgroup float* tgm, threadgroup uint* last) {
  // K2. CG divides block/32 (1, 2 or 4). Use the power-of-two mapping
  // directly. Each 128-element slice still sees exactly the same h128.
  const uint CG = P.CG, SGS = CG * KPH, NQ = (block / 32u) >> ctz(CG);
  threadgroup half* prep = (threadgroup half*)tgm;
  threadgroup float* prepf = tgm;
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
  const threadgroup float* ppf = prepf + (lane & 3u) * 4u;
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
        if (XF) { threadgroup float* pf = prepf + (pw - prep); pf[0] = v.x; pf[32] = v.y; pf[64] = v.z; pf[96] = v.w; }
        else { pw[0] = half(v.x); pw[32] = half(v.y); pw[64] = half(v.z); pw[96] = half(v.w); }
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
              XF ? *(const threadgroup float4*)(ppf + r * CH + ko) : float4(*(const threadgroup half4*)(pp + r * CH + ko));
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
  // N6 (12-15) counted finish, ONE dispatch. Threadgroup (cb, cq, split) owns columns cq*W32.. of block cb over K slice
  // split. Sole contributor (nsplit 1, CG*32 == block): finishes in place exactly as t_gemv. Otherwise every contributor writes its
  // partial to part[split][r][col]; the LAST of the block's nsplit*NQ contributors (device counter ctr[cb]) sums the splits in
  // FIXED order 0..nsplit-1 (deterministic; nsplit 1 -> bit-identical to t_gemv in place), applies H_ob / svh as t_gemv /
  // t_finish do, and re-zeroes ctr[cb]. X6: P.fin = the launch's first counter word (its slice of the page). ctr: >= N/block uints per launch, zero before the first launch.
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
    if (lid == 0u) last[0] = atomic_fetch_add_explicit(ctr + P.fin + cb, 1u, memory_order_relaxed) == P.nsplit * NQ - 1u ? 1u : 0u;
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
    if (lid == 0u) atomic_store_explicit(ctr + P.fin + cb, 0u, memory_order_relaxed);
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < rows; r += SGS) {
    const uint ob = cb * block + lane;
    out_block(red + (r * KPH) * 128u + lane, lane, ob, y + (size_t)r * yStride + ob, svh);
  }
}
template <uint R, uint KPH, uint XF, bool STAGED=false>
kernel void t_gemvc(const device uchar* x [[buffer(0)]], const device uint* trel [[buffer(1)]],
                   const device half* suh [[buffer(2)]], const device half* svh [[buffer(3)]],
                   device float* y [[buffer(4)]], device float* part [[buffer(5)]], constant TP& P [[buffer(6)]], device atomic_uint* ctr [[buffer(7)]],
                   uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint REDF = R * KPH * 128u;
  // XF 1 (N6): the prepared input stays f32 in threadgroup memory (stock: rounded to f16)
  constexpr uint PRF = STAGED ? 0u : XF ? PREPH : PREPH / 2u;
  constexpr uint TGF = (REDF > PRF ? REDF : PRF) + 4u;
  threadgroup float tgm[TGF];
  threadgroup uint last[1];
  counted<R,KPH,XF,STAGED>(x,trel,suh,svh,y,part,P,ctr,tgp,sg,lane,lid,P.N,P.N,OB,tgm,last);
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
  counted<R,2,0>(x,z==0?w0:z==1?w1:w2,z==0?u0:z==1?u1:u2,z==0?v0:z==1?v1:v2,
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
  counted<R,2,0>(x,second?kw:qw,second?ku:qu,second?kv:qv,second?k:q,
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

#define STAGED_GEMV(R) template [[host_name("t_staged_" #R)]] kernel void t_gemvc<R,2,0,true>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, uint3, uint, uint, uint);
STAGED_GEMV(3) STAGED_GEMV(4) STAGED_GEMV(5) STAGED_GEMV(6) STAGED_GEMV(7) STAGED_GEMV(8)
#undef STAGED_GEMV

#define HY4CD_TQCX(NAME, R, KPH, XF) template [[host_name(NAME)]] kernel void t_gemvc<R, KPH, XF, false>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, uint3, uint, uint, uint);
#define HY4CD_TQC(R, KPH) HY4CD_TQCX("t_gemvc_" #R "_" #KPH, R, KPH, 0u) HY4CD_TQCX("t_gemvcx_" #R "_" #KPH, R, KPH, 1u)
HY4CD_TQC(1, 1) HY4CD_TQC(1, 2) HY4CD_TQC(1, 4) HY4CD_TQC(1, 8) HY4CD_TQC(2, 1) HY4CD_TQC(2, 2) HY4CD_TQC(2, 4) HY4CD_TQC(4, 1)
HY4CD_TQC(4, 2) HY4CD_TQC(4, 4) HY4CD_TQC(8, 1) HY4CD_TQC(8, 2) HY4CD_TQC(16, 1) HY4CD_TQC(16, 2)
// N9 12-16: exact R6 template (6 rows = 5 drafts + 1): per-row math identical to the R8 template run with rows 6; 8-14% faster on o_proj
HY4CD_TQC(3, 1) HY4CD_TQC(3, 2) HY4CD_TQC(3, 4)
HY4CD_TQC(6, 1) HY4CD_TQC(6, 2) HY4CD_TQC(6, 4)
HY4CD_TQC(5, 2) HY4CD_TQC(7, 2)

// ------------------------------------------------------------------ t_gemvg (N6): grouped counted + optional RMS epilogue
template <uint R, uint KPH, uint NORM>
kernel void t_gemvg(const device uchar* x [[buffer(0)]], const device uint* trel0 [[buffer(1)]],
                   const device half* suh0 [[buffer(2)]], const device half* svh0 [[buffer(3)]],
                   device float* y0 [[buffer(4)]], device float* part0 [[buffer(5)]], constant TP& P [[buffer(6)]], device atomic_uint* ctr0 [[buffer(7)]],
                   const device uint* trel1 [[buffer(8)]], const device half* suh1 [[buffer(9)]], const device half* svh1 [[buffer(10)]], device float* y1 [[buffer(11)]],
                   const device uint* trel2 [[buffer(12)]], const device half* suh2 [[buffer(13)]], const device half* svh2 [[buffer(14)]], device float* y2 [[buffer(15)]],
                   const device float* nw [[buffer(16)]], device float* yn [[buffer(17)]], constant float& eps [[buffer(18)]],
                   uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
  // N6 grouped (grid z = tensor of up to 3 with one meta, one input x, same K and N) + optional RMS epilogue (NORM 1, tensor 0
  // only): the launch's last finished block of tensor 0 writes yn[r] = y0[r] * rsqrt(mean(y0[r]^2) + eps) * nw (f32).
  const uint tz = tgp.z;
  const device uint* trel = tz == 0u ? trel0 : (tz == 1u ? trel1 : trel2);
  const device half* suh = tz == 0u ? suh0 : (tz == 1u ? suh1 : suh2);
  const device half* svh = tz == 0u ? svh0 : (tz == 1u ? svh1 : svh2);
  device float* y = tz == 0u ? y0 : (tz == 1u ? y1 : y2);
  device float* part = part0 + (size_t)tz * P.nsplit * R * P.N;
  device atomic_uint* ctr = ctr0 + tz * 512u;
  const uint CG = P.CG, SGS = CG * KPH, NQ = (OB / 32u) / CG;
  constexpr uint REDF = R * KPH * 128u;
  constexpr uint TGF = (REDF > PREPH / 2u ? REDF : PREPH / 2u) + 4u;
  threadgroup float tgm[TGF];
  threadgroup half* prep = (threadgroup half*)tgm;
  const uint cb = tgp.x / NQ, cq = tgp.x - cb * NQ, split = tgp.y;
  const uint KS = P.KS, K = P.K, N = P.N, CH = P.CH, rows = P.rows;
  const uint k0 = split * KS;
  const uint cg = sg % CG, ph = sg / CG;
  const uint OT = N >> 4u;
  const uint lcol = (cq * CG + cg) * 32u;
  const uint ot = cb * (OB / 16u) + (lcol >> 4u);
  float acc[R][4];
  for (uint r = 0u; r < R; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  const threadgroup half* pp = prep + (lane & 3u) * 4u;
  const uint nb = CH >> 7u;
  for (uint c0 = k0; c0 < k0 + KS; c0 += CH) {
    if (c0 != k0) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint item = sg; item < R * nb; item += SGS) {
      const uint r = item / nb, b = (item - r * nb) << 7u;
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
    const uint kt0 = c0 >> 4u, kt1 = kt0 + (CH >> 4u);
    for (uint kt = kt0 + ph; kt < kt1; kt += 2u * KPH) {
      const bool two = kt + KPH < kt1;
      W3 w[2][2];
      w[0][0] = load3(trel + (size_t)(kt * OT + ot) * TW, lane);
      w[0][1] = load3(trel + (size_t)(kt * OT + ot + 1u) * TW, lane);
      if (two) {
        w[1][0] = load3(trel + (size_t)((kt + KPH) * OT + ot) * TW, lane);
        w[1][1] = load3(trel + (size_t)((kt + KPH) * OT + ot + 1u) * TW, lane);
      }
      for (uint u = 0u; u < 2u; ++u) {
        if (u == 1u && !two) break;
        half2 da[4], db[4];
        decode3(w[u][0], lane, da);
        decode3(w[u][1], lane, db);
        const uint ko = (kt + u * KPH - kt0) << 4u;
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = float4(*(const threadgroup half4*)(pp + r * CH + ko));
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
    if ((lane & 3u) == 0u) {
      threadgroup float* pr = red + (r * KPH + ph) * 128u + lcol + (lane >> 2u);
      pr[0] = acc[r][0]; pr[8] = acc[r][1]; pr[16] = acc[r][2]; pr[24] = acc[r][3];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // N6 (12-15) counted finish, ONE dispatch. Threadgroup (cb, cq, split) owns columns cq*W32.. of OB block cb over K slice
  // split. Sole contributor (nsplit 1, CG*32 == OB): finishes in place exactly as t_gemv. Otherwise every contributor writes its
  // partial to part[split][r][col]; the LAST of the block's nsplit*NQ contributors (device counter ctr[cb]) sums the splits in
  // FIXED order 0..nsplit-1 (deterministic; nsplit 1 -> bit-identical to t_gemv in place), applies H_ob / svh as t_gemv /
  // t_finish do, and re-zeroes ctr[cb]. P.fin is ignored. ctr: >= N/OB uints per launch, zero before the first launch.
  threadgroup uint last[1];
  const uint W32 = CG * 32u;
  const bool solo = P.nsplit == 1u && NQ == 1u;
  for (uint i = lid; i < R * W32; i += SGS * 32u) {
    const uint r = i / W32, cc = cq * W32 + (i - r * W32);
    float s = 0.0f;
    for (uint k = 0u; k < KPH; ++k) s += red[(r * KPH + k) * 128u + cc];
    if (solo) red[(r * KPH) * 128u + cc] = s;
    else part[((size_t)split * R + r) * N + cb * OB + cc] = s;
  }
  if (!solo) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (lid == 0u) last[0] = atomic_fetch_add_explicit(ctr + cb, 1u, memory_order_relaxed) == P.nsplit * NQ - 1u ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last[0] == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint i = lid; i < R * OB; i += SGS * 32u) {
      const uint r = i / OB, cc = i - r * OB;
      float s = 0.0f;
      for (uint sp = 0u; sp < P.nsplit; ++sp) s += atomic_load_explicit((device atomic_float*)(part + ((size_t)sp * R + r) * N + cb * OB + cc), memory_order_relaxed);
      red[(r * KPH) * 128u + cc] = s;
    }
    if (lid == 0u) atomic_store_explicit(ctr + cb, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < rows; r += SGS) {
    const uint ob = cb * OB + lane;
    out_block(red + (r * KPH) * 128u + lane, lane, ob, y + (size_t)r * N + ob, svh);
  }
  if (NORM == 0u || tz != 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (lid == 0u) last[0] = atomic_fetch_add_explicit(ctr + 511u, 1u, memory_order_relaxed) == N / OB - 1u ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (last[0] == 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup float ss[32];
  for (uint r = 0u; r < rows; ++r) {
    float a = 0.0f;
    for (uint i = lid; i < N; i += SGS * 32u) { const float v = atomic_load_explicit((device atomic_float*)(y + (size_t)r * N + i), memory_order_relaxed); a = fma(v, v, a); }
    a = simd_sum(a);
    if (lane == 0u) ss[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint k = 0u; k < SGS; ++k) t += ss[k];
    const float sc = rsqrt(t / float(N) + eps);
    for (uint i = lid; i < N; i += SGS * 32u) yn[(size_t)r * N + i] = atomic_load_explicit((device atomic_float*)(y + (size_t)r * N + i), memory_order_relaxed) * sc * nw[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0u) atomic_store_explicit(ctr + 511u, 0u, memory_order_relaxed);
}
#define HY4CD_TQG(R, KPH, NM) template [[host_name("t_gemvg_" #R "_" #KPH "_" #NM)]] kernel void t_gemvg<R, KPH, NM>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, device atomic_uint*, const device uint*, const device half*, const device half*, device float*, \
  const device uint*, const device half*, const device half*, device float*, const device float*, device float*, constant float&, \
  uint3, uint, uint, uint);
HY4CD_TQG(1, 1, 0) HY4CD_TQG(1, 2, 0) HY4CD_TQG(1, 4, 0) HY4CD_TQG(1, 8, 0) HY4CD_TQG(1, 1, 1) HY4CD_TQG(1, 2, 1) HY4CD_TQG(1, 4, 1)
HY4CD_TQG(1, 8, 1) HY4CD_TQG(2, 2, 0) HY4CD_TQG(4, 2, 0) HY4CD_TQG(8, 2, 0) HY4CD_TQG(16, 1, 0) HY4CD_TQG(16, 2, 0)
HY4CD_TQG(2, 2, 1) HY4CD_TQG(4, 2, 1) HY4CD_TQG(8, 2, 1) HY4CD_TQG(16, 2, 1)


#define X3T_FENCE atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
// hy4_chain.zig swiglu_source: (g * hy4_sigmoid(g)) * u, no contraction
static inline float x3_sigmoid(float x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
static inline float x3_swiglu(float x, float u) {
#pragma clang fp contract(off)
  float a = x * x3_sigmoid(x);
  return a * u;
}
// ------------------------------------------------------------------ t_gemv3 (X3): t_gemv verbatim over grid y = tensor
// index (2 or 3 tensors of one (n, mult, mask, ob), one input x, same K and N), in place only (P.fin == 0, nsplit 1).
template <uint R, uint KPH, uint SWI>
kernel void t_gemv3(const device uchar* x [[buffer(0)]], const device uint* trel0 [[buffer(1)]],
                   const device half* suh0 [[buffer(2)]], const device half* svh0 [[buffer(3)]],
                   device float* y0 [[buffer(4)]], device float* part [[buffer(5)]], constant TP& P [[buffer(6)]],
                   const device uint* trel1 [[buffer(7)]], const device half* suh1 [[buffer(8)]], const device half* svh1 [[buffer(9)]],
                   device float* y1 [[buffer(10)]], const device uint* trel2 [[buffer(11)]], const device half* suh2 [[buffer(12)]],
                   const device half* svh2 [[buffer(13)]], device float* y2 [[buffer(14)]],
                   device float* act [[buffer(15)]], device uint* ctr [[buffer(16)]], uint3 ntg [[threadgroups_per_grid]],
                   uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup uint flag[1];
  const uint tsel = tgp.y;   // X3 grouped dispatch: tensor tsel of up to 3 with one meta and one input, never split
  const device uint* trel = tsel == 0u ? trel0 : (tsel == 1u ? trel1 : trel2);
  const device half* suh = tsel == 0u ? suh0 : (tsel == 1u ? suh1 : suh2);
  const device half* svh = tsel == 0u ? svh0 : (tsel == 1u ? svh1 : svh2);
  device float* y = tsel == 0u ? y0 : (tsel == 1u ? y1 : y2);
  const uint CG = P.CG, SGS = CG * KPH, NQ = (OB / 32u) / CG;
  constexpr uint REDF = R * KPH * 128u;
  constexpr uint TGF = (REDF > PREPH / 2u ? REDF : PREPH / 2u) + 4u;
  threadgroup float tgm[TGF];
  threadgroup half* prep = (threadgroup half*)tgm;
  const uint cb = tgp.x / NQ, cq = tgp.x - cb * NQ, split = 0u;
  const uint KS = P.KS, K = P.K, N = P.N, CH = P.CH, rows = P.rows;
  const uint k0 = split * KS;
  const uint cg = sg % CG, ph = sg / CG;
  const uint OT = N >> 4u;
  const uint lcol = (cq * CG + cg) * 32u;
  const uint ot = cb * (OB / 16u) + (lcol >> 4u);
  float acc[R][4];
  for (uint r = 0u; r < R; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  const threadgroup half* pp = prep + (lane & 3u) * 4u;
  const uint nb = CH >> 7u;
  for (uint c0 = k0; c0 < k0 + KS; c0 += CH) {
    if (c0 != k0) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint item = sg; item < R * nb; item += SGS) {
      const uint r = item / nb, b = (item - r * nb) << 7u;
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
    const uint kt0 = c0 >> 4u, kt1 = kt0 + (CH >> 4u);
    for (uint kt = kt0 + ph; kt < kt1; kt += 2u * KPH) {
      const bool two = kt + KPH < kt1;
      W3 w[2][2];
      w[0][0] = load3(trel + (size_t)(kt * OT + ot) * TW, lane);
      w[0][1] = load3(trel + (size_t)(kt * OT + ot + 1u) * TW, lane);
      if (two) {
        w[1][0] = load3(trel + (size_t)((kt + KPH) * OT + ot) * TW, lane);
        w[1][1] = load3(trel + (size_t)((kt + KPH) * OT + ot + 1u) * TW, lane);
      }
      for (uint u = 0u; u < 2u; ++u) {
        if (u == 1u && !two) break;
        half2 da[4], db[4];
        decode3(w[u][0], lane, da);
        decode3(w[u][1], lane, db);
        const uint ko = (kt + u * KPH - kt0) << 4u;
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = float4(*(const threadgroup half4*)(pp + r * CH + ko));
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
    if ((lane & 3u) == 0u) {
      threadgroup float* pr = red + (r * KPH + ph) * 128u + lcol + (lane >> 2u);
      pr[0] = acc[r][0]; pr[8] = acc[r][1]; pr[16] = acc[r][2]; pr[24] = acc[r][3];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint W32 = CG * 32u;
  if (P.fin == 0u) {      // host guarantees nsplit == 1 and CG * 32 == OB
    for (uint i = lid; i < R * OB; i += SGS * 32u) {
      const uint r = i / OB, c = i - r * OB;
      float s = 0.0f;
      for (uint k = 0u; k < KPH; ++k) s += red[(r * KPH + k) * 128u + c];
      red[(r * KPH) * 128u + c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < rows; r += SGS) {
      const uint ob = cb * OB + lane;
      out_block(red + (r * KPH) * 128u + lane, lane, ob, y + (size_t)r * N + ob, svh);
    }
    if (SWI == 0u || tsel + 2u < ntg.y) return;   // X3 SwiGLU epilogue: the last two tensors are gate, up
    X3T_FENCE;
    threadgroup_barrier(mem_flags::mem_device);
    if (lid == 0u) {
      X3T_FENCE;
      flag[0] = atomic_fetch_add_explicit((device atomic_uint*)ctr + cb, 1u, memory_order_relaxed) == 1u ? 1u : 0u;
      X3T_FENCE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flag[0] == 0u) return;
    X3T_FENCE;
    const device float* yg = ntg.y == 3u ? y1 : y0;
    const device float* yu = ntg.y == 3u ? y2 : y1;
    for (uint i = lid; i < rows * OB; i += SGS * 32u) {
      const uint r = i / OB, c = cb * OB + (i - r * OB);
      const size_t o = (size_t)r * N + c;
      act[o] = x3_swiglu(atomic_load_explicit((const device atomic_float*)(yg + o), memory_order_relaxed),
                         atomic_load_explicit((const device atomic_float*)(yu + o), memory_order_relaxed));
    }
    if (lid == 0u) atomic_store_explicit((device atomic_uint*)ctr + cb, 0u, memory_order_relaxed);
    return;
  }
  for (uint i = lid; i < R * W32; i += SGS * 32u) {
    const uint r = i / W32, c = cq * W32 + (i - r * W32);
    float s = 0.0f;
    for (uint k = 0u; k < KPH; ++k) s += red[(r * KPH + k) * 128u + c];
    part[((size_t)split * R + r) * N + cb * OB + c] = s;
  }
}
#define HY4CD_TQ3X(NAME, R, KPH, SWI) template [[host_name(NAME)]] kernel void t_gemv3<R, KPH, SWI>( \
  const device uchar*, const device uint*, const device half*, const device half*, device float*, device float*, \
  constant TP&, const device uint*, const device half*, const device half*, device float*, const device uint*, \
  const device half*, const device half*, device float*, device float*, device uint*, uint3, uint3, uint, uint, uint);
#define HY4CD_TQ3(R, KPH) HY4CD_TQ3X("t_gemv3_" #R "_" #KPH, R, KPH, 0u) HY4CD_TQ3X("t_gemv3s_" #R "_" #KPH, R, KPH, 1u)
HY4CD_TQ3(1, 2) HY4CD_TQ3(2, 2) HY4CD_TQ3(4, 2) HY4CD_TQ3(8, 2) HY4CD_TQ3(16, 2)

// grid (N / OB, rows) x 32: y[r] = H_ob(sum_s part[s][r]) / sqrt(ob) * 4096 * svh.  P.KS = R of the t_gemv partials.
kernel void t_finish(const device float* part [[buffer(0)]], const device half* svh [[buffer(1)]], device float* y [[buffer(2)]],
                     constant TP& P [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint N = P.N, R = P.KS, ob = tg.x * OB + lane, r = tg.y;
  threadgroup float red[128];
  for (uint j = 0u; j < OB / 32u; ++j) {
    float v = 0.0f;
    for (uint sp = 0u; sp < P.nsplit; ++sp) v += part[((size_t)sp * R + r) * N + ob + 32u * j];
    red[lane + 32u * j] = v;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  out_block(red + lane, lane, ob, y + (size_t)r * N + ob, svh);
}

// ------------------------------------------------------------------ int8 router, f32 scale per (output row, 128 inputs)
// q [N][K] int8 row-major (as stored), s [N][K/128] f32, x f32 (or bf16 with FC_XBF) [rows][K] -> y f32 [rows][N].
// grid (N / (RPS * NSG)) x (32 * NSG); lane takes 16-byte chunks c = lane, lane + 32, ... (16 weights, group c / 8).
struct GP { uint K; uint N; uint rows; uint pad; };
template <uint R, uint RPS, uint NSG, bool FULL>
kernel void r_gemv(const device uchar* x [[buffer(0)]], const device char* q [[buffer(1)]], const device float* sc [[buffer(2)]],
                   device float* y [[buffer(3)]], constant GP& P [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const uint K = P.K, N = P.N, C = K >> 4u, G = K >> 7u, rows = FULL ? R : min(R, P.rows - tg.y*R);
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
      if (XBF) {
        const device bfloat4* xp = (const device bfloat4*)((const device bfloat*)x + xo);
        x0 = float4(xp[0]); x1 = float4(xp[1]); x2 = float4(xp[2]); x3 = float4(xp[3]);
      } else {
        const device float4* xp = (const device float4*)((const device float*)x + xo);
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
      }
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
#define HY4CD_FULL(R, RPS, NSG) template [[host_name("r_full_" #R "_" #RPS "_" #NSG)]] kernel void r_gemv<R, RPS, NSG, true>( \
  const device uchar*, const device char*, const device float*, device float*, constant GP&, uint2, uint, uint);
HY4CD_FULL(4, 2, 4) HY4CD_FULL(4, 4, 2) HY4CD_FULL(8, 2, 4) HY4CD_FULL(8, 4, 2) HY4CD_FULL(16, 2, 2)
#define HY4CD_RT(R, RPS, NSG) template [[host_name("r_gemv_" #R "_" #RPS "_" #NSG)]] kernel void r_gemv<R, RPS, NSG, false>( \
  const device uchar*, const device char*, const device float*, device float*, constant GP&, uint2, uint, uint);
HY4CD_RT(1, 1, 4) HY4CD_RT(1, 2, 4) HY4CD_RT(1, 4, 2) HY4CD_RT(2, 2, 4) HY4CD_RT(4, 2, 4) HY4CD_RT(8, 1, 4) HY4CD_RT(8, 2, 4)
HY4CD_RT(16, 1, 4) HY4CD_RT(16, 2, 2)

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
// TRUNK: t_xmma (heights R % 8 == 0) with S independent accumulator sets and the K loop unrolled U tiles with every
// weight and input load of the U tiles issued before their products. TRUNK H1 (xmmabench): at 8 rows the product
// was 82% of t_xmma and ran at 3.0 TMAC/s; each of the 4 accumulators a lane holds took 2 dependent products a K tile.
// Set of a product: S 1 -> 0; S 2 -> half-tile kk; S 4 -> kk + 2 (tile parity). Sets are added in order 0..S-1 at
// the end (S 1, any U: bit-identical to t_xmma; S > 1: other summation order). P.CH % U == 0 (host).
template<uint R, uint S, uint U>
kernel void t_xmmb(const device half *xp [[buffer(0)]], const device uint *trel [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *part [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint M = R/8;
  static_assert(R%8u == 0u && M >= 1u && (S == 1u || S == 2u || (S == 4u && U%2u == 0u)), "t_xmmb shape");
  const uint fm = ((lane>>2u)&4u) + ((lane>>1u)&3u);
  const uint fn = ((lane>>2u)&2u)*2u + (lane&1u)*2u;
  const uint g = 4u*fm + fn/2u;
  const uint r0 = tg.y*R + fn, c0 = tg.x*32u;
  const uint kt0 = tg.z * P.CH;
  const uint stride = (P.N/16u)*TW;
  const device uint *w = trel + size_t(kt0)*stride + tg.x*2u*TW;
  const device half *b = xp + (kt0*16u+fm)*P.KS + r0;
  simdgroup_matrix<float,8,8> acc[S][4][M];
  for (uint s=0; s<S; s++) for (uint i=0; i<4; i++) for (uint m=0; m<M; m++)
    acc[s][i][m] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
  for (uint kt=0; kt<P.CH; kt+=U, w+=U*stride, b+=U*16u*P.KS) {
    W3 words[U][2];
    half2 xin[U][2][M];
    #pragma clang loop unroll(full)
    for (uint u=0; u<U; u++) {
      words[u][0] = load3(w+u*stride,g);
      words[u][1] = load3(w+u*stride+TW,g);
      #pragma clang loop unroll(full)
      for (uint kk=0; kk<2; kk++)
        #pragma clang loop unroll(full)
        for (uint m=0; m<M; m++) {
          const device half *bp = b + (u*16u + kk*8u)*P.KS + m*8u;
          xin[u][kk][m] = half2(bp[0], bp[1]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint u=0; u<U; u++) {
      half2 pair[2][4];
      decode3(words[u][0],g,pair[0]);
      decode3(words[u][1],g,pair[1]);
      #pragma clang loop unroll(full)
      for (uint kk=0; kk<2; kk++) {
        const uint s = S == 1u ? 0u : S == 2u ? kk : kk + 2u*(u&1u);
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
          bx.thread_elements()[0] = xin[u][kk][m].x;
          bx.thread_elements()[1] = xin[u][kk][m].y;
          #pragma clang loop unroll(full)
          for (uint i=0; i<4; i++) simdgroup_multiply_accumulate(acc[s][i][m],a[i],bx,acc[s][i][m]);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint m=0; m<M; m++) {
    uint r = r0 + m*8u;
    device float *p = part + (size_t(tg.z)*P.KS + r)*P.N + c0 + fm;
    #pragma clang loop unroll(full)
    for (uint i=0; i<4; i++) {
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
X8_TR(30) X8_TR(32) X8_TR(64)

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
  for (uint i=0; i<OB/32u; i++) y[size_t(r)*P.N + c+32*i] = v[i]*float(svh[c+32*i]);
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

// Fold in original top-k order, independent of how many cache fills were needed.
kernel void d_fold(const device float* x [[buffer(0)]], const device float* tw [[buffer(1)]],
                   device float* y [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
  float a = 0;
  for (uint k=0; k<16; k++) {
    const float w = tw[i.y*16 + k];
    if (w != 0.0f) a += x[(i.y*16 + k)*1536+i.x] * w;
  }
  y[i.y*1536+i.x] = a;
}

// X16. 8 adjacent 16-column stripes rendezvous in threadgroup memory.
// Only the one-split path has all contributions available for h128.
template<uint R,uint T>
kernel void tf16(const device half *xp [[buffer(0)]], const device uint *trel [[buffer(1)]],
                   constant TP& P [[buffer(2)]], device float *part [[buffer(3)]],
                   const device half *svh [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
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
      for(uint a=0;a<4;a++) part[rr*P.N+c0+lane+32*a]=v[a]*float(svh[c0+lane+32*a]);
    }
  }
}
template [[host_name("tf16_64_16")]] kernel void tf16<64,16>(const device half*,const device uint*,constant TP&,device float*,const device half*,uint3,uint,uint);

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
HY4CD_KVM(8,true,"t_kvb_mma_key_8")
HY4CD_KVM(8,false,"t_kvb_mma_value_8")
HY4CD_KVM(16,true,"t_kvb_mma_key_16")
HY4CD_KVM(16,false,"t_kvb_mma_value_16")
HY4CD_KVM(24,true,"t_kvb_mma_key_24")
HY4CD_KVM(24,false,"t_kvb_mma_value_24")
HY4CD_KVM(32,true,"t_kvb_mma_key_32")
HY4CD_KVM(32,false,"t_kvb_mma_value_32")
#undef HY4CD_KVM

// HY4_KVB_FRAG=1: kvb_mma with the weight fragments decoded in place, as t_xmma does: the tile words are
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
    threadgroup float u[R*KVM_S];
    simdgroup_float8x8 acc[MB][2];
    #pragma clang loop unroll(full)
    for (uint m=0;m<MB;++m) {
        acc[m][0]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        acc[m][1]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    const uint kt0=g.x*8+sg, ot0=o0/16;
    const uint mr=((lane/4)&4)+(lane/2)%4, mc=((lane/4)&2)*2+lane%2*2;
    const uint gl=4*mr+mc/2;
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
                    simdgroup_load(x,u+(8*m)*KVM_S+tt*16+8*kb,KVM_S,ulong2(0,0),!Key);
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

// DFly2 vocabulary, F4s only. TP.fin is the ranking unit (1,32,128).
// No partials or completion counters are needed at nsplit=NQ=1.
template<uint R>
kernel void draft_batch(const device uchar* x [[buffer(0)]], const device uint* tiles [[buffer(1)]],
                       const device half* su [[buffer(2)]], const device half* sv [[buffer(3)]],
                       device float* y [[buffer(4)]], device float* part [[buffer(5)]],
                       device atomic_uint* ctr [[buffer(6)]], constant TP& p [[buffer(7)]],
                       uint3 g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],uint id [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[PREPH/2+4];
    threadgroup uint last[1];
    counted<R,2,0>(x,tiles,su,sv,y,part,p,ctr,g,sg,lane,id,p.N,p.N,128,tmp,last);
    if(p.fin==1)return;
    threadgroup_barrier(mem_flags::mem_device);
    if(sg>=R)return;
    uint base=sg*p.N+128*g.x;
    float v[4];
    for(uint i=0;i<4;i++)v[i]=simd_max(y[base+lane+32*i]);
    simdgroup_barrier(mem_flags::mem_device);
    if(!lane){
        if(p.fin==128)y[base]=max(max(v[0],v[1]),max(v[2],v[3]));
        else for(uint i=0;i<4;i++)y[base+i*32]=v[i];
    }
}
#define DRAFT_R(R) template [[host_name("draft_batch_" #R)]] kernel void draft_batch<R>(const device uchar*,const device uint*,const device half*,const device half*,device float*,device float*,device atomic_uint*,constant TP&,uint3,uint,uint,uint);
DRAFT_R(2) DRAFT_R(3) DRAFT_R(4) DRAFT_R(5)
#undef DRAFT_R

inline uint draft_order(float f) {
    uint x=as_type<uint>(f==0?0.f:f);
    return x^((x>>31)?~0u:0x80000000u);
}
// Exclusive scan over a 1024-thread group in increasing token/panel order.
inline uint draft_offset(uint n,uint sg,uint lane,threadgroup uint *s) {
    uint within=simd_prefix_exclusive_sum(n),total=simd_sum(n);
    if(!lane)s[sg]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint groups=simd_prefix_exclusive_sum(s[lane]);
    uint begin=simd_shuffle(groups,ushort(sg));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return begin+within;
}

// One radix threshold per row. Then compact matching panels in physical
// order and retain the 128-bit membership mask of each, breaking ties by ID.
kernel void draft_pick(device const float *scores [[buffer(0)]], device uint *lists [[buffer(1)]],
                       constant uint4 &p [[buffer(2)]],uint row [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
                       uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint pick,remaining,sums[32];
    const uint unit=p.z,panels=p.x/128,stride=p.w;
    scores+=row*p.x;
    device uint *out=lists+row*stride;
    if(t==0){pick=0;remaining=p.y;}
    for(int shift=24;shift>=0;shift-=8){
        if(t<256)atomic_store_explicit(hist+t,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint filter=pick,mask=shift==24?0u:~0u<<(shift+8);
        for(uint i=t*unit;i<p.x;i+=1024*unit){
            uint k=draft_order(scores[i]);
            if((k&mask)==filter)atomic_fetch_add_explicit(hist+((k>>shift)&255u),1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!t){
            uint left=remaining;
            for(uint j=256;j>0;j--){
                uint n=atomic_load_explicit(hist+j-1,memory_order_relaxed);
                if(n>=left){pick|=(j-1)<<shift;remaining=left;break;}
                left-=n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint4 gt=0,eq=0;
    uint ntie=0;
    if(t<panels)for(uint z=0;z<128;z+=unit){
        uint v=draft_order(scores[128*t+z]);
        uint mask=unit==1?(1u<<(z%32)):~0u;
        if(v>pick)gt[z/32]|=mask;
        if(v==pick){eq[z/32]|=mask;ntie++;}
    }
    uint first=draft_offset(ntie,sg,lane,sums);
    if(ntie && first<remaining){
        if(first+ntie<=remaining)gt|=eq;
        else for(uint z=0;z<128;z+=unit){
            uint bit=unit==1?1u<<(z%32):~0u;
            if((eq[z/32]&bit) && first++<remaining)gt[z/32]|=bit;
        }
    }
    if(unit==128)gt=uint4(gt.x);
    uint hit=any(gt!=0u),idx=draft_offset(hit,sg,lane,sums);
    if(hit){
        out[1+idx]=t;
        for(uint j=0;j<4;j++)out[1+panels+idx*4+j]=gt[j];
    }
    if(t==1023)out[0]=idx;
    if(!row && t<24)lists[5*stride+t]=0;
}

kernel void draft_gather(const device uchar* x [[buffer(0)]],const device uint* tiles [[buffer(1)]],
                         const device half* su [[buffer(2)]],const device half* sv [[buffer(3)]],
                         device float* y [[buffer(4)]],device float* part [[buffer(5)]],
                         device atomic_uint* ctr [[buffer(6)]],device const uint *ids [[buffer(7)]],
                         device uint2 *winners [[buffer(8)]],constant TP& p [[buffer(9)]],
                         uint g [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],uint id [[thread_index_in_threadgroup]]) {
    if(g>=ids[0])return;
    uint block=ids[1+g];
    threadgroup float tmp[PREPH/2+4];threadgroup uint last[1];
    counted<1,2,0>(x,tiles,su,sv,y,part,p,ctr,uint3(block,0,0),sg,lane,id,p.N,p.N,128,tmp,last);
    threadgroup_barrier(mem_flags::mem_device);
    if(sg)return;
    float m=-INFINITY;uint tok=~0u;
    for(uint j=0;j<4;j++){
        uint ix=block*128+j*32+lane;
        float v=y[ix];
        if((ids[1+p.N/128+4*g+j]&(1u<<lane)) && v>m){m=v;tok=ix;}
    }
    float v=simd_max(m);uint winner=simd_min(m==v?tok:~0u);
    if(!lane)winners[g]=uint2(as_type<uint>(v),winner);
}
