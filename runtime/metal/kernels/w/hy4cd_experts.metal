// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// One exact code per routed expert. Each pair of output panels shares
// the input tile index. Products apply the class factor before the row scales.
#include "metal/kernels/hy4/expert_record.h"
#include "metal/kernels/hy4/hadamard.h"
#include "metal/kernels/hy4/neural_abi.h"
#include "metal/kernels/hy4/pack.h"
#include "metal/kernels/hy4/seven.h"
#include <metal_stdlib>
using namespace metal;

// ---- per-layer generated line (host rule: replace this ONE line) ----------
// X(ID, FORM, N, WB, MULT, ROT, K0, K1, CF)
#define HY4CD_CASES(X)
// ---------------------------------------------------------------------------------------------------------------------

// function constants (defaults when not set): KSG / KSD = K splits of gate+up / down, SGS = simdgroups per threadgroup,
// KIL = the SGS simdgroups share one item (k-tiles interleaved) instead of one item each.
constant uint FC_KSG [[function_constant(0)]];
constant uint FC_KSD [[function_constant(1)]];
constant uint FC_SGS [[function_constant(2)]];
constant bool FC_KIL [[function_constant(3)]];
constant uint KSG = is_function_constant_defined(FC_KSG) ? FC_KSG : 1u;
constant uint KSD = is_function_constant_defined(FC_KSD) ? FC_KSD : 1u;
constant uint SGS = is_function_constant_defined(FC_SGS) ? FC_SGS : 4u;
constant bool KIL = is_function_constant_defined(FC_KIL) ? FC_KIL : false;
constant uint KSTEP = KIL ? SGS : 1u;

constant constexpr float HSC = 0.08838834764831845f;   // 1 / sqrt(128)
#ifndef HY4_EXPERT_HIDDEN
#define HY4_EXPERT_HIDDEN 1536
#endif
constant constexpr uint HID = HY4_EXPERT_HIDDEN;
constant constexpr uint TOPK = 16;
constant constexpr uint RGMAX = 8;
constant constexpr uint GW = 2 + RGMAX;                 // group record: expert, cnt, slots[RGMAX]

static inline uint funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
template <uint N, uint P> static constexpr uint dk(uint k) { return N / 2u - ((P * (k + 1u) * N) >> 4u); }

// decode of one extraction (4 weights, before CF). QUAD: window ca (lanes lo a, hi a, lo b, hi b of p & K0,
// rotl(p, ROT) & K1, p = ca * MULT). PAIR: windows ca (older step) and cb, 2 f16 half-sums each.
template <uint FORM, uint MULT, uint ROT, uint K0, uint K1>
static inline half4 dec_half(uint ca, uint cb) {
  if (FORM == 0u) {
    const uint p = ca * MULT;
    return as_type<half4>(uint2(p & K0, rotate(p, ROT) & K1));
  } else {
    const uint pa = ca * MULT, pb = cb * MULT;
    const half4 qa = as_type<half4>(uint2(pa & K0, (pa << 3u) & K1));
    const half4 qb = as_type<half4>(uint2(pb & K0, (pb << 3u) & K1));
    return half4(qa.x + qa.y, qa.z + qa.w, qb.x + qb.y, qb.z + qb.w);
  }
}
template <uint FORM, uint MULT, uint ROT, uint K0, uint K1>
static inline float4 dec(uint ca, uint cb) { return float4(dec_half<FORM, MULT, ROT, K0, K1>(ca, cb)); }

// Whether lane i - 2 has loaded the word before lane i's last word, for every lane whose NEED bits begin in that word.
template <uint W, uint NEED>
constexpr bool rotateHolds() {
  for (uint i = 0u; i < 32u; ++i) {
    const uint end = (i + 1u) * W, last = (end - 1u) / 32u, from = (i + 30u) % 32u;
    if (NEED > end - 32u * last && ((from + 1u) * W - 1u) / 32u != (last + W - 1u) % W) return false;
  }
  return true;
}
template <uint ID, uint FORM, uint N, uint WB, uint MULT, uint ROT, uint K0, uint K1, uint RG, typename PT>
static inline void accum_tile(const device uint* t, thread PT (&ip)[RG], uint cnt, uint tk, uint lane, thread float4 (&acc)[RG]) {
  constexpr uint W = N / 2u;
  constexpr uint SP0 = dk<N, 2u>(0) - dk<N, 2u>(1), SP1 = dk<N, 2u>(2) - dk<N, 2u>(3);
  constexpr uint WBITS = FORM == 0u ? WB : WB + SP0;
  constexpr uint NEED64 = dk<N, 4u>(0) + WBITS;
  constexpr bool WIDE = NEED64 > 32u;
  // X5: N5's SHR (n <= 28, non-wide): where rotateHolds, lane i's earlier window word is lane i-2's last word, so one
  // load + a simd rotate replaces the second load. It does not hold for n20 with 18-bit windows.
  // The item (hence the case) is uniform per simdgroup, so all 32 lanes run the rotate together.
  constexpr bool SHOK = !WIDE && N <= 28u && rotateHolds<W, NEED64>();
  constexpr uint LOWB = (W & (0u - W)) < 32u ? (W & (0u - W)) : 32u;   // 2-word load holds 32 + lowbit(W) bits
  constexpr uint WM = (1u << WB) - 1u;
  const uint E = (lane + 1u) * W;
  const uint last = (E - 1u) >> 5u;
  const uint prev = last == 0u ? W - 1u : last - 1u;
  const uint prev2 = prev == 0u ? W - 1u : prev - 1u;
  const uint s = (0u - E) & 31u;
  float4 x[RG];
  for (uint r = 0u; r < RG; ++r) x[r] = r < cnt ? float4(ip[r][tk * 4u * KSTEP]) : 0.0f;
  #pragma clang loop unroll(full)
  for (uint hh = 0u; hh < 2u; ++hh) {
    const device uint* tw = t + hh * W;
    ulong V64;
    if (WIDE && NEED64 <= 32u + LOWB) V64 = ((ulong(tw[prev]) << 32u) | ulong(tw[last])) >> s;
    else if (WIDE) V64 = ulong(funnel(tw[last], tw[prev], s)) | (ulong(funnel(tw[prev], tw[prev2], s)) << 32u);
    else { const uint wl = tw[last]; V64 = funnel(wl, SHOK ? simd_shuffle_rotate_up(wl, 2u) : tw[prev], s); }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 2u; ++k) {
      const uint c = uint(V64 >> dk<N, 4u>(k));
      const float4 w = FORM == 0u ? dec<FORM, MULT, ROT, K0, K1>(c & WM, 0u)
                                  : dec<FORM, MULT, ROT, K0, K1>((c >> (k == 0u ? SP0 : SP1)) & WM, c & WM);
      for (uint r = 0u; r < RG; ++r) if (r < cnt) acc[r][2u * hh + k] += dot(x[r], w);
    }
  }
}

// A verifier product still decodes each tile once. Issue successive
// tile loads in pairs without changing the order of the per-row dots.
constant uint FC_PAIR_STEPS [[function_constant(4)]];
constant uint PAIR_STEPS = is_function_constant_defined(FC_PAIR_STEPS) ? FC_PAIR_STEPS : 0;
template <uint ID, uint FORM, uint N, uint WB, uint MULT, uint ROT, uint K0, uint K1, uint RG, typename PT>
static inline void tiles(const device uint* t, thread PT (&ip)[RG], uint cnt, uint KT, uint lane, thread float4 (&acc)[RG]) {
  if (PAIR_STEPS) {
    #pragma clang loop unroll_count(2)
    for (uint tk = 0u; tk < KT; ++tk) {
      accum_tile<ID, FORM, N, WB, MULT, ROT, K0, K1, RG, PT>(
          t, ip, cnt, tk, lane, acc);
      t += N * KSTEP;
    }
  } else {
#if HY4CD_X15
    #pragma clang loop unroll_count(2)
#endif
    for (uint tk = 0u; tk < KT; ++tk) {
      accum_tile<ID, FORM, N, WB, MULT, ROT, K0, K1, RG, PT>(
          t, ip, cnt, tk, lane, acc);
      t += N * KSTEP;
    }
  }
}

static inline uint case_w(uint key) {
#define HY4CD_W(ID, FORM, N, WB, MULT, ROT, K0, K1, CF) case ID: return N / 2u;
  switch (key) { HY4CD_CASES(HY4CD_W) default: return 0u; }
}
static inline float case_cf(uint key) {
#define HY4CD_CF(ID, FORM, N, WB, MULT, ROT, K0, K1, CF) case ID: return as_type<float>(CF);
  switch (key) { HY4CD_CASES(HY4CD_CF) default: return 0.0f; }
}

template <uint RG, typename PT>
static inline void gemv_core(const device uint* eb, uint2 it, uint tk0, uint KT, thread PT (&ip)[RG], uint cnt,
                             uint lane, thread float4 (&acc)[RG]) {
  for (uint r = 0u; r < RG; ++r) acc[r] = 0.0f;
#define HY4CD_PAIR(ID, FORM, N, WB, MULT, ROT, K0, K1, CF) case ID: \
    tiles<ID, FORM, N, WB, MULT, ROT, K0, K1, RG, PT>(eb + it.y + (size_t)tk0 * N, ip, cnt, KT, lane, acc); break;
  switch (it.x) { HY4CD_CASES(HY4CD_PAIR) default: break; }
}

// ---------------- e_group: grid (1) x 256. ids [nslots] -> group records grp [nslots][GW] (expert, cnt, slots[RGMAX]):
// the slots of one expert in slot order, cut into groups of up to rg; records past the last group get cnt 0;
// slots of experts with K == 0 (removed) get no group. P.x = nslots (T * 16 <= 256), P.y = rg (1..RGMAX).
// Threadgroup b of a grid of bins takes slots [b * P.x, (b + 1) * P.x) and
// writes its records from b * P.w on (P.w, the records a bin may hold), so a
// pass of any rows runs in bins of at most 256 slots; one bin is unchanged.
kernel void e_group(const device uint* ids [[buffer(0)]], const device ED* ed [[buffer(1)]], device uint* grp [[buffer(2)]],
                    constant uint4& P [[buffer(3)]], uint tid [[thread_position_in_threadgroup]],
                    uint bin [[threadgroup_position_in_grid]]) {
  threadgroup uint sc[256];
  const uint ns = P.x, rg = P.y, offset = bin * ns;
  ids += offset;
  grp += (size_t)bin * P.w * GW;
  const bool valid = tid < ns;
  const uint e = valid ? ids[tid] : 0xFFFFFFFFu;
  const bool ok = valid && e < 512u && ed[e].K > 0u;
  uint rank = 0u, cnt = 0u, first = tid;
  if (ok) {
    for (uint j = 0u; j < ns; ++j) {
      if (ids[j] == e) { if (j < tid) { rank++; first = min(first, j); } cnt++; }
    }
  }
  const uint my = (ok && rank == 0u) ? (cnt + rg - 1u) / rg : 0u;
#if HY4CD_X15
  // One inclusive prefix per SIMD group, then just eight subtotals.
  uint sum=simd_prefix_inclusive_sum(my);
  threadgroup uint end[8];
  uint simd=tid>>5;
  if((tid&31)==31) end[simd]=sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total=0;
  for(uint t=0;t<8;t++){
    uint n=end[t];
    if(t<simd)sum+=n;
    total+=n;
  }
  sc[tid]=sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
#else
  sc[tid] = my;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = 1u; o < 256u; o <<= 1u) {            // inclusive scan
    const uint v = tid >= o ? sc[tid - o] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sc[tid] += v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint total = sc[255];
#endif
  if (ok) {
    const uint base = sc[first] - (cnt + rg - 1u) / rg;   // exclusive prefix of the expert's first slot
    const uint g = base + rank / rg, pos = rank % rg;
    device uint* gr = grp + (size_t)g * GW;
    gr[2u + pos] = offset + tid;
    if (pos == 0u) { gr[0] = e; gr[1] = min(rg, cnt - (rank / rg) * rg); }
  }
  if (valid && tid >= total) grp[(size_t)tid * GW + 1u] = 0u;
}

static inline uint lane_pos(uint r) { return ((r & 7u) >> 1u) * 4u + (r & 1u) + ((r >> 3u) << 1u); }
static inline void store_lane(device half* o, float4 v, uint lane) {
  o[(lane & ~15u) + lane_pos(lane & 15u)] = half(v.x);
  o[((lane + 32u) & ~15u) + lane_pos((lane + 32u) & 15u)] = half(v.y);
  o[((lane + 64u) & ~15u) + lane_pos((lane + 64u) & 15u)] = half(v.z);
  o[((lane + 96u) & ~15u) + lane_pos((lane + 96u) & 15u)] = half(v.w);
}

// ---------------- e_prep: grid (12, nslots) x 32. prep[slot][1536] (half, lane order) = x[row] * in_gu
static inline void prep_slot(const device float* x, const device uint* ids, const device ED* ed, const device ulong* addresses,
                             device half* prep, uint b, uint slot, uint lane) {
  const uint e = ids[slot];
  if (e >= 512u) return;
  const ED d = ed[e];
  if (d.K == 0u) return;
  const uint base = b * 128u;
  const device half* s = scales_of(addresses, d, e) + base;
  const device float* xr = x + (size_t)(slot / TOPK) * HID + base;
  const float4 v = float4(xr[lane] * float(s[lane]), xr[lane + 32u] * float(s[lane + 32u]),
                          xr[lane + 64u] * float(s[lane + 64u]), xr[lane + 96u] * float(s[lane + 96u]));
  store_lane(prep + (size_t)slot * HID + base, v, lane);
}
kernel void e_prep(const device float* x [[buffer(0)]], const device uint* ids [[buffer(1)]], const device ED* ed [[buffer(2)]],
                   const device ulong* addresses [[buffer(3)]], device half* prep [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  prep_slot(x, ids, ed, addresses, prep, tg.x, tg.y, lane);
}

// ---------------- e_gu / e_down: grid (ceil(items / SGS) [KIL: items], nslots, KS) x 32*SGS; threadgroup memory
// index 0: KIL ? SGS * RG * 32 float4 : 16 B. items: gate+up = K/16 (max 96), down = 48.
// y (gu): f32 [slot][2][KSG][1536] (stored-row order); y (down): f32 [slot][KSD][1536] (natural output order)
template <uint RG, uint DOWN, bool DIRECT>
static inline void gemv_body(const device ulong* addresses, const device uint* grp, const device half* in,
                             device float* y, const device ED* ed, const device uint2* items, uint3 tg, uint sg, uint lane,
                             threadgroup float4* red) {
  const uint KS = DOWN ? KSD : KSG;
  const uint g = tg.y, ks = tg.z;
  const device uint* gr = DIRECT ? grp+g : grp+(size_t)g*GW;
  constexpr uint cnt = RG;
  const uint e = gr[0];
  if (DIRECT && (e >= 512u || !ed[e].K)) return;
  const ED d = ed[e];
  const uint np = d.K / 32u;                              // pairs per gate / up
  const uint i = KIL ? tg.x : tg.x * SGS + sg;
  if (i >= (DOWN ? HID/32u : 2u * np)) return;
  uint2 it = items[d.item0 + (DOWN ? 2u * np + i : i)];
  const uint IT = DOWN ? d.K / 16u : HID/16u;
  uint tk0, KT;
  if (KIL) {
    const uint tkA = ks * IT / KS, tkB = (ks + 1u) * IT / KS;
    tk0 = tkA + sg; KT = tkB > tk0 ? (tkB - tk0 + SGS - 1u) / SGS : 0u;
  } else {
    tk0 = ks * IT / KS; KT = (ks + 1u) * IT / KS - tk0;
  }
  const uint pj = DOWN ? 2u : (i >= np ? 1u : 0u), otp = DOWN ? i : (i >= np ? i - np : i);
  thread const device half4* ip[RG];
  for (uint r = 0u; r < RG; ++r) {
    const uint slot = DIRECT ? g : gr[2u + min(r, cnt - 1u)];
    ip[r] = (const device half4*)(in + (size_t)slot * HID) + tk0 * 4u + (lane & 3u);
  }
  it.y -= d.r0;
  const device uint* eb = (const device uint*)addresses[e];
  float4 acc[RG];
  gemv_core<RG>(eb, it, tk0, KT, ip, cnt, lane, acc);
  if (KIL) {
    for (uint r = 0u; r < RG; ++r) red[(sg * RG + r) * 32u + lane] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    for (uint r = 0u; r < RG; ++r) { float4 a = 0.0f; for (uint q = 0u; q < SGS; ++q) a += red[(q * RG + r) * 32u + lane]; acc[r] = a; }
  }
  const float cf = case_cf(it.x);
  for (uint r = 0u; r < RG; ++r) {
    if (r >= cnt) break;
    float4 a = acc[r];
    for (uint o = 1u; o <= 2u; o <<= 1u) {
      a.x += simd_shuffle_xor(a.x, o); a.y += simd_shuffle_xor(a.y, o);
      a.z += simd_shuffle_xor(a.z, o); a.w += simd_shuffle_xor(a.w, o);
    }
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u, slot = DIRECT ? g : gr[2u + r];
      device float* yo = (DOWN ? y + ((size_t)slot * KSD + ks) * HID : y + (((size_t)slot * 2u + pj) * KSG + ks) * HID) + otp * 32u;
      yo[c] = a.x * cf; yo[c + 8u] = a.y * cf; yo[16u + c] = a.z * cf; yo[24u + c] = a.w * cf;
    }
  }
}

// X10. A single pick row already has unique expert IDs. For short
// batches, branch once per uniform group and decode only its live rows.
template <uint D, bool DIRECT>
kernel void e_short(const device ulong* addresses [[buffer(0)]],
                    const device uint* gr [[buffer(1)]], const device half* x [[buffer(2)]],
                    device float* y [[buffer(3)]], const device ED* ed [[buffer(4)]],
                    const device uint2* it [[buffer(5)]], threadgroup float4* red [[threadgroup(0)]],
                    uint3 t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = DIRECT ? 1u : gr[t.y*GW+1];
  if (!n) return;
  if (n==1) gemv_body<1,D,DIRECT>(addresses,gr,x,y,ed,it,t,sg,lane,red);
  else if (n==2) gemv_body<2,D,false>(addresses,gr,x,y,ed,it,t,sg,lane,red);
  else if (n==3) gemv_body<3,D,false>(addresses,gr,x,y,ed,it,t,sg,lane,red);
  else gemv_body<4,D,false>(addresses,gr,x,y,ed,it,t,sg,lane,red);
}
#define X10_E(D,S,NAME) template [[host_name(NAME)]] kernel void e_short<D,S>(const device ulong*, const device uint*, const device half*, device float*, const device ED*, const device uint2*, threadgroup float4*, uint3, uint, uint);
X10_E(0,true,"e_gu_one") X10_E(1,true,"e_down_one")
X10_E(0,false,"e_gu_short") X10_E(1,false,"e_down_short")

// ---------------- e_mid: grid (12, nslots) x 32. g = sum_KSG * row_gate, u = sum_KSG * row_up (stored rows < K),
// g = min(g, 10), u = clamp(u, -10, 10), h = silu(g) * u * in_down, H128 per 128 stored rows -> mid[slot] (half, lane order)
static inline void mid_slot(const device float* y, const device uint* ids, const device ED* ed, const device ulong* addresses,
                            device half* mid, uint block, uint slot, uint lane) {
  const uint e = ids[slot];
  if (e >= 512u) return;
  const ED d = ed[e];
  const uint K = d.K;
  const uint base = block * 128u;
  if (base >= K) return;
  const device half* s = scales_of(addresses, d, e);
  const device half* sa = s + HID + base;            // row_gate
  const device half* sb = s + HID + K + base;        // row_up
  const device half* sd = s + HID + 2u * K + base;   // in_down
  float4 g = 0.0f, u = 0.0f;
  for (uint sp = 0u; sp < KSG; sp++) {
    const size_t gb = (((size_t)slot * 2u) * KSG + sp) * HID + base, ub = (((size_t)slot * 2u + 1u) * KSG + sp) * HID + base;
    g += float4(y[gb + lane], y[gb + lane + 32u], y[gb + lane + 64u], y[gb + lane + 96u]);
    u += float4(y[ub + lane], y[ub + lane + 32u], y[ub + lane + 64u], y[ub + lane + 96u]);
  }
  g *= float4(sa[lane], sa[lane + 32u], sa[lane + 64u], sa[lane + 96u]);
  u *= float4(sb[lane], sb[lane + 32u], sb[lane + 64u], sb[lane + 96u]);
  g = min(g, 10.0f); u = clamp(u, -10.0f, 10.0f);
  float4 h;
  for (uint k = 0u; k < 4u; ++k) { const float gg = g[k]; const float yv = 1.0f / (1.0f + exp(abs(gg))); h[k] = gg * ((gg < 0.0f) ? yv : 1.0f - yv) * u[k]; }
  h *= float4(sd[lane], sd[lane + 32u], sd[lane + 64u], sd[lane + 96u]);
  h = h128(h, lane) * HSC;
  store_lane(mid + (size_t)slot * HID + base, h, lane);
}
kernel void e_mid(const device float* y [[buffer(0)]], const device uint* ids [[buffer(1)]], const device ED* ed [[buffer(2)]],
                  const device ulong* addresses [[buffer(3)]], device half* mid [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  mid_slot(y, ids, ed, addresses, mid, tg.x, tg.y, lane);
}

// ---------------- e_reduce: grid (12, T) x 512 (simdgroup k = pick k of the row). out[row][o] = sum_k w[row][k] *
// (sum_KSD yd) * row_down[o] * down_gain; picks with K == 0 or w == 0 contribute 0.
kernel void e_reduce(const device float* yd [[buffer(0)]], const device uint* ids [[buffer(1)]], const device ED* ed [[buffer(2)]],
                     const device ulong* addresses [[buffer(3)]], const device float* tw [[buffer(4)]],
                     device float* out [[buffer(5)]], constant uint* gp [[buffer(6)]], const device float* prev [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float vals[TOPK * 128u];
  const uint block = tg.x, base = block * 128u, row = tg.y;
  const uint slot = row * TOPK + sg;
  const uint e = ids[slot];
  float4 v = 0.0f;
  if (e < 512u && ed[e].K > 0u && tw[slot] != 0.0f) {
    const ED d = ed[e];
    for (uint sp = 0u; sp < KSD; sp++) {
      const size_t xb = ((size_t)slot * KSD + sp) * HID + base;
      v += float4(yd[xb + lane], yd[xb + lane + 32u], yd[xb + lane + 64u], yd[xb + lane + 96u]);
    }
    const device half* rd = scales_of(addresses, d, e) + HID + 3u * d.K + base;   // row_down
    v *= float4(rd[lane], rd[lane + 32u], rd[lane + 64u], rd[lane + 96u]);
  } else if (gp[4] && e >= 512u) {
    const device float *p = prev + (size_t)(gp[4]-1u+slot) * HID + base + lane;
    v = float4(p[0], p[32], p[64], p[96]);
  }
  if (gp[2]) {
    device float *dst = out + (size_t)slot * HID + base + lane;
    dst[0] = v.x; dst[32] = v.y; dst[64] = v.z; dst[96] = v.w;
    return;
  }
  vals[sg * 128u + lane] = v.x; vals[sg * 128u + lane + 32u] = v.y;
  vals[sg * 128u + lane + 64u] = v.z; vals[sg * 128u + lane + 96u] = v.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4u) {
    const uint c = sg * 32u + lane;
    float a = 0.0f;
    for (uint k = 0u; k < TOPK; k++) { const float w = tw[row * TOPK + k]; if (w != 0.0f) a += vals[k * 128u + c] * w; }
    out[(size_t)row * HID + base + c] = a;
  }
}

// =====================================================================================================================
// X8. A single workgroup bins all routes of the forward (up to 8192
// slots) by expert. Prefix sums count groups, not slots. Only the slot
// order within a group can vary. Reduction still reads original top-k order.
kernel void e_wide(const device uint* ids [[buffer(0)]], const device ED* ed [[buffer(1)]],
                   device uint* grp [[buffer(2)]], constant uint4& P [[buffer(3)]],
                   uint tid [[thread_position_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
  threadgroup uint scan[512];
#if HY4CD_X15
  const uint ns = min(P.x, 4096u);
#else
  const uint ns = P.x;
#endif
  const uint rg = P.y, offset = tg * ns;
  ids+=offset;
  grp+=tg*GW*P.w;
#if HY4CD_X15
  // The scalar tail must see the last visits in input order. Each row
  // selects distinct experts, so one bit per row records all visits in
  // this bin (up to 256 rows). A block spans 32 rows of 16 picks each.
  threadgroup atomic_uint seen[8*512];
  const uint blocks=(ns+511u)/512u;
  for (uint b=0; b<blocks; ++b)
    atomic_store_explicit(seen+512*b+tid,0u,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=tid; i<ns; i+=512u) {
    const uint e=ids[i];
    if (e<512u && ed[e].K)
      atomic_fetch_or_explicit(seen+(i&~511u)+e,1u<<((i/16u)&31u),memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint cnt=0;
  for (uint b=0; b<blocks; ++b)
    cnt+=popcount(atomic_load_explicit(seen+512*b+tid,memory_order_relaxed));
#else
  threadgroup atomic_uint hist[512];
  atomic_store_explicit(hist+tid,0u,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i=tid; i<ns; i+=512) {
    const uint e = ids[i];
    if (e<512u && ed[e].K) atomic_fetch_add_explicit(hist+e,1u,memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint cnt = atomic_load_explicit(hist+tid,memory_order_relaxed);
#endif
  const uint groups = (cnt+rg-1)/rg;
  // Prefix within each SIMD group, then add the preceding group totals.
  const uint sum=simd_prefix_inclusive_sum(groups);
  threadgroup uint sgCount[16];
  if ((tid&31u)==31u) sgCount[tid>>5]=sum;
#if !HY4CD_X15
  atomic_store_explicit(hist+tid,0u,memory_order_relaxed);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint prefix=sum;
  for (uint i=0; i<16; ++i) if (i<(tid>>5)) prefix+=sgCount[i];
  scan[tid]=prefix;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint ng = P.w;
  for (uint i=tid+scan[511]; i<ng; i+=512) grp[GW*i+1]=0;
  for (uint i=0; i<groups; i++) {
    device uint *p = grp + GW*(scan[tid]-groups+i);
    p[0] = tid;
    p[1] = min(rg,cnt-i*rg);
#if HY4CD_X32
    // Two descriptors share each full set of four 8-row fragments. They own
    // even and odd output items. Keep slot IDs and all partial groups intact.
    if (rg==8u && ns==HY4CD_X32 && (i/4u+1u)*32u<=cnt)
      p[1]=i%4u<2u ? 32u+i%4u : 0u;
#endif
  }
  for (uint i=tid; i<ns; i+=512) {
    const uint e = ids[i];
    if (e>=512u || !ed[e].K) continue;
#if HY4CD_X15
    // Earlier blocks precede all bits below this slot's row in its block.
    uint rank=0;
    for (uint j=0; j<(i&~511u); j+=512u)
      rank+=popcount(atomic_load_explicit(seen+j+e,memory_order_relaxed));
    const uint mask=(1u<<((i/16u)&31u))-1u;
    rank+=popcount(atomic_load_explicit(seen+(i&~511u)+e,memory_order_relaxed)&mask);
#else
    const uint rank = atomic_fetch_add_explicit(hist+e,1u,memory_order_relaxed);
#endif
    const uint base = e ? scan[e-1] : 0;
    grp[GW*(base+rank/rg)+2+rank%rg] = offset+i;
  }
}

// Matrix alternative for a group of up to 8 slots. Same panel selection,
// extraction and class scale as gemv_body. One SIMD group owns one pair
// item. Shrinking the last group duplicates only the uncommitted columns.
#include <metal_simdgroup_matrix>
typedef simdgroup_matrix<float,8,8> X8Acc;
typedef simdgroup_matrix<half,8,8> X8Mat;
template<uint FORM,uint N,uint WB,uint MULT,uint ROT,uint K0,uint K1>
static inline void x8_panels(const device uint *t, uint kt0, uint count, uint g,
                             const device half *p0, const device half *p1, thread X8Acc *acc) {
  constexpr uint W=N/2u, WM=(1u<<WB)-1;
  constexpr uint SP0=dk<N,2u>(0)-dk<N,2u>(1), SP1=dk<N,2u>(2)-dk<N,2u>(3);
  constexpr uint NEED=dk<N,4u>(0)+WB+(FORM ? SP0 : 0u);
  const uint end=(g+1u)*W, last=(end-1u)>>5u, s=(0u-end)&31u;
  const uint prev=last ? last-1 : W-1, prev2=prev ? prev-1 : W-1;
  t += kt0*2u*W;
#if HY4CD_X16 == 1
  #pragma clang loop unroll_count(8)
#else
  #pragma clang loop unroll_count(4)
#endif
  for (uint kt=0; kt<count; kt++, t+=2u*W) {
    X8Mat x[2];
    for (uint j=0; j<2; j++) {
      x[j].thread_elements()[0] = p0[16*kt+2*j];
      x[j].thread_elements()[1] = p1[16*kt+2*j];
    }
    for (uint h=0; h<2u; h++) {
      const device uint *tw=t+h*W;
      ulong v;
#if HY4CD_X15 || HY4CD_X16
      // A pair of 32-bit words covers NEED if shift <= 64-NEED.
      // Keep the general extractor for other N and window combinations.
      constexpr uint low = W & (0u-W);
      if ((N==64u || N==48u || N==40u || N==32u) && NEED<=32u+low)
        v=(ulong(tw[last])|(ulong(tw[prev])<<32u))>>s;
      else
#endif
      {
        v = funnel(tw[last],tw[prev],s);
        if (NEED>32u) v |= ulong(funnel(tw[prev],tw[prev2],s))<<32u;
      }
      for (uint k=0; k<2; k++) {
        const uint c=uint(v>>dk<N,4u>(k));
        const half4 w=half4(FORM==0u ? dec<FORM,MULT,ROT,K0,K1>(c&WM,0u)
                                    : dec<FORM,MULT,ROT,K0,K1>((c>>(k ? SP1:SP0))&WM,c&WM));
        const uint a=2*h+k;
        for (uint j=0; j<2; j++) {
          X8Mat m;
          m.thread_elements()[0]=w[2*j];
          m.thread_elements()[1]=w[2*j+1];
          simdgroup_multiply_accumulate(acc[a],m,x[j],acc[a]);
        }
      }
    }
  }
}

#if HY4CD_X32
// One SIMD group per 16-column panel. Decode once for four 8-row
// fragments. Each accumulator has the same K order as x8_panels.
template<uint FORM,uint N,uint WB,uint MULT,uint ROT,uint K0,uint K1>
static inline void x32_panel(const device uint *t, uint kt0, uint count, uint g,
                            const device half *p0, const device half *p1,
                            const device half *p2, const device half *p3,
                            const device half *p4, const device half *p5,
                            const device half *p6, const device half *p7, thread X8Acc *acc) {
  constexpr uint W=N/2u, WM=(1u<<WB)-1;
  constexpr uint SP0=dk<N,2u>(0)-dk<N,2u>(1), SP1=dk<N,2u>(2)-dk<N,2u>(3);
  constexpr uint NEED=dk<N,4u>(0)+WB+(FORM ? SP0 : 0u), low=W & (0u-W);
  const uint end=(g+1u)*W, last=(end-1u)>>5u, s=(0u-end)&31u;
  const uint prev=last ? last-1 : W-1, prev2=prev ? prev-1 : W-1;
  t+=kt0*2u*W;
  #pragma clang loop unroll_count(8)
  for (uint kt=0; kt<count; kt++, t+=2u*W) {
    X8Mat x0[2], x1[2], x2[2], x3[2];
    for (uint j=0; j<2; j++) {
      const uint ix=16*kt+2*j;
      x0[j].thread_elements()[0]=p0[ix];
      x0[j].thread_elements()[1]=p1[ix];
      x1[j].thread_elements()[0]=p2[ix];
      x1[j].thread_elements()[1]=p3[ix];
      x2[j].thread_elements()[0]=p4[ix];
      x2[j].thread_elements()[1]=p5[ix];
      x3[j].thread_elements()[0]=p6[ix];
      x3[j].thread_elements()[1]=p7[ix];
    }
    ulong v;
    if ((N==64u || N==48u || N==40u || N==32u) && NEED<=32u+low)
      v=(ulong(t[last])|(ulong(t[prev])<<32u))>>s;
    else {
      v=funnel(t[last],t[prev],s);
      if (NEED>32u) v|=ulong(funnel(t[prev],t[prev2],s))<<32u;
    }
    for (uint k=0; k<2; k++) {
      const uint c=uint(v>>dk<N,4u>(k));
      const half4 w=half4(FORM==0u ? dec<FORM,MULT,ROT,K0,K1>(c&WM,0u)
                                   : dec<FORM,MULT,ROT,K0,K1>((c>>(k ? SP1:SP0))&WM,c&WM));
      for (uint j=0; j<2; j++) {
        X8Mat m;
        m.thread_elements()[0]=w[2*j];
        m.thread_elements()[1]=w[2*j+1];
        simdgroup_multiply_accumulate(acc[k],m,x0[j],acc[k]);
        simdgroup_multiply_accumulate(acc[k+2],m,x1[j],acc[k+2]);
        simdgroup_multiply_accumulate(acc[k+4],m,x2[j],acc[k+4]);
        simdgroup_multiply_accumulate(acc[k+6],m,x3[j],acc[k+6]);
      }
    }
  }
}
#endif

template<bool DOWN>
kernel void e_xmma(const device ulong* addresses [[buffer(0)]],
                   const device uint *grp [[buffer(1)]], const device half *in [[buffer(2)]],
                   device float *y [[buffer(3)]], const device ED *ed [[buffer(4)]],
                   const device uint2 *items [[buffer(5)]], threadgroup float4 *unused [[threadgroup(0)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const device uint *gr=grp+tg.y*GW;
  const uint cnt=gr[1];
  if (!cnt) return;
#if HY4CD_X32
  const uint side=uint(cnt==33u);
  gr-=side*GW;
#endif
#if HY4CD_X15
  // Keep all eight-column blocks intact. The last block of this expert
  // can share one decode on a scalar path without issuing padded columns.
  // cnt is uniform across this threadgroup, and the original split,
  // slot destinations and activation layout apply to both paths.
  if(cnt==1u) { gemv_body<1,DOWN,false>(addresses,grp,in,y,ed,items,tg,sg,lane,unused); return; }
  if(cnt==2u) { gemv_body<2,DOWN,false>(addresses,grp,in,y,ed,items,tg,sg,lane,unused); return; }
  if(cnt==3u) { gemv_body<3,DOWN,false>(addresses,grp,in,y,ed,items,tg,sg,lane,unused); return; }
#if HY4CD_X15 >= 4
  if(cnt==4u) { gemv_body<4,DOWN,false>(addresses,grp,in,y,ed,items,tg,sg,lane,unused); return; }
#endif
#endif
  const ED d=ed[gr[0]];
  const uint np=d.K/32u;
#if HY4CD_X32
  const uint i=cnt>=32u ? tg.x*2u+side : tg.x*SGS+sg;
#else
  const uint i=tg.x*SGS+sg;
#endif
  if (i>=(DOWN ? HID/32u:2u*np)) return;
  const uint2 it=items[d.item0+(DOWN ? 2u*np+i:i)];
  const uint ks=tg.z, splits=DOWN ? KSD:KSG, IT=DOWN ? d.K/16u:HID/16u;
  const uint tk0=ks*IT/splits, count=(ks+1u)*IT/splits-tk0;
  const uint key=it.x;
  const uint fm=((lane>>2u)&4u)+((lane>>1u)&3u), fn=((lane>>2u)&2u)*2u+(lane&1u)*2u;
  const uint g=4u*fm+fn/2u;
  const device half *x=in+tk0*16u+lane_pos(fm);
  const device half *p0=x+gr[2+min(fn,cnt-1)]*HID, *p1=x+gr[2+min(fn+1,cnt-1)]*HID;
  const device uint *eb=(const device uint*)addresses[gr[0]]+(it.y-d.r0);
#if HY4CD_X32
  if (cnt>=32u) {
    const device half *p2=x+gr[GW+2+fn]*HID, *p3=x+gr[GW+3+fn]*HID;
    const device half *p4=x+gr[2*GW+2+fn]*HID, *p5=x+gr[2*GW+3+fn]*HID;
    const device half *p6=x+gr[3*GW+2+fn]*HID, *p7=x+gr[3*GW+3+fn]*HID;
    X8Acc acc[8];
    for (uint j=0; j<8; j++) acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    const device uint *panel=eb+sg*case_w(key);
#define X32_CASE(ID,F,N,W,M,R,K0,K1,CF) case ID: x32_panel<F,N,W,M,R,K0,K1>(panel,tk0,count,g,p0,p1,p2,p3,p4,p5,p6,p7,acc); break;
    switch (key) { HY4CD_CASES(X32_CASE) default: return; }
#undef X32_CASE
    const uint pj=DOWN ? 0u:uint(i>=np), col=(i-pj*np)*32u+16u*sg+fm;
    for (uint part=0; part<4; part++) for (uint j=0; j<2; j++) {
      const uint slot=gr[2+fn+j+GW*part];
      device float *out=y+((DOWN ? slot:2u*slot+pj)*splits+ks)*HID+col;
      for (uint a=0; a<2; a++) out[8u*a]=acc[a+2*part].thread_elements()[j]*case_cf(key);
    }
    return;
  }
#endif
  X8Acc acc[4];
  for (uint j=0;j<4;j++) acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
#define X8_BOTH(ID,F,N,W,M,R,K0,K1,CF) case ID: x8_panels<F,N,W,M,R,K0,K1>(eb,tk0,count,g,p0,p1,acc); break;
  switch (key) { HY4CD_CASES(X8_BOTH) default: return; }
  const uint pj=DOWN ? 0u:uint(i>=np), col=(i-pj*np)*32u+fm;
  for (uint j=0;j<2;j++) {
    if (fn+j>=cnt) break;
    const uint slot=gr[2+fn+j];
    device float *out=y+((DOWN ? slot:2u*slot+pj)*splits+ks)*HID+col;
    for (uint a=0;a<4;a++) out[8u*a]=acc[a].thread_elements()[j]*case_cf(key);
  }
}
#define X8_EXPERT(D,NAME) template [[host_name(NAME)]] kernel void e_xmma<D>(const device ulong*, const device uint*, const device half*, device float*, const device ED*, const device uint2*, threadgroup float4*, uint3, uint, uint);
X8_EXPERT(false,"e_gu_m8")
X8_EXPERT(true,"e_down_m8")

// =====================================================================================================================
// One pass of a prompt over all its rows (Products::planPass): the host sorts every pick of the pass by expert and cuts
// each expert's picks into tiles of 32, 16 or 8 rows, which decode the weights once, or a tail of a few rows.
// A tile record is (expert, first slot, rows, height), height 0 a tail: its rows lie in successive slots of the batch, whose picks
// (row * TOPK + k) `picks` lists. Every step takes all tiles of a batch in one dispatch, in an order that spreads the heights evenly:
// tails wait for their weights, tall tiles for the arithmetic, so that a core with both does the one's work while the other waits.
// The inputs of a tile's products are laid out for the threads that read them: from 16 rows on two rows in an operand (hy4/pack.h), with
// their factors back in a slot past the tile's, below as in hy4/seven.h; a tail's as one row after another. A tile of
// 16 or 8 rows takes up to SINGLES more, one by one beside its matrix products, for which a thread holds the weights already: their inputs
// are [K / 16][4 threads][SINGLES] of half4 past all others.
// A batch takes four steps: the inputs (e_in), gate and up through to the activation (e_act), its transform (e_had), and the down product
// (e_out), which leaves the output of every pick in its own place, so that no order of tiles or batches changes a row's sum (e_rows): the
// pick that shares a row's operands is always the same one. The first and the third only move data: they run beside the products of
// another batch.

// The slots of a tile's inputs: those of its rows and their factors back.
template<uint R> static constexpr uint tile_slots() { return R > 8u ? R + 1u : R; }
// Writes the inputs of 8 rows of a tile (SIMD group sg), v[j][h]: input lane + 32 j of the 128 from `base` on, rows 4 h to 4 h + 3.
template<uint R>
static inline void put_tile(device half* in, uint4 tile, uint base, uint sg, thread const float4 (&v)[4][2], uint lane) {
  device half* to = in + (size_t)tile.y * HID;
  if constexpr (R > 8u) put_pairs<R>((device float4*)to, (device half4*)(to + R * HID), base, sg, 120.0f, v, lane);
  else {
    half4 z[4][2];
    EACH(j, 4u) EACH(h, 2u) z[j][h] = half4(v[j][h]);
    put_rows((device uint2*)to + base / 16u * 32u, 32u, false, z, lane);
  }
}
// The rows whose products run in FP16 (HALF_STEPS), those past R and the tails', have inputs of this size: weights of up to 127 / 2^18 would else give
// products below FP16's normal range (the inputs reach about 0.1). The class factor takes it back.
constant constexpr float SINGLE = 4096.0f;
constant constexpr uint SINGLES = 2u;
// The inputs of a tile's rows past R, of a SIMD group that holds 128 inputs from `base` on of each: v[r] has inputs lane + 32 j of row R + r.
static inline void put_single(device half* to, uint base, thread const half4 (&v)[SINGLES], uint lane) {
  const uint n = lane & 15u;
  EACH(j, 4u) {
    device half* o = to + (base + 32u * j + (lane & 16u)) * SINGLES + (n & 6u) * 2u * SINGLES + ((n >> 2u) & 2u) + (n & 1u);
    EACH(r, SINGLES) o[4u * r] = v[r][j];
  }
}
static inline uint single_rows(uint4 tile, uint R) { return tile.z > R ? tile.z - R : 0u; }
// A SIMD group takes 8 rows, the one after them those past R: the rows' latents times the expert's input scale.
template<uint R>
static inline void tile_in(uint4 tile, const device float* x, const device half* s, device half* in, const device uint* picks, uint base,
                           uint sg, uint lane) {
  const float4 scale = float4(s[0], s[32], s[64], s[96]), single = scale * SINGLE;
  if (sg > R / 8u) return;
  if (R < 32u && sg == R / 8u) {
    const uint more = single_rows(tile, R);
    if (!more) return;
    half4 one[SINGLES];
    EACH(r, SINGLES) {
      const device float* xr = x + (size_t)(picks[tile.y + R + min(r, more - 1u)] / TOPK) * HID + base + lane;
      one[r] = half4(float4(xr[0], xr[32], xr[64], xr[96]) * single);
    }
    put_single(in + (size_t)(tile.y + tile_slots<R>()) * HID, base, one, lane);
    return;
  }
  float4 v[4][2];
  EACH(r, 8u) {
    const uint row = min(8u * sg + r, tile.z - 1u);   // rows past the last repeat it
    const device float* xr = x + (size_t)(picks[tile.y + row] / TOPK) * HID + base + lane;
    const float4 a = float4(xr[0], xr[32], xr[64], xr[96]) * scale;
    EACH(j, 4u) v[j][r / 4u][r % 4u] = a[j];
  }
  put_tile<R>(in, tile, base, sg, v, lane);
}
// grid (12, tiles) x 128.
kernel void e_in(const device ulong* addresses [[buffer(0)]], const device uint4* tiles [[buffer(1)]], const device float* x [[buffer(2)]],
                 device half* in [[buffer(3)]], const device ED* ed [[buffer(4)]], const device uint* picks [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
  const uint4 tile = tiles[tg.y];
  const uint base = tg.x * 128u;
  const device half* s = scales_of(addresses, ed[tile.x], tile.x) + base + lane;
  switch (tile.w) {
    case 32u: tile_in<32>(tile, x, s, in, picks, base, sg, lane); break;
    case 16u: tile_in<16>(tile, x, s, in, picks, base, sg, lane); break;
    case 8u: tile_in<8>(tile, x, s, in, picks, base, sg, lane); break;
    default: {   // a tail: a SIMD group for a row
      if (sg >= tile.z) break;
      const device float* xr = x + (size_t)(picks[tile.y + sg] / TOPK) * HID + base + lane;
      store_lane(in + (size_t)(tile.y + sg) * HID + base, float4(xr[0], xr[32], xr[64], xr[96]) * float4(s[0], s[32], s[64], s[96]) * SINGLE, lane);
    }
  }
}

// The weights of a panel of 16 outputs and 16 inputs that a thread holds: the 4 inputs from 4 (g % 4) on of outputs g / 4 + 8 i.
template<uint FORM, uint N, uint WB, uint MULT, uint ROT, uint K0, uint K1>
static inline void panel_weights(const device uint* t, uint g, thread half4 (&w)[2]) {
  constexpr uint W = N / 2u, WM = (1u << WB) - 1u;
  constexpr uint SP0 = dk<N, 2u>(0) - dk<N, 2u>(1), SP1 = dk<N, 2u>(2) - dk<N, 2u>(3);
  constexpr uint NEED = dk<N, 4u>(0) + WB + (FORM ? SP0 : 0u), low = W & (0u - W);
  const uint end = (g + 1u) * W, last = (end - 1u) >> 5u, s = (0u - end) & 31u;
  const uint prev = last ? last - 1u : W - 1u, prev2 = prev ? prev - 1u : W - 1u;
  ulong v;
  if ((N == 64u || N == 48u || N == 40u || N == 32u) && NEED <= 32u + low) v = (ulong(t[last]) | (ulong(t[prev]) << 32u)) >> s;
  else {
    v = funnel(t[last], t[prev], s);
    if (NEED > 32u) v |= ulong(funnel(t[prev], t[prev2], s)) << 32u;
  }
  EACH(i, 2u) {
    const uint c = uint(v >> dk<N, 4u>(i));
    w[i] = FORM == 0u ? dec_half<FORM, MULT, ROT, K0, K1>(c & WM, 0u)
                      : dec_half<FORM, MULT, ROT, K0, K1>((c >> (i ? SP1 : SP0)) & WM, c & WM);
  }
}
// Steps of 16 inputs for which FP16 sums of single rows run before they go into the FP32 ones: FP16 multiply-adds run beside matrix
// products, FP32 ones do not.
constant constexpr uint HALF_STEPS = 4u;
// The rows of a tile that a thread computes: ROWS of each of BLOCKS blocks, from row first(block, y) on.
template<uint R> struct TileRows {
  enum : uint { BLOCKS = R > 8u ? R / 16u : 1u, ROWS = R > 8u ? 4u : 2u };
  static inline uint first(uint q, uint y) { return R > 8u ? 16u * q + 2u * y : y; }
  typedef vec<float, ROWS> Values;
};
// Weights in units of 2^-18 (QUAD) or 2^-17 (PAIR: sums of two halves) are whole and at most 120, as hy4/pack.h needs them.
template<uint FORM, uint K0, uint K1> constexpr bool fits_pairs() {
  constexpr uint below = FORM ? 0x007f007fu : 0x003f003fu;
  return !((K0 | K1) & below) && (K0 & 0x7fffu) <= 0x0f80u && (K0 >> 16u & 0x7fffu) <= 0x0f80u && (K1 & 0x7fffu) <= 0x0f80u &&
         (K1 >> 16u & 0x7fffu) <= 0x0f80u;
}
// An item's (a pair of panels) sums for a tile of R rows and, with MORE, those past it, each thread's part of theirs: outputs x + 8 a.
template<uint R, bool MORE> struct TileSums { half4 pairs[TileRows<R>::BLOCKS][4]; RowSums<8> rows; float4 one[SINGLES]; half4 part[SINGLES]; };
// Where a thread reads a tile's inputs: b those of the rows of its matrix products, back their factors, one those of the rows past them.
struct TileInputs { const device float4* b; const device half4 *back, *one; };
template<uint R, bool MORE, uint FORM, uint N, uint WB, uint MULT, uint ROT, uint K0, uint K1>
static inline void tile_case(const device uint* t, uint count, uint g, TileInputs in, thread TileSums<R, MORE>& sum) {
  static_assert(fits_pairs<FORM, K0, K1>(), "weights that hy4/pack.h cannot take");
  constexpr uint STEPS = R == 8u || MORE ? HALF_STEPS : 2u;
  for (uint k = 0u; k < count; k += STEPS) {
    Float8 pairs[TileRows<R>::BLOCKS][4];
    if (MORE) EACH(r, SINGLES) sum.part[r] = 0.0h;
    EACH(j, STEPS) {
      half4 w[2][2];
      EACH(e, 2u) panel_weights<FORM, N, WB, MULT, ROT, K0, K1>(t + e * (N / 2u), g, w[e]);
      if constexpr (R > 8u) {
        add_pairs<R / 16u>(pairs, w, in.b, j % 2u == 0u);
        in.b += 2u * R;
        if (j % 2u) { part_pairs<R / 16u>(sum.pairs, pairs, in.back, whole_at(FORM ? 17u : 18u)); in.back += R / 4u; }
      } else {
        half2 a[2][4];
        EACH(e, 2u) EACH(i, 2u) { a[e][2u * i] = w[e][i].xy; a[e][2u * i + 1u] = w[e][i].zw; }
        add_rows<8>(sum.rows, a, (const device uint2*)in.b);
        in.b += 16u;
      }
      if (MORE) EACH(r, SINGLES) {
        const half4 v = in.one[r];
        EACH(i, 4u) sum.part[r] = fma(half4(w[0][0][i], w[0][1][i], w[1][0][i], w[1][1][i]), half4(v[i]), sum.part[r]);
      }
      t += N; in.one += 4u * SINGLES;
    }
    if (MORE) EACH(r, SINGLES) sum.one[r] += float4(sum.part[r]);
  }
}
// The product of an item with the inputs of a tile, before the class factor: v[a][q] output x + 8 a of the rows of block q (TileRows). Of
// the rows past R, a thread gets the outputs at.x + 8 a of row at.y / 2 in `one`.
template<uint R, bool MORE>
static inline void tile_product(const device uint* expert, uint2 it, uint count, const device half* in, uint lane,
                                thread typename TileRows<R>::Values (&v)[4][TileRows<R>::BLOCKS], thread float4& one) {
  const uint2 at = matrix_place(lane);
  const uint g = 4u * at.x + at.y / 2u;
  TileSums<R, MORE> sum;
  if constexpr (R > 8u) { EACH(q, R / 16u) EACH(a, 4u) sum.pairs[q][a] = 0.0h; } else clear<8>(sum.rows);
  EACH(r, SINGLES) sum.one[r] = 0.0f;
  const TileInputs from = {R > 8u ? (const device float4*)in + lane : (const device float4*)((const device uint2*)in + lane),
                           (const device half4*)(in + R * HID) + at.y / 2u, (const device half4*)(in + tile_slots<R>() * HID) + SINGLES * at.y / 2u};
#define TILE_CASE(ID, F, N, WB, M, ROT, K0, K1, CF) case ID: tile_case<R, MORE, F, N, WB, M, ROT, K0, K1>(expert + it.y, count, g, from, sum); break;
  switch (it.x) { HY4CD_CASES(TILE_CASE) default: break; }
#undef TILE_CASE
  if constexpr (R > 8u) { EACH(a, 4u) EACH(q, R / 16u) v[a][q] = float4(sum.pairs[q][a]) * (1.0f / PAIR_UNIT); } else rows_of<8>(sum.rows, v);
  one = 0.0f;
  if (MORE) EACH(r, SINGLES) {
    float4 a = sum.one[r];
    a += simd_shuffle_xor(a, ushort(1)); a += simd_shuffle_xor(a, ushort(8));
    if (r == at.y / 2u) one = a * (1.0f / SINGLE);
  }
}
template<typename V> static inline V silu_capped(V g) {
  g = min(g, 10.0f);
  const V y = 1.0f / (1.0f + exp(abs(g)));
  return g * select(1.0f - y, y, g < 0.0f);
}
template<uint R, bool MORE>
static inline void tile_act(const device uint* expert, const device half* s, uint K, uint2 gate, uint2 up, const device half* x, device half* act,
                            uint from, uint more, uint lane) {
  typedef TileRows<R> Rows;
  const uint2 at = matrix_place(lane);
  typename Rows::Values v[4][Rows::BLOCKS];
  vec<half, Rows::ROWS> g[4][Rows::BLOCKS];
  float4 one, f, to;
  tile_product<R, MORE>(expert, gate, HID / 16u, x, lane, v, one);
  EACH(a, 4u) { f[a] = case_cf(gate.x) * float(s[8u * a]); EACH(q, Rows::BLOCKS) g[a][q] = vec<half, Rows::ROWS>(silu_capped(v[a][q] * f[a])); }
  const half4 one_gate = half4(silu_capped(one * f));
  tile_product<R, MORE>(expert, up, HID / 16u, x, lane, v, one);
  EACH(a, 4u) {
    f[a] = case_cf(up.x) * float(s[K + 8u * a]); to[a] = s[2u * K + 8u * a];
    EACH(q, Rows::BLOCKS) *(device vec<half, Rows::ROWS>*)(act + (size_t)(from + at.x + 8u * a) * R + Rows::first(q, at.y)) =
        vec<half, Rows::ROWS>(typename Rows::Values(g[a][q]) * clamp(v[a][q] * f[a], -10.0f, 10.0f) * to[a]);
  }
  if (!MORE || at.y / 2u >= more) return;
  const half4 o = half4(float4(one_gate) * clamp(one * f, -10.0f, 10.0f) * to);
  EACH(a, 4u) act[size_t(R + at.y / 2u) * HID + from + at.x + 8u * a] = o[a];
}
// Item i of an expert's hidden outputs: silu(gate) * up, with the gate at most 10 and up in [-10, 10], times the down product's input
// scale. act: [output][R], then the rows past R one after another.
template<uint R>
static inline void act_of(const device ulong* addresses, uint4 tile, const device half* in, device half* act, ED d, const device uint2* items,
                          uint i, uint lane) {
  const uint K = d.K;
  const device uint* expert = (const device uint*)addresses[tile.x] - d.r0;
  const device half* x = in + (size_t)tile.y * HID;
  const device half* s = scales_of(addresses, d, tile.x) + HID + 32u * i + matrix_place(lane).x;   // row_gate, row_up, in_down
  const uint2 gate = items[d.item0 + i], up = items[d.item0 + i + K / 32u];
  // Its outputs 32 i on: the matrix rows' as [output][R], the others' a row of HID each.
  device half* o = act + (size_t)tile.y * HID;
  const uint more = R < 32u ? single_rows(tile, R) : 0u;
  if constexpr (R < 32u) { if (more) { tile_act<R, true>(expert, s, K, gate, up, x, o, 32u * i, more, lane); return; } }
  tile_act<R, false>(expert, s, K, gate, up, x, o, 32u * i, more, lane);
}
// H128 over a block of 128 hidden outputs, into the order of the down product's inputs; SIMD groups as in tile_in.
template<uint R>
static inline void tile_had(uint4 tile, const device half* act, device half* in, uint base, uint sg, uint lane) {
  if (sg > R / 8u) return;
  if (R < 32u && sg == R / 8u) {
    const uint more = single_rows(tile, R);
    if (!more) return;
    const device half* row = act + (size_t)(tile.y + R) * HID + base + lane;
    float2 v[4];
    EACH(j, 4u) EACH(r, SINGLES) v[j][r] = row[(size_t)min(r, more - 1u) * HID + 32u * j];
    h128_rows(v, lane);
    half4 z[SINGLES];
    EACH(j, 4u) EACH(r, SINGLES) z[r][j] = half(v[j][r] * (HSC * SINGLE));
    put_single(in + (size_t)(tile.y + tile_slots<R>()) * HID, base, z, lane);
    return;
  }
  const device half* from = act + (size_t)tile.y * HID + (size_t)(base + lane) * R + 8u * sg;
  float4 v[4], w[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) { const device half4* o = (const device half4*)(from + 32u * j * R); v[j] = float4(o[0]); w[j] = float4(o[1]); }
  h128_rows(v, lane); h128_rows(w, lane);
  float4 z[4][2];
  EACH(j, 4u) { z[j][0] = v[j] * HSC; z[j][1] = w[j] * HSC; }
  put_tile<R>(in, tile, base, sg, z, lane);
}
// grid (12, tiles) x 128.
kernel void e_had(const device uint4* tiles [[buffer(0)]], const device half* act [[buffer(1)]], device half* in [[buffer(2)]],
                  const device ED* ed [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint4 tile = tiles[tg.y];
  const uint base = tg.x * 128u;
  if (base >= ed[tile.x].K) return;
  switch (tile.w) {
    case 32u: tile_had<32>(tile, act, in, base, sg, lane); break;
    case 16u: tile_had<16>(tile, act, in, base, sg, lane); break;
    case 8u: tile_had<8>(tile, act, in, base, sg, lane); break;
    default: {   // a tail: a SIMD group for a row
      if (sg >= tile.z) break;
      const size_t at = (size_t)(tile.y + sg) * HID + base;
      const device half* v = act + at + lane;
      store_lane(in + at, h128(float4(v[0], v[32], v[64], v[96]), lane) * (HSC * SINGLE), lane);
    }
  }
}
template<uint R, bool MORE>
static inline void tile_out(const device uint* expert, const device half* s, uint2 it, uint count, const device half* x, device half* out,
                            const device uint* picks, uint rows, uint lane) {
  typedef TileRows<R> Rows;
  const uint2 at = matrix_place(lane);
  typename Rows::Values v[4][Rows::BLOCKS];
  float4 one, f;
  tile_product<R, MORE>(expert, it, count, x, lane, v, one);
  EACH(a, 4u) f[a] = case_cf(it.x) * float(s[8u * a]);
  EACH(q, Rows::BLOCKS) EACH(j, Rows::ROWS) {
    const uint row = Rows::first(q, at.y) + j;
    if (row >= rows) continue;
    *(device half4*)(out + (size_t)picks[row] * HID) = half4(float4(v[0][q][j], v[1][q][j], v[2][q][j], v[3][q][j]) * f);
  }
  if (!MORE || R + at.y / 2u >= rows) return;
  *(device half4*)(out + (size_t)picks[R + at.y / 2u] * HID) = half4(one * f);
}
// Item i of the down product times the output scale, into out [pick][HID]: outputs x + 8 a of 32 in places 4 x + a, side by side.
template<uint R>
static inline void out_of(const device ulong* addresses, uint4 tile, const device half* act, device half* out, ED d, const device uint2* items,
                          const device uint* picks, uint i, uint lane) {
  const uint2 it = items[d.item0 + d.K / 16u + i];
  const uint x = matrix_place(lane).x;
  const device uint* expert = (const device uint*)addresses[tile.x] - d.r0;
  const device half* s = scales_of(addresses, d, tile.x) + HID + 3u * d.K + 32u * i + x;   // row_down
  const device half* in = act + (size_t)tile.y * HID;
  device half* o = out + 32u * i + 4u * x;
  if constexpr (R < 32u) { if (single_rows(tile, R)) { tile_out<R, true>(expert, s, it, d.K / 16u, in, o, picks + tile.y, tile.z, lane); return; } }
  tile_out<R, false>(expert, s, it, d.K / 16u, in, o, picks + tile.y, tile.z, lane);
}

// A tail's products take the scalar path, a SIMD group a pair of panels over all its rows.
template<uint RG, uint FORM, uint N, uint WB, uint MULT, uint ROT, uint K0, uint K1>
static inline void tail_case(const device uint* t, uint count, const device half4* x, uint lane, thread float4 (&acc)[RG]) {
  for (uint k = 0u; k < count; k += HALF_STEPS, t += HALF_STEPS * N, x += 4u * HALF_STEPS) {
    half4 part[RG];
    EACH(r, RG) part[r] = 0.0h;
    EACH(j, HALF_STEPS) {
      half4 w[2][2];
      EACH(e, 2u) panel_weights<FORM, N, WB, MULT, ROT, K0, K1>(t + j * N + e * (N / 2u), lane, w[e]);
      EACH(r, RG) {
        const half4 v = x[4u * j + r * (HID / 4u)];
        EACH(i, 4u) part[r] = fma(half4(w[0][0][i], w[0][1][i], w[1][0][i], w[1][1][i]), half4(v[i]), part[r]);
      }
    }
    EACH(r, RG) acc[r] += float4(part[r]);
  }
}
template<uint RG>
static inline void tail_product(const device uint* expert, uint2 it, uint count, const device half* x, uint lane, thread float4 (&acc)[RG]) {
  EACH(r, RG) acc[r] = 0.0f;
#define TAIL_CASE(ID, F, N, WB, M, ROT, K0, K1, CF) case ID: tail_case<RG, F, N, WB, M, ROT, K0, K1>(expert + it.y, count, (const device half4*)x + (lane & 3u), lane, acc); break;
  switch (it.x) { HY4CD_CASES(TAIL_CASE) default: break; }
#undef TAIL_CASE
  const float cf = case_cf(it.x) * (1.0f / SINGLE);
  for (uint r = 0u; r < RG; ++r) {
    float4 a = acc[r];
    for (ushort o = 1u; o <= 2u; o <<= 1u) a += simd_shuffle_xor(a, o);
    acc[r] = a * cf;   // outputs c, c + 8, c + 16, c + 24 of the pair, c = lane / 4
  }
}
template<uint RG>
static inline void tail_act(const device ulong* addresses, uint4 tile, const device half* in, device half* act, ED d, const device uint2* items,
                            uint i, uint lane) {
  const uint c = lane >> 2u, K = d.K;
  const device uint* expert = (const device uint*)addresses[tile.x] - d.r0;
  const device half* x = in + (size_t)tile.y * HID;
  const device half* s = scales_of(addresses, d, tile.x) + HID + 32u * i + c;
  float4 g[RG], u[RG];
  tail_product<RG>(expert, items[d.item0 + i], HID / 16u, x, lane, g);
  const float4 fg = float4(s[0], s[8], s[16], s[24]);
  for (uint r = 0u; r < RG; ++r) g[r] = silu_capped(g[r] * fg);
  tail_product<RG>(expert, items[d.item0 + i + K / 32u], HID / 16u, x, lane, u);
  if (lane & 3u) return;
  const float4 fu = float4(s[K], s[K + 8u], s[K + 16u], s[K + 24u]), to = float4(s[2u * K], s[2u * K + 8u], s[2u * K + 16u], s[2u * K + 24u]);
  for (uint r = 0u; r < RG; ++r) {
    const half4 v = half4(g[r] * clamp(u[r] * fu, -10.0f, 10.0f) * to);
    device half* o = act + (size_t)(tile.y + r) * HID + 32u * i + c;
    o[0] = v.x; o[8] = v.y; o[16] = v.z; o[24] = v.w;
  }
}
// grid (ceil(48 / SGS), tiles) x 32 SGS, a SIMD group an item.
kernel void e_act(const device ulong* addresses [[buffer(0)]], const device uint4* tiles [[buffer(1)]], const device half* in [[buffer(2)]],
                       device half* act [[buffer(3)]], const device ED* ed [[buffer(4)]], const device uint2* items [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint4 tile = tiles[tg.y];
  const ED d = ed[tile.x];
  const uint i = tg.x * SGS + sg;
  if (!tile.z || i >= d.K / 32u) return;
  switch (tile.w) {
    case 32u: act_of<32>(addresses, tile, in, act, d, items, i, lane); return;
    case 16u: act_of<16>(addresses, tile, in, act, d, items, i, lane); return;
    case 8u: act_of<8>(addresses, tile, in, act, d, items, i, lane); return;
    default: break;
  }
  switch (tile.z) {
    case 1u: tail_act<1>(addresses, tile, in, act, d, items, i, lane); break;
    case 2u: tail_act<2>(addresses, tile, in, act, d, items, i, lane); break;
    case 3u: tail_act<3>(addresses, tile, in, act, d, items, i, lane); break;
    default: tail_act<4>(addresses, tile, in, act, d, items, i, lane); break;
  }
}
template<uint RG>
static inline void tail_out(const device ulong* addresses, uint4 tile, const device half* act, device half* out, ED d, const device uint2* items,
                            const device uint* picks, uint i, uint lane) {
  const uint c = lane >> 2u;
  float4 v[RG];
  tail_product<RG>((const device uint*)addresses[tile.x] - d.r0, items[d.item0 + d.K / 16u + i], d.K / 16u, act + (size_t)tile.y * HID, lane, v);
  if (lane & 3u) return;
  const device half* s = scales_of(addresses, d, tile.x) + HID + 3u * d.K + 32u * i + c;
  const float4 f = float4(s[0], s[8], s[16], s[24]);
  for (uint r = 0u; r < RG; ++r) *(device half4*)(out + (size_t)picks[tile.y + r] * HID + 32u * i + 4u * c) = half4(v[r] * f);
}
// grid (ceil(48 / SGS), tiles) x 32 SGS, a SIMD group an item.
kernel void e_out(const device ulong* addresses [[buffer(0)]], const device uint4* tiles [[buffer(1)]], const device half* act [[buffer(2)]],
                       device half* out [[buffer(3)]], const device ED* ed [[buffer(4)]], const device uint2* items [[buffer(5)]],
                       const device uint* picks [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint4 tile = tiles[tg.y];
  const uint i = tg.x * SGS + sg;
  if (!tile.z || i >= HID / 32u) return;
  const ED d = ed[tile.x];
  switch (tile.w) {
    case 32u: out_of<32>(addresses, tile, act, out, d, items, picks, i, lane); return;
    case 16u: out_of<16>(addresses, tile, act, out, d, items, picks, i, lane); return;
    case 8u: out_of<8>(addresses, tile, act, out, d, items, picks, i, lane); return;
    default: break;
  }
  switch (tile.z) {
    case 1u: tail_out<1>(addresses, tile, act, out, d, items, picks, i, lane); break;
    case 2u: tail_out<2>(addresses, tile, act, out, d, items, picks, i, lane); break;
    case 3u: tail_out<3>(addresses, tile, act, out, d, items, picks, i, lane); break;
    default: tail_out<4>(addresses, tile, act, out, d, items, picks, i, lane); break;
  }
}
// grid (12, rows) x 32: the outputs of a row's picks (in out_of's places) times their weights, summed in the order of its picks. Row P + tg.y;
// live: a bit per pick of a row whose expert has an output.
kernel void e_rows(const device half* out [[buffer(0)]], const device float* tw [[buffer(1)]], const device uint* live [[buffer(2)]],
                   device float* sum [[buffer(3)]], constant uint& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const uint row = P + tg.y, mask = live[row], block = tg.x * 128u;
  const device float* w = tw + (size_t)row * TOPK;
  const device half* o = out + (size_t)row * TOPK * HID + block + 4u * lane;
  float4 a = 0.0f;
  for (uint k = 0u; k < TOPK; ++k) if (mask >> k & 1u) a += float4(*(const device half4*)(o + k * HID)) * w[k];
  device float* to = sum + (size_t)tg.y * HID + block + (lane & ~7u) * 4u + (lane & 7u);
  EACH(k, 4u) to[8u * k] = a[k];
}

// ---- An expert's matrices for the Neural Engine (hy4/NeuralExperts.hpp): the whole numbers its packed weights are, [inputs][outputs], for each piece of a
// batch. Of 4 items' 128 outputs, x + 8 k of item q lies at place 16 x + 4 q + k, so that eight threads write a whole line. The hidden inputs of the down
// product lie in out_of's places, whose transform (x_act) does not mind: a Hadamard transform commutes with an exchange of index bits.
static inline uint place_of(uint o) { return 4u * (o % 8u) + o / 8u; }   // of 32
// `count` tiles of 16 inputs of each item from the `from`th on. A half in [2^n, 2^(n + 1)) has ten bits of fraction: added to the middle of such a range that
// fits its unit, a weight leaves its whole number in the low byte. `middle` is the range's.
template<uint FORM, uint N, uint WB, uint MULT, uint ROT, uint K0, uint K1>
static inline void whole_weights(const device uint* record, const device uint2* items, uint from, uint count, uint g, device uchar* to, size_t stride, bool down,
                                 half middle) {
  const device uint* t[4];
  EACH(q, 4u) t[q] = record + items[q].y + from * N;
  for (uint k = from; k < from + count; ++k) {
    uint4 rows[4];
    EACH(q, 4u) {
      ushort4 b[2][2];
      EACH(e, 2u) {
        half4 w[2];
        panel_weights<FORM, N, WB, MULT, ROT, K0, K1>(t[q] + e * (N / 2u), g, w);
        EACH(i, 2u) b[e][i] = as_type<ushort4>(fma(w[i], 32768.0h, middle));
      }
      EACH(j, 4u) rows[j][q] = as_type<uint>(uchar4(ushort4(b[0][0][j], b[0][1][j], b[1][0][j], b[1][1][j])));
      t[q] += N;
    }
    EACH(j, 4u) {
      const uint input = 16u * k + 2u * (g % 4u) + j % 2u + 8u * (j / 2u), row = down ? (input & ~31u) + place_of(input % 32u) : input;
      *(device uint4*)(to + row * stride) = rows[j];
    }
  }
}
// The gate's outputs from column 0 on, the up's from K on, of 2 p.channels; or the down product's. The SIMD groups share the inputs of 4 items. Grid
// (items / 4, pieces).
kernel void x_weights(const device ulong* addresses [[buffer(0)]], const device ED* ed [[buffer(1)]], const device uint2* items [[buffer(2)]],
                      const device Hy4NeuralPiece* pieces [[buffer(3)]], device uchar* to [[buffer(4)]], constant uint& down [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const Hy4NeuralPiece p = pieces[tg.y];
  const ED d = ed[p.expert];
  if (!p.rows || 4u * tg.x >= (down ? HID / 32u : d.K / 16u)) return;
  const device uint2* it = items + d.item0 + (down ? d.K / 16u : 0u) + 4u * tg.x;
  const device uint* record = (const device uint*)addresses[p.expert] - d.r0;
  const uint count = (down ? d.K : HID) / 16u / sgs;
  const size_t stride = down ? HID : 2u * p.channels;
  device uchar* o = to + p.place * stride * (down ? p.channels : HID) + 128u * tg.x + 16u * (lane / 4u);
#define WHOLE_CASE(ID, F, N, WB, M, ROT, K0, K1, CF) case ID: whole_weights<F, N, WB, M, ROT, K0, K1>(record, it, sg * count, count, lane, o, stride, down, half(p.middle)); break;
  switch (it->x) { HY4CD_CASES(WHOLE_CASE) default: break; }   // one class for all items of an expert
#undef WHOLE_CASE
}
