// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// One exact code per routed expert. Each pair of output panels shares
// the input tile index. Products apply the class factor before the row scales.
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

struct ED { uint reserved; uint K; uint sc; uint item0; uint reserved1; uint r0; uint r1; uint r2; };   // 32 B per expert

static inline uint funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
template <uint N, uint P> static constexpr uint dk(uint k) { return N / 2u - ((P * (k + 1u) * N) >> 4u); }

// decode of one extraction (4 weights, before CF). QUAD: window ca (lanes lo a, hi a, lo b, hi b of p & K0,
// rotl(p, ROT) & K1, p = ca * MULT). PAIR: windows ca (older step) and cb, 2 f16 half-sums each.
template <uint FORM, uint MULT, uint ROT, uint K0, uint K1>
static inline float4 dec(uint ca, uint cb) {
  if (FORM == 0u) {
    const uint p = ca * MULT;
    return float4(as_type<half4>(uint2(p & K0, rotate(p, ROT) & K1)));
  } else {
    const uint pa = ca * MULT, pb = cb * MULT;
    const half4 qa = as_type<half4>(uint2(pa & K0, (pa << 3u) & K1));
    const half4 qb = as_type<half4>(uint2(pb & K0, (pb << 3u) & K1));
    return float4(float(qa.x + qa.y), float(qa.z + qa.w), float(qb.x + qb.y), float(qb.z + qb.w));
  }
}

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
static inline float4 h128x(float4 v, uint lane) {   // 128-point Hadamard (unnormalised) of v.{x,y,z,w} = elements lane+32i
  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    const float p0 = simd_shuffle_xor(v.x, bit), p1 = simd_shuffle_xor(v.y, bit), p2 = simd_shuffle_xor(v.z, bit), p3 = simd_shuffle_xor(v.w, bit);
    const bool lower = (lane & bit) == 0u;
    v.x = lower ? v.x + p0 : p0 - v.x; v.y = lower ? v.y + p1 : p1 - v.y; v.z = lower ? v.z + p2 : p2 - v.z; v.w = lower ? v.w + p3 : p3 - v.w;
  }
  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
  return float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
}
static inline void store_lane(device half* o, float4 v, uint lane) {
  o[(lane & ~15u) + lane_pos(lane & 15u)] = half(v.x);
  o[((lane + 32u) & ~15u) + lane_pos((lane + 32u) & 15u)] = half(v.y);
  o[((lane + 64u) & ~15u) + lane_pos((lane + 64u) & 15u)] = half(v.z);
  o[((lane + 96u) & ~15u) + lane_pos((lane + 96u) & 15u)] = half(v.w);
}
static inline const device half* scales_of(const device ulong* addresses, ED d, uint expert) {
  // r0 is the record's original offset in words. The address table names
  // cache slots directly, even when they lie in separate allocations.
  return (const device half*)addresses[expert] + (d.sc - 2u * d.r0);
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
// Of the slots in a list, grid (12, its length): the few of a prompt tile whose experts were read (Products::partProducts).
kernel void e_prep_at(const device float* x [[buffer(0)]], const device uint* ids [[buffer(1)]], const device ED* ed [[buffer(2)]],
                      const device ulong* addresses [[buffer(3)]], device half* prep [[buffer(4)]],
                      const device uint* at [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  prep_slot(x, ids, ed, addresses, prep, tg.x, at[tg.y], lane);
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
  h = h128x(h, lane) * HSC;
  store_lane(mid + (size_t)slot * HID + base, h, lane);
}
kernel void e_mid(const device float* y [[buffer(0)]], const device uint* ids [[buffer(1)]], const device ED* ed [[buffer(2)]],
                  const device ulong* addresses [[buffer(3)]], device half* mid [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  mid_slot(y, ids, ed, addresses, mid, tg.x, tg.y, lane);
}
kernel void e_mid_at(const device float* y [[buffer(0)]], const device uint* ids [[buffer(1)]], const device ED* ed [[buffer(2)]],
                     const device ulong* addresses [[buffer(3)]], device half* mid [[buffer(4)]],
                     const device uint* at [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  mid_slot(y, ids, ed, addresses, mid, tg.x, at[tg.y], lane);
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
