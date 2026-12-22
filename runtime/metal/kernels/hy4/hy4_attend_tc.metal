#include "activation.h"
// Hy4-flash's latent (MLA) attention with the heads batched on the tensor units (Hy4FlashTarget addAttention): a
// threadgroup per (row, 16 heads) reads each key's 576 values once for all 16 heads, where hy4_mla_attend
// (hy4_core.metal) reads them once per head. Its keys are those hy4_mla_attend sees, in blocks of 128 (32 a
// simdgroup): each block's scores S = Q K^T (fp32 absorbed queries hy4_mla_absorb wrote, bf16 keys staged in
// threadgroup memory, fp32 sums), an online softmax over them with the head's sink as its first key, then
// O += P V (fp32 probabilities, bf16 latent values, fp32 sums), each simdgroup owning 128 of the 512 latent values.
// Output: o_latent as hy4_mla_attend writes it. 4 simdgroups, grid (lane rows, heads / 16, splits): with more
// than one split (decode rows), split z takes its share of the key blocks and writes its unnormalized sums and its
// (max, sum) to partials that hy4_mla_merge combines; the sink counts in split 0.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/hy4/kv_pack.h"

using namespace metal;
using namespace mpp::tensor_ops;

namespace hy4 {

using TcAddressing = SplashKvAddressing<1, HY4_KV_SLOT, bfloat>;
constant constexpr uint kTcHeads = 16;
constant constexpr uint kTcSimdgroups = 4;
constant constexpr uint kTcKeys = 32;                         // keys a simdgroup scores in a block
constant constexpr uint kTcBlock = kTcKeys * kTcSimdgroups;   // keys a block
constant constexpr uint kTcStep = 32;                         // values a stage holds of each key
constant constexpr uint kTcSlices = HY4_LATENT / kTcStep;     // value slices of 32
constant constexpr uint kTcOwn = kTcSlices / kTcSimdgroups;   // a simdgroup's slices
constant constexpr uint kTcPerHead = kTcSimdgroups * 32 / kTcHeads;  // softmax threads a head
constant constexpr uint kTcSpan = kTcBlock / kTcPerHead;             // keys a softmax thread

template <class Acc> inline void tc_zero(thread Acc &acc) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
}

// Values [d0, d0 + 32) of the key at `slot` (~0u: none, zeros) into the lane's row of a stage.
inline void tc_stage(threadgroup bfloat *stage, ushort lane, uint slot, uint d0, device const SplashKvPage *table,
                     thread const TcAddressing &kv) {
  threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(stage + lane * kTcStep);
  if (slot == ~0u) {
#pragma unroll
    for (uint i = 0; i < 4; ++i) dst[i] = uint4(0);
    return;
  }
  const SplashKvPageTensors<bfloat> page = kv.page(table[slot / SplashKvPageTokens]);
  const uint token = slot % SplashKvPageTokens;
  device const bfloat *src = d0 < HY4_KV_SLOT ? page.keys + token * HY4_KV_SLOT + d0
                                              : page.values + token * HY4_KV_SLOT + (d0 - HY4_KV_SLOT);
  device const uint4 *s = reinterpret_cast<device const uint4 *>(src);
#pragma unroll
  for (uint i = 0; i < 4; ++i) dst[i] = s[i];
}

inline bool fullPlane(device const SplashKvPage *table, uint start) {
  if (start % SplashKvPageTokens == 0) return true;
  uint p=start/SplashKvPageTokens;
  // A consecutive page number is sufficient only within one physical
  // extent. Otherwise gather each slot through the original table.
  auto a=table[p], b=table[p+1];
  return (a & SPLASH_KV_PAGE_INDEX_MASK) != SPLASH_KV_PAGE_INDEX_MASK && b==a+1;
}
template <bool DirectKeys, bool Cross=false, bool Values=false>
kernel void mla_attend_tc(device const float *q_latent [[buffer(0)]],
                                                             device const Hy4Act *q [[buffer(1)]],
                                                             device const Hy4RowInfo *rows [[buffer(2)]],
                                                             device const SplashKvPage *table [[buffer(3)]],
                                                             device const float *sinks [[buffer(4)]],
                                                             device float *o_latent [[buffer(5)]],
                                                             device const SplashLaneRows *lanes [[buffer(6)]],
                                                             device const uint *selected [[buffer(7)]],
                                                             device float *part_o [[buffer(8)]],
                                                             device float2 *part_ml [[buffer(9)]],
                                                             constant Hy4AttendParams &p [[buffer(10)]],
                                                             uint3 group [[threadgroup_position_in_grid]],
                                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                                             ushort lane [[thread_index_in_simdgroup]],
                                                             ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float scores[kTcHeads * kTcBlock];
  threadgroup bfloat stages[kTcSimdgroups][kTcKeys * kTcStep];
  threadgroup uint slots[kTcBlock];
  threadgroup float scale_by[kTcHeads];
  if (p.lane >= HY4_MAX_LANES) return;
  const SplashLaneRows mine = lanes[p.lane];
  if (group.x >= mine.rows || mine.first + mine.rows > HY4_MAX_COMMAND_ROWS) return;
  const uint row = mine.first + group.x, h0 = group.y * kTcHeads;
  const Hy4RowInfo info = rows[row];
  if (info.history > HY4_MAX_HISTORY || popcount(info.ancestors) > 32) return;
  const uint first_visible = p.window && info.position + 1 > p.window ? min(info.position + 1 - p.window, info.history) : 0;
  const uint lo = max(first_visible, min(p.draft_begin, info.history));
  const bool chosen = p.top && info.position / HY4_INDEX_GROUP > p.top;
  device const uint *groups = selected + ulong(row) * HY4_INDEX_LIST;
  const uint spans = chosen ? HY4_INDEX_LIST * HY4_INDEX_GROUP : info.history - lo;
  const uint keys_seen = spans + popcount(info.ancestors);
  const TcAddressing kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);

  constexpr auto ds = matmul2d_descriptor(kTcHeads, kTcKeys, kTcStep, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<ds, execution_simdgroups<1>> op_s;
  constexpr auto dv = matmul2d_descriptor(kTcHeads, kTcStep, kTcKeys, false, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dv, execution_simdgroups<1>> op_v;
  threadgroup bfloat *stage = stages[sg];
  // The stage as Kᵀ (values x keys, for S) and as V (keys x values, for O): one layout, key-major.
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> st(stage, dextents<int, 2>{int(kTcStep), int(kTcKeys)},
                                                                 array<int, 2>{1, int(kTcStep)});
  auto kb = st.slice<kTcStep, kTcKeys>(0, 0);
  auto qa = tensor(const_cast<device float *>(q_latent) + (ulong(row) * p.heads + h0) * HY4_Q_LATENT,
                   dextents<int, 2>{int(HY4_Q_LATENT), int(kTcHeads)}, array<int, 2>{1, int(HY4_Q_LATENT)});
  auto qa0 = qa.slice<kTcStep, kTcHeads>(0, 0);
  tensor<threadgroup float, dextents<int, 2>, tensor_inline> pt(scores, dextents<int, 2>{int(kTcBlock), int(kTcHeads)},
                                                                array<int, 2>{1, int(kTcBlock)});
  auto pa0 = pt.slice<kTcKeys, kTcHeads>(0, 0);
  auto s_acc = op_s.get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto o0 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o1 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o2 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o3 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  tc_zero(o0); tc_zero(o1); tc_zero(o2); tc_zero(o3);

  // Softmax thread: head tid / kTcPerHead, keys [kTcSpan x part, +kTcSpan) of a block.
  const uint sh = tid / kTcPerHead, part = tid % kTcPerHead;
  const uint splits = clamp(p.splits, 1u, 64u), split = group.z;
  if (split >= splits) return;
  float m = split == 0 ? sinks[h0 + sh] : -INFINITY, l = split == 0 ? 1.0f : 0.0f;
  const uint per = (keys_seen + kTcBlock * splits - 1) / (kTcBlock * splits) * kTcBlock;
  const uint first = split * per, end = min(keys_seen, first + per);

  for (uint base = first; base < end; base += kTcBlock) {
    // This simdgroup's keys of the block: the lane's slot.
    {
      const uint i = base + sg * kTcKeys + lane;
      uint s = ~0u;
      if (i < end) {
        if (chosen && i < spans) {
          const uint t = groups[i / HY4_INDEX_GROUP] * HY4_INDEX_GROUP + i % HY4_INDEX_GROUP;
          if (t < info.history) s = t;
        } else if (i < spans) {
          s = lo + i;
        } else {
          uint bits = info.ancestors, k = i - spans;
          for (; k; --k) bits &= bits - 1;
          s = info.block_slot + ctz(bits);
        }
      }
      slots[sg * kTcKeys + lane] = s;
      tc_zero(s_acc);
      // A full, aligned history page has two contiguous planes of 288
      // channels. Feed those views to the same 32-channel score products.
      // Keep the original slot path for selected keys and the partial tail.
      static_assert(SplashKvPageTokens == kTcKeys && HY4_KV_SLOT % kTcStep == 0);
      const uint start = lo + base + sg * kTcKeys;
      if (DirectKeys && !chosen && base + (sg+1)*kTcKeys <= spans &&
          (Cross ? fullPlane(table,start) : start % SplashKvPageTokens == 0)) {
        const auto page=kv.page(table[start/SplashKvPageTokens]);
        auto kt=tensor(page.keys+(Cross ? start%SplashKvPageTokens*HY4_KV_SLOT : 0u),dextents<int,2>{int(HY4_KV_SLOT),int(kTcKeys)},array<int,2>{1,int(HY4_KV_SLOT)});
        auto vt=tensor(page.values+(Cross ? start%SplashKvPageTokens*HY4_KV_SLOT : 0u),dextents<int,2>{int(HY4_KV_SLOT),int(kTcKeys)},array<int,2>{1,int(HY4_KV_SLOT)});
        for(uint d0=0;d0<HY4_KV_SLOT;d0+=kTcStep) {
          auto qk=qa.slice<kTcStep,kTcHeads>(int(d0),0);
          auto dk=kt.slice<kTcStep,kTcKeys>(int(d0),0);
          op_s.run(qk,dk,s_acc);
        }
        for(uint d0=0;d0<HY4_KV_SLOT;d0+=kTcStep) {
          auto qk=qa.slice<kTcStep,kTcHeads>(int(d0+HY4_KV_SLOT),0);
          auto dk=vt.slice<kTcStep,kTcKeys>(int(d0),0);
          op_s.run(qk,dk,s_acc);
        }
      } else {
        for (uint d0 = 0; d0 < HY4_Q_LATENT; d0 += kTcStep) {
          tc_stage(stage, lane, s, d0, table, kv);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          auto qk = qa.slice<kTcStep, kTcHeads>(int(d0), 0);
          op_s.run(qk, kb, s_acc);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
#pragma unroll
      for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
        if (!s_acc.is_valid_element(e)) continue;
        const auto idx = s_acc.get_multidimensional_index(e);
        scores[uint(idx[1]) * kTcBlock + sg * kTcKeys + uint(idx[0])] = float(s_acc[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Online softmax over the block's keys, kTcPerHead threads a head.
    {
      threadgroup float *srow = scores + sh * kTcBlock + part * kTcSpan;
      float top = -INFINITY;
      for (uint j = 0; j < kTcSpan; ++j)
        if (slots[part * kTcSpan + j] != ~0u) top = max(top, srow[j] * p.scale);
      for (ushort o = 1; o < kTcPerHead; o <<= 1) top = max(top, simd_shuffle_xor(top, o));
      const float next = max(m, top);
      const float correction = m == -INFINITY ? 0.0f : exp(m - next);
      float sum = 0.0f;
      for (uint j = 0; j < kTcSpan; ++j) {
        const float w = slots[part * kTcSpan + j] != ~0u ? exp(srow[j] * p.scale - next) : 0.0f;
        srow[j] = w;
        sum += w;
      }
      for (ushort o = 1; o < kTcPerHead; o <<= 1) sum += simd_shuffle_xor(sum, o);
      l = l * correction + sum;
      m = next;
      if (part == 0) scale_by[sh] = correction;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // O = O x correction + P V over this simdgroup's value slices.
#pragma unroll
    for (ushort e = 0; e < o0.get_capacity(); ++e) {
      if (!o0.is_valid_element(e)) continue;
      const float c = scale_by[uint(o0.get_multidimensional_index(e)[1])];
      o0[e] = float(o0[e]) * c; o1[e] = float(o1[e]) * c; o2[e] = float(o2[e]) * c; o3[e] = float(o3[e]) * c;
    }
    for (uint b = 0; b < kTcSimdgroups; ++b) {
      const uint s = slots[b * kTcKeys + lane];
      auto pk = pt.slice<kTcKeys, kTcHeads>(int(b * kTcKeys), 0);
#define HY4_TC_PV(acc, j)                                                    \
  tc_stage(stage, lane, s, (sg * kTcOwn + (j)) * kTcStep, table, kv);        \
  simdgroup_barrier(mem_flags::mem_threadgroup);                             \
  op_v.run(pk, kb, acc);                                                     \
  simdgroup_barrier(mem_flags::mem_threadgroup);
      HY4_TC_PV(o0, 0)
      HY4_TC_PV(o1, 1)
      HY4_TC_PV(o2, 2)
      HY4_TC_PV(o3, 3)
#undef HY4_TC_PV
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (splits > 1 && part == 0) part_ml[(ulong(row) * splits + split) * p.heads + h0 + sh] = float2(m, l);
  if (part == 0) scale_by[sh] = splits > 1 ? 1.0f : 1.0f / l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *out = (splits > 1 ? part_o + ((ulong(row) * splits + split) * p.heads + h0) * HY4_LATENT
                                  : o_latent + (ulong(row) * p.heads + h0) * HY4_LATENT) +
                      sg * kTcOwn * kTcStep;
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e) {
    if (!o0.is_valid_element(e)) continue;
    const auto idx = o0.get_multidimensional_index(e);
    const uint h = uint(idx[1]), d = uint(idx[0]);
    const float inv = scale_by[h];
    device float *o = out + ulong(h) * HY4_LATENT + d;
    o[0] = float(o0[e]) * inv;
    o[kTcStep] = float(o1[e]) * inv;
    o[2 * kTcStep] = float(o2[e]) * inv;
    o[3 * kTcStep] = float(o3[e]) * inv;
  }
}


#define HY4_MLA_KERNEL(name, direct) \
  template [[host_name(name)]] kernel void mla_attend_tc<direct>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
HY4_MLA_KERNEL("hy4_mla_attend_tc", false)
HY4_MLA_KERNEL("hy4_mla_draft", true)
// hy4_mla_attend_tc again under a window-layer name (the unused Values flag only separates the instantiation), so
// dispatch profiles split window from DSA layers.
  template [[host_name("hy4_mla_attend_tcw")]] kernel void mla_attend_tc<false,false,true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
  template [[host_name("hy4_mla_w1")]] kernel void mla_attend_tc<true,true,false>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
#undef HY4_MLA_KERNEL

// INT8 pages (kv::Format::Int8, the Splash fork's rule): hy4_mla_attend_tc with the codes as the products' operands
// and each key's two tensor scales outside them, as the fork's q8 paged attention applies its per-token scales.
// key_scales holds the latent's scale, value_scales the rope key's (kv_int8.h): S = sL * (Q[0:512] . latent codes) +
// sR * (Q[512:576] . rope codes) from two products; O += (P sL) latent codes. A simdgroup's 32 keys that lie whole in the dense history
// (one page, or two consecutive pages of one extent) are read in place from the pages; selected (DSA) keys, the
// block's ancestors and a partial tail are gathered into an int8 stage (32 bytes a key and step).
using TcAddressing8 = SplashKvAddressing<1, HY4_KV_SLOT, int8_t>;
inline void tc_stage8(threadgroup int8_t *stage, ushort lane, uint slot, uint d0, device const SplashKvPage *table,
                      thread const TcAddressing8 &kv) {
  threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(stage + lane * kTcStep);
  if (slot == ~0u) {
    dst[0] = uint4(0);
    dst[1] = uint4(0);
    return;
  }
  const SplashKvPageTensors<int8_t> page = kv.page(table[slot / SplashKvPageTokens]);
  const uint token = slot % SplashKvPageTokens;
  device const int8_t *src = d0 < HY4_KV_SLOT ? page.keys + token * HY4_KV_SLOT + d0
                                              : page.values + token * HY4_KV_SLOT + (d0 - HY4_KV_SLOT);
  device const uint4 *s = reinterpret_cast<device const uint4 *>(src);
  dst[0] = s[0];
  dst[1] = s[1];
}

// A key's two code rows (null: no key) and the pair of 32-code chunks c (chunks 0..8 of K, 9..17 of V) as 4 uint4.
struct TcRow8 {
  device const int8_t *k;
  device const int8_t *v;
};
// The same for a reader that may meet packed pages (kv_pack.h): a key's rows of either form, its two scales, and a
// chunk of its 32 codes, loaded or decoded.
template <bool Pack> struct TcKey8 {
  TcRow8 row;
  Hy4PackedToken packed;
  float2 scales;  // latent, rope
  inline void chunk(uint c, thread uint4 &a, thread uint4 &b) const {
    if (Pack && packed.codes) { hy4_pack_chunk(packed, c, a, b); return; }
    if (!row.k) { a = uint4(0); b = uint4(0); return; }
    constexpr uint kChunks = HY4_KV_SLOT / kTcStep;
    device const uint4 *s = reinterpret_cast<device const uint4 *>(c < kChunks ? row.k + c * kTcStep : row.v + (c - kChunks) * kTcStep);
    a = s[0]; b = s[1];
  }
};
template <bool Pack>
inline TcKey8<Pack> tc_key8(uint slot, device const SplashKvPage *table, thread const TcAddressing8 &kv, uint extent_pages,
                            uint layer_offset, bool scales) {
  TcKey8<Pack> key;
  key.row = {nullptr, nullptr};
  key.packed.codes = nullptr;
  key.scales = float2(0.0f);
  if (slot == ~0u) return key;
  const SplashKvPage entry = table[slot / SplashKvPageTokens];
  const uint token = slot % SplashKvPageTokens;
  if (Pack && hy4_page_packed(entry)) {
    key.packed = hy4_packed_token(entry, token, extent_pages, layer_offset);
    key.scales = key.packed.scales;
    return key;
  }
  const SplashKvPageTensors<int8_t> page = kv.page(entry);
  key.row = {page.keys + token * HY4_KV_SLOT, page.values + token * HY4_KV_SLOT};
  if (scales) key.scales = float2(page.key_scales[token], page.value_scales[token]);
  return key;
}
// The same where a slot may name a token of the pass's scratch of decoded groups (hy4_kv_gather).
constant constexpr uint kGathered = 1u << 31;
inline TcKey8<true> tc_key8_gathered(uint slot, device const SplashKvPage *table, thread const TcAddressing8 &kv,
                                     uint extent_pages, uint layer_offset, bool scales, device const uchar *scratch) {
  if (slot == ~0u || !(slot & kGathered)) return tc_key8<true>(slot, table, kv, extent_pages, layer_offset, scales);
  TcKey8<true> key;
  const uint at = slot & ~kGathered;
  device const int8_t *k = reinterpret_cast<device const int8_t *>(scratch + ulong(at) * 2 * HY4_KV_SLOT);
  key.row = {k, k + HY4_KV_SLOT};
  key.packed.codes = nullptr;
  key.scales = scales ? reinterpret_cast<device const float2 *>(scratch + ulong(HY4_GATHER_TOKENS) * 2 * HY4_KV_SLOT)[at]
                      : float2(0.0f);
  return key;
}
inline TcRow8 tc_row8(uint slot, device const SplashKvPage *table, thread const TcAddressing8 &kv) {
  if (slot == ~0u) return {nullptr, nullptr};
  const SplashKvPageTensors<int8_t> page = kv.page(table[slot / SplashKvPageTokens]);
  const uint token = slot % SplashKvPageTokens;
  return {page.keys + token * HY4_KV_SLOT, page.values + token * HY4_KV_SLOT};
}
inline device const uint4 *tc_chunk8(TcRow8 r, uint chunk) {
  constexpr uint kChunks = HY4_KV_SLOT / kTcStep;
  return reinterpret_cast<device const uint4 *>(chunk < kChunks ? r.k + chunk * kTcStep : r.v + (chunk - kChunks) * kTcStep);
}
struct TcPair8 { uint4 a0, a1, b0, b1; };
inline TcPair8 tc_load8(TcRow8 r, uint chunk0, uint chunk1) {
  if (!r.k) return {uint4(0), uint4(0), uint4(0), uint4(0)};
  device const uint4 *a = tc_chunk8(r, chunk0), *b = tc_chunk8(r, chunk1);
  return {a[0], a[1], b[0], b[1]};
}
inline void tc_put8(threadgroup int8_t *stage, ushort lane, TcPair8 x) {
  threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(stage + lane * 2 * kTcStep);
  dst[0] = x.a0; dst[1] = x.a1; dst[2] = x.b0; dst[3] = x.b1;
}

// DirectPV: whole dense chunks also feed O += P V from the pages in place (else staged, as the BF16 kernel does).
// Tag only separates the host names by use (dispatch profiles).
// P: the probabilities' type in O += P V (float, or half as the fork's bfloat probabilities: half x int8 products).
template <bool DirectPV, int Tag, int Diag = 0, typename P = float>
kernel void mla_attend_tc_q8(device const float *q_latent [[buffer(0)]],
                             device const Hy4Act *q [[buffer(1)]],
                             device const Hy4RowInfo *rows [[buffer(2)]],
                             device const SplashKvPage *table [[buffer(3)]],
                             device const float *sinks [[buffer(4)]],
                             device float *o_latent [[buffer(5)]],
                             device const SplashLaneRows *lanes [[buffer(6)]],
                             device const uint *selected [[buffer(7)]],
                             device float *part_o [[buffer(8)]],
                             device float2 *part_ml [[buffer(9)]],
                             constant Hy4AttendParams &p [[buffer(10)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup float scores[kTcHeads * kTcBlock];
  constexpr bool kOwnP = !is_same<P, float>::value;
  threadgroup P probv[kTcHeads * kTcBlock];
  threadgroup P probk_own[kOwnP ? kTcHeads * kTcBlock : 1];
  threadgroup P *probk = kOwnP ? probk_own : reinterpret_cast<threadgroup P *>(scores);
  threadgroup int8_t stages[kTcSimdgroups][kTcKeys * 2 * kTcStep];
  threadgroup uint slots[kTcBlock];
  threadgroup float key_scale[kTcBlock], value_scale[kTcBlock];
  threadgroup float scale_by[kTcHeads];
  if (p.lane >= HY4_MAX_LANES) return;
  const SplashLaneRows mine = lanes[p.lane];
  if (group.x >= mine.rows || mine.first + mine.rows > HY4_MAX_COMMAND_ROWS) return;
  const uint row = mine.first + group.x, h0 = group.y * kTcHeads;
  const Hy4RowInfo info = rows[row];
  if (info.history > HY4_MAX_HISTORY || popcount(info.ancestors) > 32) return;
  const uint first_visible = p.window && info.position + 1 > p.window ? min(info.position + 1 - p.window, info.history) : 0;
  const uint lo = max(first_visible, min(p.draft_begin, info.history));
  const bool chosen = p.top && info.position / HY4_INDEX_GROUP > p.top;
  device const uint *groups = selected + ulong(row) * HY4_INDEX_LIST;
  const uint spans = chosen ? HY4_INDEX_LIST * HY4_INDEX_GROUP : info.history - lo;
  const uint keys_seen = spans + popcount(info.ancestors);
  const TcAddressing8 kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);

  constexpr auto ds = matmul2d_descriptor(kTcHeads, kTcKeys, kTcStep, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<ds, execution_simdgroups<1>> op_s;
  constexpr auto dv = matmul2d_descriptor(kTcHeads, kTcStep, kTcKeys, false, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dv, execution_simdgroups<1>> op_v;
  threadgroup int8_t *stage = stages[sg];
  // The stage holds two 32-code chunks a key (64 bytes a key row): kb the first, kb2 the second.
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> st(stage, dextents<int, 2>{int(2 * kTcStep), int(kTcKeys)},
                                                                 array<int, 2>{1, int(2 * kTcStep)});
  auto kb = st.slice<kTcStep, kTcKeys>(0, 0);
  auto kb2 = st.slice<kTcStep, kTcKeys>(int(kTcStep), 0);
  auto qa = tensor(const_cast<device float *>(q_latent) + (ulong(row) * p.heads + h0) * HY4_Q_LATENT,
                   dextents<int, 2>{int(HY4_Q_LATENT), int(kTcHeads)}, array<int, 2>{1, int(HY4_Q_LATENT)});
  auto qa0 = qa.slice<kTcStep, kTcHeads>(0, 0);
  tensor<threadgroup P, dextents<int, 2>, tensor_inline> pt(probk, dextents<int, 2>{int(kTcBlock), int(kTcHeads)},
                                                                array<int, 2>{1, int(kTcBlock)});
  tensor<threadgroup P, dextents<int, 2>, tensor_inline> ptv(probv, dextents<int, 2>{int(kTcBlock), int(kTcHeads)},
                                                                 array<int, 2>{1, int(kTcBlock)});
  auto pa0 = pt.template slice<kTcKeys, kTcHeads>(0, 0);
  auto s_acc = op_s.get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto s_val = op_s.get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto o0 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o1 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o2 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o3 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  tc_zero(o0); tc_zero(o1); tc_zero(o2); tc_zero(o3);

  const uint sh = tid / kTcPerHead, part = tid % kTcPerHead;
  const uint splits = clamp(p.splits, 1u, 64u), split = group.z;
  if (split >= splits) return;
  float m = split == 0 ? sinks[h0 + sh] : -INFINITY, l = split == 0 ? 1.0f : 0.0f;
  const uint per = (keys_seen + kTcBlock * splits - 1) / (kTcBlock * splits) * kTcBlock;
  const uint first = split * per, end = min(keys_seen, first + per);
  static_assert(SplashKvPageTokens == kTcKeys && HY4_KV_SLOT % kTcStep == 0);

  for (uint base = first; base < end; base += kTcBlock) {
    {
      const uint i = base + sg * kTcKeys + lane;
      uint s = ~0u;
      if (i < end) {
        if (chosen && i < spans) {
          const uint t = groups[i / HY4_INDEX_GROUP] * HY4_INDEX_GROUP + i % HY4_INDEX_GROUP;
          if (t < info.history) s = t;
        } else if (i < spans) {
          s = lo + i;
        } else {
          uint bits = info.ancestors, k = i - spans;
          for (; k; --k) bits &= bits - 1;
          s = info.block_slot + ctz(bits);
        }
      }
      slots[sg * kTcKeys + lane] = s;
      // The scales are loaded now and stored after the products, so their latency hides behind them.
      float ks = 0.0f, vs = 0.0f;
      const TcRow8 row8 = tc_row8(s, table, kv);
      if (s != ~0u) {
        const SplashKvPageTensors<int8_t> page = kv.page(table[s / SplashKvPageTokens]);
        ks = page.key_scales[s % SplashKvPageTokens];
        vs = page.value_scales[s % SplashKvPageTokens];
      }
      const uint start = lo + base + sg * kTcKeys;
      const bool direct = Diag != 1 && !chosen && base + (sg + 1) * kTcKeys <= spans && fullPlane(table, start);
      tc_zero(s_acc);
      tc_zero(s_val);
      if (direct) {
        const auto page = kv.page(table[start / SplashKvPageTokens]);
        const uint off = start % SplashKvPageTokens * HY4_KV_SLOT;
        auto kt = tensor(page.keys + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kTcKeys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        auto vt = tensor(page.values + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kTcKeys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        for (uint d0 = 0; d0 < HY4_KV_SLOT; d0 += kTcStep) {
          auto qk = qa.slice<kTcStep, kTcHeads>(int(d0), 0);
          auto dk = kt.slice<kTcStep, kTcKeys>(int(d0), 0);
          op_s.run(qk, dk, s_acc);
          auto qv = qa.slice<kTcStep, kTcHeads>(int(d0 + HY4_KV_SLOT), 0);
          auto dv = vt.slice<kTcStep, kTcKeys>(int(d0), 0);
          if (d0 + HY4_KV_SLOT < HY4_LATENT) op_s.run(qv, dv, s_acc); else op_s.run(qv, dv, s_val);
        }
      } else {
        // 18 chunks of 32 (9 K, 9 V), two a stage; the next pair is loaded while this one's products run.
        TcPair8 next = tc_load8(row8, 0, 1);
        for (uint c = 0; c < 2 * HY4_KV_SLOT / kTcStep; c += 2) {
          const uint d0 = c * kTcStep, d1 = d0 + kTcStep;
          tc_put8(stage, lane, next);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (c + 2 < 2 * HY4_KV_SLOT / kTcStep) next = tc_load8(row8, c + 2, c + 3);
          auto q0 = qa.slice<kTcStep, kTcHeads>(int(d0), 0);
          auto q1 = qa.slice<kTcStep, kTcHeads>(int(d1), 0);
          if (Diag != 1) {
            if (d0 < HY4_LATENT) op_s.run(q0, kb, s_acc); else op_s.run(q0, kb, s_val);
            if (d1 < HY4_LATENT) op_s.run(q1, kb2, s_acc); else op_s.run(q1, kb2, s_val);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      key_scale[sg * kTcKeys + lane] = ks;
      value_scale[sg * kTcKeys + lane] = vs;
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
        if (!s_acc.is_valid_element(e)) continue;
        const auto idx = s_acc.get_multidimensional_index(e);
        const uint key = sg * kTcKeys + uint(idx[0]);
        scores[uint(idx[1]) * kTcBlock + key] = float(s_acc[e]) * key_scale[key] + float(s_val[e]) * value_scale[key];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup float *srow = scores + sh * kTcBlock + part * kTcSpan;
      threadgroup P *krow = probk + sh * kTcBlock + part * kTcSpan;
      threadgroup P *vrow = probv + sh * kTcBlock + part * kTcSpan;
      float top = -INFINITY;
      for (uint j = 0; j < kTcSpan; ++j)
        if (slots[part * kTcSpan + j] != ~0u) top = max(top, srow[j] * p.scale);
      for (ushort o = 1; o < kTcPerHead; o <<= 1) top = max(top, simd_shuffle_xor(top, o));
      const float next = max(m, top);
      const float correction = m == -INFINITY ? 0.0f : exp(m - next);
      float sum = 0.0f;
      for (uint j = 0; j < kTcSpan; ++j) {
        const uint key = part * kTcSpan + j;
        const float w = slots[key] != ~0u ? exp(srow[j] * p.scale - next) : 0.0f;
        krow[j] = P(w * key_scale[key]);
        vrow[j] = P(w * value_scale[key]);
        sum += w;
      }
      for (ushort o = 1; o < kTcPerHead; o <<= 1) sum += simd_shuffle_xor(sum, o);
      l = l * correction + sum;
      m = next;
      if (part == 0) scale_by[sh] = correction;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < o0.get_capacity(); ++e) {
      if (!o0.is_valid_element(e)) continue;
      const float c = scale_by[uint(o0.get_multidimensional_index(e)[1])];
      o0[e] = float(o0[e]) * c; o1[e] = float(o1[e]) * c; o2[e] = float(o2[e]) * c; o3[e] = float(o3[e]) * c;
    }
    for (uint b = 0; b < kTcSimdgroups; ++b) {
      const uint s = slots[b * kTcKeys + lane];
      auto pk = pt.template slice<kTcKeys, kTcHeads>(int(b * kTcKeys), 0);
      auto pkv = ptv.template slice<kTcKeys, kTcHeads>(int(b * kTcKeys), 0);
      const uint start = lo + base + b * kTcKeys;
      const bool direct = DirectPV && !chosen && base + (b + 1) * kTcKeys <= spans && fullPlane(table, start);
      if (direct) {
        const auto page = kv.page(table[start / SplashKvPageTokens]);
        const uint off = start % SplashKvPageTokens * HY4_KV_SLOT;
        auto kt = tensor(page.keys + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kTcKeys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        auto vt = tensor(page.values + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kTcKeys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
#define HY4_TC8_PV(acc, j)                                                                         \
  {                                                                                                \
    const uint d = (sg * kTcOwn + (j)) * kTcStep;                                                  \
    if (d < HY4_KV_SLOT) { auto dk = kt.slice<kTcStep, kTcKeys>(int(d), 0); op_v.run(pk, dk, acc); }                 \
    else { auto dk = vt.slice<kTcStep, kTcKeys>(int(d - HY4_KV_SLOT), 0); op_v.run(pk, dk, acc); }                  \
  }
        HY4_TC8_PV(o0, 0)
        HY4_TC8_PV(o1, 1)
        HY4_TC8_PV(o2, 2)
        HY4_TC8_PV(o3, 3)
#undef HY4_TC8_PV
      } else {
        // The simdgroup's 4 slices, two a stage (a pair may span the K and V tensors: slices 8 and 9).
        // Both pairs loaded up front: the second's latency hides behind the first's products.
        const TcRow8 r = tc_row8(s, table, kv);
        const uint c0 = sg * kTcOwn;
        const TcPair8 x0 = tc_load8(r, c0, c0 + 1), x1 = tc_load8(r, c0 + 2, c0 + 3);
#define HY4_TC8_PV2(accA, accB, j, x)                                                              \
  {                                                                                                \
    tc_put8(stage, lane, x);                                                                       \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    if (Diag != 2) {                                                                               \
      op_v.run(pk, kb, accA); op_v.run(pk, kb2, accB);                                             \
    }                                                                                              \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
  }
        HY4_TC8_PV2(o0, o1, 0, x0)
        HY4_TC8_PV2(o2, o3, 2, x1)
#undef HY4_TC8_PV2
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (splits > 1 && part == 0) part_ml[(ulong(row) * splits + split) * p.heads + h0 + sh] = float2(m, l);
  if (part == 0) scale_by[sh] = splits > 1 ? 1.0f : 1.0f / l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *out = (splits > 1 ? part_o + ((ulong(row) * splits + split) * p.heads + h0) * HY4_LATENT
                                  : o_latent + (ulong(row) * p.heads + h0) * HY4_LATENT) +
                      sg * kTcOwn * kTcStep;
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e) {
    if (!o0.is_valid_element(e)) continue;
    const auto idx = o0.get_multidimensional_index(e);
    const uint h = uint(idx[1]), d = uint(idx[0]);
    const float inv = scale_by[h];
    device float *o = out + ulong(h) * HY4_LATENT + d;
    o[0] = float(o0[e]) * inv;
    o[kTcStep] = float(o1[e]) * inv;
    o[2 * kTcStep] = float(o2[e]) * inv;
    o[3 * kTcStep] = float(o3[e]) * inv;
  }
}

#define HY4_MLA_Q8(name, directPv, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8<directPv, tag>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
HY4_MLA_Q8("hy4_mla_attend_tc_q8", false, 0)
HY4_MLA_Q8("hy4_mla_w1_q8", false, 1)
HY4_MLA_Q8("hy4_mla_draft_q8", false, 2)
HY4_MLA_Q8("hy4_mla_attend_tc_q8d", true, 0)
HY4_MLA_Q8("hy4_mla_w1_q8d", true, 1)
HY4_MLA_Q8("hy4_mla_draft_q8d", true, 2)
#undef HY4_MLA_Q8
// Benchmark-only cost split (HY4_KV8_DIAG=1: no score products; 2: no P V products). Wrong outputs.
#define HY4_MLA_Q8X(name, tag, diag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8<false, tag, diag>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
HY4_MLA_Q8X("hy4_mla_attend_tc_q8x1", 0, 1)
HY4_MLA_Q8X("hy4_mla_w1_q8x1", 1, 1)
HY4_MLA_Q8X("hy4_mla_attend_tc_q8x2", 0, 2)
HY4_MLA_Q8X("hy4_mla_w1_q8x2", 1, 2)
#define HY4_MLA_Q8H(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8<false, tag, 0, half>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
HY4_MLA_Q8H("hy4_mla_attend_tc_q8h", 0)
HY4_MLA_Q8H("hy4_mla_w1_q8h", 1)
HY4_MLA_Q8H("hy4_mla_draft_q8h", 2)
#undef HY4_MLA_Q8H
#undef HY4_MLA_Q8X

// The q8 kernel with half operands on both sides of the int8 codes, as the fork's bfloat queries and probabilities:
// the 16 heads' absorbed queries are rounded to half once into threadgroup memory (18 KB), scores are kept in fp32,
// and the probabilities (P sK, P sV) are written as half over the scores. One 32-code stage a simdgroup.
// Threadgroup memory 32,320 bytes. Products accumulate in fp32.
// HalfQ false: the queries stay fp32 in device memory (float x int8 scores); threadgroup memory 13,888 bytes, below
// the BF16 kernel's, so more threadgroups fit a core when a verify block's rows split their keys.
// Skip false (A/B, names _q8ln): rescale the accumulators after every block, as before D(5).
// Lanes (names *_lanes, HY4_LANE_BATCH): one dispatch for every lane of a decode step, grid (the step's packed rows
// p.rows, heads / 16, splits); row group.x reads its lane from its Hy4RowInfo and that lane's page table of the 8
// bound (table0, table1..table7 at 11..17: Splash's lane bindings). Every other step is the same per row.
#define HY4_Q8HQ_FN mla_attend_tc_q8hq
#define HY4_Q8HQ_LANE_ARGS                                                                                      \
  device const SplashKvPage *table1 [[buffer(11)]], device const SplashKvPage *table2 [[buffer(12)]],          \
      device const SplashKvPage *table3 [[buffer(13)]], device const SplashKvPage *table4 [[buffer(14)]],      \
      device const SplashKvPage *table5 [[buffer(15)]], device const SplashKvPage *table6 [[buffer(16)]],      \
      device const SplashKvPage *table7 [[buffer(17)]],
#define HY4_Q8HQ_PICK(l) SPLASH_LANE_BINDING(l, table0, table1, table2, table3, table4, table5, table6, table7)
#include "attend_q8hq.h"
#undef HY4_Q8HQ_FN
#undef HY4_Q8HQ_LANE_ARGS
#undef HY4_Q8HQ_PICK
// The reader of a pass whose packed groups were decoded once (names *_q8lg): the 8 bound page tables, then the scratch.
#define HY4_Q8HQ_GATHERED
#define HY4_Q8HQ_FN mla_attend_tc_q8gq
#define HY4_Q8HQ_LANE_ARGS                                                                                      \
  device const SplashKvPage *table1 [[buffer(11)]], device const SplashKvPage *table2 [[buffer(12)]],          \
      device const SplashKvPage *table3 [[buffer(13)]], device const SplashKvPage *table4 [[buffer(14)]],      \
      device const SplashKvPage *table5 [[buffer(15)]], device const SplashKvPage *table6 [[buffer(16)]],      \
      device const SplashKvPage *table7 [[buffer(17)]], device const uint *need [[buffer(18)]],                \
      device const uchar *scratch [[buffer(19)]],
#define HY4_Q8HQ_PICK(l) SPLASH_LANE_BINDING(l, table0, table1, table2, table3, table4, table5, table6, table7)
#include "attend_q8hq.h"
#undef HY4_Q8HQ_GATHERED
#undef HY4_Q8HQ_FN
#undef HY4_Q8HQ_LANE_ARGS
#undef HY4_Q8HQ_PICK
// HY4_LANE_TABLE=1: the lanes' page tables through the dispatch's address table, any width.
#define HY4_Q8HQ_FN mla_attend_tc_q8lt
#define HY4_Q8HQ_LANE_ARGS constant ulong *lane_table [[buffer(11)]],
#define HY4_Q8HQ_PICK(l) reinterpret_cast<device const SplashKvPage *>(lane_table[l])
#include "attend_q8hq.h"
#undef HY4_Q8HQ_FN
#undef HY4_Q8HQ_LANE_ARGS
#undef HY4_Q8HQ_PICK
#define HY4_MLA_Q8HQ(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8hq<tag>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
HY4_MLA_Q8HQ("hy4_mla_attend_tc_q8hq", 0)
HY4_MLA_Q8HQ("hy4_mla_w1_q8hq", 1)
HY4_MLA_Q8HQ("hy4_mla_draft_q8hq", 2)
#undef HY4_MLA_Q8HQ
#define HY4_MLA_Q8L(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8hq<tag, false>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
HY4_MLA_Q8L("hy4_mla_attend_tc_q8l", 0)
HY4_MLA_Q8L("hy4_mla_w1_q8l", 1)
HY4_MLA_Q8L("hy4_mla_draft_q8l", 2)
HY4_MLA_Q8L("hy4_mla_attend_tcw_q8l", 3)
#undef HY4_MLA_Q8L
#define HY4_MLA_Q8L_LANES(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8hq<tag, false, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
HY4_MLA_Q8L_LANES("hy4_mla_attend_tc_q8l_lanes", 0)
HY4_MLA_Q8L_LANES("hy4_mla_w1_q8l_lanes", 1)
HY4_MLA_Q8L_LANES("hy4_mla_attend_tcw_q8l_lanes", 3)
#undef HY4_MLA_Q8L_LANES
// HY4_LANE_TABLE=1: the same lane-batched kernels with the lanes' page tables in one address table.
#define HY4_MLA_Q8L_LT(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8lt<tag, false, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, constant ulong *, uint3, ushort, ushort, ushort);
HY4_MLA_Q8L_LT("hy4_mla_attend_tc_q8l_lanes_lt", 0)
HY4_MLA_Q8L_LT("hy4_mla_w1_q8l_lanes_lt", 1)
HY4_MLA_Q8L_LT("hy4_mla_attend_tcw_q8l_lanes_lt", 3)
#undef HY4_MLA_Q8L_LT
// Readers of the layers whose old pages may be packed (kv_pack.h, HY4_KV_OLD=pack4).
template [[host_name("hy4_mla_attend_tc_q8lp")]] kernel void mla_attend_tc_q8hq<0, false, true, false, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
template [[host_name("hy4_mla_attend_tc_q8lp_lanes")]] kernel void mla_attend_tc_q8hq<0, false, true, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
template [[host_name("hy4_mla_attend_tc_q8lp_lanes_lt")]] kernel void mla_attend_tc_q8lt<0, false, true, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, constant ulong *, uint3, ushort, ushort, ushort);
template [[host_name("hy4_mla_attend_tc_q8lg")]] kernel void mla_attend_tc_q8gq<0, false, true, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const uint *, device const uchar *, uint3, ushort, ushort, ushort);
#define HY4_MLA_Q8LN(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8hq<tag, false, false>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
HY4_MLA_Q8LN("hy4_mla_attend_tc_q8ln", 0)
HY4_MLA_Q8LN("hy4_mla_w1_q8ln", 1)
HY4_MLA_Q8LN("hy4_mla_draft_q8ln", 2)
HY4_MLA_Q8LN("hy4_mla_attend_tcw_q8ln", 3)
#undef HY4_MLA_Q8LN

// 32 heads a product (after Splash's fused-row tiles): a threadgroup of 8 simdgroups per (row, 32 heads),
// where hy4_mla_attend_tc has 4 per 16 heads. Each simdgroup scores 16 keys of a 128-key block for all 32 heads
// (32 x 16 x 32 products) and owns 64 of the 512 latent values in O += P V (32 x 32 x 16 products), so each key
// element is staged and widened once per 32 heads instead of once per 16. Same keys, splits, sink and merge as
// hy4_mla_attend_tc. E = bfloat (BF16 pages) or int8_t (the fork's Format::Int8: scales outside the products, one
// accumulator per tensor, half probabilities P sK / P sV written over the scores). Threadgroup memory: scores
// 16 KB (probabilities alias them), stages 8 x 16 keys x 32 values, slots and scales.
constant constexpr uint kG32Heads = 32;
constant constexpr uint kG32Groups = 8;                       // simdgroups
constant constexpr uint kG32Keys = 16;                        // keys a simdgroup scores in a block
constant constexpr uint kG32Block = kG32Keys * kG32Groups;    // 128
constant constexpr uint kG32PerHead = kG32Groups * 32 / kG32Heads;  // 8 softmax threads a head
constant constexpr uint kG32Span = kG32Block / kG32PerHead;         // 16 keys a softmax thread
constant constexpr uint kG32Own = 2;                                // value slices of 32 a simdgroup

template <typename E>
inline device const uint4 *g32_chunk(SplashKvPageTensors<E> page, uint token, uint d) {
  device const E *src = d < HY4_KV_SLOT ? page.keys + token * HY4_KV_SLOT + d
                                        : page.values + token * HY4_KV_SLOT + (d - HY4_KV_SLOT);
  return reinterpret_cast<device const uint4 *>(src);
}

template <typename E>
kernel void mla_attend_g32(device const float *q_latent [[buffer(0)]],
                           device const Hy4Act *q [[buffer(1)]],
                           device const Hy4RowInfo *rows [[buffer(2)]],
                           device const SplashKvPage *table [[buffer(3)]],
                           device const float *sinks [[buffer(4)]],
                           device float *o_latent [[buffer(5)]],
                           device const SplashLaneRows *lanes [[buffer(6)]],
                           device const uint *selected [[buffer(7)]],
                           device float *part_o [[buffer(8)]],
                           device float2 *part_ml [[buffer(9)]],
                           constant Hy4AttendParams &p [[buffer(10)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
  constexpr bool Q8 = is_same<E, int8_t>::value;
  using P = conditional_t<Q8, half, float>;
  constexpr uint kStageU4 = kG32Keys * kTcStep * sizeof(E) / 16 / 32;  // uint4 a lane a stage: 1 (int8), 2 (bf16)
  threadgroup float scores[kG32Heads * kG32Block];
  threadgroup uint4 stages[kG32Groups][32 * kStageU4];
  threadgroup uint slots[kG32Block];
  threadgroup float key_scale[Q8 ? kG32Block : 1], value_scale[Q8 ? kG32Block : 1];
  threadgroup float scale_by[kG32Heads];
  threadgroup P *probk = reinterpret_cast<threadgroup P *>(scores);
  threadgroup P *probv = probk + (Q8 ? kG32Heads * kG32Block : 0);
  if (p.lane >= HY4_MAX_LANES) return;
  const SplashLaneRows mine = lanes[p.lane];
  if (group.x >= mine.rows || mine.first + mine.rows > HY4_MAX_COMMAND_ROWS) return;
  const uint row = mine.first + group.x, h0 = group.y * kG32Heads;
  const Hy4RowInfo info = rows[row];
  if (info.history > HY4_MAX_HISTORY || popcount(info.ancestors) > 32) return;
  const uint splits = clamp(p.splits, 1u, 64u), split = group.z;
  if (split >= splits) return;
  const uint first_visible = p.window && info.position + 1 > p.window ? min(info.position + 1 - p.window, info.history) : 0;
  const uint lo = max(first_visible, min(p.draft_begin, info.history));
  const bool chosen = p.top && info.position / HY4_INDEX_GROUP > p.top;
  device const uint *groups = selected + ulong(row) * HY4_INDEX_LIST;
  const uint spans = chosen ? HY4_INDEX_LIST * HY4_INDEX_GROUP : info.history - lo;
  const uint keys_seen = spans + popcount(info.ancestors);
  const SplashKvAddressing<1, HY4_KV_SLOT, E> kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);

  constexpr auto ds = matmul2d_descriptor(kG32Heads, kG32Keys, kTcStep, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<ds, execution_simdgroups<1>> op_s;
  constexpr auto dv = matmul2d_descriptor(kG32Heads, kTcStep, kG32Keys, false, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dv, execution_simdgroups<1>> op_v;
  threadgroup E *stage = reinterpret_cast<threadgroup E *>(stages[sg]);
  // A stage: 16 keys x 32 values, key-major; as Kᵀ (values x keys) for S and as V (keys x values) for O.
  tensor<threadgroup E, dextents<int, 2>, tensor_inline> st(stage, dextents<int, 2>{int(kTcStep), int(kG32Keys)},
                                                            array<int, 2>{1, int(kTcStep)});
  auto kb = st.template slice<kTcStep, kG32Keys>(0, 0);
  auto qa = tensor(const_cast<device float *>(q_latent) + (ulong(row) * p.heads + h0) * HY4_Q_LATENT,
                   dextents<int, 2>{int(HY4_Q_LATENT), int(kG32Heads)}, array<int, 2>{1, int(HY4_Q_LATENT)});
  auto qa0 = qa.template slice<kTcStep, kG32Heads>(0, 0);
  tensor<threadgroup P, dextents<int, 2>, tensor_inline> pt(probk, dextents<int, 2>{int(kG32Block), int(kG32Heads)},
                                                            array<int, 2>{1, int(kG32Block)});
  tensor<threadgroup P, dextents<int, 2>, tensor_inline> ptv(probv, dextents<int, 2>{int(kG32Block), int(kG32Heads)},
                                                             array<int, 2>{1, int(kG32Block)});
  auto pa0 = pt.template slice<kG32Keys, kG32Heads>(0, 0);
  auto s_acc = op_s.template get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto s_val = op_s.template get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto o0 = op_v.template get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o1 = op_v.template get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  tc_zero(o0); tc_zero(o1);

  const uint sh = tid / kG32PerHead, part = tid % kG32PerHead;
  float m = split == 0 ? sinks[h0 + sh] : -INFINITY, l = split == 0 ? 1.0f : 0.0f;
  const uint per = (keys_seen + kG32Block * splits - 1) / (kG32Block * splits) * kG32Block;
  const uint first = split * per, end = min(keys_seen, first + per);
  constexpr uint kChunks = HY4_Q_LATENT / kTcStep;  // 18: 9 of K, 9 of V
  // A lane's part of a stage: key lane / 2, half lane % 2 of the 32 values.
  const uint lk = lane / 2, lh = lane % 2;
  threadgroup uint4 *mystage = stages[sg] + lane * kStageU4;

  for (uint base = first; base < end; base += kG32Block) {
    {
      // Lanes 0..15 resolve this simdgroup's 16 keys; every lane then reads its key's slot.
      if (lane < kG32Keys) {
        const uint i = base + sg * kG32Keys + lane;
        uint s = ~0u;
        if (i < end) {
          if (chosen && i < spans) {
            const uint t = groups[i / HY4_INDEX_GROUP] * HY4_INDEX_GROUP + i % HY4_INDEX_GROUP;
            if (t < info.history) s = t;
          } else if (i < spans) {
            s = lo + i;
          } else {
            uint bits = info.ancestors, k = i - spans;
            for (; k; --k) bits &= bits - 1;
            s = info.block_slot + ctz(bits);
          }
        }
        slots[sg * kG32Keys + lane] = s;
        if (Q8) {
          float ks = 0.0f, vs = 0.0f;
          if (s != ~0u) {
            const auto page = kv.page(table[s / SplashKvPageTokens]);
            ks = page.key_scales[s % SplashKvPageTokens];
            vs = page.value_scales[s % SplashKvPageTokens];
          }
          key_scale[sg * kG32Keys + lane] = ks;
          value_scale[sg * kG32Keys + lane] = vs;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint s = slots[sg * kG32Keys + lk];
      const auto pg = kv.page(table[(s == ~0u ? 0u : s) / SplashKvPageTokens]);
      const uint token = s % SplashKvPageTokens;
      tc_zero(s_acc);
      if (Q8) tc_zero(s_val);
      const uint start = lo + base + sg * kG32Keys;
      const bool direct = !chosen && base + (sg + 1) * kG32Keys <= spans &&
                          (start % SplashKvPageTokens + kG32Keys <= SplashKvPageTokens || fullPlane(table, start));
      if (direct) {
        const auto page = kv.page(table[start / SplashKvPageTokens]);
        const uint off = start % SplashKvPageTokens * HY4_KV_SLOT;
        auto kt = tensor(page.keys + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kG32Keys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        auto vt = tensor(page.values + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kG32Keys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        for (uint d0 = 0; d0 < HY4_KV_SLOT; d0 += kTcStep) {
          auto qk = qa.template slice<kTcStep, kG32Heads>(int(d0), 0);
          auto dk = kt.template slice<kTcStep, kG32Keys>(int(d0), 0);
          op_s.run(qk, dk, s_acc);
          auto qv = qa.template slice<kTcStep, kG32Heads>(int(d0 + HY4_KV_SLOT), 0);
          auto dv8 = vt.template slice<kTcStep, kG32Keys>(int(d0), 0);
          if (Q8 && d0 + HY4_KV_SLOT >= HY4_LATENT) op_s.run(qv, dv8, s_val); else op_s.run(qv, dv8, s_acc);
        }
      } else {
        uint4 n[kStageU4];
#pragma unroll
        for (uint u = 0; u < kStageU4; ++u) n[u] = s == ~0u ? uint4(0) : g32_chunk(pg, token, lh * kTcStep / 2)[u];
        for (uint c = 0; c < kChunks; ++c) {
#pragma unroll
          for (uint u = 0; u < kStageU4; ++u) mystage[u] = n[u];
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (c + 1 < kChunks) {
#pragma unroll
            for (uint u = 0; u < kStageU4; ++u)
              n[u] = s == ~0u ? uint4(0) : g32_chunk(pg, token, (c + 1) * kTcStep + lh * kTcStep / 2)[u];
          }
          auto qk = qa.template slice<kTcStep, kG32Heads>(int(c * kTcStep), 0);
          if (Q8 && c * kTcStep >= HY4_LATENT) op_s.run(qk, kb, s_val); else op_s.run(qk, kb, s_acc);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
#pragma unroll
      for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
        if (!s_acc.is_valid_element(e)) continue;
        const auto idx = s_acc.get_multidimensional_index(e);
        const uint key = sg * kG32Keys + uint(idx[0]);
        float v = float(s_acc[e]);
        if (Q8) v = v * key_scale[key] + float(s_val[e]) * value_scale[key];
        scores[uint(idx[1]) * kG32Block + key] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup float *srow = scores + sh * kG32Block + part * kG32Span;
      float w[kG32Span];
      float top = -INFINITY;
      for (uint j = 0; j < kG32Span; ++j) {
        w[j] = srow[j] * p.scale;
        if (slots[part * kG32Span + j] != ~0u) top = max(top, w[j]);
      }
      for (ushort o = 1; o < kG32PerHead; o <<= 1) top = max(top, simd_shuffle_xor(top, o));
      const float next = max(m, top);
      const float correction = m == -INFINITY ? 0.0f : exp(m - next);
      float sum = 0.0f;
      for (uint j = 0; j < kG32Span; ++j) {
        w[j] = slots[part * kG32Span + j] != ~0u ? exp(w[j] - next) : 0.0f;
        sum += w[j];
      }
      for (ushort o = 1; o < kG32PerHead; o <<= 1) sum += simd_shuffle_xor(sum, o);
      l = l * correction + sum;
      m = next;
      if (part == 0) scale_by[sh] = correction;
      if (Q8) threadgroup_barrier(mem_flags::mem_threadgroup);  // half probabilities overwrite other threads' scores
      threadgroup P *krow = probk + sh * kG32Block + part * kG32Span;
      threadgroup P *vrow = probv + sh * kG32Block + part * kG32Span;
      for (uint j = 0; j < kG32Span; ++j) {
        const uint key = part * kG32Span + j;
        if (Q8) { krow[j] = P(w[j] * key_scale[key]); vrow[j] = P(w[j] * value_scale[key]); }
        else krow[j] = P(w[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < o0.get_capacity(); ++e) {
      if (!o0.is_valid_element(e)) continue;
      const float c = scale_by[uint(o0.get_multidimensional_index(e)[1])];
      o0[e] = float(o0[e]) * c; o1[e] = float(o1[e]) * c;
    }
    const uint d0 = sg * kG32Own * kTcStep;
    for (uint g = 0; g < kG32Groups; ++g) {
      const uint s = slots[g * kG32Keys + lk];
      const auto pg = kv.page(table[(s == ~0u ? 0u : s) / SplashKvPageTokens]);
      const uint token = s % SplashKvPageTokens;
      uint4 x[kG32Own][kStageU4];
#pragma unroll
      for (uint j = 0; j < kG32Own; ++j)
#pragma unroll
        for (uint u = 0; u < kStageU4; ++u)
          x[j][u] = s == ~0u ? uint4(0) : g32_chunk(pg, token, d0 + j * kTcStep + lh * kTcStep / 2)[u];
      auto pk = pt.template slice<kG32Keys, kG32Heads>(int(g * kG32Keys), 0);
      auto pkv = ptv.template slice<kG32Keys, kG32Heads>(int(g * kG32Keys), 0);
#define HY4_G32_PV(acc, j)                                                                         \
  {                                                                                                \
    for (uint u = 0; u < kStageU4; ++u) mystage[u] = x[j][u];                                         \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    op_v.run(pk, kb, acc);                                                                         \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
  }
      HY4_G32_PV(o0, 0)
      HY4_G32_PV(o1, 1)
#undef HY4_G32_PV
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (splits > 1 && part == 0) part_ml[(ulong(row) * splits + split) * p.heads + h0 + sh] = float2(m, l);
  if (part == 0) scale_by[sh] = splits > 1 ? 1.0f : 1.0f / l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *out = (splits > 1 ? part_o + ((ulong(row) * splits + split) * p.heads + h0) * HY4_LATENT
                                  : o_latent + (ulong(row) * p.heads + h0) * HY4_LATENT) + sg * kG32Own * kTcStep;
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e) {
    if (!o0.is_valid_element(e)) continue;
    const auto idx = o0.get_multidimensional_index(e);
    const uint h = uint(idx[1]), d = uint(idx[0]);
    const float inv = scale_by[h];
    device float *o = out + ulong(h) * HY4_LATENT + d;
    o[0] = float(o0[e]) * inv;
    o[kTcStep] = float(o1[e]) * inv;
  }
}
#define HY4_MLA_G32(name, E) \
  template [[host_name(name)]] kernel void mla_attend_g32<E>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, uint3, ushort, ushort, ushort);
HY4_MLA_G32("hy4_mla_g32", bfloat)
HY4_MLA_G32("hy4_mla_g32_q8", int8_t)
#undef HY4_MLA_G32

// A decode row's splits combined (hy4_mla_attend_tc): a threadgroup per (row, head), a thread per 4 values.
[[host_name("hy4_mla_merge")]] kernel void mla_merge(device const float *part_o [[buffer(0)]],
                                                     device const float2 *part_ml [[buffer(1)]],
                                                     device float *o_latent [[buffer(2)]],
                                                     constant Hy4MergeParams &p [[buffer(3)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, head = group.y;
  if (row >= p.rows || p.rows > HY4_MAX_COMMAND_ROWS || p.splits > 64) return;
  float top = -INFINITY;
  for (uint s = 0; s < p.splits; ++s) top = max(top, part_ml[(ulong(row) * p.splits + s) * p.heads + head].x);
  float total = 0.0f;
  float4 acc = 0.0f;
  for (uint s = 0; s < p.splits; ++s) {
    const float2 ml = part_ml[(ulong(row) * p.splits + s) * p.heads + head];
    if (ml.x == -INFINITY) continue;
    const float w = exp(ml.x - top);
    total += ml.y * w;
    acc += w * *reinterpret_cast<device const float4 *>(part_o + ((ulong(row) * p.splits + s) * p.heads + head) *
                                                                     HY4_LATENT + 4 * tid);
  }
  *reinterpret_cast<device float4 *>(o_latent + (ulong(row) * p.heads + head) * HY4_LATENT + 4 * tid) = acc / total;
}

}  // namespace hy4
