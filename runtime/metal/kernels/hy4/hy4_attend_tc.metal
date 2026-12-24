#include "activation.h"
// Hy4-flash's latent (MLA) attention with the heads batched on the tensor units (Hy4FlashTarget addAttention): a
// threadgroup per (row, 16 heads) reads each key's 576 values once for all 16 heads, where hy4_mla_attend
// (hy4_core.metal) reads them once per head. Its keys are those hy4_mla_attend sees, in blocks of 128 (32 a
// simdgroup). Queries stay in FP32 and INT8 keys and values carry separate latent and rope scales.
// The online softmax includes the sink in split zero. Half probabilities multiply the INT8 values.
// Scores and output sums stay in FP32.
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

inline bool fullPlane(device const SplashKvPage *table, uint start) {
  if (start % SplashKvPageTokens == 0) return true;
  uint p=start/SplashKvPageTokens;
  // A consecutive page number is sufficient only within one physical
  // extent. Otherwise gather each slot through the original table.
  auto a=table[p], b=table[p+1];
  return (a & SPLASH_KV_PAGE_INDEX_MASK) != SPLASH_KV_PAGE_INDEX_MASK && b==a+1;
}
using TcAddressing8 = SplashKvAddressing<1, HY4_KV_SLOT, int8_t>;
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
// Lane batches run every request of a decode step in one dispatch. The grid covers the packed rows,
// with sixteen heads per group. Each row reads its own page table.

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
#define HY4_MLA_Q8L(name, tag) \
  template [[host_name(name)]] kernel void mla_attend_tc_q8hq<tag>( \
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
  template [[host_name(name)]] kernel void mla_attend_tc_q8hq<tag, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
HY4_MLA_Q8L_LANES("hy4_mla_attend_tc_q8l_lanes", 0)
HY4_MLA_Q8L_LANES("hy4_mla_w1_q8l_lanes", 1)
HY4_MLA_Q8L_LANES("hy4_mla_attend_tcw_q8l_lanes", 3)
#undef HY4_MLA_Q8L_LANES
// Readers of the layers whose old pages may be packed (kv_pack.h, HY4_KV_OLD=pack4).
template [[host_name("hy4_mla_attend_tc_q8lp")]] kernel void mla_attend_tc_q8hq<0, false, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
template [[host_name("hy4_mla_attend_tc_q8lp_lanes")]] kernel void mla_attend_tc_q8hq<0, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, uint3, ushort, ushort, ushort);
template [[host_name("hy4_mla_attend_tc_q8lg")]] kernel void mla_attend_tc_q8gq<0, true, true>( \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *, \
      device const float *, device float *, device const SplashLaneRows *, device const uint *, device float *, \
      device float2 *, constant Hy4AttendParams &, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, device const SplashKvPage *, \
      device const SplashKvPage *, device const uint *, device const uchar *, uint3, ushort, ushort, ushort);
// Keep the FP32 reduction in split order. Constant loop bounds let
// the compiler schedule independent loads ahead of the running sum.
template <uint N>
inline void merge_splits(device const float *part_o, device const float2 *part_ml, device float *o_latent,
                         constant Hy4MergeParams &p, uint row, uint head, uint tid) {
  const uint splits = N ? N : p.splits;
  float top = -INFINITY;
  for (uint s = 0; s < splits; ++s) top = max(top, part_ml[(ulong(row) * splits + s) * p.heads + head].x);
  float total = 0.0f;
  float4 acc = 0.0f;
  for (uint s = 0; s < splits; ++s) {
    const float2 ml = part_ml[(ulong(row) * splits + s) * p.heads + head];
    if (ml.x == -INFINITY) continue;
    const float w = exp(ml.x - top);
    total += ml.y * w;
    acc += w * *reinterpret_cast<device const float4 *>(part_o + ((ulong(row) * splits + s) * p.heads + head) *
                                                                     HY4_LATENT + 4 * tid);
  }
  *reinterpret_cast<device float4 *>(o_latent + (ulong(row) * p.heads + head) * HY4_LATENT + 4 * tid) = acc / total;
}

// A decode row's splits combined (hy4_mla_attend_tc): a threadgroup per (row, head), a thread per 4 values.
[[host_name("hy4_mla_merge")]] kernel void mla_merge(device const float *part_o [[buffer(0)]],
                                                     device const float2 *part_ml [[buffer(1)]],
                                                     device float *o_latent [[buffer(2)]],
                                                     constant Hy4MergeParams &p [[buffer(3)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, head = group.y;
  if (row >= p.rows || p.rows > HY4_MAX_COMMAND_ROWS || p.splits > 64) return;
  if (p.splits == 4) merge_splits<4>(part_o, part_ml, o_latent, p, row, head, tid);
  else if (p.splits == 8) merge_splits<8>(part_o, part_ml, o_latent, p, row, head, tid);
  else if (p.splits == 16) merge_splits<16>(part_o, part_ml, o_latent, p, row, head, tid);
  else merge_splits<0>(part_o, part_ml, o_latent, p, row, head, tid);
}

}  // namespace hy4
