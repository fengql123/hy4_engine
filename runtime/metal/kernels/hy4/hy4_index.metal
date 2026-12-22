// Hy4-flash's compressed indexer on its DSA layers (hy4_abi.h, "compressed indexer"; HF
// HYV4FlashCompressedIndexer): the groups' pooled keys into the KV pages' index plane, a row's scores of them, the
// groups it attends, and a decode lane's commit of its accepted path.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"

using namespace metal;

namespace hy4_index {

constant constexpr uint kDim = HY4_INDEX_DIM;
constant constexpr uint kGroup = HY4_INDEX_GROUP;
constant constexpr uint kHeads = HY4_INDEX_HEADS;
constant constexpr uint kPageGroups = SplashKvPageTokens / kGroup;
constant constexpr uint kNope = kDim - HY4_ROPE_DIMS;  // a key's and a query's trailing 64 dims rotate

// The key of group `group` in a lane's index: its page's index entry, the layer's index `offset` bytes into the
// plane the entry names (as the shared block indexer's, kernels/shared/block_indexer.metal).
inline device bfloat *group_key(device const SplashKvPage *table, uint offset, uint group) {
  const SplashKvPage entry = table[group / kPageGroups];
  const uint index = splash_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(splash_kv_extent(entry, index) + offset) +
         (ulong(index) * kPageGroups + group % kPageGroups) * kDim;
}

// The sum over a threadgroup of kDim threads (4 simdgroups).
inline float group_sum(float value, threadgroup float *scratch, uint simd, uint lane) {
  value = simd_sum(value);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simd] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

// Thread d of kDim: the key of the group whose tokens' keys `tokens` holds (slot by slot), its first token at
// `position`, from the layer's pooling weights `w` (HY4_INDEX_POOL_FLOATS), into `out`. In fp32 as HF pools:
// values and gates, softmax over the slots, the weighted sum, key_norm; rounded to bf16, then the trailing dims
// rotated in fp32 (pairs 2i, 2i + 1 by frequency i) and rounded again.
inline void pool(threadgroup const float (*tokens)[kDim], device const float *w, uint position, float eps,
                 device const float *inverse_frequencies, device bfloat *out, threadgroup float *scratch,
                 threadgroup float *rotated, uint d, uint simd, uint lane) {
  device const float *wv = w + ulong(d) * kDim;
  device const float *wg = w + kDim * kDim + ulong(d) * kDim;
  device const float *ape = w + 2 * kDim * kDim;
  device const float *norm = ape + kGroup * kDim;
  float v[kGroup], g[kGroup];
  for (uint j = 0; j < kGroup; ++j) v[j] = g[j] = 0.0f;
  for (uint e = 0; e < kDim; e += 4) {
    const float4 a = *reinterpret_cast<device const float4 *>(wv + e);
    const float4 b = *reinterpret_cast<device const float4 *>(wg + e);
    for (uint j = 0; j < kGroup; ++j) {
      const float4 t = float4(tokens[j][e], tokens[j][e + 1], tokens[j][e + 2], tokens[j][e + 3]);
      v[j] += dot(a, t);
      g[j] += dot(b, t);
    }
  }
  float top = -INFINITY;
  for (uint j = 0; j < kGroup; ++j) {
    g[j] += ape[j * kDim + d];
    top = max(top, g[j]);
  }
  float total = 0.0f;
  for (uint j = 0; j < kGroup; ++j) {
    g[j] = exp(g[j] - top);
    total += g[j];
  }
  float pooled = 0.0f;
  for (uint j = 0; j < kGroup; ++j) pooled += v[j] * (g[j] / total);
  const float inverse = rsqrt(group_sum(pooled * pooled, scratch, simd, lane) / float(kDim) + eps);
  const float key = float(bfloat(norm[d] * (pooled * inverse)));
  rotated[d] = key;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = key;
  if (d >= kNope) {
    const uint pair = (d - kNope) / 2;
    const float angle = float(position) * inverse_frequencies[pair];
    const float c = precise::cos(angle), s = precise::sin(angle);
    result = (d - kNope) % 2 == 0 ? key * c - rotated[d + 1] * s : key * c + rotated[d - 1] * s;
  }
  out[d] = bfloat(result);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// A score as an order key: the larger score's the larger, 31 bits (the select's radix runs below the sign), 0
// below every score.
inline uint order_key(float score) {
  const uint bits = as_type<uint>(score);
  return (score >= 0.0f ? (bits | 0x80000000u) : ~bits) >> 1;
}

} // namespace hy4_index

using namespace hy4_index;

// A threadgroup of kDim threads a group a prompt sequence's rows of the tile complete (Hy4IndexPoolParams).
[[host_name("hy4_index_pool")]] kernel void index_pool(device const bfloat *keys [[buffer(0)]],
                                                       device const bfloat *pending [[buffer(1)]],
                                                       device const float *weights [[buffer(2)]],
                                                       device const float *inverse_frequencies [[buffer(3)]],
                                                       device const SplashKvPage *table [[buffer(4)]],
                                                       constant Hy4IndexPoolParams &p [[buffer(5)]],
                                                       uint group [[threadgroup_position_in_grid]],
                                                       uint d [[thread_index_in_threadgroup]],
                                                       uint simd [[simdgroup_index_in_threadgroup]],
                                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tokens[kGroup][kDim];
  threadgroup float scratch[4];
  threadgroup float rotated[kDim];
  if (group >= p.groups) return;
  const uint g = p.first_group + group;
  for (uint j = 0; j < kGroup; ++j) {
    const uint position = g * kGroup + j;
    tokens[j][d] = float(position >= p.first_position
                             ? keys[ulong(p.key_row + position - p.first_position) * kDim + d]
                             : pending[j * kDim + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  pool(tokens, weights, g * kGroup, p.eps, inverse_frequencies, group_key(table, p.index_offset, g), scratch, rotated,
       d, simd, lane);
}

// One threadgroup of kDim threads: a prompt sequence's pending keys after its rows (Hy4IndexPendingParams), in
// place when its pending keys before and after are one buffer (a token keeps its slot).
[[host_name("hy4_index_pending")]] kernel void index_pending(device const bfloat *keys [[buffer(0)]],
                                                             device const bfloat *pending_in [[buffer(1)]],
                                                             device bfloat *pending_out [[buffer(2)]],
                                                             constant Hy4IndexPendingParams &p [[buffer(3)]],
                                                             uint d [[thread_index_in_threadgroup]]) {
  for (uint position = p.end / kGroup * kGroup; position < p.end; ++position) {
    const uint j = position % kGroup;
    pending_out[j * kDim + d] = position >= p.first_position
                                    ? keys[ulong(p.key_row + position - p.first_position) * kDim + d]
                                    : pending_in[j * kDim + d];
  }
}

// Lane-batched pool (HY4_LANE_BATCH): one threadgroup of kDim threads a group any lane of a decode step completes,
// items[group] = (lane, group, the lane's committed tokens, its first row); that lane's pending keys and index table of
// the 8 bound of each (Splash's lane bindings). The same pooling as hy4_index_pool.
[[host_name("hy4_index_pool_lanes")]] kernel void index_pool_lanes(device const bfloat *keys [[buffer(0)]],
    device const float *weights [[buffer(1)]], device const float *inverse_frequencies [[buffer(2)]],
    device const uint4 *items [[buffer(3)]], constant Hy4LaneIndexParams &p [[buffer(4)]],
    device const bfloat *pending0 [[buffer(5)]], device const bfloat *pending1 [[buffer(6)]],
    device const bfloat *pending2 [[buffer(7)]], device const bfloat *pending3 [[buffer(8)]],
    device const bfloat *pending4 [[buffer(9)]], device const bfloat *pending5 [[buffer(10)]],
    device const bfloat *pending6 [[buffer(11)]], device const bfloat *pending7 [[buffer(12)]],
    device const SplashKvPage *table0 [[buffer(13)]], device const SplashKvPage *table1 [[buffer(14)]],
    device const SplashKvPage *table2 [[buffer(15)]], device const SplashKvPage *table3 [[buffer(16)]],
    device const SplashKvPage *table4 [[buffer(17)]], device const SplashKvPage *table5 [[buffer(18)]],
    device const SplashKvPage *table6 [[buffer(19)]], device const SplashKvPage *table7 [[buffer(20)]],
    uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tokens[kGroup][kDim];
  threadgroup float scratch[4];
  threadgroup float rotated[kDim];
  if (group >= p.items) return;
  const uint4 item = items[group];
  if (item.x >= HY4_MAX_LANES) return;
  device const bfloat *pending =
      SPLASH_LANE_BINDING(item.x, pending0, pending1, pending2, pending3, pending4, pending5, pending6, pending7);
  device const SplashKvPage *table =
      SPLASH_LANE_BINDING(item.x, table0, table1, table2, table3, table4, table5, table6, table7);
  const uint g = item.y, first_position = item.z, key_row = item.w;
  for (uint j = 0; j < kGroup; ++j) {
    const uint position = g * kGroup + j;
    tokens[j][d] = float(position >= first_position ? keys[ulong(key_row + position - first_position) * kDim + d]
                                                    : pending[j * kDim + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  pool(tokens, weights, g * kGroup, p.eps, inverse_frequencies, group_key(table, p.index_offset, g), scratch, rotated,
       d, simd, lane);
}

// Lane-batched pending keys (HY4_LANE_BATCH): one threadgroup of kDim threads an item = (lane, j, through, committed):
// the lane's pending keys through position `through` (its first row lanes[lane].first) into its j-th pending copy
// (out + j * p.out_stride); as hy4_index_pending.
[[host_name("hy4_index_pending_lanes")]] kernel void index_pending_lanes(device const bfloat *keys [[buffer(0)]],
    device const SplashLaneRows *lanes [[buffer(1)]], device const uint4 *items [[buffer(2)]],
    constant Hy4LaneIndexParams &p [[buffer(3)]],
    device const bfloat *in0 [[buffer(4)]], device const bfloat *in1 [[buffer(5)]], device const bfloat *in2 [[buffer(6)]],
    device const bfloat *in3 [[buffer(7)]], device const bfloat *in4 [[buffer(8)]], device const bfloat *in5 [[buffer(9)]],
    device const bfloat *in6 [[buffer(10)]], device const bfloat *in7 [[buffer(11)]],
    device bfloat *out0 [[buffer(12)]], device bfloat *out1 [[buffer(13)]], device bfloat *out2 [[buffer(14)]],
    device bfloat *out3 [[buffer(15)]], device bfloat *out4 [[buffer(16)]], device bfloat *out5 [[buffer(17)]],
    device bfloat *out6 [[buffer(18)]], device bfloat *out7 [[buffer(19)]],
    uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  if (group >= p.items) return;
  const uint4 item = items[group];
  if (item.x >= HY4_MAX_LANES) return;
  device const bfloat *pending_in = SPLASH_LANE_BINDING(item.x, in0, in1, in2, in3, in4, in5, in6, in7);
  device bfloat *pending_out =
      SPLASH_LANE_BINDING(item.x, out0, out1, out2, out3, out4, out5, out6, out7) + ulong(item.y) * p.out_stride;
  const uint end = item.z, first_position = item.w, key_row = lanes[item.x].first;
  for (uint position = end / kGroup * kGroup; position < end; ++position) {
    const uint j = position % kGroup;
    pending_out[j * kDim + d] = position >= first_position
                                    ? keys[ulong(key_row + position - first_position) * kDim + d]
                                    : pending_in[j * kDim + d];
  }
}

// HY4_LANE_TABLE=1: hy4_index_pool_lanes with the lanes' pending keys and index tables reached through the
// dispatch's address table (lane_table[lane] the pending keys, lane_table[HY4_MAX_LANES + lane] the index table).
[[host_name("hy4_index_pool_lanes_lt")]] kernel void index_pool_lanes_lt(device const bfloat *keys [[buffer(0)]],
    device const float *weights [[buffer(1)]], device const float *inverse_frequencies [[buffer(2)]],
    device const uint4 *items [[buffer(3)]], constant Hy4LaneIndexParams &p [[buffer(4)]],
    constant ulong *lane_table [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tokens[kGroup][kDim];
  threadgroup float scratch[4];
  threadgroup float rotated[kDim];
  if (group >= p.items) return;
  const uint4 item = items[group];
  if (item.x >= HY4_MAX_LANES) return;
  device const bfloat *pending = reinterpret_cast<device const bfloat *>(lane_table[item.x]);
  device const SplashKvPage *table = reinterpret_cast<device const SplashKvPage *>(lane_table[HY4_MAX_LANES + item.x]);
  const uint g = item.y, first_position = item.z, key_row = item.w;
  for (uint j = 0; j < kGroup; ++j) {
    const uint position = g * kGroup + j;
    tokens[j][d] = float(position >= first_position ? keys[ulong(key_row + position - first_position) * kDim + d]
                                                    : pending[j * kDim + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  pool(tokens, weights, g * kGroup, p.eps, inverse_frequencies, group_key(table, p.index_offset, g), scratch, rotated,
       d, simd, lane);
}

// HY4_LANE_TABLE=1: hy4_index_pending_lanes with lane_table[lane] the lane's pending keys in and
// lane_table[HY4_MAX_LANES + lane] its pending copies out.
[[host_name("hy4_index_pending_lanes_lt")]] kernel void index_pending_lanes_lt(device const bfloat *keys [[buffer(0)]],
    device const SplashLaneRows *lanes [[buffer(1)]], device const uint4 *items [[buffer(2)]],
    constant Hy4LaneIndexParams &p [[buffer(3)]], constant ulong *lane_table [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  if (group >= p.items) return;
  const uint4 item = items[group];
  if (item.x >= HY4_MAX_LANES) return;
  device const bfloat *pending_in = reinterpret_cast<device const bfloat *>(lane_table[item.x]);
  device bfloat *pending_out =
      reinterpret_cast<device bfloat *>(lane_table[HY4_MAX_LANES + item.x]) + ulong(item.y) * p.out_stride;
  const uint end = item.z, first_position = item.w, key_row = lanes[item.x].first;
  for (uint position = end / kGroup * kGroup; position < end; ++position) {
    const uint j = position % kGroup;
    pending_out[j * kDim + d] = position >= first_position
                                    ? keys[ulong(key_row + position - first_position) * kDim + d]
                                    : pending_in[j * kDim + d];
  }
}

// Threadgroup (32 groups, 4 rows of the batch) of 128 threads, simdgroup r a row and lane b a group: the row's
// score of the group, sum over the heads of w_h relu(q_h . k_g) in fp32, for each group before the row's own
// (only a row past `top` groups scores), as an order key; 0 for a group its history does not hold complete (a
// verify row's past its anchor's).
constant constexpr uint kScoreRows = 4;
constant constexpr uint kScoreGroups = 32;
[[host_name("hy4_index_score")]] kernel void index_score(device const bfloat *query [[buffer(0)]],
                                                         device const bfloat *head_weights [[buffer(1)]],
                                                         device const Hy4RowInfo *rows [[buffer(2)]],
                                                         device const SplashLaneRows *lanes [[buffer(3)]],
                                                         device const SplashKvPage *table [[buffer(4)]],
                                                         device uint *scores [[buffer(5)]],
                                                         constant Hy4IndexScoreParams &p [[buffer(6)]],
                                                         uint2 tile [[threadgroup_position_in_grid]],
                                                         uint tid [[thread_index_in_threadgroup]],
                                                         uint simd [[simdgroup_index_in_threadgroup]],
                                                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat q[kScoreRows][kHeads * kDim];
  threadgroup float w[kScoreRows][kHeads];
  threadgroup bfloat key_t[kDim][kScoreGroups];
  threadgroup uint info[kScoreRows][3];  // its own group (0: it scores none), groups its history holds, its row
  const SplashLaneRows mine = lanes[p.lane];
  const uint g0 = tile.x * kScoreGroups, r0 = tile.y * kScoreRows;
  if (tid < kScoreRows) {
    const uint k = p.row0 + r0 + tid;
    uint own = 0, held = 0, row = 0;
    if (r0 + tid < HY4_INDEX_SCORE_ROWS && k < mine.rows) {
      row = mine.first + k;
      const Hy4RowInfo i = rows[row];
      own = i.position / kGroup;
      held = min(own, i.history / kGroup);
      if (own <= p.top) own = 0;
    }
    info[tid][0] = own;
    info[tid][1] = held;
    info[tid][2] = row;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint most = 0, most_held = 0;
  for (uint r = 0; r < kScoreRows; ++r) {
    most = max(most, info[r][0]);
    if (info[r][0]) most_held = max(most_held, info[r][1]);
  }
  if (g0 >= most) return;
  for (uint i = tid; i < kScoreRows * kHeads * kDim; i += 128) {
    const uint r = i / (kHeads * kDim), c = i % (kHeads * kDim);
    q[r][c] = info[r][0] ? query[ulong(info[r][2]) * kHeads * kDim + c] : bfloat(0.0f);
  }
  if (tid < kScoreRows * kHeads) {
    const uint r = tid / kHeads, h = tid % kHeads;
    w[r][h] = info[r][0] ? float(head_weights[ulong(info[r][2]) * kHeads + h]) * p.scale : 0.0f;
  }
  for (uint i = tid; i < kScoreGroups * kDim; i += 128) {
    const uint b = i / kDim, e = i % kDim, g = g0 + b;
    key_t[e][b] = g < most_held ? group_key(table, p.index_offset, g)[e] : bfloat(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r = simd, g = g0 + lane;
  const uint own = info[r][0], held = info[r][1];
  if (!own || g >= own) return;
  uint key = 0;
  if (g < held) {
    float score = 0.0f;
    for (uint h = 0; h < kHeads; ++h) {
      threadgroup const bfloat *qh = q[r] + h * kDim;
      float product = 0.0f;
      for (uint e = 0; e < kDim; ++e) product += float(qh[e]) * float(key_t[e][lane]);
      score += w[r][h] * max(product, 0.0f);
    }
    key = order_key(score);
  }
  scores[ulong(r0 + r) * p.score_stride + g] = key;
}

// Each thread scores one row and one complete group. Read all sixteen
// query heads directly from the full eight-row prompt batch. Only the
// pooled keys and the unweighted FP32 products need threadgroup memory.
// Partial prefill batches use index_score above. Decode uses a separate selector.
[[host_name("hy4_index_score_prefill")]]
kernel void index_score_prefill(device const bfloat *query [[buffer(0)]],
                                device const bfloat *head_weights [[buffer(1)]],
                                device const Hy4RowInfo *rows [[buffer(2)]],
                                device const SplashLaneRows *lanes [[buffer(3)]],
                                device const SplashKvPage *table [[buffer(4)]],
                                device uint *scores [[buffer(5)]],
                                constant Hy4IndexScoreParams &p [[buffer(6)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr ushort M = kHeads * HY4_INDEX_SCORE_ROWS, N = HY4_INDEX_TILE_GROUPS, D = kDim;
  constexpr uint chunks = D / 8, threads = 128;
  static_assert(HY4_INDEX_SCORE_ROWS * N == threads && D % 8 == 0);
  alignas(16) threadgroup bfloat keys[N * D];
  threadgroup float dots[M * N];
  const uint first = lanes[p.lane].first + p.row0, g0 = tile.x * N;
  const Hy4RowInfo last = rows[first + HY4_INDEX_SCORE_ROWS - 1];

  // Prompt positions grow by one. The last row covers every earlier row's keys.
  for (uint i = tid; i < N * chunks; i += threads) {
    const uint g = g0 + i / chunks;
    uint4 data = 0;
    if (g < last.position / kGroup)
      data = reinterpret_cast<device const uint4 *>(group_key(table, p.index_offset, g))[i % chunks];
    reinterpret_cast<threadgroup uint4 *>(keys)[i] = data;
  }
  auto qt = tensor(const_cast<device bfloat *>(query) + first * kHeads * D,
                   dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto kt = tensor(keys, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(dots, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto qa = qt.slice<D, M>(0, 0);
  auto kb = kt.slice<D, N>(0, 0);
  constexpr auto desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> product;
  auto d = product.get_destination_cooperative_tensor<decltype(qa), decltype(kb), float>();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  product.run(qa, kb, d);
  d.store(pt.slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r = tid / N, g = g0 + tid % N;
  if (g >= rows[first + r].position / kGroup) return;
  // Preserve the order of the learned weights and the rectified products.
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h) {
    const float w = float(head_weights[(first + r) * kHeads + h]) * p.scale;
    score += w * max(dots[(r * kHeads + h) * N + tid % N], 0.0f);
  }
  scores[ulong(r) * p.score_stride + g] = order_key(score);
}

// Each complete query brings 16 contiguous 128-element heads. All of them reuse
// one block of paged keys. Head reduction (including ReLU) is in increasing head
// order. Only the dot products go through the FP32 cooperative accumulator.
using namespace mpp::tensor_ops;
template <ushort R, ushort B>
inline void score_decode(device const bfloat *q, device const bfloat *weights,
                         device const Hy4RowInfo *rows, device const SplashLaneRows *lanes,
                         device const SplashKvPage *table, device uint *scores,
                         constant Hy4IndexScoreParams &p, uint block, uint tid,
                         threadgroup bfloat *keys, threadgroup float *dots, uint first) {
  // One complete 16-head row per product at odd counts. A second
  // query row may be outside this lane or beyond the live buffer.
  constexpr ushort M = R % 2 ? 16 : 32;
  constexpr ushort rowsPerProduct = M / kHeads;
  constexpr ushort chunks = kDim / 8;
  constexpr ushort threads = 128;
  const uint g0 = block * B;
  // Verification rows can belong to sibling paths. The last row need
  // not have the longest prefix. Bound shared loads by the live union,
  // then apply each row's own causal bounds to its scores below.
  uint held = 0, most = 0;
#pragma unroll
  for (ushort i = 0; i < R; ++i) {
    const auto info = rows[first + i];
    const uint own = info.position / kGroup;
    if (own > p.top) {
      most = max(most, own);
      held = max(held, min(own, info.history / kGroup));
    }
  }
  if (g0 >= most) return;
  for (uint i = tid; i < B * chunks; i += threads) {
    const uint g = g0 + i / chunks;
    uint4 v = 0;
    if (g < held)
      v = reinterpret_cast<device const uint4 *>(group_key(table, p.index_offset, g))[i % chunks];
    reinterpret_cast<threadgroup uint4 *>(keys)[i] = v;
  }

  auto b = tensor(keys, dextents<int, 2>{int(kDim), B}, array<int, 2>{1, int(kDim)});
  auto c = tensor(dots, dextents<int, 2>{B, M}, array<int, 2>{1, B});
  const auto kb = b.slice<kDim, B>(0, 0);
  for (uint offset = 0; offset < R; offset += rowsPerProduct) {
    auto a = tensor(const_cast<device bfloat *>(q) + (first + offset) * kHeads * kDim,
                    dextents<int, 2>{int(kDim), M}, array<int, 2>{1, int(kDim)});
    auto qa = a.slice<kDim, M>(0, 0);
    constexpr auto desc = matmul2d_descriptor(M, B, kDim, false, true, false,
                                             matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> product;
    auto d = product.template get_destination_cooperative_tensor<decltype(qa), decltype(kb), float>();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    product.run(qa, kb, d);
    d.store(c.slice<B, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tid / B, col = tid % B, g = g0 + col;
    if (r < rowsPerProduct) {
      const uint row = first + offset + r;
      const auto info = rows[row];
      if (info.position / kGroup > p.top && g < info.position / kGroup) {
        uint key = 0;
        if (g < info.history / kGroup) {
          float sum = 0.0f;
          for (uint j = 0; j < kHeads; ++j) {
            float w = float(weights[row * kHeads + j]) * p.scale;
            sum += w * max(dots[(r * kHeads + j) * B + col], 0.0f);
          }
          key = order_key(sum);
        }
        scores[ulong(offset + r) * p.score_stride + g] = key;
      }
    }
  }
}
#define INDEX_STEP(R, B) \
[[host_name("p1_index_step_" #R)]] kernel void index_step_##R( \
    device const bfloat *query [[buffer(0)]], device const bfloat *weights [[buffer(1)]], \
    device const Hy4RowInfo *rows [[buffer(2)]], device const SplashLaneRows *lanes [[buffer(3)]], \
    device const SplashKvPage *table [[buffer(4)]], device uint *scores [[buffer(5)]], \
    constant Hy4IndexScoreParams &p [[buffer(6)]], uint block [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
  alignas(16) threadgroup bfloat keys[B * kDim]; \
  threadgroup float dots[(R % 2 ? 16 : 32) * B]; \
  score_decode<R, B>(query, weights, rows, lanes, table, scores, p, block, tid, keys, dots, \
                     lanes[p.lane].first + p.row0); \
} \
/* Lane-batched (HY4_LANE_BATCH): every R-row batch of the step's lanes in one dispatch, grid (blocks, batches); batch \
   group.y = items[group.y] (lane, row0, rows, groups); its lane's index table of the 8 bound; its scores at its rows \
   of the step (score rows = packed rows). */ \
[[host_name("p1_index_step_" #R "_lanes")]] kernel void index_step_lanes_##R( \
    device const bfloat *query [[buffer(0)]], device const bfloat *weights [[buffer(1)]], \
    device const Hy4RowInfo *rows [[buffer(2)]], device const SplashLaneRows *lanes [[buffer(3)]], \
    device const SplashKvPage *table0 [[buffer(4)]], device uint *scores [[buffer(5)]], \
    constant Hy4IndexScoreParams &p [[buffer(6)]], device const uint4 *items [[buffer(7)]], \
    device const SplashKvPage *table1 [[buffer(8)]], device const SplashKvPage *table2 [[buffer(9)]], \
    device const SplashKvPage *table3 [[buffer(10)]], device const SplashKvPage *table4 [[buffer(11)]], \
    device const SplashKvPage *table5 [[buffer(12)]], device const SplashKvPage *table6 [[buffer(13)]], \
    device const SplashKvPage *table7 [[buffer(14)]], uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
  alignas(16) threadgroup bfloat keys[B * kDim]; \
  threadgroup float dots[(R % 2 ? 16 : 32) * B]; \
  const uint4 item = items[group.y]; \
  if (item.x >= HY4_MAX_LANES) return; \
  device const SplashKvPage *table = \
      SPLASH_LANE_BINDING(item.x, table0, table1, table2, table3, table4, table5, table6, table7); \
  const uint first = lanes[item.x].first + item.y; \
  score_decode<R, B>(query, weights, rows, lanes, table, scores + ulong(first) * p.score_stride, p, group.x, tid, keys, \
                     dots, first); \
} \
/* HY4_LANE_TABLE=1: the same with the lanes' index tables in the dispatch's address table at 8. */ \
[[host_name("p1_index_step_" #R "_lanes_lt")]] kernel void index_step_lanes_lt_##R( \
    device const bfloat *query [[buffer(0)]], device const bfloat *weights [[buffer(1)]], \
    device const Hy4RowInfo *rows [[buffer(2)]], device const SplashLaneRows *lanes [[buffer(3)]], \
    device const SplashKvPage *table0 [[buffer(4)]], device uint *scores [[buffer(5)]], \
    constant Hy4IndexScoreParams &p [[buffer(6)]], device const uint4 *items [[buffer(7)]], \
    constant ulong *lane_table [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
  alignas(16) threadgroup bfloat keys[B * kDim]; \
  threadgroup float dots[(R % 2 ? 16 : 32) * B]; \
  const uint4 item = items[group.y]; \
  if (item.x >= HY4_MAX_LANES) return; \
  device const SplashKvPage *table = reinterpret_cast<device const SplashKvPage *>(lane_table[item.x]); \
  const uint first = lanes[item.x].first + item.y; \
  score_decode<R, B>(query, weights, rows, lanes, table, scores + ulong(first) * p.score_stride, p, group.x, tid, keys, \
                     dots, first); \
}
INDEX_STEP(1, 64)
INDEX_STEP(2, 64)
INDEX_STEP(3, 64)
INDEX_STEP(4, 64)
INDEX_STEP(5, 64)
INDEX_STEP(6, 64)
INDEX_STEP(7, 64)
INDEX_STEP(8, 64)
#undef INDEX_STEP

// A threadgroup a row of the batch: the top `top` of its groups before its own by score (ties to the earlier
// group), ascending, then its own group, into its selection. A radix select of the top-th highest order key, as
// the shared block indexer's (kernels/shared/block_indexer.metal, indexer_select_row): kSelectBits a pass from
// the highest bit, the first pass's threshold bin gathered into threadgroup memory when small enough; then each
// simdgroup lists a run of 32-group words, the earliest of the keys equal to the threshold first.
constant constexpr uint kSelectBits = 11;
constant constexpr uint kSelectThreads = 1024;
constant constexpr uint kSelectSimdgroups = kSelectThreads / 32;
constant constexpr uint kCandidates = 4096;

struct Hy4SelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint candidates[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectSimdgroups];
  uint taken_counts[kSelectSimdgroups];
  uint threshold[3];
};

inline void select_threshold(threadgroup Hy4SelectScratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  constexpr uint kRun = (1u << kSelectBits) / kSelectThreads;
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1 - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) x.simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += x.simd_counts[g];
  if (above < wanted && above + local >= wanted)
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold[0] = bins - 1 - (tid * kRun + j);
        x.threshold[1] = wanted - above;
        x.threshold[2] = run[j] == wanted - above;
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Lanes (hy4_index_select_lanes, HY4_LANE_BATCH): grid (HY4_INDEX_SCORE_ROWS, batches), every batch of the step's
// lanes in one dispatch (items: lane, row0, rows, groups); a row's scores at its row of the step.
template <bool Lanes>
kernel void index_select_t(device const uint *scores [[buffer(0)]],
                                                           device const Hy4RowInfo *rows [[buffer(1)]],
                                                           device const SplashLaneRows *lanes [[buffer(2)]],
                                                           device uint *selected [[buffer(3)]],
                                                           constant Hy4IndexSelectParams &p [[buffer(4)]],
                                                           device const uint4 *items [[buffer(5)]],
                                                           uint2 group [[threadgroup_position_in_grid]],
                                                           uint tid [[thread_index_in_threadgroup]],
                                                           uint lane [[thread_index_in_simdgroup]],
                                                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup Hy4SelectScratch x;
  constexpr uint kBins = 1u << kSelectBits;
  const uint r = group.x;
  uint row, score_row;
  if constexpr (Lanes) {
    const uint4 item = items[group.y];
    if (item.x >= HY4_MAX_LANES || r >= HY4_INDEX_SCORE_ROWS || r >= item.z) return;
    row = lanes[item.x].first + item.y + r;
    score_row = row;
  } else {
    const SplashLaneRows mine = lanes[p.lane];
    const uint k = p.row0 + r;
    if (r >= HY4_INDEX_SCORE_ROWS || k >= mine.rows) return;
    row = mine.first + k;
    score_row = r;
  }
  const uint complete = rows[row].position / kGroup;
  if (complete <= p.top) return;
  device const uint *s = scores + ulong(score_row) * p.score_stride;
  device uint *out = selected + ulong(row) * HY4_INDEX_LIST;
  uint prefix = 0, prefix_mask = 0, wanted = p.top;
  bool gathered = false, all = false;
  for (int high = 30; high >= 0 && !all; high -= int(kSelectBits)) {
    const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < kBins; i += kSelectThreads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gathered) {
      const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
      for (uint i = tid; i < count; i += kSelectThreads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = s[b];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    select_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold[0] << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold[1];
    all = x.threshold[2];
    if (high == 30 && !all &&
        atomic_load_explicit(&x.histogram[x.threshold[0]], memory_order_relaxed) <= kCandidates) {
      if (tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = s[b];
        if ((v & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v;
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Each simdgroup's run of words: how many equal to the threshold come before it (unless all are taken), how
  // many it takes, then its groups at their places.
  const uint words = (complete + 31) / 32;
  const uint per = (words + kSelectSimdgroups - 1) / kSelectSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  const uint below = (1u << lane) - 1u;
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < complete && (s[b] & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += x.simd_counts[g];
  }
  uint taken = 0;
  for (uint w = w0, seen = before; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? s[b] & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take = (b < complete && v > prefix) || (equal && (all || seen + popcount(equals & below) < wanted));
    taken += popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(take))));
    seen += popcount(equals);
  }
  if (lane == 0) x.taken_counts[sg] = taken;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint place = 0;
  for (uint g = 0; g < sg; ++g) place += x.taken_counts[g];
  for (uint w = w0, seen = before; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? s[b] & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take = (b < complete && v > prefix) || (equal && (all || seen + popcount(equals & below) < wanted));
    const uint takes = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (take && place + popcount(takes & below) < p.top) out[place + popcount(takes & below)] = b;
    place += popcount(takes);
    seen += popcount(equals);
  }
  if (tid == 0) out[p.top] = complete;
}
#define HY4_INDEX_SELECT(name, lanes) \
  template [[host_name(name)]] kernel void index_select_t<lanes>(device const uint *, device const Hy4RowInfo *, \
      device const SplashLaneRows *, device uint *, constant Hy4IndexSelectParams &, device const uint4 *, uint2, uint, \
      uint, uint);
HY4_INDEX_SELECT("hy4_index_select", false)
HY4_INDEX_SELECT("hy4_index_select_lanes", true)
#undef HY4_INDEX_SELECT

// A threadgroup of kDim threads a DSA layer (its place among them) of a decode lane (Hy4IndexCommitParams): its
// pending keys before the step, then its accepted path's rows' keys at their slots, each row that ends a group
// pooling it into the index; the pending keys after into its state.
[[host_name("hy4_index_commit")]] kernel void index_commit(device const bfloat *keys [[buffer(0)]],
                                                           device const Hy4RowInfo *rows [[buffer(1)]],
                                                           device const SplashLaneRows *lanes [[buffer(2)]],
                                                           device const uint *paths [[buffer(3)]],
                                                           device const bfloat *pending_in [[buffer(4)]],
                                                           device bfloat *pending_out [[buffer(5)]],
                                                           device const float *weights [[buffer(6)]],
                                                           device const float *inverse_frequencies [[buffer(7)]],
                                                           device const SplashKvPage *table [[buffer(8)]],
                                                           constant Hy4IndexCommitParams &p [[buffer(9)]],
                                                           uint layer [[threadgroup_position_in_grid]],
                                                           uint d [[thread_index_in_threadgroup]],
                                                           uint simd [[simdgroup_index_in_threadgroup]],
                                                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tokens[kGroup][kDim];
  threadgroup float scratch[4];
  threadgroup float rotated[kDim];
  const SplashLaneRows mine = lanes[p.lane];
  const uint committed = rows[mine.first].history;
  device const bfloat *in = pending_in + ulong(layer) * kGroup * kDim;
  device bfloat *out = pending_out + ulong(layer) * kGroup * kDim;
  device const float *w = weights + ulong(layer) * HY4_INDEX_POOL_FLOATS;
  for (uint j = 0; j < kGroup; ++j) tokens[j][d] = float(in[j * kDim + d]);
  uint depth = 0;
  for (uint bits = paths[p.lane]; bits; bits &= bits - 1, ++depth) {
    const uint row = mine.first + ctz(bits), position = committed + depth;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tokens[position % kGroup][d] = float(keys[(ulong(layer) * p.key_rows + row) * kDim + d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (position % kGroup == kGroup - 1)
      pool(tokens, w, position - (kGroup - 1), p.eps, inverse_frequencies,
           group_key(table, layer * p.index_layer_bytes, position / kGroup), scratch, rotated, d, simd, lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < kGroup; ++j) out[j * kDim + d] = bfloat(tokens[j][d]);
}
