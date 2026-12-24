// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
#include "activation.h"
// Hy4-flash's own kernels (hy4_abi.h): projections of the package's
// weight formats, norms, hyper-connections, RoPE, latent (MLA) attention over paged KV, routing, SwiGLU and
// TokenHistory's update. They build into build/hy4.metallib, which only the Hy4 family opens.
#include <metal_stdlib>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "kv_slot.h"

using namespace metal;

namespace hy4 {

constant constexpr uint kThreads = 256;

template <typename T> inline float4 load4(device const T *p) { return float4(*reinterpret_cast<device const vec<T, 4> *>(p)); }

// ------------------------------------------------------------------------------------------- projections

// One simdgroup computes kRows output rows of kTokens rows of x; lane l takes inputs [i + 4l, i + 4l + 4) of
// every 128 inputs i. A threadgroup of 8 simdgroups covers 8 kRows outputs.
constant constexpr uint kRows = 4;
constant constexpr uint kTokens = 8;

template <typename InT, typename OutT>
inline void linear(device const uchar *weights, device const InT *x, device OutT *y, device const bfloat *bias,
                   constant Hy4LinearParams &p, uint2 group, uint simd, uint lane) {
  const uint o0 = (group.x * 8 + simd) * kRows;
  const uint t0 = group.y * kTokens;
  if (o0 >= p.outputs) return;
  const uint tokens = min(kTokens, p.rows - t0);
  float acc[kRows][kTokens];
  for (uint r = 0; r < kRows; ++r)
    for (uint t = 0; t < kTokens; ++t) acc[r][t] = 0.0f;
  for (uint i = lane * 4; i < p.inputs; i += 128) {
    float4 xv[kTokens];
    for (uint t = 0; t < kTokens; ++t) {
      xv[t] = t < tokens ? load4(x + ulong(t0 + t) * p.x_stride + i) : float4(0.0f);
    }
    for (uint r = 0; r < kRows; ++r) {
      const uint o = min(o0 + r, p.outputs - 1);
      float4 w;
      w = load4(reinterpret_cast<device const bfloat *>(weights) + ulong(o) * p.inputs + i);
      for (uint t = 0; t < kTokens; ++t) acc[r][t] += dot(w, xv[t]);
    }
  }
  for (uint r = 0; r < kRows; ++r)
    for (uint t = 0; t < kTokens; ++t) acc[r][t] = simd_sum(acc[r][t]);
  const uint r = lane / kTokens, t = lane % kTokens;
  const uint o = o0 + r;
  if (o >= p.outputs || t >= tokens) return;
  float value = acc[r][t];
  if (p.has_bias) value += float(bias[o]);
  device OutT *out = y + ulong(t0 + t) * p.y_stride + p.y_column + o;
  *out = OutT(value);
}

#define HY4_LINEAR(fmt, in, InT, out, OutT)                                                                  \
  [[host_name("hy4_linear_" #fmt "_" #in "_" #out)]] kernel void linear_##fmt##_##in##_##out(                    \
      device const uchar *weights [[buffer(0)]], device const InT *x [[buffer(1)]], device OutT *y [[buffer(2)]], \
      device const bfloat *bias [[buffer(3)]], constant Hy4LinearParams &p [[buffer(4)]],                         \
      uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],                 \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    linear<InT, OutT>(weights, x, y, bias, p, group, simd, lane);                                            \
  }
#define HY4_LINEARS(fmt)                                                                                     \
  HY4_LINEAR(fmt, f32, float, bf16, bfloat)                                                                  \
  HY4_LINEAR(fmt, f32, float, f32, float)
HY4_LINEARS(bf16w)

// Decode projections (at most T rows): one simdgroup computes kDecodeRows outputs, a threadgroup of 8 simdgroups
// 8 kDecodeRows; lane l reads 16 bytes of each of its rows a pass, inputs [i + V l, i + V (l + 1)) of every 32 V
// inputs i (V = 8 bf16): inputs a multiple of 32 V, weights 16-byte aligned (the host checks).
constant constexpr uint kDecodeRows = 4;

template <uint T, typename InT, typename OutT>
inline void linear_decode(device const uchar *weights, device const InT *x, device OutT *y, device const bfloat *bias,
                          constant Hy4LinearParams &p, uint group, uint simd, uint lane) {
  constexpr uint V = 8;
  constexpr uint Q = V / 4;
  const uint o0 = (group * 8 + simd) * kDecodeRows;
  if (o0 >= p.outputs) return;
  const uint tokens = min(T, p.rows);
  float acc[kDecodeRows][T];
  for (uint r = 0; r < kDecodeRows; ++r)
    for (uint t = 0; t < T; ++t) acc[r][t] = 0.0f;
  for (uint i = lane * V; i < p.inputs; i += 32 * V) {
    float4 xv[T][Q];
    for (uint t = 0; t < T; ++t)
      for (uint q = 0; q < Q; ++q) {
        xv[t][q] = t < tokens ? load4(x + ulong(t) * p.x_stride + i + 4 * q) : float4(0.0f);
      }
    for (uint r = 0; r < kDecodeRows; ++r) {
      const uint o = min(o0 + r, p.outputs - 1);
      float4 w[Q];
      device const bfloat4 *row = reinterpret_cast<device const bfloat4 *>(
          reinterpret_cast<device const bfloat *>(weights) + ulong(o) * p.inputs + i);
      for (uint q = 0; q < Q; ++q) w[q] = float4(row[q]);
      for (uint t = 0; t < T; ++t) {
        float d = 0.0f;
        for (uint q = 0; q < Q; ++q) d += dot(w[q], xv[t][q]);
        acc[r][t] += d;
      }
    }
  }
  for (uint r = 0; r < kDecodeRows; ++r)
    for (uint t = 0; t < T; ++t) acc[r][t] = simd_sum(acc[r][t]);
  if (lane >= kDecodeRows * T) return;
  const uint r = lane / T, t = lane % T;
  const uint o = o0 + r;
  if (o >= p.outputs || t >= tokens) return;
  float value = acc[r][t];
  if (p.has_bias) value += float(bias[o]);
  y[ulong(t) * p.y_stride + p.y_column + o] = OutT(value);
}

#define HY4_LINEAR_DECODE(T, fmt, in, InT, out, OutT)                                                        \
  [[host_name("hy4_linear_dec" #T "_" #fmt "_" #in "_" #out)]] kernel void linear_dec##T##_##fmt##_##in##_##out( \
      device const uchar *weights [[buffer(0)]], device const InT *x [[buffer(1)]], device OutT *y [[buffer(2)]], \
      device const bfloat *bias [[buffer(3)]], constant Hy4LinearParams &p [[buffer(4)]],                         \
      uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    linear_decode<T, InT, OutT>(weights, x, y, bias, p, group, simd, lane);                                  \
  }
#define HY4_LINEARS_DECODE(T, fmt)                                                                           \
  HY4_LINEAR_DECODE(T, fmt, f32, float, bf16, bfloat)                                                        \
  HY4_LINEAR_DECODE(T, fmt, f32, float, f32, float)

// These small BF16 products share dec8's two dot4 values per lane per trip.
// One SIMD group owns a column. Query tiles reuse a single weight read.
template<uint K, uint N, uint R>
inline void index_projection(device const bfloat4 *weights, device const float4 *x,
                             device bfloat *y, uint2 g, uint lane) {
  constexpr uint stride = K / 4;
  float sum[R] = {};
  for (uint i = 2 * lane; i < stride; i += 64) {
    const float4 lo = float4(weights[g.x * stride + i]);
    const float4 hi = float4(weights[g.x * stride + i + 1]);
    for (uint j = 0; j < R; ++j) {
      uint pos = (g.y * R + j) * stride + i;
      sum[j] += dot(lo, x[pos]) + dot(hi, x[pos + 1]);
    }
  }
  for (uint j = 0; j < R; ++j) {
    float v = simd_sum(sum[j]);
    if (!lane) y[(g.y * R + j) * N + g.x] = bfloat(v);
  }
}

#define INDEX_PROJECTION(NAME, K, N, R) \
  [[host_name(#NAME)]] kernel void NAME( \
      device const bfloat4 *weights [[buffer(0)]], device const float4 *x [[buffer(1)]], \
      device bfloat *y [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    index_projection<K, N, R>(weights, x, y, g, lane); \
  }
INDEX_PROJECTION(p1_index_key, HY4_HIDDEN, HY4_INDEX_DIM, 1)
INDEX_PROJECTION(p1_index_heads, HY4_HIDDEN, HY4_INDEX_HEADS, 1)
INDEX_PROJECTION(p1_index_query1, 1024, HY4_INDEX_HEADS * HY4_INDEX_DIM, 1)
INDEX_PROJECTION(p1_index_query2, 1024, HY4_INDEX_HEADS * HY4_INDEX_DIM, 2)
INDEX_PROJECTION(p1_index_query4, 1024, HY4_INDEX_HEADS * HY4_INDEX_DIM, 4)
INDEX_PROJECTION(p1_index_query3, 1024, HY4_INDEX_HEADS * HY4_INDEX_DIM, 3)
INDEX_PROJECTION(p1_index_query5, 1024, HY4_INDEX_HEADS * HY4_INDEX_DIM, 5)
INDEX_PROJECTION(p1_index_query7, 1024, HY4_INDEX_HEADS * HY4_INDEX_DIM, 7)
#undef INDEX_PROJECTION

// Keep the pair of dot products grouped like serial for TokenHistory.
HY4_LINEARS_DECODE(8, bf16w)

// A thread per row and four columns of the residual streams.
[[host_name("hy4_hyper_post")]] kernel void hyper_post(device Hy4Act *h [[buffer(0)]],
                                                       device const Hy4Act *f [[buffer(1)]],
                                                       device const float *post [[buffer(2)]],
                                                       constant Hy4HyperPostParams &p [[buffer(3)]],
                                                       uint2 id [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
  const uint c = id.x * 4, row = id.y;
  if (c >= HY4_HIDDEN || row >= p.rows) return;
  const float4 v = load4(f + ulong(row) * HY4_HIDDEN + c);
  for (uint i = 0; i < HY4_STREAMS; ++i) {
    device Hy4Act4 *out = reinterpret_cast<device Hy4Act4 *>(h + (ulong(row) * HY4_STREAMS + i) * HY4_HIDDEN + c);
    *out = Hy4Act4(post[ulong(row) * HY4_STREAMS + i] * v + float4(*out));
  }
}

// ------------------------------------------------------------------------------------------- RoPE

// A thread per (row, head, pair), in place.
[[host_name("hy4_rope")]] kernel void rope(device bfloat *x [[buffer(0)]], device const uint *positions [[buffer(1)]],
                                           device const float *inverse_frequencies [[buffer(2)]],
                                           constant Hy4RopeParams &p [[buffer(3)]],
                                           uint3 id [[thread_position_in_grid]]) {
  const uint pair = id.x, head = id.y, row = id.z;
  if (pair >= HY4_ROPE_DIMS / 2 || head >= p.heads || row >= p.rows) return;
  device bfloat *v = x + ulong(row) * p.row_stride + head * p.head_stride + p.offset + 2 * pair;
  const float angle = float(positions[row]) * inverse_frequencies[pair];
  const float c = precise::cos(angle), s = precise::sin(angle);
  const float x0 = float(v[0]), x1 = float(v[1]);
  v[0] = bfloat(x0 * c - x1 * s);
  v[1] = bfloat(x0 * s + x1 * c);
}

// Four query heads per group. A separate group handles the key's
// disjoint 512-element latent and 64-element rotary suffix.
[[host_name("p1_qk_ready")]] kernel void qk_ready(
    device float *q [[buffer(0)]], device float *kv [[buffer(1)]],
    device const uint *positions [[buffer(2)]], device const float *inverse_frequencies [[buffer(3)]],
    device const float4 *weight [[buffer(4)]], device float4 *latent [[buffer(5)]],
    constant Hy4KeyParams &p [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[4];
  uint head = 4*g.x+sg, row = g.y;
  device float *v;
  if (4*g.x < p.heads) {
    if (head >= p.heads) return;
    v = q + (row*p.heads+head)*HY4_QUERY_HEAD + HY4_NOPE_DIMS;
  } else {
    kv += row*(HY4_LATENT + HY4_ROPE_DIMS);
    float4 x = reinterpret_cast<device float4 *>(kv)[t];
    float a = 0;
    for (uint j=0;j<4;++j) a = fma(x[j], x[j], a);
    a = simd_sum(a);
    if (!lane) sums[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane<4 ? sums[lane] : 0.0f);
    float inv = precise::rsqrt(total/float(HY4_LATENT)+p.eps);
    latent[row*(HY4_LATENT/4)+t] = weight[t]*(x*inv);
    if (sg) return;
    v = kv + HY4_LATENT;
  }
  v += 2*lane;
  const float angle = float(positions[row]) * inverse_frequencies[lane];
  const float c = precise::cos(angle), s = precise::sin(angle);
  float x0 = v[0], x1 = v[1];
  v[0] = x0*c - x1*s;
  v[1] = x0*s + x1*c;
}

// ------------------------------------------------------------------------------------------- latent attention

// INT8 pages (kv::Format::Int8, the Splash fork's store rule, common/attention_store.h): a threadgroup of
// HY4_KV_SLOT threads per sequence row; thread d codes K dimension d (latent d) and V dimension d (latent 288 + d,
// or rope d - 224), each tensor at its own scale, its largest magnitude over 127 (values first rounded to bf16).
// Lanes (hy4_kv_int8_lanes): grid {1, the step's packed rows}; row group.y of every lane at once,
// through its Hy4RowInfo lane's page table of the 8 bound (table, table1..table7: Splash's lane bindings).
#define HY4_KV8_FN kv_int8_t
#define HY4_KV8_LANE_ARGS                                                                                       \
  device const SplashKvPage *table1 [[buffer(6)]], device const SplashKvPage *table2 [[buffer(7)]],            \
      device const SplashKvPage *table3 [[buffer(8)]], device const SplashKvPage *table4 [[buffer(9)]],        \
      device const SplashKvPage *table5 [[buffer(10)]], device const SplashKvPage *table6 [[buffer(11)]],      \
      device const SplashKvPage *table7 [[buffer(12)]],
#define HY4_KV8_PICK(l) SPLASH_LANE_BINDING(l, table0, table1, table2, table3, table4, table5, table6, table7)
#include "kv_int8.h"
#undef HY4_KV8_FN
#undef HY4_KV8_LANE_ARGS
#undef HY4_KV8_PICK
#define HY4_KV_INT8(name, lanes)                                                                              \
  template [[host_name(name)]] kernel void kv_int8_t<lanes>(device const Hy4Act *, device const Hy4Act *,     \
                                                         device const Hy4RowInfo *, device const SplashKvPage *, \
                                                         device const SplashLaneRows *, constant Hy4KvWriteParams &, \
                                                         device const SplashKvPage *, device const SplashKvPage *, \
                                                         device const SplashKvPage *, device const SplashKvPage *, \
                                                         device const SplashKvPage *, device const SplashKvPage *, \
                                                         device const SplashKvPage *, uint2, uint, uint, uint);
HY4_KV_INT8("hy4_kv_int8", false)
HY4_KV_INT8("hy4_kv_int8_lanes", true)
#undef HY4_KV_INT8

// One threadgroup per (row, head), 8 simdgroups each taking every 8th key; lane l holds latent dims
// [16 l, 16 l + 16) and rope dims [2 l, 2 l + 2).
[[host_name("hy4_mla_attend_q8")]]
kernel void mla_attend(device const float *q_latent [[buffer(0)]],
                                                       device const Hy4Act *q [[buffer(1)]],
                                                       device const Hy4RowInfo *rows [[buffer(2)]],
                                                       device const SplashKvPage *table [[buffer(3)]],
                                                       device const float *sinks [[buffer(4)]],
                                                       device float *o_latent [[buffer(5)]],
                                                       device const SplashLaneRows *lanes [[buffer(6)]],
                                                       device const uint *selected [[buffer(7)]],
                                                       constant Hy4AttendParams &p [[buffer(8)]],
                                                       uint2 group [[threadgroup_position_in_grid]],
                                                       uint simd [[simdgroup_index_in_threadgroup]],
                                                       uint lane [[thread_index_in_simdgroup]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
  if (p.lane >= HY4_MAX_LANES) return;
  const SplashLaneRows mine = lanes[p.lane];
  if (group.x >= mine.rows || mine.first + mine.rows > HY4_MAX_COMMAND_ROWS) return;
  const uint row = mine.first + group.x, head = group.y;
  threadgroup float maxima[8], sums[8];
  threadgroup float partial[8][HY4_LATENT];
  device const float *ql = q_latent + (ulong(row) * p.heads + head) * HY4_Q_LATENT + lane * 16;
  float qv[16];
  for (uint d = 0; d < 16; ++d) qv[d] = ql[d];
  device const Hy4Act *qr = q + ulong(row) * p.q_stride + head * HY4_QUERY_HEAD + HY4_NOPE_DIMS + lane * 2;
  const float qr0 = float(qr[0]), qr1 = float(qr[1]);
  const Hy4RowInfo info = rows[row];
  if (info.history > HY4_MAX_HISTORY) return;
  const uint first_visible = p.window && info.position + 1 > p.window ? min(info.position + 1 - p.window, info.history) : 0;
  const uint lo = max(first_visible, min(p.draft_begin, info.history));
  // A row past top groups: the tokens of its selected groups (hy4_index_select) its history holds.
  const bool chosen = p.top && info.position / HY4_INDEX_GROUP > p.top;
  device const uint *groups = selected + ulong(row) * HY4_INDEX_LIST;
  const uint spans = chosen ? HY4_INDEX_LIST * HY4_INDEX_GROUP : info.history - lo;
  const uint keys_seen = spans + popcount(info.ancestors);
  const SplashKvAddressing<1, HY4_KV_SLOT, int8_t> kv8(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
  float m = -INFINITY, l = 0.0f;
  float acc[16];
  for (uint d = 0; d < 16; ++d) acc[d] = 0.0f;
  for (uint i = simd; i < keys_seen; i += 8) {
    uint s;
    if (chosen && i < spans) {
      s = groups[i / HY4_INDEX_GROUP] * HY4_INDEX_GROUP + i % HY4_INDEX_GROUP;
      if (s >= info.history) continue;
    } else if (i < spans) {
      s = lo + i;
    } else {
      // The (i - spans)-th row of the block's ancestors.
      uint bits = info.ancestors, k = i - spans;
      for (; k; --k) bits &= bits - 1;
      s = info.block_slot + ctz(bits);
    }
    const uint token = s % SplashKvPageTokens;
    float cv[16];
    float score;
    const SplashKvPageTensors<int8_t> page = kv8.page(table[s / SplashKvPageTokens]);
    device const int8_t *keys = page.keys + token * HY4_KV_SLOT;
    device const int8_t *values = page.values + token * HY4_KV_SLOT;
    const float ks = page.key_scales[token], vs = page.value_scales[token];
    device const int8_t *c = lane < 18 ? keys + lane * 16 : values + lane * 16 - HY4_KV_SLOT;
    const float cs = ks;
    for (uint d = 0; d < 16; d += 4) {
      const float4 v = float4(*reinterpret_cast<device const char4 *>(c + d)) * cs;
      cv[d] = v.x; cv[d + 1] = v.y; cv[d + 2] = v.z; cv[d + 3] = v.w;
    }
    score = (qr0 * float(values[224 + lane * 2]) + qr1 * float(values[225 + lane * 2])) * vs;
    for (uint d = 0; d < 16; ++d) score += qv[d] * cv[d];
    score = simd_sum(score) * p.scale;
    const float next = max(m, score);
    const float correction = exp(m - next), weight = exp(score - next);
    l = l * correction + weight;
    for (uint d = 0; d < 16; ++d) acc[d] = acc[d] * correction + weight * cv[d];
    m = next;
  }
  if (lane == 0) {
    maxima[simd] = m;
    sums[simd] = l;
  }
  for (uint d = 0; d < 16; ++d) partial[simd][lane * 16 + d] = acc[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float top = sinks[head];
  for (uint g = 0; g < 8; ++g) top = max(top, maxima[g]);
  float total = exp(sinks[head] - top);
  for (uint g = 0; g < 8; ++g) total += maxima[g] == -INFINITY ? 0.0f : sums[g] * exp(maxima[g] - top);
  for (uint d = tid; d < HY4_LATENT; d += kThreads) {
    float v = 0.0f;
    for (uint g = 0; g < 8; ++g)
      if (maxima[g] != -INFINITY) v += partial[g][d] * exp(maxima[g] - top);
    o_latent[(ulong(row) * p.heads + head) * HY4_LATENT + d] = v / total;
  }
}

// ------------------------------------------------------------------------------------------- MoE

// Each half SIMD group ranks 16 experts. The first SIMD group then
// merges the 32 sorted lists in order of descending biased score.
[[host_name("hy4_route")]] kernel void route(device const float *logits [[buffer(0)]],
                                             device const float *bias [[buffer(1)]],
                                             device uint *chosen [[buffer(2)]], device float *weights [[buffer(3)]],
                                             constant Hy4RouteParams &p [[buffer(4)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
  static_assert(HY4_EXPERTS == 512 && HY4_TOP_K == 16);
  threadgroup float ordered[HY4_EXPERTS], raw[HY4_EXPERTS];
  threadgroup uint id[HY4_EXPERTS];
  const float score = hy4Sigmoid(logits[ulong(row) * p.experts + tid]);
  const float choice = score + bias[tid];
  uint rank = 0;
  #pragma clang loop unroll(full)
  for (uint i = 1; i < HY4_TOP_K; ++i) {
    const float other = simd_shuffle_xor(choice, ushort(i));
    rank += uint(other > choice || (other == choice && (tid ^ i) < tid));
  }
  const uint at = rank * 32 + tid / HY4_TOP_K;
  ordered[at] = choice;
  id[at] = tid;
  raw[at] = score;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd) return;

  // A lower list number always means a lower expert ID. This preserves
  // the original tie break both within lists and between them.
  float picked = 0, sum = 0;
  uint which = 0, pos = lane;
  #pragma clang loop unroll(full)
  for (uint k = 0; k < HY4_TOP_K; ++k) {
    const float v = ordered[pos];
    const float top = simd_max(v);
    const uint leader = ctz(uint(static_cast<simd_vote::vote_t>(simd_ballot(v == top))));
    const float w = simd_shuffle(raw[pos], ushort(leader));
    const uint e = simd_shuffle(id[pos], ushort(leader));
    sum += w;
    if (lane == k) {
      picked = w;
      which = e;
    }
    if (lane == leader) pos += 32;
  }
  if (lane < HY4_TOP_K) {
    chosen[ulong(row) * HY4_TOP_K + lane] = which;
    weights[ulong(row) * HY4_TOP_K + lane] = picked / (sum + 1e-20f) * p.scale;
  }
}

// Lossy (HY4_EXPERT_BIAS > 0, decode widths only). The same election as hy4_route, twice: first the
// exact top_k (written to `exact`, for counting only), then the top_k of s + bias - penalty for every
// expert that has a record (present: a masked expert costs nothing) and whose store address is 0 (not
// resident). The weights are the unbiased s of the biased picks.
[[host_name("hy4_route_bias")]] kernel void route_bias(device const float *logits [[buffer(0)]],
                                                       device const float *bias [[buffer(1)]],
                                                       device uint *chosen [[buffer(2)]],
                                                       device float *weights [[buffer(3)]],
                                                       device const ulong *resident [[buffer(4)]],
                                                       device const uint *present [[buffer(5)]],
                                                       device uint *exact [[buffer(6)]],
                                                       constant Hy4RouteBiasParams &p [[buffer(7)]],
                                                       uint row [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]],
                                                       uint simd [[simdgroup_index_in_threadgroup]],
                                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float best[2][16];
  threadgroup uint best_index[2][16];
  threadgroup float picked[HY4_TOP_K];
  const float score = hy4Sigmoid(logits[ulong(row) * p.experts + tid]);
  const float base = tid < p.experts ? score + bias[tid] : -INFINITY;
  for (uint pass = 0; pass < 2; ++pass) {
    float choice = base;
    if (pass == 1 && tid < p.experts && present[tid] != 0 && resident[tid] == 0) choice -= p.penalty;
    for (uint k = 0; k < p.top_k; ++k) {
      const float value = simd_max(choice);
      const uint index = simd_min(choice == value ? tid : ~0u);
      if (lane == 0) {
        best[k & 1][simd] = value;
        best_index[k & 1][simd] = index;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float local = best[k & 1][lane & 15];
      const uint candidate = best_index[k & 1][lane & 15];
      const float maximum = simd_max(local);
      const uint winner = simd_min(local == maximum ? candidate : ~0u);
      if (tid == winner) {
        if (pass == 0) exact[ulong(row) * p.top_k + k] = tid;
        else {
          chosen[ulong(row) * p.top_k + k] = tid;
          picked[k] = score;
        }
        choice = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid < p.top_k) {
    float sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) sum += picked[k];
    weights[ulong(row) * p.top_k + tid] = picked[tid] / (sum + 1e-20f) * p.scale;
  }
}

// A thread per (row, column).
[[host_name("hy4_swiglu")]] kernel void swiglu(device const Hy4Act *x [[buffer(0)]], device Hy4Act *y [[buffer(1)]],
                                               constant Hy4SwigluParams &p [[buffer(2)]],
                                               uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  const float g = float(x[ulong(row) * p.x_stride + c]);
  const float u = float(x[ulong(row) * p.x_stride + p.up + c]);
  y[ulong(row) * p.width + c] = g * hy4Sigmoid(g) * u;
}

// A thread per (row, 4 columns).
[[host_name("hy4_add")]] kernel void add(device const Hy4Act *a [[buffer(0)]], device const Hy4Act *b [[buffer(1)]],
                                         device Hy4Act *y [[buffer(2)]], constant Hy4AddParams &p [[buffer(3)]],
                                         uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x * 4, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  const ulong at = ulong(row) * p.width + c;
  *reinterpret_cast<device Hy4Act4 *>(y + at) = Hy4Act4(load4(a + at) + load4(b + at));
}


} // namespace hy4
