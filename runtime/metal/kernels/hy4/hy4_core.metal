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

// ------------------------------------------------------------------------------------------- weight decoding

// e4m3 bits as the half whose exponent and mantissa they fill, times 2^8: exact for every finite value.
inline float4 e4m3x4(uchar4 b) {
  const ushort4 bits = (ushort4(b & uchar4(0x80)) << 8) | (ushort4(b & uchar4(0x7F)) << 7);
  return float4(as_type<half4>(bits)) * 256.0f;
}

template <typename T> inline float4 load4(device const T *p) { return float4(*reinterpret_cast<device const vec<T, 4> *>(p)); }

// ------------------------------------------------------------------------------------------- projections

// One simdgroup computes kRows output rows of kTokens rows of x; lane l takes inputs [i + 4l, i + 4l + 4) of
// every 128 inputs i. A threadgroup of 8 simdgroups covers 8 kRows outputs.
constant constexpr uint kRows = 4;
constant constexpr uint kTokens = 8;

template <uint Format, typename InT, typename OutT>
inline void linear(device const uchar *weights, device const InT *x, device OutT *y, device const bfloat *bias,
                   constant Hy4LinearParams &p, uint2 group, uint simd, uint lane) {
  const uint o0 = (group.x * 8 + simd) * kRows;
  const uint t0 = group.y * kTokens;
  if (o0 >= p.outputs) return;
  const uint tokens = min(kTokens, p.rows - t0);
  float acc[kRows][kTokens];
  float sx[kTokens];
  for (uint r = 0; r < kRows; ++r)
    for (uint t = 0; t < kTokens; ++t) acc[r][t] = 0.0f;
  for (uint t = 0; t < kTokens; ++t) sx[t] = 0.0f;
  device const float *scales = reinterpret_cast<device const float *>(weights + p.scale_offset);
  const uint blocks = (p.inputs + 127) / 128;
  for (uint i = lane * 4, block = 0; i < p.inputs; i += 128, ++block) {
    float4 xv[kTokens];
    for (uint t = 0; t < kTokens; ++t) {
      xv[t] = t < tokens ? load4(x + ulong(t0 + t) * p.x_stride + i) : float4(0.0f);
      if (Format == HY4_WEIGHT_Q8O) sx[t] += xv[t].x + xv[t].y + xv[t].z + xv[t].w;
    }
    for (uint r = 0; r < kRows; ++r) {
      const uint o = min(o0 + r, p.outputs - 1);
      float4 w;
      float s = 1.0f;
      if (Format == HY4_WEIGHT_BF16) {
        w = load4(reinterpret_cast<device const bfloat *>(weights) + ulong(o) * p.inputs + i);
      } else {
        const uchar4 b = *reinterpret_cast<device const uchar4 *>(weights + ulong(o) * p.inputs + i);
        if (Format == HY4_WEIGHT_Q8O) {
          w = float4(b);
        } else {
          w = e4m3x4(b);
          s = scales[(o / 128) * blocks + block];
        }
      }
      for (uint t = 0; t < kTokens; ++t) acc[r][t] += s * dot(w, xv[t]);
    }
  }
  for (uint t = 0; t < kTokens; ++t) sx[t] = simd_sum(sx[t]);
  for (uint r = 0; r < kRows; ++r)
    for (uint t = 0; t < kTokens; ++t) acc[r][t] = simd_sum(acc[r][t]);
  const uint r = lane / kTokens, t = lane % kTokens;
  const uint o = o0 + r;
  if (o >= p.outputs || t >= tokens) return;
  float value = acc[r][t];
  if (Format == HY4_WEIGHT_Q8O) value = scales[o] * (2.0f * value - 255.0f * sx[t]);
  if (p.has_bias) value += float(bias[o]);
  device OutT *out = y + ulong(t0 + t) * p.y_stride + p.y_column + o;
  *out = OutT(value);
}

#define HY4_LINEAR(fmt, FMT, in, InT, out, OutT)                                                                  \
  [[host_name("hy4_linear_" #fmt "_" #in "_" #out)]] kernel void linear_##fmt##_##in##_##out(                    \
      device const uchar *weights [[buffer(0)]], device const InT *x [[buffer(1)]], device OutT *y [[buffer(2)]], \
      device const bfloat *bias [[buffer(3)]], constant Hy4LinearParams &p [[buffer(4)]],                         \
      uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],                 \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    linear<FMT, InT, OutT>(weights, x, y, bias, p, group, simd, lane);                                            \
  }
#define HY4_LINEARS(fmt, FMT)                                                                                     \
  HY4_LINEAR(fmt, FMT, bf16, bfloat, bf16, bfloat)                                                                \
  HY4_LINEAR(fmt, FMT, bf16, bfloat, f32, float)                                                                  \
  HY4_LINEAR(fmt, FMT, f32, float, bf16, bfloat)                                                                  \
  HY4_LINEAR(fmt, FMT, f32, float, f32, float)
HY4_LINEARS(q8o, HY4_WEIGHT_Q8O)
HY4_LINEARS(fp8b, HY4_WEIGHT_FP8B)
HY4_LINEARS(bf16w, HY4_WEIGHT_BF16)

// Decode projections (at most T rows): one simdgroup computes kDecodeRows outputs, a threadgroup of 8 simdgroups
// 8 kDecodeRows; lane l reads 16 bytes of each of its rows a pass, inputs [i + V l, i + V (l + 1)) of every 32 V
// inputs i (V = 16 one-byte weights or 8 bf16): inputs a multiple of 32 V, weights 16-byte aligned (the host checks).
constant constexpr uint kDecodeRows = 4;

template <uint Format, uint T, typename InT, typename OutT>
inline void linear_decode(device const uchar *weights, device const InT *x, device OutT *y, device const bfloat *bias,
                          constant Hy4LinearParams &p, uint group, uint simd, uint lane) {
  constexpr uint V = Format == HY4_WEIGHT_BF16 ? 8 : 16;
  constexpr uint Q = V / 4;
  const uint o0 = (group * 8 + simd) * kDecodeRows;
  if (o0 >= p.outputs) return;
  const uint tokens = min(T, p.rows);
  float acc[kDecodeRows][T];
  float sx[T];
  for (uint r = 0; r < kDecodeRows; ++r)
    for (uint t = 0; t < T; ++t) acc[r][t] = 0.0f;
  for (uint t = 0; t < T; ++t) sx[t] = 0.0f;
  device const float *scales = reinterpret_cast<device const float *>(weights + p.scale_offset);
  const uint blocks = (p.inputs + 127) / 128;
  for (uint i = lane * V; i < p.inputs; i += 32 * V) {
    float4 xv[T][Q];
    for (uint t = 0; t < T; ++t)
      for (uint q = 0; q < Q; ++q) {
        xv[t][q] = t < tokens ? load4(x + ulong(t) * p.x_stride + i + 4 * q) : float4(0.0f);
        if (Format == HY4_WEIGHT_Q8O) sx[t] += xv[t][q].x + xv[t][q].y + xv[t][q].z + xv[t][q].w;
      }
    for (uint r = 0; r < kDecodeRows; ++r) {
      const uint o = min(o0 + r, p.outputs - 1);
      float4 w[Q];
      float s = 1.0f;
      if (Format == HY4_WEIGHT_BF16) {
        device const bfloat4 *row = reinterpret_cast<device const bfloat4 *>(
            reinterpret_cast<device const bfloat *>(weights) + ulong(o) * p.inputs + i);
        for (uint q = 0; q < Q; ++q) w[q] = float4(row[q]);
      } else {
        const uint4 b = *reinterpret_cast<device const uint4 *>(weights + ulong(o) * p.inputs + i);
        for (uint q = 0; q < Q; ++q) {
          const uchar4 bytes = as_type<uchar4>(b[q]);
          w[q] = Format == HY4_WEIGHT_Q8O ? float4(bytes) : e4m3x4(bytes);
        }
        if (Format == HY4_WEIGHT_FP8B) s = scales[(o / 128) * blocks + i / 128];
      }
      for (uint t = 0; t < T; ++t) {
        float d = 0.0f;
        for (uint q = 0; q < Q; ++q) d += dot(w[q], xv[t][q]);
        acc[r][t] += s * d;
      }
    }
  }
  for (uint t = 0; t < T; ++t) sx[t] = simd_sum(sx[t]);
  for (uint r = 0; r < kDecodeRows; ++r)
    for (uint t = 0; t < T; ++t) acc[r][t] = simd_sum(acc[r][t]);
  if (lane >= kDecodeRows * T) return;
  const uint r = lane / T, t = lane % T;
  const uint o = o0 + r;
  if (o >= p.outputs || t >= tokens) return;
  float value = acc[r][t];
  if (Format == HY4_WEIGHT_Q8O) value = scales[o] * (2.0f * value - 255.0f * sx[t]);
  if (p.has_bias) value += float(bias[o]);
  y[ulong(t) * p.y_stride + p.y_column + o] = OutT(value);
}

#define HY4_LINEAR_DECODE(T, fmt, FMT, in, InT, out, OutT)                                                        \
  [[host_name("hy4_linear_dec" #T "_" #fmt "_" #in "_" #out)]] kernel void linear_dec##T##_##fmt##_##in##_##out( \
      device const uchar *weights [[buffer(0)]], device const InT *x [[buffer(1)]], device OutT *y [[buffer(2)]], \
      device const bfloat *bias [[buffer(3)]], constant Hy4LinearParams &p [[buffer(4)]],                         \
      uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    linear_decode<FMT, T, InT, OutT>(weights, x, y, bias, p, group, simd, lane);                                  \
  }
#define HY4_LINEARS_DECODE(T, fmt, FMT)                                                                           \
  HY4_LINEAR_DECODE(T, fmt, FMT, bf16, bfloat, bf16, bfloat)                                                      \
  HY4_LINEAR_DECODE(T, fmt, FMT, bf16, bfloat, f32, float)                                                        \
  HY4_LINEAR_DECODE(T, fmt, FMT, f32, float, bf16, bfloat)                                                        \
  HY4_LINEAR_DECODE(T, fmt, FMT, f32, float, f32, float)
HY4_LINEARS_DECODE(1, q8o, HY4_WEIGHT_Q8O)
HY4_LINEARS_DECODE(1, fp8b, HY4_WEIGHT_FP8B)
HY4_LINEARS_DECODE(1, bf16w, HY4_WEIGHT_BF16)
HY4_LINEARS_DECODE(4, q8o, HY4_WEIGHT_Q8O)
HY4_LINEARS_DECODE(4, fp8b, HY4_WEIGHT_FP8B)
HY4_LINEARS_DECODE(4, bf16w, HY4_WEIGHT_BF16)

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

// The same for 5 to 8 rows: a lane's 16 bytes of each of its rows read once a pass, then 4 inputs at a time
// against every row of x (fewer live registers than linear_decode's whole pass of x).
template <uint Format, typename InT, typename OutT>
inline void linear_decode8(device const uchar *weights, device const InT *x, device OutT *y, device const bfloat *bias,
                           constant Hy4LinearParams &p, uint group, uint simd, uint lane) {
  constexpr uint T = 8;
  constexpr uint V = Format == HY4_WEIGHT_BF16 ? 8 : 16;
  constexpr uint Q = V / 4;
  const uint o0 = (group * 8 + simd) * kDecodeRows;
  if (o0 >= p.outputs) return;
  const uint tokens = min(T, p.rows);
  float acc[kDecodeRows][T];
  float sx[T];
  for (uint r = 0; r < kDecodeRows; ++r)
    for (uint t = 0; t < T; ++t) acc[r][t] = 0.0f;
  for (uint t = 0; t < T; ++t) sx[t] = 0.0f;
  device const float *scales = reinterpret_cast<device const float *>(weights + p.scale_offset);
  const uint blocks = (p.inputs + 127) / 128;
  for (uint i = lane * V; i < p.inputs; i += 32 * V) {
    uint4 b[kDecodeRows];
    float s[kDecodeRows];
    for (uint r = 0; r < kDecodeRows; ++r) {
      const uint o = min(o0 + r, p.outputs - 1);
      b[r] = *reinterpret_cast<device const uint4 *>(Format == HY4_WEIGHT_BF16
                                                         ? weights + (ulong(o) * p.inputs + i) * 2
                                                         : weights + ulong(o) * p.inputs + i);
      s[r] = Format == HY4_WEIGHT_FP8B ? scales[(o / 128) * blocks + i / 128] : 1.0f;
    }
    for (uint q = 0; q < Q; ++q) {
      float4 xv[T];
      for (uint t = 0; t < T; ++t) {
        xv[t] = t < tokens ? load4(x + ulong(t) * p.x_stride + i + 4 * q) : float4(0.0f);
        if (Format == HY4_WEIGHT_Q8O) sx[t] += xv[t].x + xv[t].y + xv[t].z + xv[t].w;
      }
      for (uint r = 0; r < kDecodeRows; ++r) {
        float4 w;
        if (Format == HY4_WEIGHT_BF16) {
          const uint2 pair = q == 0 ? b[r].xy : b[r].zw;
          w = float4(as_type<bfloat4>(pair));
        } else {
          const uchar4 bytes = as_type<uchar4>(b[r][q]);
          w = Format == HY4_WEIGHT_Q8O ? float4(bytes) : e4m3x4(bytes);
        }
        for (uint t = 0; t < T; ++t) acc[r][t] += s[r] * dot(w, xv[t]);
      }
    }
  }
  for (uint t = 0; t < T; ++t) sx[t] = simd_sum(sx[t]);
  for (uint r = 0; r < kDecodeRows; ++r)
    for (uint t = 0; t < T; ++t) acc[r][t] = simd_sum(acc[r][t]);
  const uint r = lane / T, t = lane % T;
  const uint o = o0 + r;
  if (o >= p.outputs || t >= tokens) return;
  float value = acc[r][t];
  if (Format == HY4_WEIGHT_Q8O) value = scales[o] * (2.0f * value - 255.0f * sx[t]);
  if (p.has_bias) value += float(bias[o]);
  y[ulong(t) * p.y_stride + p.y_column + o] = OutT(value);
}

#define HY4_LINEAR_DECODE8(fmt, FMT, in, InT, out, OutT)                                                          \
  [[host_name("hy4_linear_dec8_" #fmt "_" #in "_" #out)]] kernel void linear_dec8_##fmt##_##in##_##out(          \
      device const uchar *weights [[buffer(0)]], device const InT *x [[buffer(1)]], device OutT *y [[buffer(2)]], \
      device const bfloat *bias [[buffer(3)]], constant Hy4LinearParams &p [[buffer(4)]],                         \
      uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    linear_decode8<FMT, InT, OutT>(weights, x, y, bias, p, group, simd, lane);                                    \
  }
#define HY4_LINEARS_DECODE8(fmt, FMT)                                                                             \
  HY4_LINEAR_DECODE8(fmt, FMT, bf16, bfloat, bf16, bfloat)                                                        \
  HY4_LINEAR_DECODE8(fmt, FMT, bf16, bfloat, f32, float)                                                          \
  HY4_LINEAR_DECODE8(fmt, FMT, f32, float, bf16, bfloat)                                                          \
  HY4_LINEAR_DECODE8(fmt, FMT, f32, float, f32, float)
HY4_LINEARS_DECODE8(q8o, HY4_WEIGHT_Q8O)
HY4_LINEARS_DECODE8(fp8b, HY4_WEIGHT_FP8B)
// Keep the pair of dot products grouped like serial for TokenHistory.
HY4_LINEARS_DECODE(8, bf16w, HY4_WEIGHT_BF16)

// ------------------------------------------------------------------------------------------- reductions

// The sum of `value` over a threadgroup of kThreads threads; every thread gets it.
inline float group_sum(float value, threadgroup float *scratch, uint simd, uint lane) {
  value = simd_sum(value);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simd] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < kThreads / 32; ++s) total += scratch[s];
  return total;
}

// ------------------------------------------------------------------------------------------- norms

template <typename InT, typename OutT>
inline void norm(device const InT *x, device OutT *y, device const float *weight, constant Hy4NormParams &p,
                 uint2 group, uint tid, uint simd, uint lane, threadgroup float *scratch) {
  const uint row = group.x, g = group.y;
  device const InT *in = x + ulong(row) * p.x_stride + g * p.width;
  device OutT *out = y + ulong(row) * p.y_stride + g * p.width;
  float sum = 0.0f;
  for (uint c = tid; c < p.width; c += kThreads) {
    const float v = float(in[c]);
    sum += v * v;
  }
  const float scale = rsqrt(group_sum(sum, scratch, simd, lane) / float(p.width) + p.eps);
  device const float *w = weight + g * p.weight_stride;
  for (uint c = tid; c < p.width; c += kThreads) {
    float v = float(in[c]) * scale;
    if (p.has_weight) v *= w[c];
    out[c] = OutT(v);
  }
}

#define HY4_NORM(in, InT, out, OutT)                                                                              \
  [[host_name("hy4_norm_" #in "_" #out)]] kernel void norm_##in##_##out(                                         \
      device const InT *x [[buffer(0)]], device OutT *y [[buffer(1)]], device const float *weight [[buffer(2)]], \
      constant Hy4NormParams &p [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],                    \
      uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]) {                                                                 \
    threadgroup float scratch[kThreads / 32];                                                                    \
    norm<InT, OutT>(x, y, weight, p, group, tid, simd, lane, scratch);                                           \
  }
HY4_NORM(bf16, bfloat, bf16, bfloat)
HY4_NORM(f32, float, bf16, bfloat)
HY4_NORM(bf16, bfloat, f32, float)
HY4_NORM(f32, float, f32, float)

// ------------------------------------------------------------------------------------------- hyper-connections

// One threadgroup a row: the mixes of its 12288 stream values, then the sublayer input (or the head's collapse).
[[host_name("hy4_hyper_pre")]] kernel void hyper_pre(device const Hy4Act *h [[buffer(0)]],
                                                     device const float *fn [[buffer(1)]],
                                                     device const float *base [[buffer(2)]],
                                                     device const float *scale [[buffer(3)]],
                                                     device Hy4Act *x [[buffer(4)]], device float *post [[buffer(5)]],
                                                     constant Hy4HyperParams &p [[buffer(6)]],
                                                     uint row [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint simd [[simdgroup_index_in_threadgroup]],
                                                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint width = HY4_STREAMS * HY4_HIDDEN;
  threadgroup float partial[kThreads / 32][9];
  threadgroup float weights[8];
  device const Hy4Act *in = h + ulong(row) * width;
  float dots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float squares = 0.0f;
  for (uint c = tid * 4; c < width; c += kThreads * 4) {
    const float4 v = load4(in + c);
    squares += dot(v, v);
    for (uint m = 0; m < p.mixes; ++m) dots[m] += dot(v, *reinterpret_cast<device const float4 *>(fn + ulong(m) * width + c));
  }
  squares = simd_sum(squares);
  for (uint m = 0; m < 8; ++m) dots[m] = simd_sum(dots[m]);
  if (lane == 0) {
    for (uint m = 0; m < 8; ++m) partial[simd][m] = dots[m];
    partial[simd][8] = squares;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 9) {
    float total = 0.0f;
    for (uint s = 0; s < kThreads / 32; ++s) total += partial[s][tid];
    partial[0][tid] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.mixes) {
    const float r = rsqrt(partial[0][8] / float(width) + p.norm_eps);
    const float mix = partial[0][tid] * r;
    if (tid < HY4_STREAMS) {
      weights[tid] = hy4Sigmoid(mix * scale[0] + base[tid]) + p.hc_eps;
    } else {
      const float w = p.post_magnitude * hy4Sigmoid(mix * scale[1] + base[tid]) + p.hc_eps;
      weights[tid] = w;
      post[ulong(row) * HY4_STREAMS + (tid - HY4_STREAMS)] = w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = tid; c < HY4_HIDDEN; c += kThreads) {
    float v = 0.0f;
    for (uint i = 0; i < HY4_STREAMS; ++i) v += weights[i] * float(in[i * HY4_HIDDEN + c]);
    x[ulong(row) * HY4_HIDDEN + c] = Hy4Act(v);
  }
}

// The same for the rows of a decode step (at most 8), in two passes so that the 393 KB of mix weights stream
// through many threadgroups: hyper_mix's threadgroup (slice, row) sums 1024 of the row's 12288 stream values (a
// float4 a thread) into its partial mix dots and sum of squares; hyper_apply's threadgroup a row adds the
// kMixSlices partials and writes the sublayer input and the post weights as hyper_pre does.
constant constexpr uint kMixSlices = HY4_STREAMS * HY4_HIDDEN / (kThreads * 4);

[[host_name("hy4_hyper_mix")]] kernel void hyper_mix(device const Hy4Act *h [[buffer(0)]],
                                                     device const float *fn [[buffer(1)]],
                                                     device float *partials [[buffer(2)]],
                                                     constant Hy4HyperParams &p [[buffer(3)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint simd [[simdgroup_index_in_threadgroup]],
                                                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint width = HY4_STREAMS * HY4_HIDDEN;
  threadgroup float partial[kThreads / 32][9];
  const uint slice = group.x, row = group.y;
  const uint c = slice * kThreads * 4 + tid * 4;
  const float4 v = load4(h + ulong(row) * width + c);
  float dots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint m = 0; m < p.mixes; ++m) dots[m] = dot(v, *reinterpret_cast<device const float4 *>(fn + ulong(m) * width + c));
  const float squares = simd_sum(dot(v, v));
  for (uint m = 0; m < 8; ++m) dots[m] = simd_sum(dots[m]);
  if (lane == 0) {
    for (uint m = 0; m < 8; ++m) partial[simd][m] = dots[m];
    partial[simd][8] = squares;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 9) {
    float total = 0.0f;
    for (uint s = 0; s < kThreads / 32; ++s) total += partial[s][tid];
    partials[(ulong(row) * kMixSlices + slice) * 9 + tid] = total;
  }
}

[[host_name("hy4_hyper_apply")]] kernel void hyper_apply(device const Hy4Act *h [[buffer(0)]],
                                                         device const float *base [[buffer(1)]],
                                                         device const float *scale [[buffer(2)]],
                                                         device Hy4Act *x [[buffer(3)]], device float *post [[buffer(4)]],
                                                         device const float *partials [[buffer(5)]],
                                                         constant Hy4HyperParams &p [[buffer(6)]],
                                                         uint row [[threadgroup_position_in_grid]],
                                                         uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint width = HY4_STREAMS * HY4_HIDDEN;
  threadgroup float totals[9];
  threadgroup float weights[8];
  if (tid < 9) {
    float total = 0.0f;
    for (uint s = 0; s < kMixSlices; ++s) total += partials[(ulong(row) * kMixSlices + s) * 9 + tid];
    totals[tid] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const Hy4Act *in = h + ulong(row) * width;
  if (tid < p.mixes) {
    const float r = rsqrt(totals[8] / float(width) + p.norm_eps);
    const float mix = totals[tid] * r;
    if (tid < HY4_STREAMS) {
      weights[tid] = hy4Sigmoid(mix * scale[0] + base[tid]) + p.hc_eps;
    } else {
      const float w = p.post_magnitude * hy4Sigmoid(mix * scale[1] + base[tid]) + p.hc_eps;
      weights[tid] = w;
      post[ulong(row) * HY4_STREAMS + (tid - HY4_STREAMS)] = w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = tid; c < HY4_HIDDEN; c += kThreads) {
    float v = 0.0f;
    for (uint i = 0; i < HY4_STREAMS; ++i) v += weights[i] * float(in[i * HY4_HIDDEN + c]);
    x[ulong(row) * HY4_HIDDEN + c] = Hy4Act(v);
  }
}

// h[t][i][c] = bf16(post[t][i] * f[t][c] + h[t][i][c]); a thread per (row, 4 columns).
[[host_name("hy4_hyper_post")]] kernel void hyper_post(device Hy4Act *h [[buffer(0)]],
                                                       device const Hy4Act *f [[buffer(1)]],
                                                       device const float *post [[buffer(2)]],
                                                       constant Hy4HyperPostParams &p [[buffer(3)]],
                                                       uint2 id [[thread_position_in_grid]]) {
#ifdef F4S_P1
#pragma clang fp contract(off)
#endif
  const uint c = id.x * 4, row = id.y;
  if (c >= HY4_HIDDEN || row >= p.rows) return;
  const float4 v = load4(f + ulong(row) * HY4_HIDDEN + c);
  for (uint i = 0; i < HY4_STREAMS; ++i) {
    device Hy4Act4 *out = reinterpret_cast<device Hy4Act4 *>(h + (ulong(row) * HY4_STREAMS + i) * HY4_HIDDEN + c);
    *out = Hy4Act4(post[ulong(row) * HY4_STREAMS + i] * v + float4(*out));
  }
}

// ------------------------------------------------------------------------------------------- embedding

// A thread per (row, 4 columns): the token's Q8O row into the row's 4 streams.
[[host_name("hy4_embed")]] kernel void embed(device const uint *tokens [[buffer(0)]],
                                             device const uchar *table [[buffer(1)]], device bfloat *h [[buffer(2)]],
                                             constant Hy4EmbedParams &p [[buffer(3)]],
                                             uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x * 4, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  const uint token = min(tokens[row], p.vocabulary - 1);
  const float s = reinterpret_cast<device const float *>(table + p.scale_offset)[token];
  const uchar4 b = *reinterpret_cast<device const uchar4 *>(table + ulong(token) * p.width + c);
  const bfloat4 v = bfloat4(s * (2.0f * float4(b) - 255.0f));
  for (uint i = 0; i < p.copies; ++i)
    *reinterpret_cast<device bfloat4 *>(h + (ulong(row) * p.copies + i) * p.width + c) = v;
}

// A thread per (row, 4 columns): the token's row from the embedding's row cache (Hy4EmbeddingRows: row
// token % pad0 holds the token named by tags[] there), or zeros when the cache does not hold it; its fp32 scale from
// the resident table. For the DFly drafter's proposals, whose tokens the GPU makes (a miss costs only its drafts).
[[host_name("hy4_embed_cached")]] kernel void embed_cached(device const uint *tokens [[buffer(0)]],
                                                           device const uchar *cache [[buffer(1)]],
                                                           device bfloat *h [[buffer(2)]],
                                                           device const uint *tags [[buffer(3)]],
                                                           device const float *scales [[buffer(4)]],
                                                           constant Hy4EmbedParams &p [[buffer(5)]],
                                                           uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x * 4, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  const uint token = min(tokens[row], p.vocabulary - 1), slot = token % p.pad0;
  bfloat4 v = bfloat4(float4(0.0f));
  if (tags[slot] == token) {
    const uchar4 b = *reinterpret_cast<device const uchar4 *>(cache + ulong(slot) * p.width + c);
    v = bfloat4(scales[token] * (2.0f * float4(b) - 255.0f));
  }
  for (uint i = 0; i < p.copies; ++i)
    *reinterpret_cast<device bfloat4 *>(h + (ulong(row) * p.copies + i) * p.width + c) = v;
}

// A thread per (row, 4 columns): a row into its `copies` streams.
[[host_name("hy4_broadcast")]] kernel void broadcast(device const bfloat *x [[buffer(0)]], device bfloat *h [[buffer(1)]],
                                                     constant Hy4BroadcastParams &p [[buffer(2)]],
                                                     uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x * 4, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  const bfloat4 v = *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.width + c);
  for (uint i = 0; i < p.copies; ++i)
    *reinterpret_cast<device bfloat4 *>(h + (ulong(row) * p.copies + i) * p.width + c) = v;
}

// A thread per (grouped row, 4 columns).
[[host_name("hy4_gather_bf16")]] kernel void gather_bf16(device const bfloat *x [[buffer(0)]],
                                                         device const uint *source [[buffer(1)]],
                                                         device bfloat *y [[buffer(2)]],
                                                         constant Hy4GatherParams &p [[buffer(3)]],
                                                         uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x * 4, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.width + c) =
      *reinterpret_cast<device const bfloat4 *>(x + ulong(source[row]) * p.width + c);
}

// A prompt command's expert batch (Hy4FlashTarget addExpertBatches): each row's routes in the batch's range
// {first, end, first batch, last batch} (ranges[batch]), in the row's expert order, added (weighted, fp32) to its
// running sum; the first batch starts the sums, the last writes the combined row as bf16. A thread per (d, row).
[[host_name("hy4_combine_batch")]] kernel void combine_batch(device const bfloat *output [[buffer(0)]],
                                                            device const uint *route_rows [[buffer(1)]],
                                                            device const uint *order [[buffer(2)]],
                                                            device const float *weights [[buffer(3)]],
                                                            device const uint *ranges [[buffer(4)]],
                                                            device float *sums [[buffer(5)]],
                                                            device bfloat *combined [[buffer(6)]],
                                                            constant Hy4CombineBatchParams &p [[buffer(7)]],
                                                            uint2 id [[thread_position_in_grid]]) {
  const uint d = id.x, row = id.y;
  if (d >= p.width || row >= p.rows || p.top_k > 64) return;
  const uint first = ranges[p.batch * 4], end = ranges[p.batch * 4 + 1];
  const ulong at = ulong(row) * p.width + d;
  float acc = ranges[p.batch * 4 + 2] ? 0.0f : sums[at];
  for (uint i = 0; i < p.top_k; ++i) {
    const uint k = order[row * p.top_k + i], r = route_rows[row * p.top_k + k];
    if (r < first || r >= end) continue;
    acc = fma(weights[row * p.top_k + k], float(output[ulong(r - first) * p.width + d]), acc);
  }
  if (ranges[p.batch * 4 + 3]) combined[at] = bfloat(acc);
  else sums[at] = acc;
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
#ifdef F4S_P1
  const float freq=exp2(-float(pair)/float(HY4_ROPE_DIMS/2)*inverse_frequencies[pair]);
  const float angle=float(positions[row])*freq;
  const float c=fast::cos(angle),s=fast::sin(angle);
#else
  const float angle = float(positions[row]) * inverse_frequencies[pair];
  const float c = precise::cos(angle), s = precise::sin(angle);
#endif
  const float x0 = float(v[0]), x1 = float(v[1]);
  v[0] = bfloat(x0 * c - x1 * s);
  v[1] = bfloat(x0 * s + x1 * c);
}

// Four query heads per group. A separate group handles the key's
// disjoint 512-element latent and 64-element rotary suffix.
[[host_name("p1_qk_ready")]] kernel void qk_ready(
    device float *q [[buffer(0)]], device float *kv [[buffer(1)]],
    device const uint *positions [[buffer(2)]], device const float *freqs [[buffer(3)]],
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
  float angle = float(positions[row])*exp2(-float(lane)/float(HY4_ROPE_DIMS/2)*freqs[lane]);
  float c = fast::cos(angle), s = fast::sin(angle);
  float x0 = v[0], x1 = v[1];
  v[0] = x0*c - x1*s;
  v[1] = x0*s + x1*c;
}

[[host_name("hy4_rope_act")]] kernel void rope_act(device Hy4Act *x [[buffer(0)]], device const uint *positions [[buffer(1)]],
                                           device const float *inverse_frequencies [[buffer(2)]],
                                           constant Hy4RopeParams &p [[buffer(3)]],
                                           uint3 id [[thread_position_in_grid]]) {
  const uint pair = id.x, head = id.y, row = id.z;
  if (pair >= HY4_ROPE_DIMS / 2 || head >= p.heads || row >= p.rows) return;
  device Hy4Act *v = x + ulong(row) * p.row_stride + head * p.head_stride + p.offset + 2 * pair;
#ifdef F4S_P1
  const float freq=exp2(-float(pair)/float(HY4_ROPE_DIMS/2)*inverse_frequencies[pair]);
  const float angle=float(positions[row])*freq;
  const float c=fast::cos(angle),s=fast::sin(angle);
#else
  const float angle = float(positions[row]) * inverse_frequencies[pair];
  const float c = precise::cos(angle), s = precise::sin(angle);
#endif
  const float x0 = float(v[0]), x1 = float(v[1]);
  v[0] = Hy4Act(x0 * c - x1 * s);
  v[1] = Hy4Act(x0 * s + x1 * c);
}

// ------------------------------------------------------------------------------------------- latent attention

using Addressing = SplashKvAddressing<1, HY4_KV_SLOT, bfloat>;

// A thread per (sequence row, value): latent value d < 512 to slot dimension d of K (d < 288) or d - 288 of V;
// rope value d - 512 to V dimension 224 + (d - 512).
[[host_name("hy4_kv_write")]] kernel void kv_write(device const Hy4Act *latent [[buffer(0)]],
                                                   device const Hy4Act *rope_key [[buffer(1)]],
                                                   device const Hy4RowInfo *rows [[buffer(2)]],
                                                   device const SplashKvPage *table [[buffer(3)]],
                                                   device const SplashLaneRows *lanes [[buffer(4)]],
                                                   constant Hy4KvWriteParams &p [[buffer(5)]],
                                                   uint2 id [[thread_position_in_grid]]) {
  const SplashLaneRows mine = lanes[p.lane];
  const uint d = id.x;
  if (d >= HY4_LATENT + HY4_ROPE_DIMS || id.y >= mine.rows) return;
  const uint row = mine.first + id.y;
  const uint slot = rows[row].slot;
  const Addressing kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
  const SplashKvPageTensors<bfloat> page = kv.page(table[slot / SplashKvPageTokens]);
  const uint token = slot % SplashKvPageTokens;
  const Hy4Act value = d < HY4_LATENT ? latent[ulong(row) * p.latent_stride + d]
                                      : rope_key[ulong(row) * p.rope_stride + d - HY4_LATENT];
  if (d < HY4_KV_SLOT) page.keys[token * HY4_KV_SLOT + d] = bfloat(value);
  else page.values[token * HY4_KV_SLOT + d - HY4_KV_SLOT] = bfloat(value);
}

// Sushi hy4_latent.append and rangeBf16. Expand on write to retain Splash's
// page format and let the same attention code consume either representation.
[[host_name("hy4_kv_affine")]] kernel void kv_affine(device const Hy4Act *latent [[buffer(0)]],
                                                   device const Hy4Act *rope_key [[buffer(1)]],
                                                   device const Hy4RowInfo *rows [[buffer(2)]],
                                                   device const SplashKvPage *table [[buffer(3)]],
                                                   device const SplashLaneRows *lanes [[buffer(4)]],
                                                   constant Hy4KvWriteParams &p [[buffer(5)]],
                                                   uint2 id [[thread_position_in_grid]]) {
  const SplashLaneRows mine=lanes[p.lane];
  if (id.y>=mine.rows || 2*id.x>=HY4_LATENT) return;
  const uint row=mine.first+id.y, slot=rows[row].slot, d=id.x*2;
  const Addressing kv(SplashKvLayer{p.extent_pages,p.layer_offset},0);
  const SplashKvPageTensors<bfloat> page=kv.page(table[slot/SplashKvPageTokens]);
  const uint base=(slot%SplashKvPageTokens)*HY4_KV_SLOT;
  device const Hy4Act *src=latent+ulong(row)*p.latent_stride+d;
  float x=float(bfloat(src[0])), y=float(bfloat(src[1]));
  float lo=simd_min(min(x,y)), hi=simd_max(max(0.0f,max(x,y)));
  float s=max((hi-lo)/255.0f,1e-7f);
  bool side=abs(lo)>abs(hi);
  s=side?s:-s;
  float edge=side?lo:hi, q=round(edge/s);
  s=q==0.0f?s:edge/q;
  float offset=q==0.0f?0.0f:edge;
  bfloat scale=bfloat(s), bias=bfloat(offset);
  static_assert(HY4_KV_SLOT%2==0);
  device bfloat *dst=d<HY4_KV_SLOT?page.keys+base+d:page.values+base+(d-HY4_KV_SLOT);
  dst[0]=scale*uchar(min(round((x-offset)/s),255.0f))+bias;
  dst[1]=scale*uchar(min(round((y-offset)/s),255.0f))+bias;
  if (id.x<HY4_ROPE_DIMS)
    page.values[base+HY4_LATENT-HY4_KV_SLOT+id.x]=bfloat(rope_key[ulong(row)*p.rope_stride+id.x]);
}

// INT8 pages (kv::Format::Int8, the Splash fork's store rule, common/attention_store.h): a threadgroup of
// HY4_KV_SLOT threads per sequence row; thread d codes K dimension d (latent d) and V dimension d (latent 288 + d,
// or rope d - 224), each tensor at its own scale, its largest magnitude over 127 (values first rounded to bf16).
// Lanes (hy4_kv_int8_lanes, HY4_LANE_BATCH): grid {1, the step's packed rows}; row group.y of every lane at once,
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
// HY4_LANE_TABLE=1: the lanes' page tables through the dispatch's address table, any width.
#define HY4_KV8_FN kv_int8_lt
#define HY4_KV8_LANE_ARGS constant ulong *lane_table [[buffer(6)]],
#define HY4_KV8_PICK(l) reinterpret_cast<device const SplashKvPage *>(lane_table[l])
#include "kv_int8.h"
#undef HY4_KV8_FN
#undef HY4_KV8_LANE_ARGS
#undef HY4_KV8_PICK
#define HY4_KV_INT8(name, dq, lanes)                                                                              \
  template [[host_name(name)]] kernel void kv_int8_t<dq, lanes>(device const Hy4Act *, device const Hy4Act *,     \
                                                         device const Hy4RowInfo *, device const SplashKvPage *, \
                                                         device const SplashLaneRows *, constant Hy4KvWriteParams &, \
                                                         device const SplashKvPage *, device const SplashKvPage *, \
                                                         device const SplashKvPage *, device const SplashKvPage *, \
                                                         device const SplashKvPage *, device const SplashKvPage *, \
                                                         device const SplashKvPage *, uint2, uint, uint, uint);
HY4_KV_INT8("hy4_kv_int8", false, false)
HY4_KV_INT8("hy4_kv_int8_dq", true, false)
HY4_KV_INT8("hy4_kv_int8_lanes", false, true)
#undef HY4_KV_INT8
template [[host_name("hy4_kv_int8_lanes_lt")]] kernel void kv_int8_lt<false, true>(
    device const Hy4Act *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *,
    device const SplashLaneRows *, constant Hy4KvWriteParams &, constant ulong *, uint2, uint, uint, uint);

// Diagnostic (HY4_KV_RANGES): per layer (p.pad0) the largest magnitudes of the rope key, the latent
// 288..511 and the latent 0..287 over every row written, the sum and count of each row's rope / latent 288..511
// ratio and the rows where the rope's is the larger. One simdgroup a sequence row.
[[host_name("hy4_kv_ranges")]] kernel void kv_ranges(device const Hy4Act *latent [[buffer(0)]],
                                                     device const Hy4Act *rope_key [[buffer(1)]],
                                                     device const Hy4RowInfo *rows [[buffer(2)]],
                                                     device const SplashLaneRows *lanes [[buffer(3)]],
                                                     device atomic_uint *stats [[buffer(4)]],
                                                     constant Hy4KvWriteParams &p [[buffer(5)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint lane [[thread_index_in_simdgroup]]) {
  const SplashLaneRows mine = lanes[p.lane];
  if (group.y >= mine.rows) return;
  const uint row = mine.first + group.y;
  float k = 0.0f, v = 0.0f, r = 0.0f;
  for (uint d = lane; d < HY4_KV_SLOT; d += 32) k = max(k, abs(float(bfloat(latent[ulong(row) * p.latent_stride + d]))));
  for (uint d = HY4_KV_SLOT + lane; d < HY4_LATENT; d += 32)
    v = max(v, abs(float(bfloat(latent[ulong(row) * p.latent_stride + d]))));
  for (uint d = lane; d < HY4_ROPE_DIMS; d += 32) r = max(r, abs(float(bfloat(rope_key[ulong(row) * p.rope_stride + d]))));
  k = simd_max(k); v = simd_max(v); r = simd_max(r);
  if (lane == 0) {
    device atomic_uint *s = stats + p.pad0 * 8;
    atomic_fetch_max_explicit(s + 0, as_type<uint>(r), memory_order_relaxed);
    atomic_fetch_max_explicit(s + 1, as_type<uint>(v), memory_order_relaxed);
    atomic_fetch_max_explicit(s + 2, as_type<uint>(k), memory_order_relaxed);
    atomic_fetch_add_explicit(s + 3, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_float *>(s + 4), v > 0.0f ? r / v : 0.0f, memory_order_relaxed);
    atomic_fetch_add_explicit(s + 5, r > v ? 1u : 0u, memory_order_relaxed);
  }
}

// Moves each lane's accepted path's KV rows (paths[lane]: a bit per row of its block, as acceptance wrote it) from
// the slots of their rows (committed + row, hy4_kv_write) to those of their depths, in order of depth (a row's
// target is a slot only an earlier row read); a row at its depth stays, so a chain moves nothing. Grid {layers,
// lanes}; a thread per dimension of the 576 (keys then values of the 288-wide slot).
[[host_name("hy4_kv_path_commit")]] kernel void kv_path_commit(device const SplashKvPage *table0 [[buffer(0)]],
                                                               device const SplashKvPage *table1 [[buffer(1)]],
                                                               device const SplashKvPage *table2 [[buffer(2)]],
                                                               device const SplashKvPage *table3 [[buffer(3)]],
                                                               device const SplashKvPage *table4 [[buffer(4)]],
                                                               device const SplashKvPage *table5 [[buffer(5)]],
                                                               device const SplashKvPage *table6 [[buffer(6)]],
                                                               device const SplashKvPage *table7 [[buffer(7)]],
                                                               device const uint *paths [[buffer(8)]],
                                                               constant Hy4KvPathCommitParams &p [[buffer(9)]],
                                                               uint2 group [[threadgroup_position_in_grid]],
                                                               uint d [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, lane = group.y;
  if (layer >= p.layers || d >= HY4_LATENT + HY4_ROPE_DIMS) return;
  device const SplashKvPage *table =
      SPLASH_LANE_BINDING(lane, table0, table1, table2, table3, table4, table5, table6, table7);
  const Addressing kv(SplashKvLayer{p.extent_pages, p.layer_offsets[layer]}, 0);
  const uint committed = p.committed_tokens[lane];
  for (uint depth = 0, rows = paths[lane]; rows; ++depth, rows &= rows - 1) {
    const uint row = ctz(rows);
    if (row == depth) continue;
    const uint from = committed + row, to = committed + depth;
    const SplashKvPageTensors<bfloat> source = kv.page(table[from / SplashKvPageTokens]);
    const SplashKvPageTensors<bfloat> target = kv.page(table[to / SplashKvPageTokens]);
    const uint fs = from % SplashKvPageTokens, ts = to % SplashKvPageTokens;
    if (d < HY4_KV_SLOT) target.keys[ts * HY4_KV_SLOT + d] = source.keys[fs * HY4_KV_SLOT + d];
    else target.values[ts * HY4_KV_SLOT + d - HY4_KV_SLOT] = source.values[fs * HY4_KV_SLOT + d - HY4_KV_SLOT];
  }
}

// One threadgroup per (row, head); a thread per 2 of the 512 latent columns.
[[host_name("hy4_mla_absorb")]] kernel void mla_absorb(device const Hy4Act *q [[buffer(0)]],
                                                       device const bfloat *kv_b [[buffer(1)]],
                                                       device float *q_latent [[buffer(2)]],
                                                       constant Hy4AbsorbParams &p [[buffer(3)]],
                                                       uint2 group [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, head = group.y;
  threadgroup float nope[HY4_NOPE_DIMS];
  if (tid < HY4_NOPE_DIMS) nope[tid] = float(q[ulong(row) * p.q_stride + head * HY4_QUERY_HEAD + tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 acc = 0.0f;
  const uint j = tid * 2;
  for (uint d = 0; d < HY4_NOPE_DIMS; ++d) {
    const uint w = head * HY4_KV_B_ROWS + d;
    const bfloat2 b = *reinterpret_cast<device const bfloat2 *>(kv_b + ulong(w) * HY4_LATENT + j);
    acc += nope[d] * float2(b);
  }
  device float *out = q_latent + (ulong(row) * p.heads + head) * HY4_Q_LATENT;
  *reinterpret_cast<device float2 *>(out + j) = acc;
  if (tid < HY4_ROPE_DIMS / 2) {
    device const Hy4Act *rope = q + ulong(row) * p.q_stride + head * HY4_QUERY_HEAD + HY4_NOPE_DIMS + 2 * tid;
    out[HY4_LATENT + 2 * tid] = float(rope[0]);
    out[HY4_LATENT + 2 * tid + 1] = float(rope[1]);
  }
}

// One threadgroup per (row, head), 8 simdgroups each taking every 8th key; lane l holds latent dims
// [16 l, 16 l + 16) and rope dims [2 l, 2 l + 2).
template <bool Q8>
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
  const Addressing kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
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
    if constexpr (Q8) {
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
    } else {
      const SplashKvPageTensors<bfloat> page = kv.page(table[s / SplashKvPageTokens]);
      device const bfloat *keys = page.keys + token * HY4_KV_SLOT;
      device const bfloat *values = page.values + token * HY4_KV_SLOT;
      device const bfloat *c = lane < 18 ? keys + lane * 16 : values + lane * 16 - HY4_KV_SLOT;
      for (uint d = 0; d < 16; d += 4) {
        const float4 v = load4(c + d);
        cv[d] = v.x; cv[d + 1] = v.y; cv[d + 2] = v.z; cv[d + 3] = v.w;
      }
      score = qr0 * float(values[224 + lane * 2]) + qr1 * float(values[225 + lane * 2]);
    }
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

#define HY4_MLA_ATTEND(name, q8)                                                                                \
  template [[host_name(name)]] kernel void mla_attend<q8>(                                                       \
      device const float *, device const Hy4Act *, device const Hy4RowInfo *, device const SplashKvPage *,        \
      device const float *, device float *, device const SplashLaneRows *, device const uint *,                  \
      constant Hy4AttendParams &, uint2, uint, uint, uint);
HY4_MLA_ATTEND("hy4_mla_attend", false)
HY4_MLA_ATTEND("hy4_mla_attend_q8", true)
#undef HY4_MLA_ATTEND

// One threadgroup per (row, head); simdgroup g computes values [32 g, 32 g + 32), lanes splitting the 512.
[[host_name("hy4_mla_expand")]] kernel void mla_expand(device const float *o_latent [[buffer(0)]],
                                                       device const bfloat *kv_b [[buffer(1)]],
                                                       device const Hy4Act *gate [[buffer(2)]],
                                                       device Hy4Act *o [[buffer(3)]],
                                                       constant Hy4ExpandParams &p [[buffer(4)]],
                                                       uint2 group [[threadgroup_position_in_grid]],
                                                       uint simd [[simdgroup_index_in_threadgroup]],
                                                       uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, head = group.y;
  device const float *ol = o_latent + (ulong(row) * p.heads + head) * HY4_LATENT + lane * 16;
  float lv[16];
  for (uint d = 0; d < 16; ++d) lv[d] = ol[d];
  for (uint k = 0; k < 32; ++k) {
    const uint v = simd * 32 + k;
    const uint w = head * HY4_KV_B_ROWS + HY4_NOPE_DIMS + v;
    device const bfloat *codes = kv_b + ulong(w) * HY4_LATENT + lane * 16;
    float sum = 0.0f;
    for (uint d = 0; d < 16; d += 4) {
      const float4 b = float4(*reinterpret_cast<device const bfloat4 *>(codes + d));
      sum += dot(b, float4(lv[d], lv[d + 1], lv[d + 2], lv[d + 3]));
    }
    sum = simd_sum(sum);
    if (lane == k) {
      const float value = sum;
      const ulong at = ulong(row) * p.gate_stride + head * HY4_VALUE_DIMS + v;
      const float g = float(gate[at]);
      const Hy4Act attended = Hy4Act(value);
      o[ulong(row) * p.heads * HY4_VALUE_DIMS + head * HY4_VALUE_DIMS + v] =
          Hy4Act(float(attended) * float(Hy4Act(hy4Sigmoid(g))));
    }
  }
}

// ------------------------------------------------------------------------------------------- MoE

// One threadgroup of 512 threads a row: a thread per expert, then top_k rounds of a threadgroup argmax.
[[host_name("hy4_route")]] kernel void route(device const float *logits [[buffer(0)]],
                                             device const float *bias [[buffer(1)]],
                                             device uint *chosen [[buffer(2)]], device float *weights [[buffer(3)]],
                                             constant Hy4RouteParams &p [[buffer(4)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
  // Publish one local winner per SIMD group. Every group can elect
  // the global winner from those sixteen entries in the same way.
  // Ping-pong so no entry is replaced until all readers have finished.
  threadgroup float best[2][16];
  threadgroup uint best_index[2][16];
  threadgroup float picked[HY4_TOP_K];
  const float score = hy4Sigmoid(logits[ulong(row) * p.experts + tid]);
  float choice = tid < p.experts ? score + bias[tid] : -INFINITY;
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
      chosen[ulong(row) * p.top_k + k] = tid;
      picked[k] = score;
      choice = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.top_k) {
    float sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) sum += picked[k];
    weights[ulong(row) * p.top_k + tid] = picked[tid] / (sum + 1e-20f) * p.scale;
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
  float g = float(x[ulong(row) * p.x_stride + c]);
  float u = float(x[ulong(row) * p.x_stride + p.width + c]);
  if (p.clamp > 0.0f) {
    g = min(g, p.clamp);
    u = clamp(u, -p.clamp, p.clamp);
  }
#ifdef F4S_FULL_PRECISION
  y[ulong(row) * p.width + c] = g * hy4Sigmoid(g) * u;
#else
  y[ulong(row) * p.width + c] = Hy4Act(g / (1.0f + exp(-g)) * u);
#endif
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

// y[t][c] = bf16(a[t][c] + g[c] * b[t][c]) (g fp32; DFly's slot-0 fusion gate, used raw).
[[host_name("hy4_gated_add")]] kernel void gated_add(device const Hy4Act *a [[buffer(0)]],
                                                     device const Hy4Act *b [[buffer(1)]],
                                                     device const float *g [[buffer(2)]], device Hy4Act *y [[buffer(3)]],
                                                     constant Hy4AddParams &p [[buffer(4)]],
                                                     uint2 id [[thread_position_in_grid]]) {
  const uint c = id.x * 4, row = id.y;
  if (c >= p.width || row >= p.rows) return;
  const ulong at = ulong(row) * p.width + c;
  *reinterpret_cast<device Hy4Act4 *>(y + at) =
      Hy4Act4(load4(a + at) + *reinterpret_cast<device const float4 *>(g + c) * load4(b + at));
}

// The index of each row's largest value (the lowest index among equals) into out[row], and its softmax
// probability, exp(max - logsumexp), as float bits into out[p.rows + row]: one threadgroup of kThreads a row
// (p.width values, fp32).
[[host_name("hy4_argmax")]] kernel void argmax(device const float *x [[buffer(0)]], device uint *out [[buffer(1)]],
                                               constant Hy4AddParams &p [[buffer(2)]],
                                               uint row [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint simd [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bestValue[kThreads / 32];
  threadgroup uint bestIndex[kThreads / 32];
  threadgroup float sums[kThreads / 32];
  device const float *in = x + ulong(row) * p.width;
  float value = -INFINITY, sum = 0.0f;  // sum: of exp(v - value) over this thread's values
  uint index = 0xFFFFFFFFu;
  for (uint c = tid; c < p.width; c += kThreads) {
    const float v = in[c];
    if (v > value) {
      sum = sum * exp(value - v) + 1.0f;
      value = v;
      index = c;
    } else {
      sum += exp(v - value);
    }
  }
  for (uint offset = 16; offset > 0; offset /= 2) {
    const float v = simd_shuffle_down(value, offset);
    const uint i = simd_shuffle_down(index, offset);
    const float s = simd_shuffle_down(sum, offset);
    const float m = max(value, v);
    const float merged = (value == -INFINITY ? 0.0f : sum * exp(value - m)) + (v == -INFINITY ? 0.0f : s * exp(v - m));
    if (v > value || (v == value && i < index)) index = i;
    value = m;
    sum = merged;
  }
  if (lane == 0) {
    bestValue[simd] = value;
    bestIndex[simd] = index;
    sums[simd] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (uint g = 1; g < kThreads / 32; ++g) {
      const float v = bestValue[g], m = max(value, v);
      const float merged = (value == -INFINITY ? 0.0f : sum * exp(value - m)) + (v == -INFINITY ? 0.0f : sums[g] * exp(v - m));
      if (v > value || (v == value && bestIndex[g] < index)) index = bestIndex[g];
      value = m;
      sum = merged;
    }
    out[row] = index;
    out[p.rows + row] = as_type<uint>(1.0f / sum);
  }
}

// Only DFly's best-ID path uses this. No softmax result is needed.
// Preserve the lowest index across equal maxima, including cross-block ties.
[[host_name("hy4_best_blocks")]] kernel void hy4_best_blocks(device const float *x [[buffer(0)]], device uint2 *tmp [[buffer(1)]],
                            constant Hy4AddParams &p [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  uint id = ~0u;
  for (uint c = 512u * block + lane; c < min(p.width, 512u * (block + 1u)); c += 32u) {
    float value = x[c];
    if (value > best) id = c;
    best = max(value, best);
  }
  const float v = simd_max(best);
  id = simd_min(best == v ? id : ~0u);
  if (lane == 0) tmp[block] = uint2(as_type<uint>(v), id);
}

[[host_name("hy4_best_finish")]] kernel void hy4_best_finish(device const uint2 *tmp [[buffer(0)]], device uint *out [[buffer(1)]],
                            constant Hy4AddParams &p [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  uint id = ~0u;
  for (uint i = lane; i < p.width; i += 32u) {
    const uint2 a = tmp[i];
    const float value = as_type<float>(a.x);
    if (value > best) id = a.y;
    best = max(value, best);
  }
  const float v = simd_max(best);
  id = simd_min(best == v ? id : ~0u);
  if (lane == 0) out[0] = id;
}

// The cost gate and confidence head do not consume the draft's softmax.
// Select the lowest ID among tied maxima, leaving word one for the head.
[[host_name("hy4_best_id")]] kernel void best_id(device const float *x [[buffer(0)]], device uint *out [[buffer(1)]],
                        constant Hy4AddParams &p [[buffer(2)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scores[kThreads/32];
  threadgroup uint indices[kThreads/32];
  float best=-INFINITY;
  uint id=0xffffffffu;
  for (uint c=tid;c<p.width;c+=kThreads) {
    float value=x[c];
    if (value>best) id=c;
    best=max(value,best);
  }
  float v=simd_max(best);
  id=simd_min(best==v?id:0xffffffffu);
  if (!lane) { scores[sg]=v; indices[sg]=id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    best=lane<kThreads/32?scores[lane]:-INFINITY;
    v=simd_max(best);
    id=simd_min(lane<kThreads/32 && best==v?indices[lane]:0xffffffffu);
    if (!lane) out[0]=id;
  }
}

// DFly's block rows at anchor p.rows (Hy4RowInfo, positions, lane rows {0, 6}): row j at position and slot anchor + j,
// seeing the keys before the anchor and the block's rows up to itself. A thread per row.
[[host_name("hy4_dfly_rows")]] kernel void dfly_rows(device Hy4RowInfo *info [[buffer(0)]], device uint *positions [[buffer(1)]],
                                                     device uint *lanes [[buffer(2)]], constant Hy4AddParams &p [[buffer(3)]],
                                                     uint j [[thread_position_in_grid]]) {
  if (j >= p.width) return;
  const uint anchor = p.rows;
  Hy4RowInfo r;
  r.position = anchor + j;
  r.slot = anchor + j;
  r.history = anchor;
  r.block_slot = anchor;
  r.ancestors = (2u << j) - 1;
  r.lane = r.pad1 = r.pad2 = 0;
  info[j] = r;
  positions[j] = anchor + j;
  if (j == 0) {
    lanes[0] = 0;
    lanes[1] = p.width;
  }
}

// DFly's kept row of lane p.rows of a step: the final normed row (bf16, p.width values) of the lane's last retained
// row, its rows' first (lane_rows[lane], SplashLaneRows) plus the highest bit of its retained mask, into `out`.
// One threadgroup.
[[host_name("hy4_dfly_keep")]] kernel void dfly_keep(device const bfloat *rows [[buffer(0)]],
                                                     device const uint *lane_rows [[buffer(1)]],
                                                     device const uint *retained [[buffer(2)]], device bfloat *out [[buffer(3)]],
                                                     constant Hy4AddParams &p [[buffer(4)]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint mask = retained[p.rows];
  if (!mask) return;
  const uint row = lane_rows[2 * p.rows] + 31 - clz(mask);
  for (uint c = tid; c < p.width; c += kThreads) out[c] = rows[ulong(row) * p.width + c];
}

// y[i] = p.rows (u32 words; p.width of them). DFly's logits rows a proposal leaves out: 0, a flat row.
[[host_name("hy4_fill")]] kernel void fill(device uint *y [[buffer(0)]], constant Hy4AddParams &p [[buffer(1)]],
                                           uint i [[thread_position_in_grid]]) {
  if (i < p.width) y[i] = p.rows;
}

// DFly's gate after proposal p.rows - 1: the product of the draft probabilities so far (fp32 bits at
// drafts[8 ..]) against the gate (p.width as fp32 bits); the next proposal's head grid (grid[0..2]) is
// (p.pad0, 1, 1) while it holds, else empty, and the fill's grid at grid[4..6] the other way, (p.pad1, 1, 1).
// One thread.
[[host_name("hy4_dfly_gate")]] kernel void dfly_gate(device const uint *drafts [[buffer(0)]], device uint *grid [[buffer(1)]],
                                                     constant Hy4AddParams &p [[buffer(2)]]) {
  float product = 1.0f;
  for (uint s = 0; s < p.rows; ++s) product *= as_type<float>(drafts[8 + s]);
  const bool pass = product >= as_type<float>(p.width);
  grid[0] = pass ? p.pad0 : 0u;
  grid[1] = 1;
  grid[2] = 1;
  // At 4: the grid of the fill of the proposal's logits row (hy4_fill) where the head does not run.
  grid[4] = pass ? 0u : p.pad1;
  grid[5] = 1;
  grid[6] = 1;
}

// ------------------------------------------------------------------------------------------- TokenHistory

// One threadgroup a row: the 4 streams' gates, then their update.
[[host_name("hy4_tokenHistory_update")]] kernel void tokenHistory_update(device Hy4Act *h [[buffer(0)]],
                                                             device const Hy4Act *keys [[buffer(1)]],
                                                             device const Hy4Act *queries [[buffer(2)]],
                                                             device const Hy4Act *value [[buffer(3)]],
                                                             device const float *per_hc_scales [[buffer(4)]],
                                                             device const uint *mask [[buffer(5)]],
                                                             constant Hy4TokenHistoryParams &p [[buffer(6)]],
                                                             uint row [[threadgroup_position_in_grid]],
                                                             uint tid [[thread_index_in_threadgroup]],
                                                             uint simd [[simdgroup_index_in_threadgroup]],
                                                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[kThreads / 32];
  if (row >= p.rows || !mask[row]) return;
  for (uint i = 0; i < HY4_STREAMS; ++i) {
    const ulong base = (ulong(row) * HY4_STREAMS + i) * HY4_HIDDEN;
    float sum = 0.0f;
    for (uint c = tid; c < HY4_HIDDEN; c += kThreads) sum += float(keys[base + c]) * float(queries[base + c]);
    const float g = float(Hy4Act(group_sum(sum, scratch, simd, lane) / sqrt(float(HY4_HIDDEN))));
    const float magnitude = float(Hy4Act(sqrt(max(abs(g), 1e-6f))));
    const float gate = float(Hy4Act(hy4Sigmoid(sign(g)*magnitude)));
    for (uint c = tid; c < HY4_HIDDEN; c += kThreads) {
      const float v = float(value[ulong(row) * HY4_HIDDEN + c]);
#ifdef F4S_FULL_PRECISION
      const float update = (gate + per_hc_scales[i * HY4_HIDDEN + c]) * v;
#else
      const float update = float(Hy4Act(gate * v + per_hc_scales[i * HY4_HIDDEN + c] * v));
#endif
      h[base + c] = Hy4Act(float(h[base + c]) + update);
    }
  }
}

} // namespace hy4

// The expert store's copy of staged slots into their slots: threadgroup x of job y copies its share of 16-byte
// words, strided over the grid's x.
[[host_name("hy4_slot_copy")]] kernel void slot_copy(device const uchar *staging [[buffer(0)]],
                                                    device const ulong *sources [[buffer(1)]],
                                                    constant Hy4SlotCopyParams &p [[buffer(2)]],
                                                    uint3 group [[threadgroup_position_in_grid]],
                                                    uint3 groups [[threadgroups_per_grid]],
                                                    uint lane [[thread_index_in_threadgroup]]) {
  const uint job = group.y;
  if (job >= p.jobs_bound) return;
  const ulong offset = sources[job * 3], words = sources[job * 3 + 2] / 16;
  device const uint4 *from = reinterpret_cast<device const uint4 *>(staging + offset);
  device uint4 *to = reinterpret_cast<device uint4 *>(sources[job * 3 + 1]);
  for (ulong w = ulong(group.x) * 256 + lane; w < words; w += ulong(groups.x) * 256) to[w] = from[w];
}
