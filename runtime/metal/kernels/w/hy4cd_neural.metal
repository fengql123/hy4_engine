// The GPU's steps around the products that a prompt pass runs on the Neural Engine (hy4/Neural.hpp). The Neural Engine multiplies whole
// numbers of 8 bits, x [rows][inputs] by W [inputs][outputs], and gives sums in half precision. Here the packed weights become such numbers (they
// are whole numbers times a power of two; the QTIP code's are rounded to 1/32), the inputs are transformed as for any product and rounded with one
// step for each row, and the sums go through the output transform into the form that the next step reads.
// The Neural Engine does not mind the order of a matrix' inputs and outputs, so both lie as the threads of a transform hold them: of a block of 128,
// thread `lane` has the elements lane + 32 a, a = 0 .. 3, side by side at places 4 lane + a (of a block of 64: two, at 2 lane + a).
#include "metal/kernels/hy4/codes.h"
#include "metal/kernels/hy4/expert_record.h"
#include "metal/kernels/hy4/activation.h"
#include "metal/kernels/hy4/hy4_abi.h"
#include "metal/kernels/hy4/kv_basis.h"
#include "metal/kernels/hy4/neural_abi.h"
#include "metal/kernels/hy4/seven.h"
#include "metal/kernels/hy4/window.h"

static inline float4 four(const device half *p) { return float4(p[0], p[32], p[64], p[96]); }
static inline float4 four(const device float *p) { return float4(p[0], p[32], p[64], p[96]); }
static inline float4 sigmoid4(float4 x) { return float4(hy4Sigmoid(x.x), hy4Sigmoid(x.y), hy4Sigmoid(x.z), hy4Sigmoid(x.w)); }
static inline float widest(half4 v) { const half4 a = abs(v); return float(max(max(a.x, a.y), max(a.z, a.w))); }
static inline char4 whole(half4 v, float inverse) { return char4(rint(float4(v) * inverse)); }
static inline float inverse_step(float peak) { return 127.0f / max(peak, 1e-20f); }

// The packed matrix as whole numbers, in pieces of p.segment inputs by p.part outputs, for each part its segments: a SIMD group takes 128 inputs and
// every other of the 8 tiles that share 128 outputs, whose bytes for one input lie together. Grid (outputs / 512, inputs / 128) x 8 SIMD groups.
kernel void n_weights(const device uint *tiles [[buffer(0)]], device uchar *to [[buffer(1)]], constant Hy4NeuralWeights &p [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint block = 4u * tg.x + sg / 2u, odd = sg % 2u, c0 = 128u * block, across = p.outputs / 16u, place = 16u * odd + lane / 4u;
  if (c0 >= p.outputs) return;
  const uint i0 = 128u * tg.y;
  const size_t piece = size_t(p.segment) * p.part;
  device uchar *w0 = to + (size_t(c0 / p.part) * (p.inputs / p.segment) + i0 / p.segment) * piece + size_t(i0 % p.segment) * p.part + c0 % p.part;
  #pragma clang loop unroll(disable)
  for (uint t = 0u; t < 8u; ++t) {
    const device uint *w = tiles + (size_t(8u * tg.y + t) * across + 8u * block + odd) * TW;
    half2 d[4][4];
    EACH(a, 4u) {
      if (OB == 128u || 8u * block + odd + 2u * a < across) decode3(load3(w + 2u * a * TW, lane), lane, d[a]);
      else EACH(m, 4u) d[a][m] = half2(0.0h);
    }
    EACH(h, 2u) EACH(j, 2u) EACH(e, 2u) {   // input 16 t + 2 (lane % 4) + 8 j + e, outputs 32 a + place + 8 h
      const uint i = 16u * t + 2u * (lane % 4u) + 8u * j + e, c = place + 8u * h;
      float4 v;
      EACH(a, 4u) v[a] = float(d[a][2u * h + j][e]);
      const uchar4 q = as_type<uchar4>(char4(clamp(rint(v * p.scale), -127.0f, 127.0f)));
      device uchar *row = w0 + size_t(4u * (i % 32u) + i / 32u) * p.part;
      if (OB == 128u) *(device uchar4 *)(row + 4u * c) = q;
      else {
        *(device uchar2 *)(row + 2u * c) = q.xy;
        if (c0 + 64u < p.outputs) *(device uchar2 *)(row + 64u + 2u * c) = q.zw;
      }
    }
  }
}

// Where a SIMD group's 128 inputs from `at` on lie in segments of rows of p.segment bytes: [segment][p.capacity rows][p.segment].
struct Segments { uint segment, capacity; };
static inline size_t segment_place(Segments p, uint row, uint at) { return (size_t(at / p.segment) * p.capacity + row) * p.segment + at % p.segment; }

// 8 rows from `row` on, of `rows`, of a matrix' prepared inputs, held by a SIMD group for each 128 of them: their steps, and the bytes. All of the
// threadgroup takes part.
static inline void round_rows(thread const half4 (&v)[8], threadgroup float (&peaks)[24][8], device char *to, device float *steps, Segments p, uint rows,
                              uint blocks, uint row, uint sg, uint lane) {
  float peak[8];
  EACH(j, 8u) peak[j] = simd_max(widest(v[j]));
  if (lane < 8u) peaks[sg][lane] = peak[lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  EACH(j, 8u) peak[j] = simd_max(lane < blocks ? peaks[lane][j] : 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= blocks) return;
  EACH(j, 8u) if (row + j < rows) {
    const float inverse = inverse_step(peak[j]);
    ((device char4 *)(to + segment_place(p, row + j, 128u * sg)))[lane] = whole(v[j], inverse);
    if (sg == 0u && lane == j) steps[row + j] = 1.0f / inverse;
  }
}

// The inputs of up to three products of the same rows, x [rows][inputs]: a byte an input, a step a row. Grid (1, rows / 8) x a SIMD group for
// each 128 inputs.
template <typename X>
kernel void n_inputs(const device X *x [[buffer(0)]], const device half *su0 [[buffer(1)]], const device half *su1 [[buffer(2)]],
                     const device half *su2 [[buffer(3)]], device char *to0 [[buffer(4)]], device char *to1 [[buffer(5)]], device char *to2 [[buffer(6)]],
                     device float *steps0 [[buffer(7)]], device float *steps1 [[buffer(8)]], device float *steps2 [[buffer(9)]],
                     constant Hy4NeuralInputs &p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float peaks[24][8];
  const uint row = 8u * tg.y, at = 128u * sg + lane;
  EACH(q, 3u) if (q < p.matrices) {
    const float4 s = four((q == 0u ? su0 : q == 1u ? su1 : su2) + at) * PSC;
    half4 v[8];
    EACH(j, 8u) v[j] = row + j < p.rows ? half4(h128(four(x + size_t(row + j) * p.inputs + at) * s, lane)) : half4(0.0h);
    round_rows(v, peaks, q == 0u ? to0 : q == 1u ? to1 : to2, q == 0u ? steps0 : q == 1u ? steps1 : steps2, {p.segment, p.capacity}, p.rows,
               p.inputs / 128u, row, sg, lane);
  }
}
#define INPUTS(NAME, X) template [[host_name(NAME)]] kernel void n_inputs<X>(const device X *, const device half *, const device half *, \
  const device half *, device char *, device char *, device char *, device float *, device float *, device float *, constant Hy4NeuralInputs &, \
  uint2, uint, uint);
INPUTS("n_inputs", float) INPUTS("n_inputs_half", half)

// The inputs of a gated block's down product, from the sums of its gate and up: silu(gate) up, then as n_inputs. Grid (1, rows / 8) x width / 4.
kernel void n_gated(const device half *gate [[buffer(0)]], const device float *gateSteps [[buffer(1)]], const device half *gateOut [[buffer(2)]],
                    const device half *up [[buffer(3)]], const device float *upSteps [[buffer(4)]], const device half *upOut [[buffer(5)]],
                    const device half *su [[buffer(6)]], device char *to [[buffer(7)]], device float *steps [[buffer(8)]],
                    constant Hy4NeuralGated &g [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float peaks[24][8];
  constant Hy4NeuralInputs &p = g.to;
  const uint row = 8u * tg.y, at = 128u * sg + lane;
  const float4 a = four(gateOut + at) * g.gate, b = four(upOut + at) * g.up, s = four(su + at) * PSC;
  half4 v[8];
  EACH(j, 8u) {
    if (row + j >= p.rows) { v[j] = half4(0.0h); continue; }
    const size_t place = size_t(row + j) * p.inputs + 128u * sg;
    const float4 y = h128(float4(((const device half4 *)(gate + place))[lane]), lane) * a * gateSteps[row + j];
    const float4 z = h128(float4(((const device half4 *)(up + place))[lane]), lane) * b * upSteps[row + j];
    v[j] = half4(h128(y * sigmoid4(y) * z * s, lane));
  }
  round_rows(v, peaks, to, steps, {p.segment, p.capacity}, p.rows, p.inputs / 128u, row, sg, lane);
}

// Sums [units][rows][outputs] into rows; steps [rows][units]. Grid (outputs / B, rows / 8) x 32.
template <uint B, typename Y>
kernel void n_rows(const device half *sums [[buffer(0)]], const device float *steps [[buffer(1)]], const device half *svh [[buffer(2)]],
                   device Y *y [[buffer(3)]], constant Hy4NeuralSums &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const uint c = B * tg.x + lane;
  EACH(j, 8u) {
    const uint row = 8u * tg.y + j;
    if (row >= p.rows) return;
    const device half *s = sums + size_t(row) * p.outputs + B * tg.x + (B / 32u) * lane;
    device Y *o = y + size_t(row) * p.outputs + c;
    const device float *step = steps + size_t(row) * p.units;
    const float unit = p.unit * step[0];
    if (B == 64u) {
      const float2 v = h64(float2(*(const device half2 *)s), lane) * unit;
      o[0] = Y(v.x * float(svh[c])); o[32] = Y(v.y * float(svh[c + 32u]));
    } else {
      float4 v = float4(*(const device half4 *)s);
      for (uint u = 1u; u < p.units; ++u) v += float4(*(const device half4 *)(s + size_t(u) * p.apart)) * (step[u] / step[0]);
      v = h128(v, lane) * unit * four(svh + c);
      EACH(a, 4u) o[32u * a] = Y(v[a]);
    }
  }
}
#define ROWS(NAME, B, Y) template [[host_name(NAME)]] kernel void n_rows<B, Y>(const device half *, const device float *, \
  const device half *, device Y *, constant Hy4NeuralSums &, uint2, uint);
ROWS("n_floats_128", 128, float) ROWS("n_floats_64", 64, float) ROWS("n_halves_128", 128, half)

// What lies between two branches of a prompt pass, in one step: the sums of the last one's product, or of two that add up, through the output
// transform (n_rows); with them the update of the rows' streams, and the next branch's inputs (p1_advance, hy4/streams.metal); and what up to three
// products take of these (n_inputs). All of it waits for the memory, which holds nothing in between here but, where p.keep asks for it, the
// inputs. A group has a row, a SIMD group two blocks of 128 elements. Grid (rows) x 384.
kernel void n_between(const device half *sums [[buffer(0)]], const device float *steps [[buffer(1)]], const device half4 *svh [[buffer(2)]],
                      const device half *more [[buffer(3)]], const device float *moreSteps [[buffer(4)]], const device half4 *moreSvh [[buffer(5)]],
                      const device float4 *after [[buffer(6)]], device float *post [[buffer(7)]], device half4 *h [[buffer(8)]],
                      const device half4 *fn [[buffer(9)]], const device float *base [[buffer(10)]], const device float *scale [[buffer(11)]],
                      const device float4 *norm [[buffer(12)]], device half4 *y [[buffer(13)]], const device half4 *su0 [[buffer(14)]],
                      const device half4 *su1 [[buffer(15)]], const device half4 *su2 [[buffer(16)]], device char *to0 [[buffer(17)]],
                      device char *to1 [[buffer(18)]], device char *to2 [[buffer(19)]], device float *steps0 [[buffer(20)]],
                      device float *steps1 [[buffer(21)]], device float *steps2 [[buffer(22)]], constant Hy4NeuralBetween &p [[buffer(23)]],
                      uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint M = 2u * HY4_STREAMS, SGS = 12u, WIDTH = HY4_HIDDEN / 4u, ALL = HY4_STREAMS * WIDTH;
  threadgroup float parts[(M + 1u) * SGS], pre[HY4_STREAMS + 1u];
  threadgroup float4 *ends = (threadgroup float4 *)parts;
  constant Hy4AdvanceParams &q = p.streams;
  const uint block[2] = {sg, sg + SGS}, at[2] = {32u * sg + along(lane), 32u * (sg + SGS) + along(lane)};
  float4 v[2];
  float squares = 0.0f;
  const device float *step = steps + size_t(row) * p.sums.units;
  EACH(i, 2u) {
    const size_t from = size_t(row) * HY4_HIDDEN + 128u * block[i] + 4u * across(lane);
    float4 sum = float4(*(const device half4 *)(sums + from));
    for (uint u = 1u; u < p.sums.units; ++u) sum += float4(*(const device half4 *)(sums + from + size_t(u) * p.sums.apart)) * (step[u] / step[0]);
    v[i] = h128_across(sum, lane) * (p.sums.unit * step[0]) * float4(svh[at[i]]);
    if (q.residual > 1u)
      v[i] += h128_across(float4(*(const device half4 *)(more + from)), lane) * (p.more * moreSteps[row]) * float4(moreSvh[at[i]]);
    squares += dot(v[i], v[i]);
  }
  squares = simd_sum(squares);
  if (lane == 0u) parts[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float own = precise::rsqrt(simd_sum(lane < SGS ? parts[lane] : 0.0f) / float(HY4_HIDDEN) + q.norm_eps);
  EACH(i, 2u) v[i] = after[at[i]] * (v[i] * own);

  device half4 *streams = h + size_t(row) * ALL;
  float mixes[M + 1u] = {};   // and the squares
  EACH(i, 2u) {
    #pragma clang loop unroll(disable)   // unrolled, its reads take twice the time
    for (uint s = 0u; s < HY4_STREAMS; ++s) {
      const uint c = s * WIDTH + at[i];
      const half4 kept = half4(fma(v[i], post[row * HY4_STREAMS + s], float4(streams[c])));
      streams[c] = kept;
      const float4 z = float4(kept);
      EACH(j, M) mixes[j] += dot(z, float4(fn[j * ALL + c]));
      mixes[M] += dot(z, z);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  EACH(j, M + 1u) {
    const float sum = simd_sum(mixes[j]);
    if (lane == 0u) parts[j * SGS + sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < M) {
    float2 sum = 0.0f;
    for (uint i = 0u; i < SGS; ++i) sum += float2(parts[t * SGS + i], parts[M * SGS + i]);
    const float size = precise::rsqrt(sum.y / float(4u * ALL) + q.norm_eps);
    const float gate = 1.0f / (1.0f + precise::exp(-(sum.x * size * scale[t / HY4_STREAMS] + base[t])));
    if (t < HY4_STREAMS) pre[t] = gate + q.hc_eps;
    else post[row * HY4_STREAMS + t - HY4_STREAMS] = gate * q.post_magnitude + q.hc_eps;
    if (t == 0u) pre[HY4_STREAMS] = size;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rough = pre[HY4_STREAMS];   // the streams' own size brings the inputs near 1, where halves hold them; the rest goes into the steps
  half4 x[3][2];
  float3 peak = 0.0f;
  squares = 0.0f;
  EACH(i, 2u) {
    v[i] = 0.0f;
    EACH(s, HY4_STREAMS) v[i] += pre[s] * float4(streams[s * WIDTH + at[i]]);
    v[i] *= rough;
    squares += dot(v[i], v[i]);
    v[i] *= norm[at[i]];
    EACH(k, 3u) if (k < p.to.matrices) {
      x[k][i] = half4(h128_across(v[i] * float4((k == 0u ? su0 : k == 1u ? su1 : su2)[at[i]]) * PSC, lane));
      peak[k] = max(peak[k], widest(x[k][i]));
    }
  }
  const float4 end = float4(simd_max(peak), simd_sum(squares));
  if (lane == 0u) ends[sg] = end;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = simd_max(lane < SGS ? ends[lane].xyz : 0.0f);
  const float size = precise::rsqrt(simd_sum(lane < SGS ? ends[lane].w : 0.0f) / float(HY4_HIDDEN) + q.norm_eps * rough * rough);
  EACH(k, 3u) if (k < p.to.matrices) {
    const float inverse = inverse_step(peak[k]);
    device char *to = k == 0u ? to0 : k == 1u ? to1 : to2;
    EACH(i, 2u) ((device char4 *)(to + segment_place({p.to.segment, p.to.capacity}, row, 128u * block[i])))[across(lane)] = whole(x[k][i], inverse);
    if (t == 0u) (k == 0u ? steps0 : k == 1u ? steps1 : steps2)[row] = size / inverse;
  }
  if (p.keep) EACH(i, 2u) y[size_t(row) * WIDTH + at[i]] = half4(v[i] * size);
}

// A row's queries from their sums: thread `lane` holds a head's inputs lane + 32 k at v[k / 4][k % 4], the rotary part turned to the row's position,
// and into the basis of the cached keys (kv_basis.h) where p.turn says so.
struct QueryRow {
  RotaryTurn turn;
  float unit;
  QueryRow(uint position, const device float *inverse_frequencies, float u, uint lane) : turn(position, inverse_frequencies, lane), unit(u) {}
  inline void of(const device half *sums, const device half *svh, bool basis, uint lane, thread float4 (&v)[2]) const {
    EACH(i, 2u) v[i] = h128(float4(((const device half4 *)(sums + 128u * i))[lane]), lane) * unit * four(svh + 128u * i + lane);
    v[1].zw = turn.of(v[1].zw, basis, lane);
  }
};
// The queries in place, half [rows][heads][192 plain, 64 rotary]. A SIMD group takes 16 heads of a row. Grid (heads / 16, rows) x 32.
kernel void n_queries(device half *q [[buffer(0)]], const device float *steps [[buffer(1)]], const device half *svh [[buffer(2)]],
                      const device uint *positions [[buffer(3)]], const device float *inverse_frequencies [[buffer(4)]],
                      constant Hy4NeuralQueries &p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const QueryRow row(positions[tg.y], inverse_frequencies, p.unit * steps[tg.y], lane);
  #pragma clang loop unroll(disable)
  for (uint h = 16u * tg.x; h < min(16u * tg.x + 16u, p.heads); ++h) {
    device half *to = q + (size_t(tg.y) * p.heads + h) * 256u + lane;
    float4 v[2];
    row.of(to - lane, svh + 256u * h, p.turn, lane, v);
    EACH(k, 8u) to[32u * k] = half(v[k / 4u][k % 4u]);
  }
}
// Those that window.metal reads, two rows in an operand (hy4/window.h); an odd last row goes with zeros. A SIMD group takes 8 heads of two rows.
// Grid (heads / 8, rows / 2) x 32.
kernel void n_queries_paired(device half *q [[buffer(0)]], const device float *steps [[buffer(1)]], const device half *svh [[buffer(2)]],
                             const device uint *positions [[buffer(3)]], const device float *inverse_frequencies [[buffer(4)]],
                             device half2 *back [[buffer(5)]], constant Hy4NeuralQueries &p [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint first = 2u * tg.y, second = min(first + 1u, p.rows - 1u);
  const QueryRow row[2] = {{positions[first], inverse_frequencies, p.unit * steps[first], lane},
                           {positions[second], inverse_frequencies, p.unit * steps[second], lane}};
  const PairedQueries to{(device float *)q, back, p.heads};
  #pragma clang loop unroll(disable)
  for (uint h = 8u * tg.x; h < min(8u * tg.x + 8u, p.heads); ++h) {
    float4 a[2], b[2];
    row[0].of(q + (size_t(first) * p.heads + h) * 256u, svh + 256u * h, p.turn, lane, a);
    row[1].of(q + (size_t(second) * p.heads + h) * 256u, svh + 256u * h, p.turn, lane, b);
    float2 v[8];
    EACH(k, 8u) v[k] = float2(a[k / 4u][k % 4u], second > first ? b[k / 4u][k % 4u] : 0.0f);
    to.put(tg.y, h, v, lane);
  }
}

// kv_b's sums [parts][capacity][part] of tokens into the rings of window.metal: row r at slot (p.slot + r) & p.mask, p.slot a multiple of 8. A
// threadgroup takes two heads of 8 rows, a SIMD group 128 of their outputs; for a token's step it needs the largest of the others too. Grid
// (outputs / 896, rows / 8) x 7 SIMD groups.
kernel void n_keys(const device half *sums [[buffer(0)]], const device float *steps [[buffer(1)]], const device half *svh [[buffer(2)]],
                   device char *keys [[buffer(3)]], device char *values [[buffer(4)]], device float *key_steps [[buffer(5)]],
                   constant Hy4NeuralKeys &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 peaks[14][2];   // of each 64 outputs, for the 8 rows
  const Rings to{keys, values, key_steps, p.outputs / HY4_KV_B_ROWS, p.mask + 1u};
  const uint first = 896u * tg.x + 128u * sg, row = 8u * tg.y, slot = (p.slot + row) & p.mask;
  const device half *s = sums + size_t(first / p.part) * p.apart + size_t(row) * p.part + first % p.part + 4u * lane;
  const float4 by = four(svh + first + lane) * p.unit;
  half4 v[8];
  EACH(j, 8u) v[j] = half4(h128(float4(*(const device half4 *)(s + size_t(j) * p.part)), lane) * by * steps[row + j]);
  EACH(e, 2u) EACH(i, 2u) {
    half4 peak;
    EACH(j, 4u) peak[j] = max(abs(v[4u * i + j][2u * e]), abs(v[4u * i + j][2u * e + 1u]));
    peak = simd_max(peak);
    if (lane == 0u) peaks[2u * sg + e][i] = peak;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  EACH(e, 2u) {   // 64 outputs: the place-th of a head's 7, of which 3 are its key's
    const uint part = 2u * sg + e, place = part % 7u, head = 2u * tg.x + part / 7u;
    const bool value = place > 2u;
    half4 peak[2] = {0.0h, 0.0h};
    for (uint j = part - place + (value ? 3u : 0u); j < part - place + (value ? 7u : 3u); ++j) EACH(i, 2u) peak[i] = max(peak[i], peaks[j][i]);
    if (lane == 0u && place % 3u == 0u && place < 6u) to.put_steps(value, head, slot, peak);
    EACH(k, 2u) {
      const uint a = 2u * e + k;
      const float4 rows[2] = {float4(v[0][a], v[1][a], v[2][a], v[3][a]), float4(v[4][a], v[5][a], v[6][a], v[7][a])};
      to.put(head, 64u * place + lane + 32u * k, slot, rows, peak);
    }
  }
}

// The inputs of the attention's output product: the heads' outputs `values` times the sigmoid of their gates, whose sums over the halves of their
// inputs, `sums` and `others`, get their output transform here, mixed over G blocks (as t_mixprep), transformed and rounded, with a step for each
// 4,096 of a row, which one evaluation takes. A threadgroup has so many of two rows, a SIMD group 4 of their 32 blocks; more would wait for its memory.
// Grid (rows / 2, inputs / 4096) x 8 SIMD groups.
template <uint G>
kernel void n_mixed(const device half *sums [[buffer(0)]], const device float *steps [[buffer(1)]], const device half *svh [[buffer(2)]],
                    const device half *values [[buffer(3)]], const device float *signs [[buffer(4)]], const device uint *perm [[buffer(5)]],
                    const device half *suh [[buffer(6)]], device char *to [[buffer(7)]], device float *own [[buffer(8)]],
                    const device half *others [[buffer(9)]], constant Hy4NeuralMixed &p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 mixed[2][32][32];   // [row][block][thread of its transforms]
  const uint row = 2u * tg.x, first = 32u * tg.y + 4u * sg;
  EACH(b, 4u) {
    const uint from = 128u * perm[first + b];
    const float4 by = four(svh + from + lane) * p.unit, sign = four(signs + from + lane) * (G == 16u ? 0.25f : G == 4u ? 0.5f : 0.35355339059327373f);
    EACH(j, 2u) {
      half4 x = 0.0h;
      if (row + j < p.rows) {
        const size_t at = size_t(row + j) * p.inputs + from;
        const float4 sum = float4(((const device half4 *)(sums + at))[lane]) + float4(((const device half4 *)(others + at))[lane]);
        x = half4(sigmoid4(h128(sum, lane) * by * steps[row + j]) * four(values + at + lane) * sign);
      }
      mixed[j][4u * sg + b][lane] = x;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    threadgroup half2 *at = (threadgroup half2 *)mixed[t / 128u][16u * (t / 64u % 2u)] + t % 64u;   // two elements of 16 blocks
    half2 v[16];
    EACH(m, 16u) v[m] = at[64u * m];
    #pragma clang loop unroll(full)
    for (uint step = 1u; step < G; step <<= 1u)
      EACH(m, 16u) if (!(m & step)) { const half2 x = v[m], y = v[m + step]; v[m] = x + y; v[m + step] = x - y; }
    EACH(m, 16u) at[64u * m] = v[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  half4 z[4][2];
  half2 peak = 0.0h;
  EACH(b, 4u) {
    const float4 s = four(suh + 128u * (first + b) + lane) * PSC;
    EACH(j, 2u) {
      z[b][j] = h128(half4(float4(mixed[j][4u * sg + b][lane]) * s), lane);
      peak[j] = max(peak[j], half(widest(z[b][j])));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup half2 *peaks = (threadgroup half2 *)mixed;
  peak = simd_max(peak);
  if (lane == 0u) peaks[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = simd_max(lane < 8u ? peaks[lane] : 0.0h);
  EACH(j, 2u) if (row + j < p.rows) {
    const float inverse = inverse_step(peak[j]);
    if (sg == 0u && lane == j) own[size_t(row + j) * (p.inputs / 4096u) + tg.y] = 1.0f / inverse;
    EACH(b, 4u) ((device char4 *)(to + segment_place({p.segment, p.capacity}, row + j, 128u * (first + b))))[lane] = whole(z[b][j], inverse);
  }
}
#define N_MIXED(G) template [[host_name("n_mixed_" #G)]] kernel void n_mixed<G>(const device half *, const device float *, const device half *, \
  const device half *, const device float *, const device uint *, const device half *, device char *, device float *, const device half *, \
  constant Hy4NeuralMixed &, uint2, uint, uint, uint);
N_MIXED(4) N_MIXED(8) N_MIXED(16)

// n_gated for a block too wide for one threadgroup, from sums [parts][capacity][part]: half4 z in the places of the bytes n_round makes of them, and the
// widest of each row's 128.
// Grid (rows / 8, inputs / 1024) x 8 SIMD groups.
kernel void n_gated_wide(const device half *gate [[buffer(0)]], const device float *gateSteps [[buffer(1)]], const device half *gateOut [[buffer(2)]],
                         const device half *up [[buffer(3)]], const device float *upSteps [[buffer(4)]], const device half *upOut [[buffer(5)]],
                         const device half *suh [[buffer(6)]], device half *z [[buffer(7)]], device float *peaks [[buffer(8)]],
                         constant Hy4NeuralWide &w [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constant Hy4NeuralMixed &p = w.gate;
  const uint row = 8u * tg.x, block = 8u * tg.y + sg, from = 128u * block;
  if (from >= p.inputs) return;
  const size_t at = size_t(from / p.part) * p.apart + size_t(row) * p.part + from % p.part + 4u * lane;
  const float4 a = four(gateOut + from + lane) * p.unit, b = four(upOut + from + lane) * w.up, s = four(suh + from + lane) * PSC;
  EACH(j, 8u) if (row + j < p.rows) {
    const size_t place = at + size_t(j) * p.part;
    const float4 x = h128(float4(*(const device half4 *)(gate + place)), lane) * a * gateSteps[row + j];
    const float4 y = h128(float4(*(const device half4 *)(up + place)), lane) * b * upSteps[row + j];
    const half4 v = half4(h128(x * sigmoid4(x) * y * s, lane));
    ((device half4 *)(z + segment_place({p.segment, p.capacity}, row + j, from)))[lane] = v;
    const float peak = simd_max(widest(v));
    if (lane == 0u) peaks[size_t(row + j) * (p.inputs / 128u) + block] = peak;
  }
}

// These inputs as bytes, with a step for those of each evaluation, p.each of a row. A SIMD group takes a segment of a row. Grid (inputs / segment, rows) x 32.
kernel void n_round(const device half *z [[buffer(0)]], const device float *peaks [[buffer(1)]], device char *to [[buffer(2)]],
                    device float *steps [[buffer(3)]], constant Hy4NeuralMixed &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, from = tg.x * p.segment, unit = from / p.each;
  float peak = 0.0f;
  for (uint b = lane; b < p.each / 128u; b += 32u) peak = max(peak, peaks[(size_t(row) * p.inputs + unit * p.each) / 128u + b]);
  const float inverse = inverse_step(simd_max(peak));
  if (from % p.each == 0u && lane == 0u) steps[size_t(row) * (p.inputs / p.each) + unit] = 1.0f / inverse;
  const size_t at = segment_place({p.segment, p.capacity}, row, from);
  for (uint i = lane; i < p.segment / 4u; i += 32u) ((device char4 *)(to + at))[i] = whole(((const device half4 *)(z + at))[i], inverse);
}

// ---- The steps around the routed experts' products (hy4/NeuralExperts.hpp), over the pieces of a batch; x_weights (hy4cd_experts.metal) unpacks their
// matrices. The hidden outputs and the outputs lie as there: of a block of 128, thread `lane` has the elements spot(lane) + 8 k at places
// 4 seat(lane) + k.
static inline uint spot(uint lane) { return 32u * (lane / 8u) + lane % 8u; }
static inline uint seat(uint lane) { return 4u * (lane % 8u) + lane / 8u; }
static inline float4 eights(const device half *p) { return float4(p[0], p[8], p[16], p[24]); }
static inline float4 silu_capped(float4 g) {
  g = min(g, 10.0f);
  const float4 y = 1.0f / (1.0f + exp(abs(g)));
  return g * select(1.0f - y, y, g < 0.0f);
}

// The gate's and the up's inputs: the rows' latents times the expert's scales. A SIMD group takes a pick. Grid (picks / SIMD groups, pieces).
kernel void x_inputs(const device float *x [[buffer(0)]], const device ulong *addresses [[buffer(1)]], const device ED *ed [[buffer(2)]],
                     const device Hy4NeuralPiece *pieces [[buffer(3)]], const device uint *picks [[buffer(4)]], device char *to [[buffer(5)]],
                     device float *steps [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const Hy4NeuralPiece p = pieces[tg.y];
  const uint r = tg.x * sgs + sg, place = p.place * p.capacity + r;
  if (r >= p.rows) return;
  const device packed_half4 *s = (const device packed_half4 *)scales_of(addresses, ed[p.expert], p.expert) + lane;
  const device float4 *row = (const device float4 *)(x + size_t(picks[p.first + r] / HY4_TOP_K) * HY4_ROUTED_WIDTH) + lane;
  half4 v[HY4_ROUTED_WIDTH / 128u], peak = 0.0h;
  EACH(q, HY4_ROUTED_WIDTH / 128u) { v[q] = half4(row[32u * q] * float4(half4(s[32u * q]))); peak = max(peak, abs(v[q])); }
  const float inverse = inverse_step(simd_max(widest(peak)));
  device char4 *o = (device char4 *)(to + size_t(place) * HY4_ROUTED_WIDTH) + lane;
  EACH(q, HY4_ROUTED_WIDTH / 128u) o[32u * q] = whole(v[q], inverse);
  if (lane == 0u) steps[place] = 1.0f / inverse;
}

// From the sums of gate and up to the inputs of the down product: silu(gate) up, with the gate at most 10 and up in [-10, 10], times their scales, and
// the transform; none past the expert's K. Grid (picks / 8, pieces) x 12 SIMD groups.
kernel void x_act(const device half *sums [[buffer(0)]], const device float *from [[buffer(1)]], const device ulong *addresses [[buffer(2)]],
                  const device ED *ed [[buffer(3)]], const device Hy4NeuralPiece *pieces [[buffer(4)]], device char *to [[buffer(5)]],
                  device float *steps [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float peaks[24][8];
  const Hy4NeuralPiece p = pieces[tg.y];
  const uint row = 8u * tg.x, at = 128u * sg;
  if (row >= p.rows) return;
  const ED d = ed[p.expert];
  half4 v[8];
  EACH(j, 8u) v[j] = 0.0h;
  if (at < d.K) {
    const device half *s = scales_of(addresses, d, p.expert) + HY4_ROUTED_WIDTH + at + spot(lane);
    const float4 a = eights(s) * p.unit, b = eights(s + d.K) * p.unit, c = eights(s + 2u * d.K) * PSC;
    EACH(j, 8u) if (row + j < p.rows) {
      const uint place = p.place * p.capacity + row + j;
      const device half4 *y = (const device half4 *)(sums + size_t(place) * 2u * p.channels + at) + seat(lane);
      const float step = from[place];
      v[j] = half4(h128(silu_capped(float4(y[0]) * a * step) * clamp(float4(y[d.K / 4u]) * b * step, -10.0f, 10.0f) * c, lane));
    }
  }
  const size_t first = size_t(p.place) * p.capacity;
  round_rows(v, peaks, to + first * p.channels, steps + first, {p.channels, 0u}, p.rows, p.channels / 128u, row, sg, lane);
}

// One thread at work for `steps` steps, while the GPU would only wait for the Neural Engine. It writes nothing: the numbers repeat after 2^32 steps.
kernel void n_occupy(device uint *out [[buffer(0)]], constant uint &steps [[buffer(1)]], uint at [[thread_position_in_grid]]) {
  uint x = at;
  for (uint k = 0u; k < steps; ++k) x = x * 1664525u + 1013904223u;
  if (x == at && steps) out[0] = x;
}

// The picks' outputs, half [pick][width] in the places of e_out. A SIMD group takes a pick. Grid (picks / SIMD groups, pieces).
kernel void x_out(const device half *sums [[buffer(0)]], const device float *from [[buffer(1)]], const device ulong *addresses [[buffer(2)]],
                  const device ED *ed [[buffer(3)]], const device Hy4NeuralPiece *pieces [[buffer(4)]], const device uint *picks [[buffer(5)]],
                  device half *out [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const Hy4NeuralPiece p = pieces[tg.y];
  const uint r = tg.x * sgs + sg, place = p.place * p.capacity + r;
  if (r >= p.rows) return;
  const ED d = ed[p.expert];
  const float by = p.unit * from[place];
  const device half *s = scales_of(addresses, d, p.expert) + HY4_ROUTED_WIDTH + 3u * d.K + spot(lane);
  const device half4 *y = (const device half4 *)(sums + size_t(place) * HY4_ROUTED_WIDTH) + seat(lane);
  device half4 *o = (device half4 *)(out + size_t(picks[p.first + r]) * HY4_ROUTED_WIDTH) + lane;
  EACH(q, HY4_ROUTED_WIDTH / 128u) o[32u * q] = half4(float4(y[32u * q]) * (eights(s + 128u * q) * by));
}
