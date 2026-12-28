#pragma once
#include "metal/kernels/hy4/seven.h"
// Two rows of inputs in one FP32 operand, so that one multiply-add does two products: the token packing of Magnitude
// (https://github.com/magnitudedev/magnitude, Apache-2.0), written anew for weights that are whole numbers of at most 127. For S inputs, 16 or
// 32, a of an even row and b of the odd one after it
//   operand = 65536 rint(p a) + q b     sum of w times it = 65536 E + O,  E = sum w rint(p a),  O = q sum w b.
// E is whole: the sum over 65536 rounds to it and the rest is O, as long as O stays within 16 bits. No weights reach more than the largest
// of them (`most`) times the sum of the inputs' sizes, which sets q; the field also holds what S additions (at most 128 each below 2^32)
// and the operands round.
// E only has to keep the sum below 2^32: its larger field makes the errors of both rows equal, 0.9% of a sum with S = 16 and 1.5% with 32,
// from the rounded inputs of the even row and the 24 bits of the FP32 sum in the odd one.
// The parts are added up in FP16, times PAIR_UNIT / p and PAIR_UNIT / q: beside other SIMD groups' matrix products, as FP32 cannot.
constant constexpr float PAIR_UNIT = 65536.0f;
constexpr float odd_field(uint S) { return 32767.0f - 128.0f * float(S) - 960.0f; }
constexpr float even_field(uint S) { return (S == 32u ? 2.18f : 1.75f) * odd_field(S); }

static inline Float8 matrix_of(float2 v) { Float8 m; m.thread_elements()[0] = v.x; m.thread_elements()[1] = v.y; return m; }

// The operands of 8 rows (SIMD group sg of a tile's R / 8) for the 128 inputs from `base` on, v[j][h] input lane + 32 j of rows 4 h to 4 h + 3,
// as the threads of a product read them. to: [16 inputs][R / 16][32 threads], pairs y and y + 1 of 8 at input x, then at x + 8.
// back: [S inputs][R / 16][4], the factors back of rows 2 y to 2 y + 3 of 16.
template<uint R, uint S = 32u>
static inline void put_pairs(device float4* to, device half4* back, uint base, uint sg, float most, thread const float4 (&v)[4][2], uint lane) {
  const bool upper = (lane & 8u) != 0u, second = lane >= 16u;
  const uint place = ((lane & 4u) << 2u) | ((lane & 3u) << 1u) | (sg % 2u * 8u) | (upper ? 1u : 0u);
  const float4 field = float4(even_field(S), odd_field(S), even_field(S), odd_field(S)) / most;
  EACH(j, 4u) {
    float2 pair[2];
    EACH(h, 2u) {
      const float4 size = abs(v[j][h]);
      float4 sum;
      if (S == 32u) sum = simd_sum(size);
      else { const float4 low = simd_sum(second ? 0.0f : size), high = simd_sum(second ? size : 0.0f); sum = second ? high : low; }
      sum = max(sum, 1e-20f);
      const float4 a = v[j][h] * fast::divide(field, sum);
      pair[h] = fma(rint(a.xz), 65536.0f, a.yw);
      if (lane % S == 0u) back[(((base + 32u * j + lane) / S) * (R / 16u) + sg / 2u) * 4u + sg % 2u * 2u + h] = half4(sum * (PAIR_UNIT / field));
    }
    const float2 got = simd_shuffle_xor(upper ? pair[0] : pair[1], ushort(8));
    to[((base / 16u + 2u * j + lane / 16u) * (R / 16u) + sg / 2u) * 32u + place] = upper ? float4(got, pair[1]) : float4(pair[0], got);
  }
}

// A SIMD group's products of 32 outputs, two panels of 16, with P x 16 rows for 16 inputs, the first of a sum or the rest: w[e][i] the weights of
// output x + 8 (2 e + i) at inputs y, y + 1, y + 8, y + 9.
template<uint P>
static inline void add_pairs(thread Float8 (&acc)[P][4], thread const half4 (&w)[2][2], const device float4* x, bool first) {
  EACH(p, P) {
    const float4 v = x[32u * p];
    const Float8 low = matrix_of(v.xy), high = matrix_of(v.zw);
    EACH(a, 4u) {
      const Half8 m = matrix_of(w[a / 2u][a % 2u].xy);
      if (first) simdgroup_multiply(acc[p][a], m, low); else simdgroup_multiply_accumulate(acc[p][a], m, low, acc[p][a]);
    }
    EACH(a, 4u) simdgroup_multiply_accumulate(acc[p][a], matrix_of(w[a / 2u][a % 2u].zw), high, acc[p][a]);
  }
}
// Where FP32 numbers are 2^-shift apart, the unit of the weights.
constexpr float whole_at(uint shift) { return 1.5f * float(1u << (23u - shift)); }
// The parts of a sum over S inputs, of its even and its odd row at one output, then at the next. C: whole_at the weights' unit.
static inline half4 parts_of(thread const Float8 &acc, float C) {
  const float2 v = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
  const float2 even = fma(v, 0x1p-16f, C) - C, odd = fma(even, -65536.0f, v);
  return half4(half(even.x), half(odd.x), half(even.y), half(odd.y));
}
// sum[p][a]: output x + 8 a of rows 16 p + 2 y and the three after it, times PAIR_UNIT.
template<uint P>
static inline void part_pairs(thread half4 (&sum)[P][4], thread Float8 (&acc)[P][4], const device half4* back, float C) {
  EACH(p, P) {
    const half4 by = back[4u * p];
    EACH(a, 4u) sum[p][a] = fma(parts_of(acc[p][a], C), by, sum[p][a]);
  }
}

// The attention's products: from the right whole numbers of 8 bits as half, the codes of cached latents or of keys and values, and from the left two
// heads or rows in an operand.
static inline float2 code_field(uint S) { return float2(even_field(S), odd_field(S)) / 127.0f; }
// Four codes as half. The step over c / 127 takes the fewest instructions, and its product with 127 rounds back to c.
static inline half4 codes_of(uint four) { return unpack_snorm4x8_to_half(four) * 127.0h; }

// Writes the operand of two numbers at one of 32 inputs, each thread's own, for sums of S = 32 inputs, of 16 (threads with the same bit 1) or of 8
// (the same two low bits), as add_inputs takes them; and the factors of the thread's sum, times `unit`, `apart` from the next sum's.
template <uint S>
static inline void put_pair(device float *to, device half2 *back, uint apart, float unit, float2 v, uint lane) {
  float2 sum = abs(v);
  if (S == 32u) sum = simd_sum(sum);
  else {
    if (S == 16u) sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(4)); sum += simd_shuffle_xor(sum, ushort(8)); sum += simd_shuffle_xor(sum, ushort(16));
  }
  const float2 by = max(sum, 1e-20f) / code_field(S), whole = v / by;
  *to = fma(rint(whole.x), 65536.0f, whole.y);
  if (lane < 4u && lane % (S / 8u) == 0u) back[lane / (S / 8u) * apart] = half2(by * unit);
}
// N x 8 operands at inputs y and y + 1 times the codes of input x at columns y + 8 m and the next, the first inputs of a sum or more of them.
template <uint N, uint M>
static inline void add_codes(thread Float8 (&acc)[N][M], thread const float2 (&pairs)[N], thread const half2 (&codes)[M], bool first) {
  Half8 b[M];
  EACH(m, M) b[m] = matrix_of(codes[m]);
  EACH(n, N) {
    const Float8 a = matrix_of(pairs[n]);
    EACH(m, M) if (first) simdgroup_multiply(acc[n][m], a, b[m]); else simdgroup_multiply_accumulate(acc[n][m], a, b[m], acc[n][m]);
  }
}
// sum[n][m]: both rows of operand x + 8 n at column y + 8 m, then at the next, times by[n].
template <uint N, uint M>
static inline void part_codes(thread half4 (&sum)[N][M], thread Float8 (&acc)[N][M], thread const half2 (&by)[N]) {
  EACH(n, N) EACH(m, M) sum[n][m] = fma(parts_of(acc[n][m], whole_at(0u)), by[n].xyxy, sum[n][m]);
}
// Adds the products of 32 inputs in sums of S: a[n][e][s] operand x + 8 n at input 4 (y + e) + s, b[s][m] the codes of input 4 x + s at columns
// y + 8 m and the next, by[k] the factors of the k-th sum.
template <uint S, uint N, uint M>
static inline void add_inputs(thread half4 (&sum)[N][M], thread const float4 (&a)[N][2], thread const half2 (&b)[4][M],
                              thread const half2 (&by)[32u / S][N]) {
  Float8 acc[N][M];
  EACH(s, 4u) {
    float2 pairs[N];
    EACH(n, N) pairs[n] = float2(a[n][0][s], a[n][1][s]);
    add_codes(acc, pairs, b[s], s % (S / 8u) == 0u);
    if (s % (S / 8u) == S / 8u - 1u) part_codes(sum, acc, by[s / (S / 8u)]);
  }
}
// The softmax over 32 tokens, 8 of each thread; those of the same tile differ in lane bits 0 and 3. z[o]: the scores of head or row o, in log2, -1e30
// for a token it does not see. whole: the probabilities times the tokens' steps as whole numbers, both o in an operand for sums of 32, and unit[o]
// what one of them stands for; mass[o] = log2 of the sum of exp2(z). They are all positive, which makes the errors of both equal at another ratio
// of the fields.
static inline void weigh(thread const float4 (&z)[2][2], thread const float4 (&step)[2], thread float4 (&whole)[2], thread float2 &mass,
                         thread float2 &unit) {
  const float2 field = float2(1.4f, 1.0f) * odd_field(32u) / 127.0f;
  float4 w[2][2];
  EACH(o, 2u) {
    const float4 m = max(z[o][0], z[o][1]);
    float most = max(max(m.x, m.y), max(m.z, m.w));
    most = max(most, simd_shuffle_xor(most, ushort(1)));
    most = max(most, simd_shuffle_xor(most, ushort(8)));
    float2 total = 0.0f;   // of the probabilities, and of those times the steps
    EACH(e, 2u) {
      const float4 v = exp2(z[o][e] - most);
      w[o][e] = v * step[e];
      total += float2(v.x + v.y + v.z + v.w, w[o][e].x + w[o][e].y + w[o][e].z + w[o][e].w);
    }
    total += simd_shuffle_xor(total, ushort(1));
    total += simd_shuffle_xor(total, ushort(8));
    const float by = field[o] / max(total.y, 1e-30f);
    EACH(e, 2u) w[o][e] *= by;
    mass[o] = most + log2(total.x);   // stays -1e30 where none is seen
    unit[o] = total.y / (total.x * field[o]);
  }
  EACH(e, 2u) whole[e] = fma(rint(w[0][e]), 65536.0f, w[1][e]);
}
