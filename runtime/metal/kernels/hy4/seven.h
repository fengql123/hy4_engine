#pragma once
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// The products of a prompt pass by the scheme of Strassen and Winograd: two blocks of 8 outputs, two of 8 inputs and two of 8 rows take
// 7 products of 8 x 8 matrices where the plain way takes 8. With the weights A (outputs, inputs) and the prepared inputs B (inputs, rows):
//   S1 = A21 + A22, S2 = S1 - A11, S3 = A11 - A21, S4 = A12 - S2        once for all rows of a SIMD group
//   T3 = B22 - B12, T2 = T3 + B11, T1 = B22 - T2, T4 = T2 - B21         once for all its outputs
//   P1 = A11 B11, P2 = A12 B21, P3 = S4 B22, P4 = A22 T4, P5 = S1 T1, P6 = S2 T2, P7 = S3 T3
//   C11 = P1 + P2, C12 = P1 + P6 + P5 + P3, C21 = P1 + P6 + P7 - P4, C22 = P1 + P6 + P7 + P5        once at the end
// S and T are half: the cores issue half additions beside another SIMD group's matrix products. The weights lie on a grid of few bits,
// so that S is exact; T rounds. No product takes B12 alone, so the inputs hold T3 in its place, rounded once.
#define EACH(V, N) _Pragma("clang loop unroll(full)") for (uint V = 0u; V < (N); ++V)
typedef simdgroup_matrix<half, 8, 8> Half8;
typedef simdgroup_matrix<float, 8, 8> Float8;

// A thread's place in a matrix of 8 x 8: input or output x of 8, rows y and y + 1 of 8.
static inline uint2 matrix_place(uint lane) { return uint2(((lane >> 2u) & 4u) + ((lane >> 1u) & 3u), ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u); }
static inline Half8 matrix_of(half2 v) { Half8 m; m.thread_elements()[0] = v.x; m.thread_elements()[1] = v.y; return m; }
static inline half2 half2_of(uint v) { return as_type<half2>(v); }

// Prepared inputs lie as the threads of a product read them: for each 16 inputs a block of 32 threads' pairs of half2 for every 8 rows,
// rows y, y + 1 of input x, then of input x + 8. For the second 8 rows of 16 the first of the two is their difference, (x + 8) - x.
// put_rows writes the 8 rows of a SIMD group that holds 128 inputs of them (v[i]: input lane + 32 i, rows 0 to 3 and 4 to 7) from `to`
// on, the next 16 inputs `step` pairs further.
static inline void put_rows(device uint2 *to, size_t step, bool second, thread const half4 (&v)[4][2], uint lane) {
  const bool upper = (lane & 8u) != 0u;
  const uint thread0 = ((lane & 3u) << 1u) | (upper ? 8u : 0u) | ((lane & 4u) << 2u);
  EACH(i, 4u) {
    const half4 got = simd_shuffle_xor(upper ? v[i][0] : v[i][1], ushort(8));
    const half4 low = upper ? got : v[i][0], high = upper ? v[i][1] : got, first = second ? high - low : low;
    *(device uint4 *)(to + ((lane >> 4u) + 2u * i) * step + thread0) =
        uint4(as_type<uint>(first.xy), as_type<uint>(high.xy), as_type<uint>(first.zw), as_type<uint>(high.zw));
  }
}

// The weights' operands of a panel of 16 outputs, from its four blocks.
static inline void weight_sums(half2 a11, half2 a12, half2 a21, half2 a22, thread Half8 (&s)[7]) {
  const half2 s1 = a21 + a22, s2 = s1 - a11;
  s[0] = matrix_of(a11); s[1] = matrix_of(a12); s[2] = matrix_of(a12 - s2); s[3] = matrix_of(a22);
  s[4] = matrix_of(s1); s[5] = matrix_of(s2); s[6] = matrix_of(a11 - a21);
}
// The inputs' of 16 rows: a thread's pairs of the first 8 and of the second.
static inline void input_sums(uint2 first, uint2 second, thread Half8 (&t)[7]) {
  const half2 b11 = half2_of(first.x), b21 = half2_of(first.y), t3 = half2_of(second.x), b22 = half2_of(second.y), t2 = t3 + b11;
  t[0] = matrix_of(b11); t[1] = matrix_of(b21); t[2] = matrix_of(b22); t[3] = matrix_of(t2 - b21);
  t[4] = matrix_of(b22 - t2); t[5] = matrix_of(t2); t[6] = matrix_of(t3);
}
static inline void add_products(thread Float8 (&sum)[7], thread const Half8 (&s)[7], thread const Half8 (&t)[7]) {
  EACH(i, 7u) simdgroup_multiply_accumulate(sum[i], s[i], t[i], sum[i]);
}
// c[2 m + i]: outputs x + 8 i of rows y + 8 m and the next.
static inline void output_sums(thread Float8 (&sum)[7], thread float2 (&c)[4]) {
  float2 p[7];
  EACH(i, 7u) p[i] = float2(sum[i].thread_elements()[0], sum[i].thread_elements()[1]);
  const float2 u = p[0] + p[5], v = u + p[6];
  c[0] = p[0] + p[1]; c[1] = v - p[3]; c[2] = u + p[4] + p[2]; c[3] = v + p[4];
}

// A SIMD group's products of 32 outputs, two panels of 16, with R rows: 16 at a time by 7 products, the last 8 of 8 or 24 by the plain 8.
template <uint R> struct RowSums { Float8 seven[2][R > 8u ? R / 16u : 1u][7], eight[R / 8u % 2u ? 4u : 1u]; };
template <uint R> static inline void clear(thread RowSums<R> &sum) {
  if constexpr (R > 8u) { EACH(e, 2u) EACH(q, R / 16u) EACH(i, 7u) sum.seven[e][q][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
  if constexpr (R / 8u % 2u) { EACH(a, 4u) sum.eight[a] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
}
// 16 inputs: w[panel] the panel's four blocks, b the rows' prepared inputs.
template <uint R> static inline void add_rows(thread RowSums<R> &sum, thread const half2 (&w)[2][4], const device uint2 *b) {
  if constexpr (R > 8u) {
    Half8 s[2][7];
    EACH(e, 2u) weight_sums(w[e][0], w[e][1], w[e][2], w[e][3], s[e]);
    EACH(q, R / 16u) {
      Half8 t[7];
      input_sums(b[64u * q], b[64u * q + 32u], t);
      EACH(e, 2u) add_products(sum.seven[e][q], s[e], t);
    }
  }
  if constexpr (R / 8u % 2u) {
    const uint2 pair = b[4u * (R - 8u)];
    const Half8 t[2] = {matrix_of(half2_of(pair.x)), matrix_of(half2_of(pair.y))};
    EACH(e, 2u) EACH(i, 2u) EACH(j, 2u) simdgroup_multiply_accumulate(sum.eight[2u * e + i], matrix_of(w[e][2u * i + j]), t[j], sum.eight[2u * e + i]);
  }
}
// v[a][q]: outputs x + 8 a of rows y + 8 q and the next.
template <uint R> static inline void rows_of(thread RowSums<R> &sum, thread float2 (&v)[4][R / 8u]) {
  if constexpr (R > 8u) { EACH(e, 2u) EACH(q, R / 16u) {
    float2 c[4];
    output_sums(sum.seven[e][q], c);
    EACH(m, 2u) EACH(i, 2u) v[2u * e + i][2u * q + m] = c[2u * m + i];
  } }
  if constexpr (R / 8u % 2u) { EACH(a, 4u) v[a][R / 8u - 1u] = float2(sum.eight[a].thread_elements()[0], sum.eight[a].thread_elements()[1]); }
}

// Products C = A B of plain matrices, for a SIMD group's 32 rows of A and 32 columns of B, where a thread reads runs of neighbours: rows
// x + 8 i of A, and what it computes are those rows of C at columns y + 8 m and the next. The order of the inputs in a step is free as
// long as both sides keep it, and so is that of the columns.
typedef Float8 Sums[2][2][7];
static inline void clear(thread Sums &sum) { EACH(i, 2u) EACH(m, 2u) EACH(k, 7u) sum[i][m][k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
// The operands of 16 columns: b11, b12 input x of columns y and y + 8 (and the next ones), b21, b22 input x + 8.
static inline void column_sums(half2 b11, half2 b12, half2 b21, half2 b22, thread Half8 (&t)[7]) {
  const half2 t3 = b22 - b12, t2 = t3 + b11;
  t[0] = matrix_of(b11); t[1] = matrix_of(b21); t[2] = matrix_of(b22); t[3] = matrix_of(t2 - b21);
  t[4] = matrix_of(b22 - t2); t[5] = matrix_of(t2); t[6] = matrix_of(t3);
}
// 32 inputs in two steps, B by columns (its rows hold a column's inputs): input 4 (y + e) + 2 s + j is the e-th of a thread's pair in block
// j of step s. a[i][e]: 4 inputs from 4 (y + e) on of row x + 8 i; b[m][e]: 4 inputs from 4 x on of column y + e + 8 m, times by[m][e].
template <bool Scaled>
static inline void dot_steps(thread const half4 (&a)[4][2], thread const half4 (&b)[4][2], thread const half2 (&by)[4], thread Sums &sum) {
  EACH(s, 2u) {
    Half8 l[2][7], r[2][7];
    EACH(i, 2u) weight_sums(half2(a[2u * i][0][2u * s], a[2u * i][1][2u * s]), half2(a[2u * i][0][2u * s + 1u], a[2u * i][1][2u * s + 1u]),
                            half2(a[2u * i + 1u][0][2u * s], a[2u * i + 1u][1][2u * s]),
                            half2(a[2u * i + 1u][0][2u * s + 1u], a[2u * i + 1u][1][2u * s + 1u]), l[i]);
    EACH(m, 2u) {
      half2 v[4];   // b11, b12, b21, b22
      EACH(k, 4u) v[k] = half2(b[2u * m + k % 2u][0][2u * s + k / 2u], b[2u * m + k % 2u][1][2u * s + k / 2u]);
      if (Scaled) EACH(k, 4u) v[k] *= by[2u * m + k % 2u];
      column_sums(v[0], v[1], v[2], v[3], r[m]);
    }
    EACH(i, 2u) EACH(m, 2u) add_products(sum[i][m], l[i], r[m]);
  }
}
// 16 inputs in a step, B by rows: column 4 y + 2 m + e of 32 is the e-th of a thread's pair in block m. a[i]: inputs y, y + 1, y + 8, y + 9 of
// row x + 8 i; b[j][m]: columns 4 (y + m) to 4 (y + m) + 3 of input x + 8 j.
static inline void sum_step(thread const half4 (&a)[4], thread const half4 (&b)[2][2], thread Sums &sum) {
  Half8 l[2][7], r[2][7];
  EACH(i, 2u) weight_sums(a[2u * i].xy, a[2u * i].zw, a[2u * i + 1u].xy, a[2u * i + 1u].zw, l[i]);
  EACH(m, 2u) column_sums(b[0][m].xy, b[0][m].zw, b[1][m].xy, b[1][m].zw, r[m]);
  EACH(i, 2u) EACH(m, 2u) add_products(sum[i][m], l[i], r[m]);
}
// c[i][m]: row x + 8 i of C at columns y + 8 m and the next (after dot_steps), 4 y + 2 m and the next (after sum_step).
static inline void product_of(thread Sums &sum, thread float2 (&c)[4][4]) {
  EACH(i, 2u) EACH(m, 2u) {
    float2 v[4];
    output_sums(sum[i][m], v);
    EACH(k, 4u) c[2u * i + k % 2u][2u * m + k / 2u] = v[k];
  }
}
