// The products of a prompt's rows with plain BF16 matrices (the token history's and the indexer's), by 7 matrix products instead of 8
// (seven.h): y [rows][outputs] = x [rows][inputs] w [outputs][inputs]' (+ bias). A SIMD group takes 32 rows and 32 outputs over all inputs,
// a multiple of 32; a row or an output past the last stands for the last one and is not written. Many outputs read each input often, and
// many rows each weight: those come in half (to_half), as the conversion would cost as much as the products.
// Grid (outputs / 128, rows / 32) x 128.
#include "seven.h"
#include "hy4_abi.h"

template <typename X, typename W, typename Y>
kernel void plain_product(device const W *w [[buffer(0)]], device const X *x_ [[buffer(1)]], device Y *y_ [[buffer(2)]],
                          device const bfloat *bias [[buffer(3)]], constant Hy4LinearParams &p [[buffer(4)]],
                          uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y, r0 = 32u * g.y, c0 = 128u * g.x + 32u * sg;
  if (c0 >= p.outputs) return;
  device const vec<X, 4> *rows = reinterpret_cast<device const vec<X, 4> *>(x_ + 4u * y);
  device const vec<W, 4> *columns = reinterpret_cast<device const vec<W, 4> *>(w + 4u * x);
  uint row[4], column[4][2];
  EACH(i, 4u) row[i] = min(r0 + x + 8u * i, p.rows - 1u) * (p.x_stride / 4u);
  EACH(m, 4u) EACH(e, 2u) column[m][e] = min(c0 + y + e + 8u * m, p.outputs - 1u) * (p.inputs / 4u);
  const half2 none[4] = {};
  Sums sum;
  clear(sum);
  for (uint c = 0u; c < p.inputs / 32u; ++c) {
    half4 a[4][2], b[4][2];
    EACH(i, 4u) EACH(e, 2u) a[i][e] = half4(rows[row[i] + 8u * c + e]);
    EACH(m, 4u) EACH(e, 2u) b[m][e] = half4(columns[column[m][e] + 8u * c]);
    dot_steps<false>(a, b, none, sum);
  }
  float2 v[4][4];
  product_of(sum, v);
  EACH(i, 4u) EACH(m, 4u) EACH(e, 2u) {
    const uint r = r0 + x + 8u * i, o = c0 + y + e + 8u * m;
    if (r < p.rows && o < p.outputs) y_[size_t(r) * p.y_stride + p.y_column + o] = Y(v[i][m][e] + (p.has_bias ? float(bias[o]) : 0.0f));
  }
}
#define PLAIN(NAME, X, W, Y) template [[host_name("plain_product_" #NAME)]] kernel void plain_product<X, W, Y>( \
  device const W *, device const X *, device Y *, device const bfloat *, constant Hy4LinearParams &, uint2, uint, uint);
PLAIN(half_bf16, half, bfloat, bfloat) PLAIN(half_half, half, half, bfloat) PLAIN(half_f32, half, half, float)

// Grid (values / 1024) x 256.
template <typename T>
kernel void to_half(device const vec<T, 4> *x [[buffer(0)]], device half4 *y [[buffer(1)]], uint id [[thread_position_in_grid]]) { y[id] = half4(x[id]); }
template [[host_name("to_half_f32")]] kernel void to_half<float>(device const float4 *, device half4 *, uint);
template [[host_name("to_half_bf16")]] kernel void to_half<bfloat>(device const bfloat4 *, device half4 *, uint);
