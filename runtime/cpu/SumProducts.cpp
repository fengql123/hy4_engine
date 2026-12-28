#include "cpu/SumProducts.hpp"

#include <arm_sme.h>

namespace splash::cpu {
namespace {
#define INLINE inline __attribute__((always_inline))
// The matrix unit adds the products of 16 rows of n with 16 of m, 4 inputs or 2 halves at a time, to a tile of 16 x 16 sums, of which it has four.
template<bool kHalves, int kTile> INLINE void add(svint8_t n, svint8_t m) __arm_streaming __arm_inout("za") {
  const svbool_t all = svptrue_b8();
  if constexpr (kHalves) svmopa_za32_f16_m(kTile, all, all, svreinterpret_f16(n), svreinterpret_f16(m));
  else svmopa_za32_s8_m(kTile, all, all, n, m);
}
// 32 rows of n by 32 of m.
template<bool kHalves>
INLINE void square(const int8_t *n, const int8_t *m, size_t panel, int32_t *to, size_t stride) __arm_streaming __arm_inout("za") {
  const svcount_t bytes = svptrue_c8(), words = svptrue_c32();
  svzero_za();
  for (size_t at = 0; at < panel; at += 128) {
    const svint8x2_t n0 = svld1_s8_x2(bytes, n + at), m0 = svld1_s8_x2(bytes, m + at);
    const svint8x2_t m1 = svld1_s8_x2(bytes, m + panel + at), n1 = svld1_s8_x2(bytes, n + panel + at);
    add<kHalves, 0>(svget2_s8(n0, 0), svget2_s8(m0, 0));
    add<kHalves, 2>(svget2_s8(n0, 0), svget2_s8(m1, 0));
    add<kHalves, 1>(svget2_s8(n1, 0), svget2_s8(m0, 0));
    add<kHalves, 3>(svget2_s8(n1, 0), svget2_s8(m1, 0));
    add<kHalves, 0>(svget2_s8(n0, 1), svget2_s8(m0, 1));
    add<kHalves, 2>(svget2_s8(n0, 1), svget2_s8(m1, 1));
    add<kHalves, 1>(svget2_s8(n1, 1), svget2_s8(m0, 1));
    add<kHalves, 3>(svget2_s8(n1, 1), svget2_s8(m1, 1));
  }
  for (uint32_t i = 0; i < 16; i += 2) {   // tiles 0 and 2 are one tile of 16-bit words, 1 and 3 another: four vectors of it are two rows of 32 sums
    const svint32x4_t a = svreinterpret_s32_s16_x4(svread_hor_za16_s16_vg4(0, 2 * i));
    const svint32x4_t b = svreinterpret_s32_s16_x4(svread_hor_za16_s16_vg4(1, 2 * i));
    svst1_s32_x2(words, to + i * stride, svcreate2_s32(svget4_s32(a, 0), svget4_s32(a, 1)));
    svst1_s32_x2(words, to + (i + 1) * stride, svcreate2_s32(svget4_s32(a, 2), svget4_s32(a, 3)));
    svst1_s32_x2(words, to + (i + 16) * stride, svcreate2_s32(svget4_s32(b, 0), svget4_s32(b, 1)));
    svst1_s32_x2(words, to + (i + 17) * stride, svcreate2_s32(svget4_s32(b, 2), svget4_s32(b, 3)));
  }
}
// 16 rows of n by 64 of m.
template<bool kHalves>
INLINE void wide(const int8_t *n, const int8_t *m, size_t panel, int32_t *to, size_t stride) __arm_streaming __arm_inout("za") {
  const svbool_t all = svptrue_b8();
  svzero_za();
  for (size_t at = 0; at < panel; at += 64) {
    const svint8_t a = svld1_s8(all, n + at);
    add<kHalves, 0>(a, svld1_s8(all, m + at));
    add<kHalves, 1>(a, svld1_s8(all, m + panel + at));
    add<kHalves, 2>(a, svld1_s8(all, m + 2 * panel + at));
    add<kHalves, 3>(a, svld1_s8(all, m + 3 * panel + at));
  }
  for (uint32_t i = 0; i < 16; ++i) svst1_s32_x4(svptrue_c32(), to + i * stride, svreinterpret_s32_s8_x4(svread_hor_za8_s8_vg4(0, 4 * i)));
}
// 64 rows of n by 16 of m.
INLINE void tall(const int8_t *n, const int8_t *m, size_t panel, int32_t *to, size_t stride) __arm_streaming __arm_inout("za") {
  const svbool_t all = svptrue_b8(), words = svptrue_b32();
  svzero_za();
  for (size_t at = 0; at < panel; at += 64) {
    const svint8_t b = svld1_s8(all, m + at);
    svmopa_za32_s8_m(0, all, all, svld1_s8(all, n + at), b);
    svmopa_za32_s8_m(1, all, all, svld1_s8(all, n + panel + at), b);
    svmopa_za32_s8_m(2, all, all, svld1_s8(all, n + 2 * panel + at), b);
    svmopa_za32_s8_m(3, all, all, svld1_s8(all, n + 3 * panel + at), b);
  }
  for (uint32_t i = 0; i < 16; ++i) {
    svst1_hor_za32(0, i, words, to + i * stride);
    svst1_hor_za32(1, i, words, to + (16 + i) * stride);
    svst1_hor_za32(2, i, words, to + (32 + i) * stride);
    svst1_hor_za32(3, i, words, to + (48 + i) * stride);
  }
}
} // namespace

__arm_locally_streaming __arm_new("za")
void sumProducts(const int8_t *weights, const int8_t *x, size_t inputs, size_t rows, bool byRow, int32_t *sums) {
  const size_t panel = 16 * inputs;
  size_t r = 0;
  for (; r + 32 <= rows; r += 32) {
    const int8_t *a = x + r * inputs;
    if (byRow) {
      square<false>(a, weights, panel, sums + r * 64, 64);
      square<false>(a, weights + 2 * panel, panel, sums + r * 64 + 32, 64);
    } else {
      square<false>(weights, a, panel, sums + r, rows);
      square<false>(weights + 2 * panel, a, panel, sums + 32 * rows + r, rows);
    }
  }
  if (r == rows) return;
  if (byRow) wide<false>(x + r * inputs, weights, panel, sums + r * 64, 64);
  else tall(weights, x + r * inputs, panel, sums + r, rows);
}

__arm_locally_streaming __arm_new("za")
void sumHalves(const int8_t *weights, const int8_t *x, size_t inputs, size_t rows, float *sums) {
  const size_t panel = 32 * inputs;
  auto *to = reinterpret_cast<int32_t *>(sums);
  for (size_t r = 0; r < rows; r += 32, x += 2 * panel, to += 32 * 64) {
    if (r + 32 > rows) return wide<true>(x, weights, panel, to, 64);
    square<true>(x, weights, panel, to, 64);
    square<true>(x, weights + 2 * panel, panel, to + 32, 64);
  }
}

} // namespace splash::cpu
