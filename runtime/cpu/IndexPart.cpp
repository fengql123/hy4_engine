#include "cpu/IndexPart.hpp"

#include <arm_neon.h>
#include <arm_sme.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace splash::cpu {
namespace {
constexpr float kMost = 1e12f;   // of a step or a weight. More comes only from a pass that has failed; it must not become a NaN here.
constexpr int kShift = 5;        // of the sums: the largest that there can be just fits a half's range

inline float number(uint16_t bf16) { return std::bit_cast<float>(uint32_t{bf16} << 16); }

// kWidth numbers as whole ones of 8 bits; returns their step.
float whole(const uint16_t *from, int8_t *to) {
  constexpr uint32_t n = IndexPart::kWidth / 4;
  const uint16x8_t zero = vdupq_n_u16(0);
  float32x4_t v[n], peak = vdupq_n_f32(0);
#pragma clang loop unroll(full)
  for (uint32_t i = 0; i < n; i += 2) {
    const uint16x8_t x = vld1q_u16(from + 4 * i);
    v[i] = vreinterpretq_f32_u16(vzip1q_u16(zero, x));
    v[i + 1] = vreinterpretq_f32_u16(vzip2q_u16(zero, x));
    peak = vmaxq_f32(peak, vmaxq_f32(vabsq_f32(v[i]), vabsq_f32(v[i + 1])));
  }
  const float most = vmaxvq_f32(peak);
  const bool fine = most > 0 && most < kMost;
  const float scale = fine ? 127 / most : 0;
#pragma clang loop unroll(full)
  for (uint32_t i = 0; i < n; i += 4) {
    const auto word = [&](uint32_t k) { return vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(v[i + k], scale))); };
    vst1q_s8(to + 4 * i, vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(word(0), word(1))), vreinterpretq_s8_s16(vuzp1q_s16(word(2), word(3)))));
  }
  return fine ? most / 127 : 0;
}
// Of n numbers the one with `before` others ahead of it when the largest come first. It ends and stays within them even if others write there
// meanwhile, which the library's own search need not do.
float largest(float *v, uint32_t n, uint32_t before) {
  for (uint32_t from = 0, to = n - 1; from < to;) {
    const float middle = v[(from + to) / 2];
    uint32_t i = from, j = to;
    for (;;) {
      while (i < to && v[i] > middle) ++i;
      while (j > from && v[j] < middle) --j;
      if (i >= j) break;
      std::swap(v[i++], v[j--]);
    }
    // All before i are at least as large as the middle one, and all behind j at most.
    if (before < i) to = i - 1;
    else if (before > j) from = j + 1;
    else break;
  }
  return v[before];
}
// Four vectors into lines of `line` bytes, from the first one's place on.
void besides(const int8_t (&from)[4][IndexPart::kWidth], int8_t *to, size_t line) {
#pragma clang loop unroll(full)
  for (uint32_t i = 0; i < IndexPart::kWidth; i += 16) {
    const auto words = [&](uint32_t k) { return vreinterpretq_s32_s8(vld1q_s8(from[k] + i)); };
    const int32x4x2_t ab = vtrnq_s32(words(0), words(1)), cd = vtrnq_s32(words(2), words(3));
    const auto put = [&](uint32_t k, int64x2_t v) { vst1q_s8(to + (i / 4 + k) * line, vreinterpretq_s8_s64(v)); };
    const auto pairs = [](int32x4_t v) { return vreinterpretq_s64_s32(v); };
    put(0, vtrn1q_s64(pairs(ab.val[0]), pairs(cd.val[0])));
    put(1, vtrn1q_s64(pairs(ab.val[1]), pairs(cd.val[1])));
    put(2, vtrn2q_s64(pairs(ab.val[0]), pairs(cd.val[0])));
    put(3, vtrn2q_s64(pairs(ab.val[1]), pairs(cd.val[1])));
  }
}
} // namespace

void IndexPart::keys(const uint16_t *const *pages, uint32_t groups, int8_t *to, float *steps) {
  for (uint32_t g = 0; g < kPanel; g += 4) {
    alignas(16) int8_t four[4][kWidth] = {};   // a group that is not there stays 0
    for (uint32_t k = 0; k < 4; ++k)
      steps[g + k] = g + k < groups ? whole(pages[(g + k) / kPageGroups] + size_t{(g + k) % kPageGroups} * kWidth, four[k]) : 0;
    besides(four, to + 4 * g, 4 * kPanel);
  }
}

void IndexPart::queries(const uint16_t *from, const uint16_t *shares, int8_t *to, _Float16 *weights) {
  float all[kHeads], most = 0;
  for (uint32_t h = 0; h < kHeads; h += 4) {
    alignas(16) int8_t four[4][kWidth];
    for (uint32_t k = 0; k < 4; ++k) {
      const float w = number(shares[h + k]) * whole(from + size_t{h + k} * kWidth, four[k]);
      all[h + k] = std::fabs(w) < kMost ? w : 0;
      most = std::max(most, std::fabs(all[h + k]));
    }
    besides(four, to + 4 * h, 4 * kHeads);
  }
  for (uint32_t h = 0; h < kHeads; ++h) weights[h] = _Float16(most > 0 ? all[h] / most : 0);
}

__arm_locally_streaming __arm_new("za")
void IndexPart::multiply(const int8_t *queries, const int8_t *keys, size_t panels, uint16_t *sums) {
  const svbool_t all = svptrue_b8();
  const svcount_t bytes = svptrue_c8(), halves = svptrue_c16();
  for (size_t p = 0; p < panels; ++p, sums += kPanelSums) {
    svzero_za();
#pragma clang loop unroll_count(4)
    for (size_t i = 0; i < kWidth / 4; ++i, keys += 4 * kPanel) {
      const svint8_t q = svld1_s8(all, queries + 4 * kHeads * i);
      const svint8x4_t k = svld1_s8_x4(bytes, keys);
      svmopa_za32_s8_m(0, all, all, q, svget4_s8(k, 0));
      svmopa_za32_s8_m(1, all, all, q, svget4_s8(k, 1));
      svmopa_za32_s8_m(2, all, all, q, svget4_s8(k, 2));
      svmopa_za32_s8_m(3, all, all, q, svget4_s8(k, 3));
    }
    for (uint32_t h = 0; h < kHeads; ++h) {
      const svint32x4_t v = svreinterpret_s32_s8_x4(svread_hor_za8_s8_vg4(0, 4 * h));
      svst1_u16_x2(halves, sums + h * kPanel, svcreate2_u16(svqrshru_n_u16_s32_x2(svcreate2_s32(svget4_s32(v, 0), svget4_s32(v, 1)), kShift),
                                                            svqrshru_n_u16_s32_x2(svcreate2_s32(svget4_s32(v, 2), svget4_s32(v, 3)), kShift)));
    }
  }
}

void IndexPart::weigh(const uint16_t *sums, uint32_t panels, const _Float16 *weights, float *scores) {
  const float16x8_t low = vld1q_f16(reinterpret_cast<const float16_t *>(weights)), high = vld1q_f16(reinterpret_cast<const float16_t *>(weights) + 8);
  for (uint32_t p = 0; p < panels; ++p, sums += kPanelSums) for (uint32_t g = 0; g < kPanel; g += 16, scores += 16) {
    float32x4x4_t sum = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    const auto add = [&](const uint16_t *of, float16x8_t w) {
#define ADD(H) { \
      const float16x8_t a = vcvtq_f16_u16(vld1q_u16(of + H * kPanel + g)), b = vcvtq_f16_u16(vld1q_u16(of + H * kPanel + g + 8)); \
      sum.val[0] = vfmlalq_laneq_low_f16(sum.val[0], a, w, H); sum.val[1] = vfmlalq_laneq_high_f16(sum.val[1], a, w, H); \
      sum.val[2] = vfmlalq_laneq_low_f16(sum.val[2], b, w, H); sum.val[3] = vfmlalq_laneq_high_f16(sum.val[3], b, w, H); }
      ADD(0) ADD(1) ADD(2) ADD(3) ADD(4) ADD(5) ADD(6) ADD(7)
#undef ADD
    };
    add(sums, low);
    add(sums + kPanelSums / 2, high);
    vst1q_f32_x4(scores, sum);
  }
}

void IndexPart::choose(float *scores, const float *steps, uint32_t groups, float *room, uint32_t *list) {
  constexpr uint32_t kTop = kList - 1, kKinds = 2048;
  const uint32_t even = groups / 16 * 16, all = (groups + 15) / 16 * 16;
  float32x4_t low = vdupq_n_f32(std::numeric_limits<float>::infinity()), high = vnegq_f32(low);
  for (uint32_t g = 0; g < even; g += 16) {
    float32x4x4_t v = vld1q_f32_x4(scores + g);
    const float32x4x4_t by = vld1q_f32_x4(steps + g);
#pragma clang loop unroll(full)
    for (uint32_t k = 0; k < 4; ++k) {
      v.val[k] = vmulq_f32(v.val[k], by.val[k]);
      low = vminq_f32(low, v.val[k]);
      high = vmaxq_f32(high, v.val[k]);
    }
    vst1q_f32_x4(scores + g, v);
  }
  float least = vminvq_f32(low), most = vmaxvq_f32(high);
  for (uint32_t g = even; g < groups; ++g) {
    scores[g] *= steps[g];
    least = std::min(least, scores[g]);
    most = std::max(most, scores[g]);
  }
  std::fill(scores + groups, scores + all, least);   // behind the others, of which there are enough

  // All scores in kinds of equal width, and how many there are of each: the kind that holds the last chosen one is sorted out.
  auto *kinds = reinterpret_cast<uint16_t *>(room + all);
  const float scale = most > least ? (kKinds - 1) / (most - least) : 0;
  const auto kindOf = [&](uint32_t g) { return vcvtq_u32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(scores + g), vdupq_n_f32(least)), scale)); };
  alignas(64) uint16_t counts[4][kKinds] = {};
  for (uint32_t g = 0; g < all; g += 8) {
    const uint16x8_t k = vminq_u16(vuzp1q_u16(vreinterpretq_u16_u32(kindOf(g)), vreinterpretq_u16_u32(kindOf(g + 4))), vdupq_n_u16(kKinds - 1));
    vst1q_u16(kinds + g, k);
    const uint64x2_t two = vreinterpretq_u64_u16(k);
    for (uint64_t four : {vgetq_lane_u64(two, 0), vgetq_lane_u64(two, 1)}) {
      ++counts[0][four & 0xffff];
      ++counts[1][four >> 16 & 0xffff];
      ++counts[2][four >> 32 & 0xffff];
      ++counts[3][four >> 48];
    }
  }
  uint32_t kind = kKinds, above = 0, of = 0;
  for (;; above += of) {
    --kind;
    of = counts[0][kind] + counts[1][kind] + counts[2][kind] + counts[3][kind];
    if (above + of >= kTop || !kind) break;
  }
  uint32_t n = 0;
  for (uint32_t g = 0; g < all; ++g) if (kinds[g] == kind) room[n++] = scores[g];
  const uint32_t wanted = std::min(kTop - above, n);   // n is enough, unless others write here
  const float limit = wanted ? largest(room, n, wanted - 1) : std::numeric_limits<float>::infinity();
  uint32_t equal = wanted - uint32_t(std::count_if(room, room + n, [&](float s) { return s > limit; }));

  alignas(16) static constexpr uint16_t kBits[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  const uint16x8_t bits = vld1q_u16(kBits), from = vdupq_n_u16(uint16_t(kind));
  uint32_t *const end = list + kTop;
  for (uint32_t g = 0; g < all; g += 8)
    for (uint32_t some = vaddvq_u16(vandq_u16(vcgeq_u16(vld1q_u16(kinds + g), from), bits)); some && list < end; some &= some - 1) {
      const uint32_t i = g + uint32_t(std::countr_zero(some));
      if (i >= groups) break;
      if (kinds[i] == kind && (scores[i] < limit || (scores[i] == limit && !equal))) continue;
      if (kinds[i] == kind && scores[i] == limit) --equal;
      *list++ = i;
    }
  std::fill(list, end, 0);
  *end = groups;
}

} // namespace splash::cpu
