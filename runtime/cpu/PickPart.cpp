#include "cpu/PickPart.hpp"

#include <arm_neon.h>
#include <arm_sme.h>

#include <algorithm>
#include <cmath>

namespace splash::cpu {
namespace {
#define INLINE inline __attribute__((always_inline))
constexpr uint32_t kBlock = PickPart::kBlock;
constexpr float kLog2e = 1.44269504f;
constexpr int kLatentShift = 8, kRopeShift = 5;   // of the sums: the largest that there can be just fit 16 bits

INLINE float16x8_t load(const _Float16 *from) { return vld1q_f16(reinterpret_cast<const float16_t *>(from)); }
INLINE int64x2_t pairs(int32x4_t v) { return vreinterpretq_s64_s32(v); }
// Four rows' words as columns.
INLINE int8x16x4_t turned(int8x16_t a, int8x16_t b, int8x16_t c, int8x16_t d) {
  const auto words = [](int8x16_t v) { return vreinterpretq_s32_s8(v); };
  const auto codes = [](int64x2_t v) { return vreinterpretq_s8_s64(v); };
  const int32x4x2_t ab = vtrnq_s32(words(a), words(b)), cd = vtrnq_s32(words(c), words(d));
  return {codes(vtrn1q_s64(pairs(ab.val[0]), pairs(cd.val[0]))), codes(vtrn1q_s64(pairs(ab.val[1]), pairs(cd.val[1]))),
          codes(vtrn2q_s64(pairs(ab.val[0]), pairs(cd.val[0]))), codes(vtrn2q_s64(pairs(ab.val[1]), pairs(cd.val[1])))};
}

// `count` numbers as whole ones of 8 bits; returns their step.
float whole(const _Float16 *from, uint32_t count, int8_t *to) {
  float16x8_t peak = vdupq_n_f16(0);
  for (uint32_t i = 0; i < count; i += 8) peak = vmaxq_f16(peak, vabsq_f16(load(from + i)));
  const float most = float(vmaxvq_f16(peak));
  const bool fine = most > 0 && std::isfinite(most);   // else the row is all 0, or of a pass that has failed
  const float scale = fine ? 127 / most : 0;
  for (uint32_t i = 0; i < count; i += 16) {
    const float16x8_t a = load(from + i), b = load(from + i + 8);
    const auto word = [&](float32x4_t v) { return vreinterpretq_s16_s32(vcvtnq_s32_f32(vmulq_n_f32(v, scale))); };
    const int16x8_t low = vuzp1q_s16(word(vcvt_f32_f16(vget_low_f16(a))), word(vcvt_high_f32_f16(a)));
    const int16x8_t high = vuzp1q_s16(word(vcvt_f32_f16(vget_low_f16(b))), word(vcvt_high_f32_f16(b)));
    vst1q_s8(to + i, vuzp1q_s8(vreinterpretq_s8_s16(low), vreinterpretq_s8_s16(high)));
  }
  return fine ? most / 127 : 0;
}

// Four tiles as 32 x 32 sums: 0 and 2 hold the first 16 heads, 1 and 3 the others. Tiles 0 and 2 are one of 16-bit words, 1 and 3 another: four
// vectors of it are two heads.
INLINE svint32x4_t twoHeads(bool later, uint32_t head) __arm_streaming __arm_in("za") {
  return svreinterpret_s32_s16_x4(later ? svread_hor_za16_s16_vg4(1, 2 * head) : svread_hor_za16_s16_vg4(0, 2 * head));
}
template<int kShift> INLINE void storeHalves(int16_t *to) __arm_streaming __arm_in("za") {
  const svcount_t halves = svptrue_c16();
  for (uint32_t h = 0; h < 16; h += 2) for (uint32_t later = 0; later < 2; ++later) {
    const svint32x4_t v = twoHeads(later, h);
    svst1_s16_x2(halves, to + (16 * later + h) * 32, svcreate2_s16(svqrshr_n_s16_s32_x2(svcreate2_s32(svget4_s32(v, 0), svget4_s32(v, 1)), kShift),
                                                                 svqrshr_n_s16_s32_x2(svcreate2_s32(svget4_s32(v, 2), svget4_s32(v, 3)), kShift)));
  }
}
// Four groups' lines [16 inputs][4 tokens] as the numbers of four inputs of all 16 tokens.
INLINE svint8x4_t byInputs(svint8x4_t v) __arm_streaming {
  const svint8x4_t t = svuzp_s8_x4(v);
  const auto words = [](svint8_t x) __arm_streaming { return svreinterpret_s32_s8(x); };
  const svint32x4_t four = svcreate4_s32(words(svget4_s8(t, 0)), words(svget4_s8(t, 1)), words(svget4_s8(t, 2)), words(svget4_s8(t, 3)));
  return svreinterpret_s8_s32_x4(svuzp_s32_x4(four));
}
INLINE void addScores(const int8_t *codes, const int8_t *queries, uint32_t from, uint32_t to) __arm_streaming __arm_inout("za") {
  const svbool_t all = svptrue_b8();
  const svcount_t bytes = svptrue_c8();
  for (size_t line = from; line < to; ++line) {
    const svint8x4_t x = byInputs(svld1_s8_x4(bytes, codes + line * kBlock * 64)), y = byInputs(svld1_s8_x4(bytes, codes + (line * kBlock + 4) * 64));
    const svint8x4_t q = svld1_s8_x4(bytes, queries + line * 512), r = svld1_s8_x4(bytes, queries + line * 512 + 256);
#define ADD(EARLY, LATE, FIRST, SECOND) \
    svmopa_za32_s8_m(0, all, all, EARLY, FIRST); svmopa_za32_s8_m(2, all, all, EARLY, SECOND); \
    svmopa_za32_s8_m(1, all, all, LATE, FIRST); svmopa_za32_s8_m(3, all, all, LATE, SECOND);
    ADD(svget4_s8(q, 0), svget4_s8(q, 1), svget4_s8(x, 0), svget4_s8(y, 0))
    ADD(svget4_s8(q, 2), svget4_s8(q, 3), svget4_s8(x, 1), svget4_s8(y, 1))
    ADD(svget4_s8(r, 0), svget4_s8(r, 1), svget4_s8(x, 2), svget4_s8(y, 2))
    ADD(svget4_s8(r, 2), svget4_s8(r, 3), svget4_s8(x, 3), svget4_s8(y, 3))
#undef ADD
  }
}
} // namespace

void PickPart::gather(const Page *pages, const uint32_t *list, uint32_t own, const _Float16 *latents, const _Float16 *turned_, Row &row) {
  const auto place = [&](uint32_t i, bool values) {
    const uint32_t g = std::min(list[i], own);
    const Page &p = pages[g / (kPageTokens / 4)];
    return (values ? p.values : p.keys) + size_t{g % (kPageTokens / 4)} * 4 * kHalf;
  };
  for (uint32_t b = 0; b < kBlocks; ++b) {
    // The next groups lie anywhere.
    if (b + 2 < kBlocks) for (uint32_t k = 0; k < kBlock; ++k) for (const bool values : {false, true}) {
      const int8_t *const far = place((b + 2) * kBlock + k, values);
#pragma clang loop unroll(full)
      for (uint32_t at = 0; at < 4 * kHalf; at += 128) __builtin_prefetch(far + at);
    }
    int8_t *to = row.codes[b][0][0];
    for (const bool values : {false, true}) {
      const int8_t *from[kBlock];
      for (uint32_t k = 0; k < kBlock; ++k) from[k] = place(b * kBlock + k, values);
      for (uint32_t i = 0; i < kHalf; i += 16)
#pragma clang loop unroll(full)
        for (uint32_t k = 0; k < kBlock; ++k, to += 64) {
          const int8_t *const x = from[k] + i;
          vst4q_s8(to, (int8x16x4_t{vld1q_s8(x), vld1q_s8(x + kHalf), vld1q_s8(x + 2 * kHalf), vld1q_s8(x + 3 * kHalf)}));
        }
    }
    for (uint32_t half = 0; half < 2; ++half) for (const bool rope : {false, true}) {
      const auto steps = [&](uint32_t k) {
        const uint32_t g = std::min(list[b * kBlock + 4 * half + k], own);
        const Page &p = pages[g / (kPageTokens / 4)];
        return vreinterpretq_s8_f32(vld1q_f32((rope ? p.rope : p.latent) + g % (kPageTokens / 4) * 4));
      };
      vst1q_s8_x4(reinterpret_cast<int8_t *>(row.steps[rope] + 32 * b + 16 * half), turned(steps(0), steps(1), steps(2), steps(3)));
    }
  }
  for (uint32_t h = 0; h < kHeads; h += 4) {
    alignas(16) int8_t four[4][kLatent + kRope];
    for (uint32_t k = 0; k < 4; ++k) {
      row.stepOf[0][h + k] = whole(latents + size_t{h + k} * kLatent, kLatent, four[k]);
      row.stepOf[1][h + k] = whole(turned_ + size_t{h + k} * kQueryHead + kTurned, kRope, four[k] + kLatent);
    }
    for (uint32_t i = 0; i < kLatent + kRope; i += 16) {
      const int8x16x4_t v = turned(vld1q_s8(four[0] + i), vld1q_s8(four[1] + i), vld1q_s8(four[2] + i), vld1q_s8(four[3] + i));
#pragma clang loop unroll(full)
      for (uint32_t k = 0; k < 4; ++k) vst1q_s8(row.queries[i / 4 + k][h], v.val[k]);
    }
  }
}

__arm_locally_streaming __arm_new("za") void PickPart::score(Row &row) {
  for (uint32_t b = 0; b < kBlocks; ++b) {
    svzero_za();
    addScores(row.codes[b][0][0], row.queries[0][0], 0, kLatent / 16);
    storeHalves<kLatentShift>(row.sums[0][b][0]);
    svzero_za();
    addScores(row.codes[b][0][0], row.queries[0][0], kLatent / 16, kLines);
    storeHalves<kRopeShift>(row.sums[1][b][0]);
  }
}

__arm_locally_streaming __arm_new("za") void PickPart::weigh(Row &row) {
  const svbool_t all = svptrue_b8();
  const svcount_t bytes = svptrue_c8(), words = svptrue_c32();
  for (uint32_t line = 0; line < kLatent / 16; line += 2) {
    svzero_za();
    for (uint32_t b = 0; b < kBlocks; ++b)
#pragma clang loop unroll(full)
      for (uint32_t k = 0; k < kBlock; k += 4) {
        const svint8x4_t x = svld1_s8_x4(bytes, row.codes[b][line][k]), y = svld1_s8_x4(bytes, row.codes[b][line + 1][k]);
        const svuint8x4_t p = svld1_u8_x4(bytes, row.weights[b * kBlock + k][0]), r = svld1_u8_x4(bytes, row.weights[b * kBlock + k + 2][0]);
#define ADD(EARLY, LATE, K) \
        svusmopa_za32_u8_m(0, all, all, EARLY, svget4_s8(x, K)); svusmopa_za32_u8_m(2, all, all, EARLY, svget4_s8(y, K)); \
        svusmopa_za32_u8_m(1, all, all, LATE, svget4_s8(x, K)); svusmopa_za32_u8_m(3, all, all, LATE, svget4_s8(y, K));
        ADD(svget4_u8(p, 0), svget4_u8(p, 1), 0)
        ADD(svget4_u8(p, 2), svget4_u8(p, 3), 1)
        ADD(svget4_u8(r, 0), svget4_u8(r, 1), 2)
        ADD(svget4_u8(r, 2), svget4_u8(r, 3), 3)
#undef ADD
      }
    for (uint32_t h = 0; h < 16; h += 2) for (uint32_t later = 0; later < 2; ++later) {
      const svint32x4_t v = twoHeads(later, h);
      int32_t *const to = row.out[16 * later + h] + 16 * line;
      svst1_s32_x2(words, to, svcreate2_s32(svget4_s32(v, 0), svget4_s32(v, 1)));
      svst1_s32_x2(words, to + kLatent, svcreate2_s32(svget4_s32(v, 2), svget4_s32(v, 3)));
    }
  }
}

// The scores as whole numbers of 1/256 in the exponent of 2, under each head's largest; their powers times the tokens' steps as whole numbers of 15
// bits, of which a head loses as many as its tokens' powers and the sink sum up to more than 1.
void PickPart::soften(Row &row, const float *sinks, uint32_t seen) {
  const float scale = kLog2e * 256 / 16;   // the attention's own: 1 over the root of a head's 256 numbers
  const auto shares = [&](uint32_t block, uint32_t head) { return row.shares[block][head]; };
  int16x8_t top[kHeads];
  std::fill(top, top + kHeads, vdupq_n_s16(INT16_MIN));
  float32x4_t peak = vdupq_n_f32(0);
  for (uint32_t b = 0; b < kBlocks; ++b) {
    const float32x4x4_t latent[2] = {vld1q_f32_x4(row.steps[0] + 32 * b), vld1q_f32_x4(row.steps[0] + 32 * b + 16)};
    const float32x4x4_t rope[2] = {vld1q_f32_x4(row.steps[1] + 32 * b), vld1q_f32_x4(row.steps[1] + 32 * b + 16)};
    for (const auto &x : latent) peak = vmaxq_f32(peak, vmaxq_f32(vmaxq_f32(x.val[0], x.val[1]), vmaxq_f32(x.val[2], x.val[3])));
    for (uint32_t h = 0; h < kHeads; ++h) {
      const int16_t *const l = row.sums[0][b][h], *const r = row.sums[1][b][h];
      const float byLatent = row.stepOf[0][h] * scale * (1 << kLatentShift), byRope = row.stepOf[1][h] * scale * (1 << kRopeShift);
#pragma clang loop unroll(full)
      for (uint32_t i = 0; i < 32; i += 8) {
        const int16x8_t x = vld1q_s16(l + i), y = vld1q_s16(r + i);
        const auto score = [&](int32x4_t a, int32x4_t c, uint32_t k) {
          const float32x4_t first = vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(a), latent[k / 4].val[k % 4]), byLatent);
          return vcvtnq_s32_f32(vfmaq_n_f32(first, vmulq_f32(vcvtq_f32_s32(c), rope[k / 4].val[k % 4]), byRope));
        };
        const int16x8_t s = vqmovn_high_s32(vqmovn_s32(score(vmovl_s16(vget_low_s16(x)), vmovl_s16(vget_low_s16(y)), i / 4)),
                                            score(vmovl_high_s16(x), vmovl_high_s16(y), i / 4 + 1));
        vst1q_s16(shares(b, h) + i, s);
        top[h] = vmaxq_s16(top[h], s);
      }
    }
  }
  // The largest score may be that of a token that the row does not see: then the head's weights only lose some bits.
  for (uint32_t t = seen; t < kTokens; ++t)
    for (uint32_t h = 0; h < kHeads; ++h) shares(t / 32, h)[t % 32 / 16 * 16 + t % 4 * 4 + t % 16 / 4] = INT16_MIN;
  for (int16x8_t &t : top) t = vdupq_n_s16(int16_t(std::min(INT16_MAX, vmaxvq_s16(t) + 1)));

  const float most = vmaxvq_f32(peak), one = most > 0 ? 32640 / most : 0;
  const int16x8_t c1 = vdupq_n_s16(22713), c2 = vdupq_n_s16(7873), c3 = vdupq_n_s16(2182);
  const int16x8_t half = vdupq_n_s16(INT16_MIN), fraction = vdupq_n_s16(INT16_MAX);
  uint32x4_t total[kHeads];
  std::fill(total, total + kHeads, vdupq_n_u32(0));
  for (uint32_t b = 0; b < kBlocks; ++b) {
    int16x8_t step[4];
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 4; ++i) {
      const auto word = [&](uint32_t k) { return vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(row.steps[0] + 32 * b + 8 * i + k), one)); };
      step[i] = vqmovn_high_s32(vqmovn_s32(word(0)), word(4));
    }
    for (uint32_t h = 0; h < kHeads; ++h) {
      int16_t *const w = shares(b, h);
#pragma clang loop unroll(full)
      for (uint32_t i = 0; i < 4; ++i) {
        // 2^(n + f) for a whole n <= -1: (1 + f (c1 + f (c2 + f c3))) >> -n, 1 as 2^15.
        const int16x8_t d = vqsubq_s16(vld1q_s16(w + 8 * i), top[h]), n = vshrq_n_s16(d, 8), f = vandq_s16(vshlq_n_s16(d, 7), fraction);
        const int16x8_t p = vqrdmlahq_s16(half, f, vqrdmlahq_s16(c1, f, vqrdmlahq_s16(c2, f, c3)));
        const uint16x8_t power = vrshlq_u16(vreinterpretq_u16_s16(p), n);
        total[h] = vpadalq_u16(total[h], power);
        vst1q_s16(w + 8 * i, vqrdmulhq_s16(vreinterpretq_s16_u16(power), step[i]));
      }
    }
  }
  int16x8_t lose[kHeads];
  for (uint32_t h = 0; h < kHeads; ++h) {
    const double sink = std::exp2(std::min(60.0, double(sinks[h]) * double(kLog2e) - double(vgetq_lane_s16(top[h], 0)) / 256));
    const double all = double(vaddvq_u32(total[h])) / 32768 + (sink > 0 ? sink : 0);
    const int bits = std::clamp(std::ilogb(std::max(all, 1.0)), 0, 7);
    lose[h] = vdupq_n_s16(int16_t(-bits));
    row.unit[h] = one > 0 && all > 0 ? float((1 << bits) / (double(one) * all)) : 0;
  }

  // The weights by groups, in two halves.
  static constexpr uint8_t kTurn[16] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
  const uint8x16_t turn = vld1q_u8(kTurn);
  uint32_t highs = 0;
  for (uint32_t b = 0; b < kBlocks; ++b) for (uint32_t part = 0; part < 2; ++part) for (uint32_t h = 0; h < kHeads; h += 4) {
    int8x16_t low[4];
#pragma clang loop unroll(full)
    for (uint32_t k = 0; k < 4; ++k) {
      const int16_t *const w = shares(b, h + k) + 16 * part;
      const int8x16_t x = vreinterpretq_s8_s16(vrshlq_s16(vld1q_s16(w), lose[h + k]));
      const int8x16_t y = vreinterpretq_s8_s16(vrshlq_s16(vld1q_s16(w + 8), lose[h + k]));
      low[k] = vqtbl1q_s8(vuzp1q_s8(x, y), turn);
      const int8x16_t high = vuzp2q_s8(x, y);
      if (!vmaxvq_u8(vreinterpretq_u8_s8(high))) continue;
      alignas(16) int32_t four[4];
      vst1q_s32(four, vreinterpretq_s32_s8(vqtbl1q_s8(high, turn)));
      for (uint32_t g = 0; g < 4; ++g) if (four[g]) {
        Row::High &to = row.high[highs++];
        to.head = uint16_t(h + k); to.group = uint16_t(b * kBlock + 4 * part + g);
        __builtin_memcpy(to.of, four + g, 4);
      }
    }
    const int8x16x4_t v = turned(low[0], low[1], low[2], low[3]);
#pragma clang loop unroll(full)
    for (uint32_t g = 0; g < 4; ++g) vst1q_u8(row.weights[b * kBlock + 4 * part + g][h], vreinterpretq_u8_s8(v.val[g]));
  }
  row.highs = highs;
}

void PickPart::output(Row &row, _Float16 *to) {
  for (uint32_t i = 0, highs = std::min(row.highs, kHeads * kGroups); i < highs; ++i) {
    const Row::High &high = row.high[i];
    const uint32_t group = high.group % kGroups;
    const int8_t *from = row.codes[group / kBlock][0][group % kBlock];
    int32_t *out = row.out[high.head % kHeads];
    const int8x8_t by = vreinterpret_s8_s32(vld1_dup_s32(reinterpret_cast<const int32_t *>(high.of)));
    for (uint32_t line = 0; line < kLatent / 16; ++line, from += kBlock * 64, out += 16) {
      const int8x16x4_t x = vld1q_s8_x4(from);
      int32x4x4_t y = vld1q_s32_x4(out);
#pragma clang loop unroll(full)
      for (uint32_t k = 0; k < 4; ++k) y.val[k] = vaddq_s32(y.val[k], vshlq_n_s32(vdotq_lane_s32(vdupq_n_s32(0), x.val[k], by, 0), 8));
      vst1q_s32_x4(out, y);
    }
  }
  for (uint32_t h = 0; h < kHeads; ++h) for (uint32_t i = 0; i < kLatent; i += 8) {
    const auto value = [&](uint32_t k) { return vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(row.out[h] + i + k)), row.unit[h]); };
    vst1q_f16(reinterpret_cast<float16_t *>(to + size_t{h} * kLatent + i), vcvt_high_f16_f32(vcvt_f16_f32(value(0)), value(4)));
  }
}

} // namespace splash::cpu
