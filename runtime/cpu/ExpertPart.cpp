#include "cpu/ExpertPart.hpp"

#include "cpu/ExpertCodes.hpp"
#include "cpu/SumProducts.hpp"

#include <algorithm>
#include <cstring>

namespace splash::cpu {
namespace {
SPLASH_INLINE float32x4_t silu(float32x4_t v) {   // v / (1 + exp(-v)), v at most 10
  const float32x4_t x = vmaxq_f32(v, vdupq_n_f32(-80.0f)), n = vrndnq_f32(vmulq_n_f32(x, -1.44269504f));
  const float32x4_t r = vnegq_f32(vfmaq_n_f32(x, n, 0.693147181f));   // -x = n ln 2 + r
  float32x4_t e = vfmaq_n_f32(vdupq_n_f32(0.16666667f), r, 0.041666667f);
  e = vfmaq_f32(vdupq_n_f32(0.5f), r, e);
  e = vfmaq_f32(vdupq_n_f32(1.0f), r, e);
  e = vfmaq_f32(vdupq_n_f32(1.0f), r, e);
  e = vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(e), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
  return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}
SPLASH_INLINE int8x16_t rounded(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {   // values of at most 127
  const auto one = [](float32x4_t v) { return vreinterpretq_s16_s32(vcvtnq_s32_f32(v)); };
  return vuzp1q_s8(vreinterpretq_s8_s16(vuzp1q_s16(one(a), one(b))), vreinterpretq_s8_s16(vuzp1q_s16(one(c), one(d))));
}
template<int N> SPLASH_INLINE void hadamard(float32x4_t (&v)[N]) {
#pragma clang loop unroll(full)
  for (int half = N / 2; half; half /= 2)
#pragma clang loop unroll(full)
    for (int i = 0; i < N; ++i)
      if (!(i & half)) { const float32x4_t a = v[i], b = v[i + half]; v[i] = vaddq_f32(a, b); v[i + half] = vsubq_f32(a, b); }
}
template<int N> SPLASH_INLINE void hadamardOf(float *at, size_t next, float32x4_t &top) {
  float32x4_t v[N];
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) v[i] = vld1q_f32(at + size_t(i) * next);
  hadamard(v);
#pragma clang loop unroll(full)
  for (int i = 0; i < N; ++i) { vst1q_f32(at + size_t(i) * next, v[i]); top = vmaxq_f32(top, vabsq_f32(v[i])); }
}
SPLASH_INLINE float inverse(float peak) { return peak > 0.0f ? 127.0f / peak : 0.0f; }
} // namespace

void ExpertPart::read(const uint8_t *record) {
  const auto word = [&](size_t byte) { uint32_t v; std::memcpy(&v, record + byte, 4); return v; };
  width = word(0) & 0xffff;
  code = codeOf(word(28) / (36 * width));   // the words of its 3 x kHidden x width weights take 36 n bytes a hidden output
  scales = reinterpret_cast<const __fp16 *>(record + word(20));
  words = record + word(24);
  downWords = words + word(32);
}

void ExpertPart::unpack(uint32_t item, bool down, int8_t *weights) const {
  const size_t in = inputs(down), panels = in / 4 * size_t(kCodes[code].n);   // bytes of two panels' words
  const uint8_t *from = (down ? downWords : words) + 2 * panels * item;
  kExpand[code](from, uint32_t(in / 16), weights, weights + 16 * in);
  kExpand[code](from + panels, uint32_t(in / 16), weights + 32 * in, weights + 48 * in);
}

void ExpertPart::multiply(const int8_t *weights, bool down, int32_t *sums) const {
  sumProducts(weights, down ? y : x, inputs(down), padded, down, sums);
}

void ExpertPart::inputPanel(uint32_t panel) {
  float scale[kHidden];
  for (uint32_t i = 0; i < kHidden; i += 8) {
    const float16x8_t s = vld1q_f16(scales + i);
    vst1q_f32(scale + i, vcvt_f32_f16(vget_low_f16(s)));
    vst1q_f32(scale + i + 4, vcvt_high_f32_f16(s));
  }
  int8_t *to = x + size_t{panel} * 16 * kHidden;
  if (rows < 16 * panel + 16) std::memset(to, 0, 16 * kHidden);
  for (uint32_t r = 0; r < 16; ++r) {
    const uint32_t row = 16 * panel + r;
    step[row] = 0.0f;
    if (row >= rows) continue;
    const float *from = latents + size_t{picks[row] / kPicks} * kHidden;
    const auto scaled = [&](uint32_t i) { return vmulq_f32(vld1q_f32(from + i), vld1q_f32(scale + i)); };
    float32x4_t top[4] = {};
    for (uint32_t i = 0; i < kHidden; i += 16)
#pragma clang loop unroll(full)
      for (uint32_t j = 0; j < 4; ++j) top[j] = vmaxq_f32(top[j], vabsq_f32(scaled(i + 4 * j)));
    const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(top[0], top[1]), vmaxq_f32(top[2], top[3]))), by = inverse(peak);
    step[row] = peak / 127.0f;
    static constexpr uint8x16_t kOrder = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    for (uint32_t i = 0; i < kHidden; i += 16) {
      const auto at = [&](uint32_t j) { return vmulq_n_f32(scaled(i + 4 * j), by); };
      const uint32x4_t b = vreinterpretq_u32_s8(vqtbl1q_s8(rounded(at(0), at(1), at(2), at(3)), kOrder));
      auto *line = reinterpret_cast<uint32_t *>(to + 16 * i) + r;
      vst1q_lane_u32(line, b, 0);
      vst1q_lane_u32(line + 16, b, 1);
      vst1q_lane_u32(line + 32, b, 2);
      vst1q_lane_u32(line + 48, b, 3);
    }
  }
}

void ExpertPart::activate(const int32_t *sums, uint32_t item) {
  const float unit = kCodes[code].unit;
  const __fp16 *gate = scales + kHidden + 32 * item, *up = gate + width, *in = up + width;
  const float32x4_t limit = vdupq_n_f32(10.0f);
  for (uint32_t o = 0; o < 32; ++o) {
    const float g = float(gate[o]) * unit, u = float(up[o]) * unit, to = float(in[o]) * 0.0883883476f;   // H128's 1 / sqrt(128)
    const int32_t *a = sums + size_t{o} * padded, *b = a + size_t{32} * padded;
    float *h = hidden + size_t{32 * item + o} * padded;
    for (uint32_t r = 0; r < padded; r += 4) {
      const float32x4_t s = vld1q_f32(step + r);
      const float32x4_t v = vminq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(a + r)), vmulq_n_f32(s, g)), limit);
      const float32x4_t w = vmaxq_f32(vminq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(b + r)), vmulq_n_f32(s, u)), limit), vnegq_f32(limit));
      vst1q_f32(h + r, vmulq_n_f32(vmulq_f32(silu(v), w), to));
    }
  }
}

void ExpertPart::transform(uint32_t block) {
  for (uint32_t r = 0; r < padded; r += 4) {
    float *at = hidden + size_t{kBlock} * block * padded + r;
    float32x4_t top{};
    for (uint32_t i = 0; i < 16; ++i) hadamardOf<8>(at + size_t{i} * padded, size_t{16} * padded, top);
    top = vdupq_n_f32(0.0f);
    for (uint32_t i = 0; i < kBlock; i += 16) hadamardOf<16>(at + size_t{i} * padded, padded, top);
    vst1q_f32(peaks[block] + r, top);
  }
}

void ExpertPart::downInputs() {
  float by[kRows];
  for (uint32_t r = 0; r < padded; ++r) {
    float peak = 0.0f;
    for (uint32_t b = 0; b < width / kBlock; ++b) peak = std::max(peak, peaks[b][r]);
    downStep[r] = peak / 127.0f;
    by[r] = inverse(peak);
  }
  for (uint32_t r = 0; r < padded; r += 16) {
    const float32x4x4_t f = vld1q_f32_x4(by + r);
    int8_t *to = y + size_t{r} * width;
    for (uint32_t i = 0; i < width; i += 16)
      for (uint32_t q = 0; q < 8; q += 2, to += 64) {
        const auto one = [&](uint32_t input) {
          const float32x4x4_t h = vld1q_f32_x4(hidden + size_t{i + input} * padded + r);
          return rounded(vmulq_f32(h.val[0], f.val[0]), vmulq_f32(h.val[1], f.val[1]), vmulq_f32(h.val[2], f.val[2]), vmulq_f32(h.val[3], f.val[3]));
        };
        const int8x16x4_t four = {{one(q), one(q + 1), one(q + 8), one(q + 9)}};
        vst4q_s8(to, four);
      }
  }
}

void ExpertPart::output(const int32_t *sums, uint32_t item) const {
  float scale[kOutputs];
  const __fp16 *s = scales + kHidden + 3 * width + kOutputs * item;
  for (uint32_t o = 0; o < kOutputs; ++o) scale[o] = float(s[o]) * kCodes[code].unit;
  for (uint32_t r = 0; r < rows; ++r, sums += kOutputs) {
    auto *to = reinterpret_cast<__fp16 *>(out + size_t{picks[r]} * kHidden + kOutputs * item);
    const auto at = [&](uint32_t o) { return vmulq_f32(vcvtq_f32_s32(vld1q_s32(sums + o)), vmulq_n_f32(vld1q_f32(scale + o), downStep[r])); };
    const auto eight = [&](uint32_t o) { return vcvt_high_f16_f32(vcvt_f16_f32(at(o)), at(o + 4)); };
    for (uint32_t o = 0; o < kOutputs; o += 32) {
      const float16x8x4_t four = {{eight(o), eight(o + 8), eight(o + 16), eight(o + 24)}};
      vst4q_f16(to + o, four);
    }
  }
}

} // namespace splash::cpu
