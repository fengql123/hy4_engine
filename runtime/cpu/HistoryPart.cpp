#include "cpu/HistoryPart.hpp"

#include "cpu/Panels.hpp"
#include "cpu/SumProducts.hpp"

namespace splash::cpu {
namespace {
constexpr uint32_t kHalves = 8;   // of a vector, four words

inline float32x4x2_t floats(uint16x8_t bf16) {
  const uint16x8_t zero = vdupq_n_u16(0);
  return {vreinterpretq_f32_u16(vzip1q_u16(zero, bf16)), vreinterpretq_f32_u16(vzip2q_u16(zero, bf16))};
}
inline uint32x4_t halves(float32x4x2_t v) { return vreinterpretq_u32_f16(vcvt_high_f16_f32(vcvt_f16_f32(v.val[0]), v.val[1])); }
inline uint32x4_t halves(const uint16_t *bf16) { return halves(floats(vld1q_u16(bf16))); }

// A row's heads, each over its root mean square and times its norm's weights.
void normed(const MatrixUnits::History &h, uint32_t row, uint32x4_t *to) {
  constexpr uint32_t kHead = MatrixUnits::History::kHead;
  const uint16_t *from = h.x + size_t{row} * h.kInputs;
  const float *weight = h.norms;
  for (uint32_t head = 0; head < h.kHeads; ++head, from += kHead, weight += kHead) {
    float32x4x2_t v[kHead / kHalves], sum = {vdupq_n_f32(0), vdupq_n_f32(0)};
    for (uint32_t i = 0; i < kHead / kHalves; ++i) {
      v[i] = floats(vld1q_u16(from + kHalves * i));
      for (uint32_t k = 0; k < 2; ++k) sum.val[k] = vfmaq_f32(sum.val[k], v[i].val[k], v[i].val[k]);
    }
    const float scale = 1 / __builtin_sqrtf(vaddvq_f32(vaddq_f32(sum.val[0], sum.val[1])) / float(kHead) + h.eps);
    for (uint32_t i = 0; i < kHead / kHalves; ++i) {
      for (uint32_t k = 0; k < 2; ++k) v[i].val[k] = vmulq_f32(vmulq_n_f32(v[i].val[k], scale), vld1q_f32(weight + kHalves * i + 4 * k));
      *to++ = halves(v[i]);
    }
  }
}
} // namespace

void HistoryPart::inputPanel(uint32_t panel) const {
  for (uint32_t r = 0; r < 16; r += 4) {
    uint32x4_t v[4][kInputs / kHalves] = {};   // a row that is not there stays 0
    for (uint32_t k = 0; k < 4; ++k) if (16 * panel + r + k < rows) normed(*this, 16 * panel + r + k, v[k]);
    auto *to = reinterpret_cast<uint64_t *>(panels + kPanel * panel + 4 * r);
    for (uint32_t i = 0; i < kInputs / kHalves; ++i, to += 32) besides(v[0][i], v[1][i], v[2][i], v[3][i], to);
  }
}

void HistoryPart::unpack(uint32_t item, uint32_t count, int8_t *const *weights, bool) const {
  for (uint32_t k = 0; k < count; ++k) {
    const uint16_t *from = w[(item + k) / kOf] + size_t{kItem} * ((item + k) % kOf) * kInputs;
    for (uint32_t o = 0; o < kItem; o += 4, from += size_t{4} * kInputs) {
      auto *to = reinterpret_cast<uint64_t *>(weights[k] + kPanel * (o / 16) + 4 * (o % 16));
      for (uint32_t i = 0; i < kInputs; i += kHalves, to += 32) {
        const auto row = [&](uint32_t n) { return from + size_t{n} * kInputs + i; };
        if (i % 64 == 0)
#pragma clang loop unroll(full)
          for (uint32_t n = 4; n < 8; ++n) __builtin_prefetch(row(n), 0, 0);
        besides(halves(row(0)), halves(row(1)), halves(row(2)), halves(row(3)), to);
      }
    }
  }
}

void HistoryPart::multiply(const int8_t *weights, uint32_t panel, uint32_t end, int32_t *sums) const {
  sumHalves(weights, panels + kPanel * panel, kInputs, 16 * (end - panel), reinterpret_cast<float *>(sums) + size_t{16} * panel * kItem);
}

void HistoryPart::output(const int32_t *sums, uint32_t item) const {
  const uint32_t matrix = item / kOf, first = kItem * (item % kOf);
  const auto *from = reinterpret_cast<const float *>(sums);
  float add[kItem];
  for (uint32_t o = 0; o < kItem; o += kHalves) vst1q_f32_x2(add + o, floats(vld1q_u16(bias[matrix] + first + o)));
  for (uint32_t r = 0; r < rows; ++r, from += kItem) {
    float32x4_t v[16];
#pragma clang loop unroll(full)
    for (uint32_t k = 0; k < 16; ++k) v[k] = vaddq_f32(vld1q_f32(from + 4 * k), vld1q_f32(add + 4 * k));
    if (matrix == kKeys) {
      auto *to = reinterpret_cast<__fp16 *>(values + size_t{r} * kOutputs + first);
#pragma clang loop unroll(full)
      for (uint32_t k = 0; k < 16; k += 2) vst1q_f16(to + 4 * k, vcvt_high_f16_f32(vcvt_f16_f32(v[k]), v[k + 1]));
      continue;
    }
    float32x4_t peak = vabsq_f32(v[0]);
#pragma clang loop unroll(full)
    for (uint32_t k = 1; k < 16; ++k) peak = vmaxq_f32(peak, vabsq_f32(v[k]));
    // The step is that of the half that the GPU reads. A little more than nothing: it never is 0.
    const _Float16 step = _Float16(vmaxvq_f32(peak) / 127 + 0x1p-14f);
    steps[size_t{item} * capacity + r] = step;
    const float scale = 1 / float(step);
    int8_t *const to = keys + (size_t{r} * kKeys + matrix) * kOutputs + first;
#pragma clang loop unroll(full)
    for (uint32_t k = 0; k < 4; ++k) {
      const auto whole = [&](uint32_t n) { return vcvtnq_s32_f32(vmulq_n_f32(v[4 * k + n], scale)); };
      const int16x8_t low = vqmovn_high_s32(vqmovn_s32(whole(0)), whole(1)), high = vqmovn_high_s32(vqmovn_s32(whole(2)), whole(3));
      vst1q_s8(to + 16 * k, vqmovn_high_s16(vqmovn_s16(low), high));
    }
  }
}

} // namespace splash::cpu
