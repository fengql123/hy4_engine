#include "cpu/ProductPart.hpp"

#include "cpu/Panels.hpp"
#include "cpu/SumProducts.hpp"

namespace splash::cpu {
namespace {
constexpr int8_t kNothing[ProductPart::kInputs] = {};   // a row that is not there

// A sum over 16384. Single precision does not hold every whole number from 2^24 on; there the last six bits, which are far below half a step of
// half precision, only leave word that they were not all 0, so that the rounding to half precision is the only one.
inline float32x4_t scaled(int32x4_t sum) {
  const int32x4_t low = vdupq_n_s32(63), rest = vandq_s32(vreinterpretq_s32_u32(vtstq_s32(sum, low)), vdupq_n_s32(32));
  const uint32x4_t large = vcgeq_s32(vabsq_s32(sum), vdupq_n_s32(1 << 24));
  return vcvtq_n_f32_s32(vbslq_s32(large, vorrq_s32(vbicq_s32(sum, low), rest), sum), 14);
}
} // namespace

void ProductPart::inputPanel(uint32_t panel) const {
  int8_t *to = panels + size_t{16} * panel * allInputs();
  for (uint32_t s = 0; s < segments; ++s, to += size_t{16} * inputs)
    for (uint32_t r = 0; r < 16; r += 4) {
      const auto row = [&](uint32_t k) { return 16 * panel + r + k < rows ? x + s * xNext + size_t{16 * panel + r + k} * inputs : kNothing; };
      const int8_t *const from[4] = {row(0), row(1), row(2), row(3)};
      for (uint32_t i = 0; i < inputs; i += 32) {
        const uint8x16x2_t v[4] = {once(from[0] + i), once(from[1] + i), once(from[2] + i), once(from[3] + i)};
#pragma clang loop unroll(full)
        for (uint32_t half = 0; half < 2; ++half) {
          const auto words = [&](uint32_t k) { return vreinterpretq_u32_u8(v[k].val[half]); };
          besides(words(0), words(1), words(2), words(3), reinterpret_cast<uint64_t *>(to + 16 * (i + 16 * half) + 4 * r));
        }
      }
    }
}

void ProductPart::unpack(uint32_t item, uint32_t count, int8_t *const *weights, bool hurried) const {
  const size_t panel = size_t{16} * allInputs(), next = outputs;
  const int8_t *from = w + size_t{kItem} * item;
  for (size_t at = 0; at < panel; at += 64, from += 4 * next) {
#pragma clang loop unroll(full)
    for (size_t i = 32; i < 36; ++i) if (hurried) __builtin_prefetch(from + i * next);
    for (uint32_t k = 0; k < count; ++k)
#pragma clang loop unroll(full)
      for (uint32_t o = 0; o < 4; o += 2) {
        int8x16x4_t a, b;
#pragma clang loop unroll(full)
        for (uint32_t i = 0; i < 4; ++i) {
          const uint8x16x2_t v = once(from + i * next + kItem * k + 16 * o);
          a.val[i] = vreinterpretq_s8_u8(v.val[0]); b.val[i] = vreinterpretq_s8_u8(v.val[1]);
        }
        vst4q_s8(weights[k] + o * panel + at, a);
        vst4q_s8(weights[k] + (o + 1) * panel + at, b);
      }
  }
}

void ProductPart::multiply(const int8_t *weights, uint32_t panel, uint32_t end, int32_t *sums) const {
  sumProducts(weights, panels + size_t{16} * panel * allInputs(), allInputs(), 16 * (end - panel), true, sums + size_t{16} * panel * kItem);
}

void ProductPart::output(const int32_t *sums, uint32_t item) const {
  auto *to = reinterpret_cast<__fp16 *>(y + size_t{kItem} * item);
  for (uint32_t r = 0; r < rows; ++r, sums += kItem, to += outputs)
#pragma clang loop unroll(full)
    for (uint32_t o = 0; o < kItem; o += 8)
      vst1q_f16(to + o, vcvt_high_f16_f32(vcvt_f16_f32(scaled(vld1q_s32(sums + o))), scaled(vld1q_s32(sums + o + 4))));
}

} // namespace splash::cpu
