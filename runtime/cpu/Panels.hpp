#pragma once

#include <arm_neon.h>

namespace splash::cpu {

// The matrix unit takes 16 rows at a time as lines of 64 bytes: a word, four numbers of 8 bits or two halves, of each row, then the next of each.
// Puts four words of four rows into four lines; `to`: the first row's place in the first line.
inline void besides(uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t d, uint64_t *to) {
  const uint32x4x2_t ab = vtrnq_u32(a, b), cd = vtrnq_u32(c, d);
  const auto pairs = [](uint32x4_t w) { return vreinterpretq_u64_u32(w); };
  vst1q_u64(to, vtrn1q_u64(pairs(ab.val[0]), pairs(cd.val[0])));
  vst1q_u64(to + 8, vtrn1q_u64(pairs(ab.val[1]), pairs(cd.val[1])));
  vst1q_u64(to + 16, vtrn2q_u64(pairs(ab.val[0]), pairs(cd.val[0])));
  vst1q_u64(to + 24, vtrn2q_u64(pairs(ab.val[1]), pairs(cd.val[1])));
}

// Loads 32 bytes that are not needed again. Read in the usual way, the weights push what the matrix unit works on out of its cluster's cache:
// 2 to 6% slower products beside a busy GPU and Neural Engine.
inline uint8x16x2_t once(const void *from) {
  uint8x16x2_t v;
  __asm__("ldnp %q0, %q1, [%2]" : "=w"(v.val[0]), "=w"(v.val[1]) : "r"(from), "m"(*static_cast<const uint8x16x2_t *>(from)));
  return v;
}

} // namespace splash::cpu
