#pragma once

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <utility>

// The packed weights of the routed experts as signed bytes, in the order that the matrix units take them. A record's tile of
// 16 inputs x 16 outputs is a ring of n 16-bit words' bits, the first bit the highest of the first 32-bit word. The 18 bits before
// bit (s + 1) n d / 16 of it are step s: times `mult` they give a word p, and the halves of p & mask0 and rotl(p, rotation) & mask1
// are its d = 4 weights (n <= 48), or their sums, one a word, its 2. A weight is a multiple of 2^-exponent, at most 127 times it.
namespace splash::cpu {

struct Code {
  // One table lookup brings the last `bytes` bytes up to byte `last` for the same steps of four neighbouring outputs, whose bits lie
  // n / 4 bytes apart; the numbers here take the fewest vector operations.
  struct Lookup { int last, bytes, steps; };
  int n;
  uint32_t mult;
  int rotation;
  uint32_t mask0, mask1;
  int exponent;
  float unit;   // of the signed bytes
  std::array<Lookup, 10> lookups;
};
inline constexpr std::array<Code, 14> kCodes = {{
  {16, 0x7bbcc9e1,  3, 0x8ec08f00, 0x8f808f00, 18, 0.01928611285984516f, {{{1,4,4}, {3,4,4}}}},
  {20, 0x4a0fa671,  3, 0x8e808ec0, 0x8f408f40, 18, 0.019514013081789017f, {{{1,4,3}, {3,4,2}, {4,4,3}}}},
  {24, 0x82439e6f, 19, 0x8e408e40, 0x8e808ec0, 18, 0.02047024853527546f, {{{1,4,2}, {2,3,2}, {4,4,2}, {5,3,2}}}},
  {28, 0x4709cabf, 29, 0x8e808e80, 0x8e808e80, 17, 0.04069702327251434f, {{{0,3,1}, {2,4,2}, {4,4,2}, {6,4,3}}}},
  {32, 0x8db540c9, 19, 0x8ec08e80, 0x8f008e80, 18, 0.019980601966381073f, {{{1,4,2}, {3,4,2}, {5,4,2}, {7,4,2}}}},
  {36, 0x75639e49,  3, 0x8ec08ec0, 0x8f808f00, 18, 0.019404439255595207f, {{{1,4,1}, {2,3,1}, {4,4,2}, {6,4,2}, {8,4,2}}}},
  {40, 0x6a42e9db, 13, 0x8f408f00, 0x8ec08ec0, 18, 0.019519522786140442f, {{{1,3,1}, {2,3,1}, {4,4,2}, {7,4,2}, {9,4,2}}}},
  {44, 0xcc19c271, 13, 0x8f408f00, 0x8ec08ec0, 18, 0.01951967552304268f, {{{2,4,2}, {4,4,1}, {6,4,2}, {8,3,1}, {10,4,2}}}},
  {48, 0xd859c273, 13, 0x8f808f80, 0x8ec08ec0, 18, 0.019184527918696404f, {{{2,4,2}, {5,4,2}, {8,4,2}, {11,4,2}}}},
  {52, 0x215b4db9,  3, 0x8e808f80, 0x8f008f80, 17, 0.027112586423754692f, {{{0,3,1}, {2,4,2}, {4,4,3}, {6,4,2}, {8,4,3}, {10,4,2}, {12,4,3}}}},
  {56, 0x42c63f17,  3, 0x8f008e80, 0x8f808f80, 17, 0.02711014822125435f,
    {{{0,3,1}, {2,4,2}, {4,4,2}, {6,4,3}, {7,3,1}, {9,4,2}, {11,4,2}, {13,4,3}}}},
  {60, 0x215b5da9,  3, 0x8e808f80, 0x8f808f80, 17, 0.026810666546225548f,
    {{{1,4,2}, {3,4,2}, {5,4,2}, {7,4,2}, {9,4,2}, {10,3,1}, {12,4,2}, {13,4,2}, {14,3,1}}}},
  {64, 0x215b4db9,  3, 0x8f808f80, 0x8f808f80, 17, 0.026241566985845566f,
    {{{1,4,2}, {3,4,2}, {5,4,2}, {7,4,2}, {9,4,2}, {11,4,2}, {13,4,2}, {15,4,2}}}},
  {72, 0x46c63e17,  3, 0x8f808f80, 0x8f808f80, 17, 0.026237258687615395f,
    {{{1,4,1}, {2,3,1}, {4,4,2}, {6,4,2}, {8,4,2}, {10,4,1}, {11,3,1}, {13,4,2}, {15,4,2}, {17,4,2}}}},
}};
constexpr uint32_t codeOf(uint32_t n) { return uint32_t(std::ranges::find(kCodes, int(n), &Code::n) - kCodes.begin()); }   // 14 if none

#define SPLASH_INLINE inline __attribute__((always_inline))

template<uint32_t Which> struct Expander {
  static constexpr Code C = kCodes[Which];
  static constexpr bool kPairs = C.n > 48, kSwap = C.rotation == 19;   // rotl 19: rotl 3 with the word's halves swapped
  static constexpr int kSteps = kPairs ? 16 : 8, kRotation = kSwap ? 3 : C.rotation;
  static constexpr uint32_t kMask1 = kSwap ? std::rotl(C.mask1, 16) : C.mask1;

  // Where the bytes of a lookup lie: in two loads of 16, or in two for each half of the four outputs. -4: the ring's last word before its first.
  struct Place {
    bool split = false;
    int from[2][2] = {};
    std::array<uint8_t, 16> index[2] = {};
  };
  static constexpr bool cover(Place &to, Code::Lookup l, int part, int first, int lanes) {
    int at[16], low = C.n, count = 0;
    for (int c = first; c < first + lanes; ++c)
      for (int y = 0; y < l.bytes; ++y) {
        const int ring = c * C.n / 4 + l.last - y + 4;
        at[count++] = ring / 4 * 4 + 3 - ring % 4 - 4;
        low = std::min(low, at[count - 1]);
      }
    const int a = low < 0 ? -4 : std::min(low, C.n - 16);
    int b = C.n - 16;
    for (int i = 0; i < count; ++i) if (at[i] >= a + 16) b = std::min(b, at[i]);
    to.from[part][0] = a; to.from[part][1] = b;
    to.index[part].fill(255);
    for (int i = 0; i < count; ++i) {
      if (at[i] >= a + 16 && at[i] >= b + 16) return false;
      to.index[part][size_t((first + i / l.bytes) * 4 + i % l.bytes)] = uint8_t(at[i] < a + 16 ? at[i] - a : at[i] - b + 16);
    }
    return true;
  }
  static constexpr Place place(int which) {
    Place p;
    const Code::Lookup l = C.lookups[size_t(which)];
    p.split = !cover(p, l, 0, 0, 4);
    if (p.split) { cover(p, l, 0, 0, 2); cover(p, l, 1, 2, 2); }
    return p;
  }

  struct Constants {
    uint32x4_t mult = vdupq_n_u32(C.mult), mask0 = vdupq_n_u32(C.mask0), mask1 = vdupq_n_u32(kMask1), window = vdupq_n_u32(0x3ffff);
    // 1.5 x 2^(10 - exponent): plus a weight, its low byte is the weight's.
    float16x8_t base = vreinterpretq_f16_u16(vdupq_n_u16(uint16_t((25 - C.exponent) << 10 | 0x200)));
    uint8x16_t narrow = kPairs ? uint8x16_t{0, 8, 16, 24, 2, 10, 18, 26, 4, 12, 20, 28, 6, 14, 22, 30}
                      : kSwap ? uint8x16_t{0, 2, 18, 16, 4, 6, 22, 20, 8, 10, 26, 24, 12, 14, 30, 28}
                              : uint8x16_t{0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30};
  };
  template<int From> static SPLASH_INLINE uint8x16_t load(const uint8_t *words, uint8x16_t ring) {
    if constexpr (From < 0) return ring; else return vld1q_u8(words + From);
  }
  template<int Which_> static SPLASH_INLINE uint32x4_t look(const uint8_t *words, uint8x16_t ring) {
    static constexpr Place P = place(Which_);
    uint8x16_t v = vqtbl2q_u8({{load<P.from[0][0]>(words, ring), load<P.from[0][1]>(words, ring)}}, vld1q_u8(P.index[0].data()));
    if constexpr (P.split) v = vqtbx2q_u8(v, {{load<P.from[1][0]>(words, ring), load<P.from[1][1]>(words, ring)}}, vld1q_u8(P.index[1].data()));
    return vreinterpretq_u32_u8(v);
  }
  // The steps' weights of four outputs, not yet narrowed: a word's halves, or the sums of four outputs' first words, then of their second.
  template<int Shift, int Bits> static SPLASH_INLINE uint8x16x2_t weights(uint32x4_t w, const Constants &k) {
    if constexpr (Shift > 0) w = vshrq_n_u32(w, Shift);
    if constexpr (Shift + 18 < Bits) w = vandq_u32(w, k.window);
    const uint32x4_t p = vmulq_u32(w, k.mult);
    uint32x4_t turned;
    if constexpr (kRotation == 3) turned = vshlq_n_u32(p, 3);   // the mask drops what the rotation would bring round
    else turned = vsliq_n_u32(vshrq_n_u32(p, 32 - kRotation), p, kRotation);
    const float16x8_t a = vreinterpretq_f16_u32(vandq_u32(p, k.mask0)), b = vreinterpretq_f16_u32(vandq_u32(turned, k.mask1));
    if constexpr (kPairs) return {{vreinterpretq_u8_f16(vaddq_f16(vpaddq_f16(a, b), k.base)), {}}};
    else return {{vreinterpretq_u8_f16(vaddq_f16(a, k.base)), vreinterpretq_u8_f16(vaddq_f16(b, k.base))}};
  }
  static_assert(kRotation != 3 || !(kMask1 & 7));
  // Past the caches of this core, where the matrix unit reads it without waiting.
  template<int At> static SPLASH_INLINE void put(int8_t *to, uint8x16_t a, uint8x16_t b) {
    struct Two { uint8x16_t v[2]; };
    __asm__("stnp %q1, %q2, [%3, %4]" : "=m"(*reinterpret_cast<Two *>(to + At)) : "w"(a), "w"(b), "r"(to), "i"(At));
  }
  template<int Which_, int Step, int... Of>
  static SPLASH_INLINE void lookup(const uint8_t *words, uint8x16_t ring, int8_t *to, const Constants &k, uint8x16_t (&held)[2],
                                   std::integer_sequence<int, Of...>) {
    constexpr Code::Lookup L = C.lookups[Which_];
    const uint32x4_t v[2] = {look<Which_>(words, ring), look<Which_>(words + C.n, vld1q_u8(words + C.n - 4))};
    ([&] {
      constexpr int step = Step + Of, shift = 8 * (L.last + 1) - (step + 1) * C.n / (kPairs ? 8 : 4);
      const uint8x16x2_t a = weights<shift, 8 * L.bytes>(v[0], k), b = weights<shift, 8 * L.bytes>(v[1], k);
      if constexpr (!kPairs) put<32 * step>(to, vqtbl2q_u8(a, k.narrow), vqtbl2q_u8(b, k.narrow));
      else if constexpr (step % 2 == 0) { held[0] = a.val[0]; held[1] = b.val[0]; }
      else put<16 * (step - 1)>(to, vqtbl2q_u8({{held[0], a.val[0]}}, k.narrow), vqtbl2q_u8({{held[1], b.val[0]}}, k.narrow));
    }(), ...);
  }
  template<int Which_ = 0, int Step = 0>
  static SPLASH_INLINE void lookups(const uint8_t *words, uint8x16_t ring, int8_t *to, const Constants &k, uint8x16_t (&held)[2]) {
    if constexpr (Step < kSteps) {
      constexpr int steps = C.lookups[Which_].steps;
      lookup<Which_, Step>(words, ring, to, k, held, std::make_integer_sequence<int, steps>{});
      lookups<Which_ + 1, Step + steps>(words, ring, to, k, held);
    }
  }
  // `blocks` times 16 inputs of two neighbouring panels of 16 outputs, whose tiles alternate: into [4][16 outputs][4 inputs] a block
  // and panel, the inputs in the order 0, 1, 8, 9 | 2, 3, 10, 11 | 4, 5, 12, 13 | 6, 7, 14, 15.
  static void run(const uint8_t *words, uint32_t blocks, int8_t *first, int8_t *second) {
    const Constants k;
    uint8x16_t held[2];
    for (uint32_t i = 0; i < blocks; ++i)
      for (int8_t *to : {first + 256 * i, second + 256 * i}) {
        const auto *last = reinterpret_cast<const uint32_t *>(words + 2 * C.n - 4);
        const uint32x4_t ring = vld1q_lane_u32(last, vreinterpretq_u32_u8(vld1q_u8(words - 4)), 0);
        lookups(words, vreinterpretq_u8_u32(ring), to, k, held);
        words += 2 * C.n;
      }
  }
};

using Expand = void (*)(const uint8_t *words, uint32_t blocks, int8_t *first, int8_t *second);
inline constexpr std::array<Expand, kCodes.size()> kExpand = []<size_t... I>(std::index_sequence<I...>) {
  return std::array<Expand, sizeof...(I)>{&Expander<I>::run...};
}(std::make_index_sequence<kCodes.size()>{});

} // namespace splash::cpu
