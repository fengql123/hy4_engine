#pragma once
// What the attention over expanded keys and values (window.metal) reads, for the kernels that write it.
#include "metal/kernels/hy4/pack.h"
#include "metal/kernels/hy4/hy4_abi.h"
#include "metal/kernels/hy4/kv_basis.h"

// The tokens' keys and values for each head in rings: whole numbers of 8 bits with a step a token, of which half a SIMD group's threads read 32 bytes
// at once.
//   keys    [heads][slots / 8][192][8 slots]
//   values  [heads][slots / 8][32][2][8][4]: component 8 j + i of slot 2 s + e of 8 at [j][e][i][s]
//   steps   float [keys, values][heads][slots]
struct Rings {
  device char *keys, *values;
  device float *steps;
  uint heads, slots;
  // Writes the steps of 8 tokens, whose largest components are `peak`, from `slot` on, a multiple of 8.
  inline void put_steps(bool value, uint head, uint slot, thread const half4 (&peak)[2]) const {
    device float4 *to = reinterpret_cast<device float4 *>(steps + (size_t(value) * heads + head) * slots + slot);
    EACH(i, 2u) to[i] = float4(peak[i]) * (1.0f / 127.0f);
  }
  // Component c of a head's 448, a key's 192 and then a value's 256, of these tokens.
  inline void put(uint head, uint c, uint slot, thread const float4 (&v)[2], thread const half4 (&peak)[2]) const {
    const char4 a = char4(rint(v[0] * (127.0f / max(float4(peak[0]), 1e-20f)))), b = char4(rint(v[1] * (127.0f / max(float4(peak[1]), 1e-20f))));
    const size_t first = size_t(head) * slots + slot;
    if (c < HY4_NOPE_DIMS) {
      device char4 *k = reinterpret_cast<device char4 *>(keys + first * HY4_NOPE_DIMS + 8u * c);
      k[0] = a; k[1] = b;
    } else {
      const uint d = c - HY4_NOPE_DIMS;
      device char4 *w = reinterpret_cast<device char4 *>(values + first * HY4_VALUE_DIMS + 64u * (d / 8u)) + d % 8u;
      w[0] = char4(a.xz, b.xz); w[8] = char4(a.yw, b.yw);
    }
  }
};

// The queries of rows 2 i and 2 i + 1 in one operand: float [rows / 2][2][heads][128], in the place of the rows' halves, inputs 128 and up in the
// odd row's. back half [rows / 2][heads][HY4_WINDOW_SUMS][2 rows]: a sum takes 32 plain inputs or 8 rotary ones, where most of the scores' error
// comes from.
constant constexpr float kQueryUnit = 0x1p-3f;   // of the scores in FP16
struct PairedQueries {
  device float *q;
  device half2 *back;
  uint heads;
  // v[k]: input lane + 32 k of both rows.
  inline void put(uint pair, uint head, thread const float2 (&v)[8], uint lane) const {
    device half2 *by = back + (size_t(pair) * heads + head) * HY4_WINDOW_SUMS;
    EACH(k, 8u) {
      device float *to = q + ((2u * size_t(pair) + k / 4u) * heads + head) * (HY4_QUERY_HEAD / 2u) + 32u * (k % 4u) + lane;
      if (k < HY4_NOPE_DIMS / 32u) put_pair<32u>(to, by + k, 1u, kQueryUnit, v[k], lane);
      else put_pair<8u>(to, by + 4u * k - (HY4_NOPE_DIMS / 32u) * 3u, 1u, kQueryUnit, v[k], lane);
    }
  }
};

// Turns the rotary part of a row's queries to its position, thread `lane` its inputs lane and 32 + lane, and into the basis of the cached keys
// (kv_basis.h) where `basis` says so.
struct RotaryTurn {
  float2 c, s;
  RotaryTurn(uint position, device const float *inverse_frequencies, uint lane) {
    const uint pair = lane / 2u;
    const float2 angle = float(position) * float2(inverse_frequencies[pair], inverse_frequencies[16u + pair]);
    c = precise::cos(angle); s = precise::sin(angle) * (lane & 1u ? 1.0f : -1.0f);
  }
  inline float2 of(float2 v, bool basis, uint lane) const {
    v = v * c + simd_shuffle_xor(v, ushort(1)) * s;
    if (!basis) return v;
    v *= 0.125f * float2(basis_sign(512u + lane), basis_sign(544u + lane));
    for (uint b = 1u; b < 32u; b <<= 1u) { const float2 other = simd_shuffle_xor(v, ushort(b)); v = lane & b ? other - v : v + other; }
    return float2(v.x + v.y, v.x - v.y);
  }
};
