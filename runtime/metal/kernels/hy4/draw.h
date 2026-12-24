#pragma once
// The draw of a token, one rule for the target and its drafter. The token at place `at` of a request's sequence is the
// one of the highest score, logit * scale + gumbel(seed, at, token): a sample of the softmax at temperature 1 / scale
// (the Gumbel-max rule). Scale 0 takes the best logit. The noise depends on the request's seed, the place and the token
// alone: what is drawn does not depend on the drafts or on the other requests of a pass, and the drafter, which adds
// the same noise to its own logits, proposes what the target then draws wherever the two distributions agree.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

struct Hy4Draw {
  uint32_t seed[2];
  uint32_t at;
  float scale;
};
static_assert(sizeof(Hy4Draw) == 16, "a draw is 16 bytes on both sides");

// The blocks of a row's vocabulary whose best tokens hy4_choose leaves to the host.
#define HY4_CHOICE_BLOCKS 128u

#ifdef __METAL_VERSION__
// Four words of noise of four words (pcg4d; Jarzynski and Olano, Hash Functions for GPU Rendering, JCGT 9(3), 2020).
inline metal::uint4 drawBits(metal::uint4 v) {
  for (uint round = 0u; round < 2u; ++round) {
    if (round) v ^= v >> 16u;
    else v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
  }
  return v;
}

// The scores of tokens 128 panel + lane + {0, 32, 64, 96}, whose logits are given.
inline float4 drawScores(float4 logits, uint panel, uint lane, Hy4Draw d) {
  if (d.scale == 0.0f) return logits;
  const float4 u = (float4(drawBits(metal::uint4(d.seed[0], d.seed[1], d.at, panel * 32u + lane))) + 0.5f) * 0x1p-32f;
  // An exponential variable from the end of the unit interval where a float is exact: small ones win.
  const float4 e = metal::select(-metal::log(1.0f - u), u + 0.5f * u * u, u < 0x1p-9f);
  return logits * d.scale - metal::log(e);
}

// The highest of the four scores and its first token.
inline float bestOf(float4 scores, uint panel, uint lane, thread uint &token) {
  const float m = metal::max(metal::max(scores.x, scores.y), metal::max(scores.z, scores.w));
  token = panel * 128u + lane + (scores.x == m ? 0u : scores.y == m ? 32u : scores.z == m ? 64u : 96u);
  return m;
}
#endif
