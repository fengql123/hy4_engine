#pragma once
// The 4-bit form of a page's K/V in the layers no window bounds (kv::PageForm::Slim with Layout::packedSlim): what a
// token older than every window leaves behind. A token's latent (512) and rope key (64), both in the rotated basis
// (hy4_kv_basis), are coded by an L = 10 bitshift trellis at 4 bits a value in tail-biting rows of 128 (latent, 64
// bytes) and 64 (rope, 32 bytes), with one half scale for each part (its RMS). What is coded is a token's difference
// from the mean of its block of 16 tokens, which the page keeps in 4 bits a value and one half scale a part: neighbours
// share a component (in the first layer most of the energy) that would take the code's precision. 312 bytes a
// layer-token against 584.
// The decoder is arithmetic, no table: value(state) = hadd(char(p), char(p >> 8)), p = ushort(state * M + A), and
// depends on its own 10 bits alone, so a chunk of 32 values decodes from 16 bytes and the 4 after them (the row is a
// ring). M and A were found on synthetic N(0,1) samples (3.762 effective bits).
// Codes sit so that nibble j of a row is the newest code of state j: state_j = c[j] | c[j+1] << 4 | (c[j+2] & 3) << 8.
// Value j = 32 m + 8 i + k (i < 4, k < 8) of a row is dimension 32 m + 4 k + i of it: a uint4 of codes decodes to the
// stage's bytes without a shuffle; the basis is a random rotation, whose order of dimensions carries nothing.
#include <metal_stdlib>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_extent.h"
using namespace metal;

constant constexpr uint kPackM = 15029, kPackA = 51326;
constant constexpr uint kPackRows = 5;                              // 4 latent rows, 1 rope row
constant constexpr uint kPackTokenBytes = HY4_KV_SLOT;              // 288 of codes
constant constexpr uint kPackPageCodes = kPackTokenBytes * SplashKvPageTokens;
constant constexpr uint kPackPageScales = 4 * SplashKvPageTokens;   // half2 a token: latent, rope
constant constexpr uint kPackBlock = 16;                            // tokens a mean stands for
constant constexpr uint kPackPageMeans = kPackPageCodes / kPackBlock;  // 288 bytes a block
constant constexpr uint kPackPageMeanScales = 64;                   // half2 a block, padded: extents stay 16 KiB whole
constant constexpr uint kPackLayerPage = kPackPageCodes + kPackPageScales + kPackPageMeans + kPackPageMeanScales;
constant constexpr uint kInt8LayerPage = 2 * (kPackPageCodes + 4 * SplashKvPageTokens);
static_assert(kPackLayerPage == 9984 && kInt8LayerPage == 18688);
// A layer's place in a packed extent, from its place in a Full one.
inline uint hy4_pack_offset(uint layer_offset) { return layer_offset / 73 * 39; }  // 18,688 : 9,984

inline bool hy4_page_packed(SplashKvPage e) { return (e & SPLASH_KV_PAGE_PACKED) != 0; }
inline SplashKvPage hy4_page_plain(SplashKvPage e) { return e & ~SPLASH_KV_PAGE_PACKED; }

// A page's four planes in one layer.
struct Hy4PackPlanes {
  device uchar *codes, *scales, *means, *mean_scales;
};
inline Hy4PackPlanes hy4_pack_planes(SplashKvPage e, uint extent_pages, uint layer_offset) {
  const SplashKvPage page = hy4_page_plain(e);
  const uint index = splash_kv_page_index(page);
  device uchar *base = splash_kv_extent(page, index) + hy4_pack_offset(layer_offset);
  const ulong n = extent_pages;
  return {base + ulong(index) * kPackPageCodes, base + n * kPackPageCodes + ulong(index) * kPackPageScales,
          base + n * (kPackPageCodes + kPackPageScales) + ulong(index) * kPackPageMeans,
          base + n * (kPackPageCodes + kPackPageScales + kPackPageMeans) + ulong(index) * kPackPageMeanScales};
}

// A packed token as a reader decodes it, in int8: v = (8 code + n r + 2^(a + 2)) >> (a + 3), with n (-8..7) its block
// mean's value and r = 8 mean scale / scale: code plus mean in units of 2^a scales. a (1..3) is the least at which the
// two fit in int8 whatever they are; the encoder keeps the ratio of the scales within the last one's reach.
struct Hy4PackedToken {
  device const uint4 *codes, *means;
  short2 r;       // latent, rope
  short2 a;
  float2 scales;  // of v
};
constant constexpr float kPackReach = 110.0f;
inline Hy4PackedToken hy4_packed_token(SplashKvPage e, uint token, uint extent_pages, uint layer_offset) {
  const Hy4PackPlanes p = hy4_pack_planes(e, extent_pages, layer_offset);
  const uint block = token / kPackBlock;
  const float2 s = float2(reinterpret_cast<device const half2 *>(p.scales)[token]);
  const float2 ratio = float2(reinterpret_cast<device const half2 *>(p.mean_scales)[block]) / s;
  const int2 a = int2(1) + int2(ratio > 15.8f) + int2(ratio > 47.5f);
  return {reinterpret_cast<device const uint4 *>(p.codes + token * kPackTokenBytes),
          reinterpret_cast<device const uint4 *>(p.means + block * kPackTokenBytes), short2(rint(ratio * 8.0f)),
          short2(a), s * float2(int2(1) << a)};
}

inline char4 hy4_pack_values(uint4 states) {
  const ushort4 p = (ushort4(states) & ushort(1023)) * ushort(kPackM) + ushort(kPackA);
  return hadd(char4(p), char4(p >> 8));
}

// Chunk c (0..15 latent, 16..17 rope) of a packed token: 32 int8 values in units of its part's scale. A block mean's
// nibbles lie as the codes do: value 4 k + i of a chunk is nibble k of word i.
inline void hy4_pack_chunk(thread const Hy4PackedToken &t, uint c, thread uint4 &lo, thread uint4 &hi) {
  const bool rope = c >= 16;
  const uint4 x = t.codes[c], n = t.means[c];
  const uint after = rope ? c ^ 1 : (c & ~3u) | ((c + 1) & 3);       // the ring's next 4 words
  const uint next = reinterpret_cast<device const uint *>(t.codes + after)[0];
  const uint4 y = (x >> 16) | (uint4(x.yzw, next) << 16);
  const short r = rope ? t.r.y : t.r.x;
  const short a = rope ? t.a.y : t.a.x, half_unit = short(1 << (a + 2)), down = short(a + 3);
  const auto value = [&](uint4 states, uint4 nibbles) {
    const short4 n4 = short4(ushort4(nibbles) & ushort(15)) - short(8);
    return as_type<uint>(char4((short4(hy4_pack_values(states)) * short(8) + n4 * r + half_unit) >> down));
  };
  lo = uint4(value(x, n), value(x >> 4, n >> 4), value(x >> 8, n >> 8), value(x >> 12, n >> 12));
  hi = uint4(value(y, n >> 16), value(y >> 4, n >> 20), value(y >> 8, n >> 24), value(y >> 12, n >> 28));
}
