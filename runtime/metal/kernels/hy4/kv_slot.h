#pragma once
// A Hy4 KV slot (a layer-token's latent 512 + rope key 64, split over a K and a V tensor of HY4_KV_SLOT values) in
// either page format (kv::Format, picked at start, HY4_KV_FORMAT): BF16 values, or the Splash fork's Format::Int8,
// codes with one f32 scale per (token, tensor) (common/attention_store.h's rule, hy4_kv_int8). Readers take a
// value pair (c even, both in one tensor) as float2: an INT8 pair is its codes times its tensor's scale, the
// fork's rule of one scale multiply per token, done here per pair for the float readers; the tensor-unit reader
// (hy4_attend_tc.metal) applies the scales outside its products instead.
#include <metal_stdlib>
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_extent.h"
using namespace metal;

template <bool Q8> struct Hy4Slot;

template <> struct Hy4Slot<false> {
  using Element = bfloat;
  SplashKvAddressing<1, HY4_KV_SLOT, bfloat> a;
  Hy4Slot(SplashKvLayer l) : a(l, 0) {}
  inline float2 pair(device const SplashKvPage *table, uint t, uint c) const {
    const auto page = a.page(table[t / SplashKvPageTokens]);
    const uint offset = (t % SplashKvPageTokens) * HY4_KV_SLOT;
    device const bfloat *ptr = c < HY4_KV_SLOT ? page.keys + offset + c : page.values + offset + c - HY4_KV_SLOT;
    return float2(*reinterpret_cast<device const bfloat2 *>(ptr));
  }
};

template <> struct Hy4Slot<true> {
  using Element = int8_t;
  SplashKvAddressing<1, HY4_KV_SLOT, int8_t> a;
  Hy4Slot(SplashKvLayer l) : a(l, 0) {}
  inline float2 pair(device const SplashKvPage *table, uint t, uint c) const {
    const auto page = a.page(table[t / SplashKvPageTokens]);
    const uint token = t % SplashKvPageTokens, offset = token * HY4_KV_SLOT;
    const bool k = c < HY4_KV_SLOT;
    device const int8_t *ptr = k ? page.keys + offset + c : page.values + offset + c - HY4_KV_SLOT;
    const float s = c < HY4_LATENT ? page.key_scales[token] : page.value_scales[token];
    return float2(*reinterpret_cast<device const char2 *>(ptr)) * s;
  }
};

// The fork's INT8 code of `value` at its tensor's largest magnitude (attention_store.h splash_store_code).
inline char hy4_int8_code(float value, float maximum) {
  return maximum == 0.0f ? char(0) : char(clamp(int(rint(value * 127.0f / maximum)), -127, 127));
}
