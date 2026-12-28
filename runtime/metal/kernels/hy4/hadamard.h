#pragma once
#include <metal_stdlib>
using namespace metal;

// Hadamard transforms, without their norm, of 128 or 64 elements, of which thread `lane` has the elements lane + 32 i. Where a thread's bit is set
// it takes p - v, else v + p: a multiply-add by the sign rounds alike and needs no choice.
template <typename V> static inline V turned_by(V v, ushort k, uint lane) {
  return fma(v, V(lane >> k & 1u ? -1.0f : 1.0f), simd_shuffle_xor(v, ushort(1u << k)));
}
template <typename T> static inline vec<T, 4> h128(vec<T, 4> v, uint lane) {
  #pragma clang loop unroll(full)
  for (ushort k = 0u; k < 5u; ++k) v = turned_by(v, k, lane);
  const T s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
  return vec<T, 4>(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
}
// h128 between two layouts: the four elements of a thread differ in bits 5 and 6 of their places before and in bits 0 and 1 after it, or the other way round.
// It changes places on its way: two of five exchanges between threads take half of the values. The threads' places: 32 a + across(lane), or
// 4 along(lane) + a.
static inline uint across(uint lane) { return lane >> 2u | (lane & 3u) << 3u; }
static inline uint along(uint lane) { return (lane & 15u) << 1u | lane >> 4u; }
static inline float4 h128_across(float4 v, uint lane) {
  const bool low = lane & 4u, high = lane & 8u;
  v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  v = float4(v.xy + v.zw, v.xy - v.zw);
  const float2 one = simd_shuffle_xor(low ? v.xz : v.yw, ushort(4));
  v = low ? float4(one.x, v.y, one.y, v.w) : float4(v.x, one.x, v.z, one.y);
  v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
  const float2 two = simd_shuffle_xor(high ? v.xy : v.zw, ushort(8));
  v = high ? float4(two, v.zw) : float4(v.xy, two);
  v = float4(v.xy + v.zw, v.xy - v.zw);
  return turned_by(turned_by(turned_by(v, 0u, lane), 1u, lane), 4u, lane);
}
static inline float2 h64(float2 v, uint lane) {
  #pragma clang loop unroll(full)
  for (ushort k = 0u; k < 5u; ++k) v = turned_by(v, k, lane);
  return float2(v.x + v.y, v.x - v.y);
}
// h128 of several rows at a time: v[j] has the elements lane + 32 j of the rows.
template <typename V> static inline void h128_rows(thread V (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (ushort k = 0u; k < 5u; ++k) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) v[j] = turned_by(v[j], k, lane);
  }
  const V s0 = v[0] + v[1], s1 = v[0] - v[1], s2 = v[2] + v[3], s3 = v[2] - v[3];
  v[0] = s0 + s2; v[1] = s1 + s3; v[2] = s0 - s2; v[3] = s1 - s3;
}
