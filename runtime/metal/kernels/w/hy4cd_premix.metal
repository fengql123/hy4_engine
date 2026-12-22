// hy4cd_premix.metal: o_proj input pre-mix as ONE kernel (replaces the engine op chain
// mul(s0) -> take(perm) -> reshape/transpose -> matmul(H_g) -> transpose/contiguous).
//   x2[t][(j g + i) 128 + c] = sum_{m=0..g-1} H[m][i] * ( s0[q] * x[t][q] ),  q = perm[j g + m] * 128 + c
// f32 in, f32 out (x stays f32 up to t_gemvc's prep store). H = mix_h as f32 [g][g] row-major (Sylvester / sqrt(g)).
// The sum over m runs in order m = 0..g-1 as an fma chain from 0 (one f32 rounding per step; s0 = +-1 and H = +-2^-k for
// g = 4, 16 make every product exact, so the only roundings are the g-1 additions).
// Grid: (nb / g * (128 / TPB), rows), TPB threads per threadgroup (32, 64 or 128); thread = one column c of one group j.
#include <metal_stdlib>
using namespace metal;
constant uint FC_G [[function_constant(0)]];
constant uint G = is_function_constant_defined(FC_G) ? FC_G : 16u;
struct PMP { uint in; uint tpb; };
kernel void t3_premix(const device float* x [[buffer(0)]], const device float* s0 [[buffer(1)]],
                      const device uint* perm [[buffer(2)]], const device float* H [[buffer(3)]],
                      device float* y [[buffer(4)]], constant PMP& P [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint per = 128u / P.tpb;
  const uint j = tg.x / per, c = (tg.x - j * per) * P.tpb + lid, t = tg.y;
  const device float* xr = x + (size_t)t * P.in;
  float v[32];
  for (uint m = 0u; m < G; ++m) { const uint q = perm[j * G + m] * 128u + c; v[m] = xr[q] * s0[q]; }
  device float* yr = y + (size_t)t * P.in + j * G * 128u + c;
  for (uint i = 0u; i < G; ++i) {
    float a = 0.0f;
    for (uint m = 0u; m < G; ++m) a = fma(v[m], H[m * G + i], a);
    yr[i * 128u] = a;
  }
}

// v2 (N7): H staged in threadgroup memory before any device store (device loads of H after the y stores cannot be hoisted:
// x / y / H may alias), all g gathers issued before the first store. Same fma chain, same result bits as t3_premix.
kernel void t3_premix2(const device float* x [[buffer(0)]], const device float* s0 [[buffer(1)]],
                       const device uint* perm [[buffer(2)]], const device float* H [[buffer(3)]],
                       device float* y [[buffer(4)]], constant PMP& P [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float Hs[32 * 32];
  for (uint k = lid; k < G * G; k += P.tpb) Hs[k] = H[k];
  const uint per = 128u / P.tpb;
  const uint j = tg.x / per, c = (tg.x - j * per) * P.tpb + lid, t = tg.y;
  const device float* xr = x + (size_t)t * P.in;
  float v[32];
  for (uint m = 0u; m < G; ++m) { const uint q = perm[j * G + m] * 128u + c; v[m] = xr[q] * s0[q]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float o[32];
  for (uint i = 0u; i < G; ++i) {
    float a = 0.0f;
    for (uint m = 0u; m < G; ++m) a = fma(v[m], Hs[m * G + i], a);
    o[i] = a;
  }
  device float* yr = y + (size_t)t * P.in + j * G * 128u + c;
  for (uint i = 0u; i < G; ++i) yr[i * 128u] = o[i];
}
// butterfly variant (assumes H = Sylvester / sqrt(g), the packer's H_g): log2(g) add/sub stages, then * (1/sqrt g).
// Different rounding order from the fma chain (for g = 4, 16 the scale is exact): max difference reported by the harness.
kernel void t3_premix_bf(const device float* x [[buffer(0)]], const device float* s0 [[buffer(1)]],
                         const device uint* perm [[buffer(2)]], const device float* H [[buffer(3)]],
                         device float* y [[buffer(4)]], constant PMP& P [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint per = 128u / P.tpb;
  const uint j = tg.x / per, c = (tg.x - j * per) * P.tpb + lid, t = tg.y;
  const device float* xr = x + (size_t)t * P.in;
  float v[32];
  for (uint m = 0u; m < G; ++m) { const uint q = perm[j * G + m] * 128u + c; v[m] = xr[q] * s0[q]; }
  for (uint h = 1u; h < G; h <<= 1u)
    for (uint i = 0u; i < G; ++i) if ((i & h) == 0u) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
  const float sc = H[0];
  device float* yr = y + (size_t)t * P.in + j * G * 128u + c;
  for (uint i = 0u; i < G; ++i) yr[i * 128u] = v[i] * sc;
}

// v3 (N7): one thread per OUTPUT element (t, j, i, c): g gathers (cache hits after the first), one fma chain, one store.
// g x more threads (no per-thread serial loop); same fma chain order m = 0..g-1 -> same bits as t3_premix.
// Grid: (nb * (128 / TPB), rows); threadgroup x = ((j * g + i) * (128 / TPB) + cblock).
kernel void t3_premix3(const device float* x [[buffer(0)]], const device float* s0 [[buffer(1)]],
                       const device uint* perm [[buffer(2)]], const device float* H [[buffer(3)]],
                       device float* y [[buffer(4)]], constant PMP& P [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint per = 128u / P.tpb;
  const uint p = tg.x / per, c = (tg.x - p * per) * P.tpb + lid, t = tg.y;
  const uint j = p / G, i = p - j * G;
  const device float* xr = x + (size_t)t * P.in;
  float a = 0.0f;
  for (uint m = 0u; m < G; ++m) { const uint q = perm[j * G + m] * 128u + c; a = fma(xr[q] * s0[q], H[m * G + i], a); }
  y[(size_t)t * P.in + p * 128u + c] = a;
}
// ablation floor: the same grid and bytes, y = x (no gather, no mix)
kernel void t3_copy(const device float* x [[buffer(0)]], const device float* s0 [[buffer(1)]],
                    const device uint* perm [[buffer(2)]], const device float* H [[buffer(3)]],
                    device float* y [[buffer(4)]], constant PMP& P [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  const uint per = 128u / P.tpb;
  const uint j = tg.x / per, c = (tg.x - j * per) * P.tpb + lid, t = tg.y;
  const size_t b = (size_t)t * P.in + j * G * 128u + c;
  for (uint i = 0u; i < G; ++i) y[b + i * 128u] = x[b + i * 128u];
}
