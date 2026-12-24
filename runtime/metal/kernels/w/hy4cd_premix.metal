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
