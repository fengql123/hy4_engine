// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// hy4cd reference kernels: value-correct, simple, NOT tuned. Compiled at load from this text
// (`metal.Device.loadSource`, MTLMathModeSafe) and launched through the engine's custom-kernel path (`kernel.Def`
// named `hy4cd_*`, src/tensor/kernel.zig). Binding (the engine's, as MLX's `metal_kernel`): the inputs in order from
// buffer 0, an input's `<name>_shape` (int32 dims, setBytes) right after it where the host Def names it, then the
// outputs. Grids are in threads.
//
// Formats: FORMAT.md of the published weights (T1 SPEC1 trunk, int8 router). The trunk linear y = x W^T is computed on the
// activation side, which is exact algebra for W^T = H_ob_cols(suh * H128_rows(Y)) * svh:
//   xp = H128(x * suh) per 128-block (orthonormal),  u = xp . Y (Y decoded from the tiles),  y = svh * H_ob(u).
// The routed experts are in hy4cd_experts.metal; this file holds none.
#include <metal_stdlib>
using namespace metal;

// ── Hadamard pre/post (one threadgroup of B threads per B-block of one row) ──────────────────────────────────────────
template <uint B>
static inline float fwht(threadgroup float* buf, uint l, float v) {
  buf[l] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 1; h < B; h <<= 1) {
    const float a = buf[l];
    const float b = buf[l ^ h];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf[l] = (l & h) ? (b - a) : (a + b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return buf[l] * (B == 128 ? 0.08838834764831845f : 0.125f);
}

// xp[t, i] = H128(x[t, :] * suh)[i]. Grid (in, T), group (128, 1).
template <typename XT>
static inline void had_pre(device const XT* x, device const half* suh, device float* xp, uint3 gid, uint3 tpg, uint l,
                           threadgroup float* buf) {
  const uint in = tpg.x;
  const ulong at = (ulong)gid.y * in + gid.x;
  const float v = float(x[at]) * float(suh[gid.x]);
  xp[at] = fwht<128>(buf, l, v);
}

[[kernel]] void hy4cd_had_pre_f32(device const float* x [[buffer(0)]], device const half* suh [[buffer(1)]],
                                  device float* xp [[buffer(2)]], uint3 gid [[thread_position_in_grid]],
                                  uint3 tpg [[threads_per_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup float buf[128];
  had_pre<float>(x, suh, xp, gid, tpg, l, buf);
}

[[kernel]] void hy4cd_had_pre_bf16(device const bfloat* x [[buffer(0)]], device const half* suh [[buffer(1)]],
                                   device float* xp [[buffer(2)]], uint3 gid [[thread_position_in_grid]],
                                   uint3 tpg [[threads_per_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup float buf[128];
  had_pre<bfloat>(x, suh, xp, gid, tpg, l, buf);
}

// y[t, o] = svh[o] * H_B(u[t, :])[o]. Grid (out, T), group (B, 1).
template <uint B>
static inline void had_post(device const float* u, device const half* svh, device float* y, uint3 gid, uint3 tpg, uint l,
                            threadgroup float* buf) {
  const ulong at = (ulong)gid.y * tpg.x + gid.x;
  y[at] = fwht<B>(buf, l, u[at]) * float(svh[gid.x]);
}

[[kernel]] void hy4cd_had_post_128(device const float* u [[buffer(0)]], device const half* svh [[buffer(1)]],
                                   device float* y [[buffer(2)]], uint3 gid [[thread_position_in_grid]],
                                   uint3 tpg [[threads_per_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup float buf[128];
  had_post<128>(u, svh, y, gid, tpg, l, buf);
}

[[kernel]] void hy4cd_had_post_64(device const float* u [[buffer(0)]], device const half* svh [[buffer(1)]],
                                  device float* y [[buffer(2)]], uint3 gid [[thread_position_in_grid]],
                                  uint3 tpg [[threads_per_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup float buf[64];
  had_post<64>(u, svh, y, gid, tpg, l, buf);
}

// ── SPEC1 tile decode (d = 1, window 15) ────────────────────────────────────────────────────────────────────────────
// Trellis position of tile element (r = input offset, c = output offset): the inverse of Sushi's tensorCorePerm.
static inline uint trellis_pos(uint r, uint c) {
  const uint th = (c & 7u) * 4u + ((r & 7u) >> 1);
  const uint k = (c >> 3) * 4u + (r >> 3) * 2u + (r & 1u);
  return th * 8u + k;
}

// The 16 stream bits ending at bit `end` (exclusive), tail-biting over `nw` words; the oldest bit is the MSB.
static inline uint window16(device const uint* w, uint nw, uint end) {
  const uint total = nw * 32u;
  const uint p = (end + total - 16u) % total;
  const uint wi = p >> 5;
  const ulong hi = (ulong)w[wi];
  const ulong lo = (ulong)w[(wi + 1u == nw) ? 0u : wi + 1u];
  const ulong both = (hi << 32) | lo;
  return (uint)((both >> (48u - (p & 31u))) & 0xFFFFul);
}

// f16(f16(half(lo v) + half(hi v)) x 4096), v = ((c & 0x7FFF) * mult) & mask.
static inline float spec1_value(uint win, uint mult, uint mask) {
  const uint v = ((win & 0x7FFFu) * mult) & mask;
  const float a = float(as_type<half>(ushort(v & 0xFFFFu)));
  const float b = float(as_type<half>(ushort(v >> 16)));
  const half s = half(a + b);
  return float(half(float(s) * 4096.0f));
}

// u[t, o] = sum_i xp[t, i] * Y[i, o]. Grid (out, ceil(T / RB)), group (64, 1). `xp_shape` = (T, in).
// Tiles: tile (kt, ot) at kt * (out / 16) + ot, N/2 words each.
template <uint N, uint RB>
static inline void t1_inner(device const float* xp, constant int* xp_shape, device const uint* tiles, device float* u,
                            uint3 gid, uint3 tpg, uint mult, uint mask) {
  const uint out = tpg.x;
  const uint o = gid.x;
  const uint t_rows = (uint)xp_shape[0];
  const uint in = (uint)xp_shape[1];
  const uint t0 = gid.y * RB;
  if (t0 >= t_rows) return;
  const uint nt = min(RB, t_rows - t0);
  const uint ot = o >> 4, c = o & 15u;
  const uint nw = N / 2u;
  float acc[RB];
  for (uint r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint kt = 0; kt < in / 16u; ++kt) {
    device const uint* tw = tiles + ((ulong)kt * (out / 16u) + ot) * nw;
    for (uint r = 0; r < 16u; ++r) {
      const uint j = trellis_pos(r, c);
      const uint end = ((j + 1u) * N) >> 4;
      const float val = spec1_value(window16(tw, nw, end), mult, mask);
      const uint i = kt * 16u + r;
      for (uint q = 0; q < RB; ++q) {
        if (q >= nt) break;
        acc[q] += xp[(ulong)(t0 + q) * in + i] * val;
      }
    }
  }
  for (uint q = 0; q < nt; ++q) u[(ulong)(t0 + q) * out + o] = acc[q];
}

// One function a rate (the T1 SPEC1 rows: n -> (mult, mask), FORMAT.md / trunk JSON `spec1_mult`, `spec1_mask`).
// The host checks each tensor's stamped (mult, mask) against these before it binds a tensor to a function.
#define HY4CD_T1(N, MULT, MASK)                                                                                         \
  [[kernel]] void hy4cd_t1_inner_n##N(device const float* xp [[buffer(0)]], constant int* xp_shape [[buffer(1)]],      \
                                      device const uint* tiles [[buffer(2)]], device float* u [[buffer(3)]],          \
                                      uint3 gid [[thread_position_in_grid]], uint3 tpg [[threads_per_grid]]) {        \
    t1_inner<N, 8>(xp, xp_shape, tiles, u, gid, tpg, MULT, MASK);                                                     \
  }
HY4CD_T1(64, 0x3fed4cefu, 0x8ff08ff0u)
HY4CD_T1(80, 0x8000387bu, 0x8fe08ff7u)
HY4CD_T1(96, 0xd0003751u, 0x8ff98fffu)
// X5: the T3 table (mask 0x8f808f80, exp/E21 T3-c) at the four T3 rates (reference path only)
#define HY4CD_T3(N, MULT)                                                                                              \
  [[kernel]] void hy4cd_t3_inner_n##N(device const float* xp [[buffer(0)]], constant int* xp_shape [[buffer(1)]],      \
                                      device const uint* tiles [[buffer(2)]], device float* u [[buffer(3)]],          \
                                      uint3 gid [[thread_position_in_grid]], uint3 tpg [[threads_per_grid]]) {        \
    t1_inner<N, 8>(xp, xp_shape, tiles, u, gid, tpg, MULT, 0x8f808f80u);                                              \
  }
HY4CD_T3(48, 0x84181fb5u)
HY4CD_T3(64, 0x3fed4cefu)
HY4CD_T3(80, 0x8000387bu)
HY4CD_T3(96, 0xd0003751u)

// ── int8 router: y[t, o] = sum_g s[o, g] sum_{i in g} q[o, i] x[t, i], g = 128 inputs ─────────────────────────────────
// Grid (32 * out, T), group (32, 1): one simdgroup per (o, t). `x_shape` = (T, in).
template <typename XT>
static inline void router_i8(device const XT* x, constant int* x_shape, device const char* q, device const float* s,
                             device float* y, uint3 gid, uint3 tpg, uint lane) {
  const uint out = tpg.x / 32u;
  const uint o = gid.x / 32u;
  const uint t = gid.y;
  const uint in = (uint)x_shape[1];
  device const XT* xr = x + (ulong)t * in;
  device const char* qr = q + (ulong)o * in;
  device const float* sr = s + (ulong)o * (in / 128u);
  float acc = 0.0f;
  for (uint g = 0; g < in / 128u; ++g) {
    float part = 0.0f;
    for (uint i = g * 128u + lane; i < (g + 1u) * 128u; i += 32u) part += float(qr[i]) * float(xr[i]);
    acc += sr[g] * part;
  }
  acc = simd_sum(acc);
  if (lane == 0u) y[(ulong)t * out + o] = acc;
}

[[kernel]] void hy4cd_router_i8_f32(device const float* x [[buffer(0)]], constant int* x_shape [[buffer(1)]],
                                    device const char* q [[buffer(2)]], device const float* s [[buffer(3)]],
                                    device float* y [[buffer(4)]], uint3 gid [[thread_position_in_grid]],
                                    uint3 tpg [[threads_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
  router_i8<float>(x, x_shape, q, s, y, gid, tpg, lane);
}

[[kernel]] void hy4cd_router_i8_bf16(device const bfloat* x [[buffer(0)]], constant int* x_shape [[buffer(1)]],
                                     device const char* q [[buffer(2)]], device const float* s [[buffer(3)]],
                                     device float* y [[buffer(4)]], uint3 gid [[thread_position_in_grid]],
                                     uint3 tpg [[threads_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
  router_i8<bfloat>(x, x_shape, q, s, y, gid, tpg, lane);
}
