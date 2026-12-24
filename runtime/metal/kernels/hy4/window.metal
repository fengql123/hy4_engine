// Window attention of a prompt tile from expanded keys and values.
// The sliding-window layers attend 512 keys a row. Instead of absorbing each (row, head) query into the 512-wide latent and expanding
// the attended latent again (1,088 multiply-adds a row, head and key), the tokens' keys k = W_UK[h] c (192) and values v = W_UV[h] c
// (256) are expanded once into a ring of 1,024 tokens; a (row, head, key) then costs 192 + 64 + 256 multiply-adds.
//   ring slot of a position: (position - base) & 1023, base = chunk start - 512, so 64-row blocks never wrap inside a 64-key block
//   K ring half [heads][1024][192], V ring half [heads][1024][256], rotary keys float [1024][64] (one a token, shared by the heads)
// simdgroup_multiply_accumulate(D, A, B, C) with thread (fm, fn) holding M[fn], M[fn + 1] of column fm: D = C + B A.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "hy4_abi.h"
#include "activation.h"
#include "metal/abi/KvExtent.h"
#include "kv_slot.h"
#define WIN_RING 1024u
#define WIN_NOPE 192u
#define WIN_ROPE 64u
#define WIN_VALUE 256u
#define WIN_QHEAD 256u
#define WIN_KEYS 576u   // key columns of a 64-row block: positions block - 512 .. block + 63
typedef Hy4WindowParams WinParams;   // hy4_abi.h
static inline uint2 win_coord(uint lane) {   // (fn, fm)
  return uint2(((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u, ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u));
}

// Scores. Grid (9 key blocks, rows / 64, heads) x 128: simdgroup sg owns rows 32 (sg / 2) .. + 31 and keys 32 (sg % 2) .. + 31 of
// the block, over the whole inner length (192 from K, 64 rotary). logits [rows of the pass][heads][576] = score * scale * log2(e).
// A pass is the rows row0 .. of the tile that the logit scratch holds; q, gate and out are indexed by the tile's rows.
kernel void win_scores(device const float *q [[buffer(0)]], device const half *kring [[buffer(1)]],
                       device const float *kr [[buffer(2)]], device float *logits [[buffer(3)]],
                       constant WinParams &p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int key0 = int(p.first + p.row0 + g.y * 64u) - 512 + int(g.x * 64u);
  if (key0 + 63 < 0) return;                      // before the prompt: never read by win_values
  const uint2 c = win_coord(lane);
  const uint fn = c.x, fm = c.y, h = g.z;
  const uint l0 = g.y * 64u + (sg / 2u) * 32u, r0 = p.row0 + l0, kb = (sg % 2u) * 32u;   // row of the pass, of the tile
  const uint slot = (uint(key0) + kb - p.base) & (WIN_RING - 1u);
  // D[key fn+e][row fm] = B[key fn+e][d fm] A[d fn+e][row fm]
  const device float *qa = q + size_t(r0 + fm) * p.q_stride + h * WIN_QHEAD + fn;         // + 8 j rows, + d
  const device half *kp = kring + (size_t(h) * WIN_RING + slot + fn) * WIN_NOPE + fm;      // + 8 i keys, + d
  const device float *rp = kr + size_t(slot + fn) * WIN_ROPE + fm;
  simdgroup_float8x8 acc[4][4];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint d = 0; d < WIN_NOPE; d += 8u) {
    simdgroup_float8x8 a[4], b[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float2 v = *reinterpret_cast<device const float2 *>(qa + size_t(8u * j) * p.q_stride + d);
      a[j].thread_elements()[0] = v.x; a[j].thread_elements()[1] = v.y;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      b[i].thread_elements()[0] = float(kp[(8u * i) * WIN_NOPE + d]);
      b[i].thread_elements()[1] = float(kp[(8u * i + 1u) * WIN_NOPE + d]);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[j], b[i], acc[i][j]);
  }
  #pragma clang loop unroll(full)
  for (uint d = 0; d < WIN_ROPE; d += 8u) {
    simdgroup_float8x8 a[4], b[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float2 v = *reinterpret_cast<device const float2 *>(qa + size_t(8u * j) * p.q_stride + WIN_NOPE + d);
      a[j].thread_elements()[0] = v.x; a[j].thread_elements()[1] = v.y;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      b[i].thread_elements()[0] = rp[(8u * i) * WIN_ROPE + d];
      b[i].thread_elements()[1] = rp[(8u * i + 1u) * WIN_ROPE + d];
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[j], b[i], acc[i][j]);
  }
  const float s2 = p.scale * 1.4426950408889634f;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    device float *o = logits + (size_t(l0 + 8u * j + fm) * p.heads + h) * WIN_KEYS + g.x * 64u + kb + fn;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      *reinterpret_cast<device float2 *>(o + 8u * i) = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]) * s2;
  }
}

// Softmax and values. Grid (1, rows / 64, heads) x 512: a threadgroup owns 64 rows of one head; simdgroup sg owns rows
// 32 (sg / 8) .. + 31 and value dims 32 (sg % 8) .. + 31. First each row's maximum over its valid keys and the sink, then 16 keys
// a step: the probabilities of the 64 rows (threadgroup memory) times the 16 values; then 1 / sum and the gate.
// out [rows][heads * 256] = (sum_s p_s v_s) * sigmoid(gate).
kernel void win_values(device const float *logits [[buffer(0)]], device const half *vring [[buffer(1)]],
                       device const float *sink [[buffer(2)]], device const float *gate [[buffer(3)]],
                       device float *out [[buffer(4)]], constant WinParams &p [[buffer(5)]],
                       uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float pf[64 * 16];
  threadgroup float mx[64], inv[64];
  const uint h = g.z, L0 = g.y * 64u, R0 = p.row0 + L0;   // first row of the block in the pass, in the tile
  const uint2 c = win_coord(lane);
  const uint fn = c.x, fm = c.y;
  const int key0 = int(p.first + R0) - 512;                 // position of key column 0
  const uint srow = tid / 8u, spart = tid % 8u;              // softmax role: a row and one eighth of its keys
  const int rpos = int(p.first + R0 + srow);
  const int lo = max(max(rpos - int(p.window) + 1, 0), key0), hi = rpos;   // valid key positions of the row
  const device float *lg = logits + (size_t(L0 + srow) * p.heads + h) * WIN_KEYS;
  const float sk = sink[h] * 1.4426950408889634f;
  float m = sk;
  for (uint k = spart; k < WIN_KEYS; k += 8u) {
    const int kpos = key0 + int(k);
    if (kpos >= lo && kpos <= hi) m = max(m, lg[k]);
  }
  m = max(m, simd_shuffle_xor(m, ushort(1)));
  m = max(m, simd_shuffle_xor(m, ushort(2)));
  m = max(m, simd_shuffle_xor(m, ushort(4)));
  if (spart == 0u) mx[srow] = m;
  float psum = spart == 0u ? exp2(sk - m) : 0.0f;
  // product role: D[v fn+e][row fm] = B[v fn+e][key fm] A[key fn+e][row fm]
  const uint rb = (sg / 8u) * 32u, vb = (sg % 8u) * 32u;
  simdgroup_float8x8 acc[4][4];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  // steps that hold a key some row of the block sees
  const int first_key = max(max(int(p.first + R0) - int(p.window) + 1, 0), key0);
  const uint step0 = uint(first_key - key0) / 16u;
  for (uint st = step0; st < WIN_KEYS / 16u; ++st) {
    #pragma clang loop unroll(full)
    for (uint u = 0; u < 2; ++u) {
      const uint k = st * 16u + spart * 2u + u;
      const int kpos = key0 + int(k);
      const float pr = (kpos >= lo && kpos <= hi) ? exp2(lg[k] - m) : 0.0f;
      pf[srow * 16u + spart * 2u + u] = pr;
      psum += pr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slot = (uint(key0) + st * 16u - p.base) & (WIN_RING - 1u);
    const device half *vp = vring + (size_t(h) * WIN_RING + slot + fm) * WIN_VALUE + vb + fn;
    #pragma clang loop unroll(full)
    for (uint kc = 0; kc < 2; ++kc) {
      simdgroup_float8x8 a[4], b[4];
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float2 v = *reinterpret_cast<threadgroup const float2 *>(pf + (rb + 8u * j + fm) * 16u + 8u * kc + fn);
        a[j].thread_elements()[0] = v.x; a[j].thread_elements()[1] = v.y;
      }
      #pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i) {
        const half2 v = *reinterpret_cast<device const half2 *>(vp + size_t(8u * kc) * WIN_VALUE + 8u * i);
        b[i].thread_elements()[0] = float(v.x); b[i].thread_elements()[1] = float(v.y);
      }
      #pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[j], b[i], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  psum += simd_shuffle_xor(psum, ushort(1));
  psum += simd_shuffle_xor(psum, ushort(2));
  psum += simd_shuffle_xor(psum, ushort(4));
  if (spart == 0u) inv[srow] = 1.0f / psum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    const uint row = rb + 8u * j + fm;
    const float s = inv[row];
    const size_t at = (size_t(R0 + row) * p.heads + h) * WIN_VALUE + vb + fn;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      const float2 gt = *reinterpret_cast<device const float2 *>(gate + at + 8u * i);
      *reinterpret_cast<device float2 *>(out + at + 8u * i) =
          float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]) * s * float2(hy4Sigmoid(gt.x), hy4Sigmoid(gt.y));
    }
  }
}

// The cached latents of tokens first .. first + grid.y - 1 of a sequence, as its pages hold them (INT8 codes times
// their scale), for the kv_b product: x float [tokens][512]; their rotary keys into the ring. Tokens outside [begin, limit) are 0 without a
// read: those before the prompt, and the one 512 before a tile's first row, which no row attends and whose page may be packed.
[[host_name("win_gather_q8")]]
kernel void win_gather_t(device const SplashKvPage *table [[buffer(0)]], device float2 *x [[buffer(1)]],
                         device float2 *kr [[buffer(2)]], constant Hy4WindowGather &p [[buffer(3)]],
                         uint2 id [[thread_position_in_grid]]) {
  const Hy4Slot pages(SplashKvLayer{p.extent_pages, p.layer_offset});
  const uint t = p.first + id.y;
  const float2 v = t - p.begin < p.limit - p.begin ? pages.pair(table, t, id.x * 2u) : float2(0.0f);
  if (id.x < HY4_LATENT / 2u) x[size_t(id.y) * (HY4_LATENT / 2u) + id.x] = v;
  else kr[size_t((t - p.base) & (WIN_RING - 1u)) * (WIN_ROPE / 2u) + id.x - HY4_LATENT / 2u] = v;
}
