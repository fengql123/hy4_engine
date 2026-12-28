// Attention of a prompt tile over a range of tokens from expanded keys and values: the 512 a row of a sliding-window layer sees, or
// every token up to it in a sparse layer's rows that select none yet.
// Instead of absorbing each (row, head) query into the 512-wide latent and expanding the attended latent again (1,088 multiply-adds a
// row, head and key), the tokens' keys k = W_UK[h] c (192) and values v = W_UV[h] c (256) are expanded once into rings; a (row, head, key)
// then costs 192 + 64 + 256 products, two of them a multiply-add: two rows in an operand (pack.h), the tokens' numbers of 8 bits as half.
//   ring slot of a position: (position - base) & mask, where the pass's first row starts a block of 64 slots
//   queries, rings of keys and values: window.h
//   rotary keys, one a token, shared by the heads: the pages' codes of position base + t, int8 [HY4_WINDOW_TOKENS / 8][64][8], then their scales,
//   float [HY4_WINDOW_TOKENS]
//   key columns: those of a 64-row block start at position origin (+ the block's first row over a sliding window)
#include "window.h"
#include "activation.h"
#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_extent.h"
#define WIN_TILE HY4_WINDOW_TILE   // key columns whose probabilities are normalised together
#define WIN_ROWS 32u               // a SIMD group takes
typedef Hy4WindowParams WinParams;   // hy4_abi.h
constant constexpr float kOutputUnit = 0x1p8f;   // of the weighted values in FP16
static inline int win_origin(constant WinParams &p, uint row) { return int(p.origin) + int((row & ~63u) * p.slide); }
// Whether a row of the WIN_ROWS from `row` on sees a token of [key, key + WIN_TILE).
static inline bool win_live(constant WinParams &p, uint row, int key) {
  const int at = int(p.first + row);
  return key < at + int(WIN_ROWS) && key + int(WIN_TILE) > max(at - int(p.window) + 1, 0);
}

// Adds the products of 32 inputs in sums of S, with the codes of a thread's 8 tokens: the operands of row pairs x and x + 8 lie `apart`.
template <uint S>
static inline void add_scores(thread half4 (&sum)[2][4], device const float4 *q, size_t apart, device const uint4 *codes, device const half2 *back,
                              size_t between) {
  float4 a[2][2];
  half2 b[4][4], by[32u / S][2];
  EACH(i, 2u) EACH(e, 2u) a[i][e] = q[i * apart + e];
  EACH(e, 2u) {
    const uint4 w = codes[e];
    EACH(s, 2u) {
      const half4 low = codes_of(w[2u * s]), high = codes_of(w[2u * s + 1u]);
      b[2u * e + s][0] = low.xy; b[2u * e + s][1] = low.zw; b[2u * e + s][2] = high.xy; b[2u * e + s][3] = high.zw;
    }
  }
  EACH(k, 32u / S) EACH(i, 2u) by[k][i] = back[i * between + k];
  add_inputs<S>(sum, a, b, by);
}

// The probabilities within each tile of WIN_TILE keys. Grid (columns / 64, rows / 64, heads) x 128: a SIMD group takes WIN_ROWS rows and a tile over
// all inputs.
//   prob float [rows / 2][heads][columns]: exp(score - the row's log sum over the tile), 0 for a token the row does not see, times the token's
//        value step; of two rows, as whole numbers of unit half [rows][heads][columns / WIN_TILE]
//   mass float [rows][heads][columns / WIN_TILE] = log2 of that sum
// A tile that no row of the SIMD group sees is left unwritten, as win_values skips it.
kernel void win_weights(device const float4 *q [[buffer(0)]], device const half2 *back [[buffer(1)]], device const uint4 *keys [[buffer(2)]],
                        device const float *steps [[buffer(3)]], device const uint4 *ropes [[buffer(4)]], device float4 *prob [[buffer(5)]],
                        device float *mass [[buffer(6)]], device half *unit [[buffer(7)]], constant WinParams &p [[buffer(8)]],
                        uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = 64u * g.y + sg / 2u * WIN_ROWS, h = g.z, tile = 2u * g.x + sg % 2u, column = tile * WIN_TILE;
  const int key0 = win_origin(p, r0) + int(column);
  if (r0 >= p.rows || column >= p.columns || !win_live(p, r0, key0)) return;
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y, slots = p.mask + 1u, place = uint(key0) - p.base + 4u * y, slot = place & p.mask;   // of this thread's 8 tokens
  const size_t pair = r0 / 2u + x, half_row = size_t(p.heads) * (HY4_QUERY_HEAD / 8u), between = 8u * size_t(p.heads) * HY4_WINDOW_SUMS;
  device const float4 *a = q + 2u * pair * half_row + h * (HY4_QUERY_HEAD / 8u) + y;
  device const half2 *by = back + (pair * p.heads + h) * HY4_WINDOW_SUMS;
  device const uint4 *k = keys + (size_t(h) * slots + slot) * (HY4_NOPE_DIMS / 16u) + 2u * x, *r = ropes + place * (HY4_ROPE_DIMS / 16u) + 2u * x;
  half4 plain[2][4], turned[2][4];
  EACH(i, 2u) EACH(m, 4u) plain[i][m] = turned[i][m] = 0.0h;
  for (uint c = 0u; c < HY4_NOPE_DIMS / 32u; ++c)
    add_scores<32u>(plain, a + c / 4u * half_row + 8u * (c % 4u), 16u * half_row, k + 16u * c, by + c, between);
  for (uint c = 0u; c < HY4_ROPE_DIMS / 32u; ++c)
    add_scores<8u>(turned, a + half_row + HY4_NOPE_DIMS / 4u - 32u + 8u * c, 16u * half_row, r + 16u * c, by + HY4_NOPE_DIMS / 32u + 4u * c, between);
  const float s2 = p.scale * (1.4426950408889634f / kQueryUnit);
  float4 scale[2], rope[2], value[2];
  device const float4 *of_keys = reinterpret_cast<device const float4 *>(steps + size_t(h) * slots + slot);
  device const float4 *of_values = of_keys + size_t(p.heads) * slots / 4u;
  device const float4 *of_ropes = reinterpret_cast<device const float4 *>(ropes + HY4_WINDOW_TOKENS * (HY4_ROPE_DIMS / 16u)) + place / 4u;
  EACH(e, 2u) { scale[e] = of_keys[e] * s2; value[e] = of_values[e]; rope[e] = of_ropes[e] * s2; }
  EACH(i, 2u) {
    float4 z[2][2], whole[2];   // z[row][4 tokens]
    float2 most, units;
    const uint row = r0 + 2u * (x + 8u * i);
    EACH(o, 2u) {
      const int last = int(p.first + row + o), low = max(last - int(p.window) + 1, 0);
      EACH(e, 2u) {
        const int4 token = key0 + int(4u * (y + e)) + int4(0, 1, 2, 3);
        EACH(m, 4u) {
          const uint two = 2u * e + m / 2u, one = m % 2u * 2u + o;
          z[o][e][m] = float(plain[i][two][one]) * scale[e][m] + float(turned[i][two][one]) * rope[e][m];
        }
        z[o][e] = select(float4(-1e30f), z[o][e], token >= low && token <= last);
      }
    }
    weigh(z, value, whole, most, units);
    device float4 *to = prob + ((pair + 8u * i) * p.heads + h) * (p.columns / 4u) + column / 4u + y;
    to[0] = whole[0]; to[1] = whole[1];
    if (y == 0u) EACH(o, 2u) if (row + o < p.rows) {
      const size_t there = (size_t(row + o) * p.heads + h) * (p.columns / WIN_TILE) + tile;
      mass[there] = most[o]; unit[there] = half(units[o] * kOutputUnit);
    }
  }
}

// The weighted values. Grid (1, rows / 64, heads) x 512: a threadgroup owns 64 rows of one head; a SIMD group owns
// WIN_ROWS rows and 32 value dims. First each row's share of every tile (the softmax over the tiles and the sink), then the products.
// out [rows][heads * 256] = (sum_s p_s v_s) * sigmoid(gate), which may take the gate's place: a thread writes the elements it read. Without the
// gates where p.plain says so.
kernel void win_values(device const float4 *prob [[buffer(0)]], device const float *mass [[buffer(1)]], device const half *unit [[buffer(2)]],
                       device const uint4 *values [[buffer(3)]], device const float *sink [[buffer(4)]], device const half *gate [[buffer(5)]],
                       device half *out [[buffer(6)]], constant WinParams &p [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint most_tiles = HY4_WINDOW_COLUMNS / WIN_TILE;
  threadgroup half share[64u * most_tiles];   // times the tile's unit
  const uint h = g.z, R0 = 64u * g.y, tiles = p.columns / WIN_TILE;
  const int origin = win_origin(p, R0);
  {   // 8 threads a row
    const uint row = tid / 8u, part = tid % 8u, r0 = R0 + row / WIN_ROWS * WIN_ROWS;
    const size_t first = (size_t(R0 + row) * p.heads + h) * tiles;
    const float own = sink[h] * 1.4426950408889634f;
    float most = own;
    for (uint t = part; t < tiles; t += 8u) if (win_live(p, r0, origin + int(t * WIN_TILE))) most = max(most, mass[first + t]);
    for (uint b = 1u; b < 8u; b <<= 1u) most = max(most, simd_shuffle_xor(most, ushort(b)));
    float total = part ? 0.0f : exp2(own - most);
    for (uint t = part; t < tiles; t += 8u) if (win_live(p, r0, origin + int(t * WIN_TILE))) total += exp2(mass[first + t] - most);
    for (uint b = 1u; b < 8u; b <<= 1u) total += simd_shuffle_xor(total, ushort(b));
    for (uint t = part; t < tiles; t += 8u) if (win_live(p, r0, origin + int(t * WIN_TILE)))
      share[row * most_tiles + t] = half(exp2(mass[first + t] - most) / total * float(unit[first + t]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y, rb = sg / 8u * WIN_ROWS, first = 32u * (sg % 8u) + 4u * y;   // of this thread's 8 components
  if (R0 + rb >= p.rows) return;
  Float8 acc[2][4];
  half4 sum[2][4];
  EACH(i, 2u) EACH(m, 4u) sum[i][m] = 0.0h;
  const size_t line = size_t(p.heads) * (p.columns / 4u);
  device const float4 *weights = prob + size_t((R0 + rb) / 2u + x) * line + h * (p.columns / 4u) + y;
  for (uint t = 0u; t < tiles; ++t) {
    const int key = origin + int(t * WIN_TILE);
    if (!win_live(p, R0 + rb, key)) continue;
    // tokens 8 (x / 2) + 2 s + x % 2 of the tile at step s
    const size_t slot = size_t(h) * (p.mask + 1u) + ((uint(key) - p.base) & p.mask) + 4u * (x & ~1u);
    device const uint4 *codes = values + slot * (HY4_VALUE_DIMS / 16u) + first / 8u * 4u + 2u * (x & 1u);
    const uint4 v[2] = {codes[0], codes[1]};
    half4 b[8];
    float4 a[2][2];
    half2 by[2];
    EACH(d, 8u) b[d] = codes_of(v[d / 4u][d % 4u]);
    EACH(i, 2u) {
      EACH(j, 2u) a[i][j] = weights[8u * i * line + t * (WIN_TILE / 4u) + j];
      const threadgroup half *s = share + (rb + 2u * (x + 8u * i)) * most_tiles + t;
      by[i] = half2(s[0], s[most_tiles]);
    }
    EACH(s, 4u) {
      const float2 pairs[2] = {s % 2u ? a[0][s / 2u].zw : a[0][s / 2u].xy, s % 2u ? a[1][s / 2u].zw : a[1][s / 2u].xy};
      const half2 two[4] = {half2(b[0][s], b[1][s]), half2(b[2][s], b[3][s]), half2(b[4][s], b[5][s]), half2(b[6][s], b[7][s])};
      add_codes(acc, pairs, two, s == 0u);
    }
    part_codes(sum, acc, by);
  }
  EACH(i, 2u) EACH(o, 2u) {
    const uint row = R0 + rb + 2u * (x + 8u * i) + o;
    if (row >= p.rows) continue;
    const size_t to = (size_t(row) * p.heads + h) * HY4_VALUE_DIMS + first;
    EACH(j, 2u) {
      const half4 low = sum[i][2u * j], high = sum[i][2u * j + 1u];
      float4 v = float4(half4(low[o], low[2u + o], high[o], high[2u + o])) * (1.0f / kOutputUnit);
      if (!p.plain) {
        const float4 gt = float4(*reinterpret_cast<device const half4 *>(gate + to + 4u * j));
        v *= float4(hy4Sigmoid(gt.x), hy4Sigmoid(gt.y), hy4Sigmoid(gt.z), hy4Sigmoid(gt.w));
      }
      *reinterpret_cast<device half4 *>(out + to + 4u * j) = half4(v);
    }
  }
}

// The rotary part of the queries, in place, and into the basis of the cached keys (kv_basis.h) where p.y says so: four heads a threadgroup,
// a SIMD group each. Grid (heads / 4, rows) x 128.
kernel void win_turn(device half *q [[buffer(0)]], device const uint *positions [[buffer(1)]], device const float *inverse_frequencies [[buffer(2)]],
                     constant uint2 &p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint heads = p.x, head = 4u * g.x + sg;
  if (head >= heads) return;
  device half *v = q + (size_t(g.y) * heads + head) * HY4_QUERY_HEAD + HY4_NOPE_DIMS + lane;
  const float2 y = RotaryTurn(positions[g.y], inverse_frequencies, lane).of(float2(v[0], v[32]), p.y, lane);
  v[0] = half(y.x); v[32] = half(y.y);
}
// The same, and two rows into an operand (window.h): p.z rows, of which an odd last one goes with zeros. A SIMD group takes 8 heads of two rows.
// Grid (heads / 8, rows / 2) x 32.
kernel void win_pair(device half *q [[buffer(0)]], device const uint *positions [[buffer(1)]], device const float *inverse_frequencies [[buffer(2)]],
                     device half2 *back [[buffer(3)]], constant uint4 &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint heads = p.x, row = 2u * g.y;
  const PairedQueries to{reinterpret_cast<device float *>(q), back, heads};
  const bool both = row + 1u < p.z;
  const RotaryTurn turn[2] = {{positions[row], inverse_frequencies, lane}, {positions[both ? row + 1u : row], inverse_frequencies, lane}};
  #pragma clang loop unroll(disable)
  for (uint h = 8u * g.x; h < min(8u * g.x + 8u, heads); ++h) {
    float2 v[8];
    EACH(o, 2u) {
      device const half *from = q + (size_t(row + o) * heads + h) * HY4_QUERY_HEAD + lane;
      EACH(k, 8u) v[k][o] = o == 0u || both ? float(from[32u * k]) : 0.0f;
      const float2 t = turn[o].of(float2(v[6][o], v[7][o]), p.y, lane);
      v[6][o] = t.x; v[7][o] = t.y;
    }
    to.put(g.y, h, v, lane);
  }
}

// The kv_b product of tokens, half [rows][heads][448], into the rings: row r at slot (p.z + r) & (p.y - 1), of p.x heads and p.y slots. A SIMD group
// takes a head of 8 tokens. Grid (heads, rows / 8) x 32.
template <uint FIRST, uint COUNT>
static inline void put_codes(const Rings to, device const half *x, size_t stride, uint head, uint slot, uint lane) {
  float4 v[COUNT / 32u][2];
  half4 peak[2] = {0.0h, 0.0h};
  EACH(c, COUNT / 32u) EACH(i, 2u) {
    EACH(j, 4u) v[c][i][j] = float(x[(4u * i + j) * stride + FIRST + 32u * c + lane]);
    peak[i] = max(peak[i], half4(abs(v[c][i])));
  }
  EACH(i, 2u) peak[i] = simd_max(peak[i]);
  if (lane == 0u) to.put_steps(FIRST != 0u, head, slot, peak);
  EACH(c, COUNT / 32u) to.put(head, FIRST + 32u * c + lane, slot, v[c], peak);
}
kernel void win_codes(device const half *x [[buffer(0)]], device char *keys [[buffer(1)]], device char *values [[buffer(2)]],
                      device float *steps [[buffer(3)]], constant uint4 &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const Rings to{keys, values, steps, p.x, p.y};
  const size_t stride = size_t(p.x) * HY4_KV_B_ROWS;
  const uint slot = (p.z + 8u * g.y) & (p.y - 1u);
  device const half *from = x + 8u * g.y * stride + g.x * HY4_KV_B_ROWS;
  put_codes<0u, HY4_NOPE_DIMS>(to, from, stride, g.x, slot, lane);
  put_codes<HY4_NOPE_DIMS, HY4_VALUE_DIMS>(to, from, stride, g.x, slot, lane);
}

// The cached latents of tokens first .. first + grid.y - 1 of a sequence, as its pages hold them (INT8 codes times
// their scale), for the kv_b product: x float [tokens][512]; and their rotary keys. Tokens outside [begin, limit) are 0 without a read: those before
// the prompt, and the one 512 before a tile's first row, which no row attends and whose page may be packed. Grid (1, tokens) x 144.
kernel void win_gather_q8(device const SplashKvPage *table [[buffer(0)]], device float4 *x [[buffer(1)]],
                          device char *ropes [[buffer(2)]], constant Hy4WindowGather &p [[buffer(3)]],
                          uint2 id [[thread_position_in_grid]]) {
  const SplashKvAddressing<1, HY4_KV_SLOT, int8_t> kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
  const uint t = p.first + id.y, c = 4u * id.x;
  char4 code = 0;
  float scale = 0.0f;
  if (t - p.begin < p.limit - p.begin) {
    const auto page = kv.page(table[t / SplashKvPageTokens]);
    const uint token = t % SplashKvPageTokens, at = token * HY4_KV_SLOT + c % HY4_KV_SLOT;
    code = *reinterpret_cast<device const char4 *>((c < HY4_KV_SLOT ? page.keys : page.values) + at);
    scale = (c < HY4_LATENT ? page.key_scales : page.value_scales)[token];
  }
  if (c < HY4_LATENT) {
    x[size_t(id.y) * (HY4_LATENT / 4u) + id.x] = float4(code) * scale;
    return;
  }
  const uint d = c - HY4_LATENT, place = t - p.base;
  EACH(i, 4u) ropes[(place & ~7u) * HY4_ROPE_DIMS + 8u * (d + i) + place % 8u] = code[i];
  if (d == 0u) reinterpret_cast<device float *>(ropes + HY4_WINDOW_TOKENS * HY4_ROPE_DIMS)[place] = scale;
}
