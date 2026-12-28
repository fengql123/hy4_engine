// Attention of a prompt's rows in the latent form, where each row attends tokens of its own: the groups a sparse layer's indexer
// selected for it, or the tokens up to it. A row's 32 heads take its tokens 32 at a time, two heads in an operand (pack.h) for both products,
// the scores q [heads][576] . c [tokens][576] and the sums p [heads][tokens] . c [tokens][512]. The cached latents c are int8 codes with a scale
// for each token's latent and one for its rotary key. The products with kv_b around them go by 7 matrix products instead of 8 (seven.h).
//   q    [rows][heads / 2][576] float, a pair of heads' whole numbers; back [rows][heads / 32][HY4_PICK_SUMS][8 pairs][2][2 heads] half
//   prob [rows][heads / 32][64 tiles][32 threads][4] float4: what a thread of pick_weights computes is what the same thread of pick_values
//        needs: for 2 pairs of heads 8 tokens' weights, times their scales, as whole numbers of unit [rows][heads / 32][64 tiles][32 heads] half
//   mass [rows][heads / 32][64 tiles][32 heads] float
#include "pack.h"
#include "activation.h"
#include "hy4_abi.h"
#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_extent.h"

constant constexpr uint kPickTiles = HY4_PICK_TILES, kPickTile = 32u;

// The tokens of a row, by their place in its list.
struct PickedTokens {
  device const SplashKvPage *table;
  device const uint *groups;
  SplashKvAddressing<1, HY4_KV_SLOT, int8_t> kv;
  uint position, low;
  bool chosen;
  PickedTokens(device const SplashKvPage *t, device const uint *selected, constant Hy4PickParams &p, uint row)
      : table(t), groups(selected + size_t(row) * HY4_INDEX_LIST), kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0),
        position(p.first + row), chosen(p.top && (p.first + row) / HY4_INDEX_GROUP > p.top) {
    low = p.window && position >= p.window ? position + 1u - p.window : 0u;
  }
  inline uint tiles() const { return chosen ? HY4_INDEX_LIST * HY4_INDEX_GROUP / kPickTile : (position - (low & ~3u)) / kPickTile + 1u; }
  // The group of 4 tokens at place i of the list: its first token.
  inline uint group(uint i) const { return chosen ? groups[i] * HY4_INDEX_GROUP : (low & ~3u) + i * HY4_INDEX_GROUP; }
  inline bool sees(uint token) const { return token >= low && token <= position; }
  // Where a token lies; one past the row stands for the row's own, whose page is there to read.
  inline SplashKvPageTensors<int8_t> page(uint token) const { return kv.page(table[token / SplashKvPageTokens]); }
};

// FP16 holds a score's sums, up to some 90,000, in 32nds, and the weighted latents, below 23, in 1,024ths.
constant constexpr float kScoreUnit = 0x1p-5f, kValueUnit = 0x1p10f;

// Adds the products of 32 inputs in sums of S. heads: input 4 y of pair x; sum[i][m]: both heads of pair x + 8 i for token m of the first of the
// thread's two groups, then of the second, whose codes from input 4 x on lie at codes[e][to].
template <uint S>
static inline void add_scores(thread half4 (&sum)[2][4], device const float4 *heads, thread device const uint *(&codes)[2], uint to,
                              device const half4 *back) {
  float4 a[2][2];
  half2 b[4][4], by[32u / S][2];
  EACH(i, 2u) EACH(e, 2u) a[i][e] = heads[i * (2u * HY4_Q_LATENT) + e];
  EACH(e, 2u) EACH(m, 4u) { const half4 c = codes_of(codes[e][to + m * (HY4_KV_SLOT / 4u)]); EACH(s, 4u) b[s][m][e] = c[s]; }
  EACH(k, 32u / S) { const half4 v = back[8u * k]; by[k][0] = v.xy; by[k][1] = v.zw; }
  add_inputs<S>(sum, a, b, by);
}

// The weights of 32 tokens for a row's 32 heads. The rotary inputs, where most of the scores' error comes from, go in shorter sums. Grid
// (16 of 4 tiles, rows, heads / 32) x 128.
kernel void pick_weights(device const float4 *q [[buffer(0)]], device const half4 *back [[buffer(1)]], device const SplashKvPage *table [[buffer(2)]],
                         device const uint *selected [[buffer(3)]], device float4 *prob [[buffer(4)]], device float *mass [[buffer(5)]],
                         device half *unit [[buffer(6)]], constant Hy4PickParams &p [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = g.y, tile = 4u * g.x + sg;
  if (row >= p.rows) return;
  const PickedTokens list(table, selected, p, row);
  if (tile >= list.tiles()) return;
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y;
  // this thread's 2 groups of tokens: their codes, their latents' scales and those of their rotary keys
  device const uint *codes[2];
  uint values = 0;
  float4 scale[2], rope[2];
  bool4 sees[2];
  EACH(e, 2u) {
    const uint token = list.group(8u * tile + y + e), there = min(token, list.position & ~3u);
    const auto page = list.page(there);
    const uint in = there % SplashKvPageTokens;
    codes[e] = reinterpret_cast<device const uint *>(page.keys + in * HY4_KV_SLOT);
    values = uint((ulong(page.values) - ulong(page.keys)) / 4u);
    scale[e] = float4(*reinterpret_cast<device const packed_float4 *>(page.key_scales + in));
    rope[e] = float4(*reinterpret_cast<device const packed_float4 *>(page.value_scales + in));
    sees[e] = bool4(list.sees(token), list.sees(token + 1u), list.sees(token + 2u), list.sees(token + 3u));
  }
  const size_t part = size_t(row) * (p.heads / 32u) + g.z, to = (part * kPickTiles + tile) * 32u;
  device const float4 *heads = q + (part * 16u + x) * (HY4_Q_LATENT / 4u) + y;
  device const half4 *by = back + part * (HY4_PICK_SUMS * 8u) + x;
  half4 latent[2][4], turned[2][4];
  EACH(i, 2u) EACH(m, 4u) latent[i][m] = turned[i][m] = 0.0h;
  for (uint c = 0u; c < HY4_LATENT / 32u; ++c)
    add_scores<32u>(latent, heads + 8u * c, codes, (c < 9u ? 8u * c : values + 8u * (c - 9u)) + x, by + 8u * c);
  for (uint c = 0u; c < HY4_ROPE_DIMS / 32u; ++c)
    add_scores<16u>(turned, heads + HY4_LATENT / 4u + 8u * c, codes, values + (HY4_LATENT - HY4_KV_SLOT) / 4u + 8u * c + x,
                    by + HY4_LATENT / 4u + 16u * c);
  const float s2 = p.scale * (1.4426950408889634f / kScoreUnit);
  EACH(i, 2u) {
    float4 z[2][2], whole[2];   // z[head][group]
    float2 most, units;
    EACH(o, 2u) EACH(e, 2u) {
      EACH(m, 4u) z[o][e][m] = float(latent[i][m][2u * e + o]) * scale[e][m] + float(turned[i][m][2u * e + o]) * rope[e][m];
      z[o][e] = select(float4(-1e30f), z[o][e] * s2, sees[e]);
    }
    weigh(z, scale, whole, most, units);
    if (y == 0u) {
      *(device float2 *)(mass + to + 2u * (x + 8u * i)) = most;
      *(device half2 *)(unit + to + 2u * (x + 8u * i)) = half2(units * kValueUnit);
    }
    device float4 *out = prob + (to + lane) * 4u + 2u * i;
    out[0] = float4(whole[0].x, whole[1].x, whole[0].y, whole[1].y); out[1] = float4(whole[0].z, whole[1].z, whole[0].w, whole[1].w);
  }
}

// The weighted latents. Grid (1, rows, heads / 32) x 512: a SIMD group takes 32 of the 512 outputs over all tokens of the row.
kernel void pick_values(device const float4 *prob [[buffer(0)]], device const float *mass [[buffer(1)]], device const half *unit [[buffer(2)]],
                        device const SplashKvPage *table [[buffer(3)]], device const uint *selected [[buffer(4)]],
                        device const float *sink [[buffer(5)]], device half *out [[buffer(6)]], constant Hy4PickParams &p [[buffer(7)]],
                        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ulong where[HY4_INDEX_LIST];
  threadgroup half share[kPickTiles * 32u];   // [tile][head / 2 % 8][head / 16][head % 2], times the tile's unit
  const uint row = g.y;
  if (row >= p.rows) return;
  const PickedTokens list(table, selected, p, row);
  const uint tiles = list.tiles();
  const size_t first = (size_t(row) * (p.heads / 32u) + g.z) * kPickTiles;
  if (tid < 8u * tiles) {
    const uint token = min(list.group(tid), list.position & ~3u);
    where[tid] = ulong(list.page(token).keys) + token % SplashKvPageTokens * HY4_KV_SLOT;
  }
  {   // each head's softmax over the tiles and the sink: 16 threads a head
    const uint head = 2u * sg + lane / 16u, part = lane % 16u;
    device const float *m = mass + first * 32u + head;
    device const half *u = unit + first * 32u + head;
    const float own = sink[32u * g.z + head] * 1.4426950408889634f;
    float most = own;
    for (uint t = part; t < tiles; t += 16u) most = max(most, m[32u * t]);
    for (uint b = 1u; b < 16u; b <<= 1u) most = max(most, simd_shuffle_xor(most, ushort(b)));
    float total = part ? 0.0f : exp2(own - most);
    for (uint t = part; t < tiles; t += 16u) total += exp2(m[32u * t] - most);
    for (uint b = 1u; b < 16u; b <<= 1u) total += simd_shuffle_xor(total, ushort(b));
    for (uint t = part; t < tiles; t += 16u)
      share[32u * t + 4u * (head / 2u % 8u) + head / 16u * 2u + head % 2u] = half(exp2(m[32u * t] - most) / total * float(u[32u * t]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y;
  const auto page = list.page(list.position);
  const uint to = (sg < 9u ? 4u * sg : uint((ulong(page.values) - ulong(page.keys)) / 8u) + 4u * (sg - 9u)) + y / 2u;
  Float8 acc[2][4];
  half4 sum[2][4];
  EACH(i, 2u) EACH(m, 4u) sum[i][m] = 0.0h;
  device const float4 *weights = prob + (first * 32u + lane) * 4u;
  for (uint t = 0u; t < tiles; ++t) {
    device const uint2 *codes = reinterpret_cast<device const uint2 *>(where[8u * t + x]) + to;
    float4 a[2][2];
    EACH(i, 2u) EACH(j, 2u) a[i][j] = weights[128u * t + 2u * i + j];
    EACH(s, 4u) {   // token s of group x
      const uint2 v = codes[s * (HY4_KV_SLOT / 8u)];
      const half4 low = codes_of(v.x), high = codes_of(v.y);
      const float2 pairs[2] = {s % 2u ? a[0][s / 2u].zw : a[0][s / 2u].xy, s % 2u ? a[1][s / 2u].zw : a[1][s / 2u].xy};
      const half2 four[4] = {low.xy, low.zw, high.xy, high.zw};
      add_codes(acc, pairs, four, s == 0u);
    }
    const half4 by = *reinterpret_cast<threadgroup const half4 *>(share + 32u * t + 4u * x);
    const half2 two[2] = {by.xy, by.zw};
    part_codes(sum, acc, two);
  }
  EACH(i, 2u) EACH(o, 2u) {
    const size_t head = size_t(row) * p.heads + 32u * g.z + 2u * (x + 8u * i) + o;
    device half4 *to = reinterpret_cast<device half4 *>(out + head * HY4_LATENT + 32u * sg + 4u * y);
    EACH(j, 2u) {
      const half4 a = sum[i][2u * j], b = sum[i][2u * j + 1u];
      to[j] = half4(a[o], a[2u + o], b[o], b[2u + o]) * half(1.0f / kValueUnit);
    }
  }
}

// The two products with a head's part of kv_b around it, from its panel half [heads * 448][512] (192 rows for the keys, then 256 for the
// values; turned into the basis of the cached latents where those are): the queries into the latent, with their rotary part behind, as
// pick_weights reads them, and the weighted latents out of it, times sigmoid(gate), in the gates' place, or without the gates where size.z says so.
// A SIMD group takes 32 rows and 32 outputs of one head; a row past the last stands for the last one, as what a product mixes with a row has to be
// of its size.
// Grids (8, rows / 32, heads / 2) and (2, rows / 32, heads) x 128.
// kPlain, for the processor's rows: the queries as latents alone, half [rows][heads][512], and nothing into back.
template <bool kPlain>
kernel void pick_absorb(device const half *q [[buffer(0)]], device const half *panel [[buffer(1)]], device float *out [[buffer(2)]],
                        device half2 *back [[buffer(3)]], constant uint2 &size [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 held[2][2][32][8];   // [head][32 of the 64 outputs][row]
  const uint rows = size.x, heads = size.y, h = 2u * g.z + sg / 2u, column = 64u * g.x + 32u * (sg % 2u);
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y, r0 = 32u * g.y;
  device const uint4 *in = reinterpret_cast<device const uint4 *>(q + (size_t(r0) * heads + h) * HY4_QUERY_HEAD + 4u * y);
  uint line[4];
  EACH(i, 4u) line[i] = min(x + 8u * i, rows - 1u - r0) * heads * (HY4_QUERY_HEAD / 8u);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(panel + (size_t(h) * HY4_KV_B_ROWS + 4u * x) * HY4_LATENT + column + 4u * y);
  Sums sum;
  clear(sum);
  for (uint c = 0u; c < HY4_NOPE_DIMS / 32u; ++c) {
    uint4 v[4];
    EACH(i, 4u) v[i] = in[line[i] + 4u * c];
    EACH(s, 2u) {   // inputs 32 c + 4 (y + e) + 2 s + j
      half4 a[4], b[2][2];
      EACH(i, 4u) {
        const half4 p = as_type<half4>(v[i].xy), n = as_type<half4>(v[i].zw);
        a[i] = half4(p[2u * s], n[2u * s], p[2u * s + 1u], n[2u * s + 1u]);
      }
      EACH(j, 2u) {
        const uint4 o = w[(32u * c + 2u * s + j) * (HY4_LATENT / 8u)];
        b[j][0] = as_type<half4>(o.xy); b[j][1] = as_type<half4>(o.zw);
      }
      sum_step(a, b, sum);
    }
  }
  float2 c[4][4];
  product_of(sum, c);
  EACH(i, 4u) EACH(e, 2u) {
    const half4 v = half4(float4(c[i][2u * e], c[i][2u * e + 1u]));
    const uint r = x + 8u * i;
    if (!kPlain) held[sg / 2u][sg % 2u][r][y + e] = v;
    else if (r0 + r < rows) reinterpret_cast<device half4 *>(out)[(size_t(r0 + r) * heads + h) * (HY4_LATENT / 4u) + column / 4u + y + e] = v;
  }
  if (kPlain) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Then each SIMD group makes the operands of 16 rows at 32 outputs, a thread one of them.
  for (uint j = 0u; j < 16u; ++j) {
    const uint r = 16u * (sg / 2u) + j, row = r0 + r;
    if (row >= rows) break;
    device float *to = out + (size_t(row) * (heads / 2u) + g.z) * HY4_Q_LATENT + column + lane;
    device half2 *by = back + (size_t(row) * (heads / 32u) + g.z / 16u) * (HY4_PICK_SUMS * 16u) + g.z % 8u * 2u + g.z / 8u % 2u;
    threadgroup half4 *v = held[0][sg % 2u][r] + lane / 4u, *w = held[1][sg % 2u][r] + lane / 4u;
    put_pair<32u>(to, by + column / 32u * 16u, 16u, kScoreUnit, float2((*v)[lane % 4u], (*w)[lane % 4u]), lane);
    if (g.x) continue;
    device const half *turned = q + (size_t(row) * heads + 2u * g.z) * HY4_QUERY_HEAD + HY4_NOPE_DIMS + column + lane;
    put_pair<16u>(to + HY4_LATENT, by + (HY4_LATENT + 2u * column) / 32u * 16u, 16u, kScoreUnit, float2(turned[0], turned[HY4_QUERY_HEAD]), lane);
  }
}
#define ABSORB(NAME, PLAIN) template [[host_name(NAME)]] kernel void pick_absorb<PLAIN>(device const half *, device const half *, device float *, \
                                                                                       device half2 *, constant uint2 &, uint3, uint, uint);
ABSORB("pick_absorb", false)
ABSORB("pick_absorb_plain", true)

kernel void pick_expand(device const half *latents [[buffer(0)]], device const half *panel [[buffer(1)]], device half *gate [[buffer(2)]],
                        constant uint4 &size [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint rows = size.x, heads = size.y, h = g.z, column = 128u * g.x + 32u * sg;
  const uint2 at = matrix_place(lane);
  const uint x = at.x, y = at.y;
  const uint r0 = 32u * g.y, row = r0 + x;
  device const uint4 *in = reinterpret_cast<device const uint4 *>(latents + (size_t(r0) * heads + h) * HY4_LATENT + 4u * y);
  uint line[4];
  EACH(i, 4u) line[i] = min(x + 8u * i, rows - 1u - r0) * heads * (HY4_LATENT / 8u);
  device const half4 *w = reinterpret_cast<device const half4 *>(panel + (size_t(h) * HY4_KV_B_ROWS + HY4_NOPE_DIMS + column + y) * HY4_LATENT + 4u * x);
  const half2 none[4] = {};
  Sums sum;
  clear(sum);
  for (uint c = 0u; c < HY4_LATENT / 32u; ++c) {
    half4 a[4][2], b[4][2];
    EACH(i, 4u) { const uint4 v = in[line[i] + 4u * c]; a[i][0] = as_type<half4>(v.xy); a[i][1] = as_type<half4>(v.zw); }
    EACH(m, 4u) EACH(e, 2u) b[m][e] = w[(8u * m + e) * (HY4_LATENT / 4u) + 8u * c];
    dot_steps<false>(a, b, none, sum);
  }
  float2 c[4][4];
  product_of(sum, c);
  EACH(i, 4u) EACH(m, 4u) {
    if (row + 8u * i >= rows) continue;
    device half2 *o = reinterpret_cast<device half2 *>(gate + (size_t(row + 8u * i) * heads + h) * HY4_VALUE_DIMS + column + 8u * m + y);
    const float2 v = float2(*o);
    *o = half2(size.z ? c[i][m] : c[i][m] * float2(hy4Sigmoid(v.x), hy4Sigmoid(v.y)));
  }
}
