// Packing K/V pages (kv_pack.h): the change of basis every row of a packing layer goes through, and the encoder that
// writes a Slim page's 4-bit K/V from a Full page's INT8 when the page leaves every window.
#include "kv_pack.h"
#include "kv_basis.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/lane_bindings.h"
#include "activation.h"

// ---------------------------------------------------------------------------------------------------- basis
// y = H (s . x) / sqrt(D) on a vector's latent 512 and its rope 64 (or its inverse x = s . H y / sqrt(D)), in place.
// The signs s are fixed (kv_basis.h). Scores are unchanged when keys and queries turn together, and outputs turn back.
inline void wht8(thread float *v) {
  for (uint h = 4; h; h >>= 1)
    for (uint i = 0; i < 8; ++i)
      if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
}

// One threadgroup of 64 threads a vector. latent and rope may be two buffers (a row's K/V) or one (a query's 576).
// Tag separates the instantiations where Hy4Act is float already.
template <typename T, int Tag>
kernel void hy4_kv_basis_t(device T *latent [[buffer(0)]], device T *rope [[buffer(1)]],
                           constant Hy4BasisParams &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]]) {
  threadgroup float z[HY4_LATENT + HY4_ROPE_DIMS];
  const ulong row = ulong(g.y) * p.vectors + g.x;
  device T *l = latent + row * p.latent_stride, *r = rope + row * p.rope_stride;
  float v[8];
  const float norm = 1.0f / sqrt(512.0f);
  // Latent: 512 = 8^3, thread t holds 8 values a stage, strides 64, 8, 1.
  for (uint i = 0; i < 8; ++i) {
    const uint d = i * 64 + t;
    v[i] = float(l[d]) * (p.inverse ? norm : norm * basis_sign(d));
  }
  wht8(v);
  for (uint i = 0; i < 8; ++i) z[i * 64 + t] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint a = t / 8 * 64 + t % 8;
  for (uint i = 0; i < 8; ++i) v[i] = z[a + i * 8];
  wht8(v);
  for (uint i = 0; i < 8; ++i) z[a + i * 8] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < 8; ++i) v[i] = z[t * 8 + i];
  wht8(v);
  for (uint i = 0; i < 8; ++i) l[t * 8 + i] = T(p.inverse ? v[i] * basis_sign(t * 8 + i) : v[i]);
  if (!p.rope) return;
  // Rope: 64 = 8^2, the first 8 threads.
  if (t < 8) {
    for (uint i = 0; i < 8; ++i) {
      const uint d = i * 8 + t;
      v[i] = float(r[d]) * (p.inverse ? 0.125f : 0.125f * basis_sign(512 + d));
    }
    wht8(v);
    for (uint i = 0; i < 8; ++i) z[512 + i * 8 + t] = v[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8) {
    for (uint i = 0; i < 8; ++i) v[i] = z[512 + t * 8 + i];
    wht8(v);
    for (uint i = 0; i < 8; ++i) r[t * 8 + i] = T(p.inverse ? v[i] * basis_sign(512 + t * 8 + i) : v[i]);
  }
}
template [[host_name("hy4_kv_basis")]] kernel void hy4_kv_basis_t<Hy4Act, 0>(device Hy4Act *, device Hy4Act *,
                                                                         constant Hy4BasisParams &, uint2, uint);
template [[host_name("hy4_kv_basis_f32")]] kernel void hy4_kv_basis_t<float, 1>(device float *, device float *,
                                                                             constant Hy4BasisParams &, uint2, uint);
template [[host_name("hy4_kv_basis_half")]] kernel void hy4_kv_basis_t<half, 2>(device half *, device half *,
                                                                            constant Hy4BasisParams &, uint2, uint);

// ---------------------------------------------------------------------------------------------------- encoder
// The means of a page's two blocks in one layer (grid: blocks, regions x moves): thread t writes word t of 72, the
// values 32 (t / 4) + 4 k + t % 4 for k < 8 as its nibbles, offset by 8.
struct Hy4PackSource {
  SplashKvPageTensors<int8_t> page;
  inline float at(uint token, uint d) const {
    const float s = (d < HY4_LATENT ? page.key_scales : page.value_scales)[token];
    return s * float(d < HY4_KV_SLOT ? page.keys[token * HY4_KV_SLOT + d] : page.values[token * HY4_KV_SLOT + d - HY4_KV_SLOT]);
  }
};
inline Hy4PackSource hy4_pack_source(SplashKvPage from, constant Hy4PackParams &p, uint layer_offset) {
  const SplashKvAddressing<1, HY4_KV_SLOT, int8_t> kv(SplashKvLayer{p.extent_pages, layer_offset}, 0);
  return {kv.page(from)};
}
kernel void hy4_kv_pack_mean(device const SplashKvPage *moves [[buffer(0)]], constant Hy4PackParams &p [[buffer(1)]],
                             uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tops[2][3];
  const uint block = g.x, region = g.y % p.regions, move = g.y / p.regions, layer_offset = region * p.region_bytes;
  const Hy4PackSource from = hy4_pack_source(moves[2 * move], p, layer_offset);
  const bool live = t < 72, rope = t >= 64;
  float mu[8];
  float top = 0.0f;
  for (uint k = 0; k < 8; ++k) {
    float sum = 0.0f;
    if (live)
      for (uint j = 0; j < kPackBlock; ++j) sum += from.at(block * kPackBlock + j, t / 4 * 32 + 4 * k + t % 4);
    mu[k] = sum / float(kPackBlock);
    top = max(top, abs(mu[k]));
  }
  const float latent = simd_max(rope ? 0.0f : top), roped = simd_max(rope ? top : 0.0f);
  if (lane == 0) { tops[0][sg] = latent; tops[1][sg] = roped; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 most = 0.0f;
  for (uint i = 0; i < 3; ++i) most = max(most, float2(tops[0][i], tops[1][i]));
  const half2 scale = half2(most / 7.0f);
  const float s = float(rope ? scale.y : scale.x);
  uint w = 0;
  for (uint k = 0; k < 8; ++k) w |= uint(clamp(int(rint(s > 0.0f ? mu[k] / s : 0.0f)), -8, 7) + 8) << (4 * k);
  const Hy4PackPlanes to = hy4_pack_planes(moves[2 * move + 1], p.extent_pages, layer_offset);
  if (live) reinterpret_cast<device uint *>(to.means + block * kPackTokenBytes)[t] = w;
  if (t == 0) reinterpret_cast<device half2 *>(to.mean_scales)[block] = scale;
}

// One threadgroup of 64 threads codes one row of one token in one layer of one page (after its means): thread hi owns
// the 16 states hi << 4 | code, whose predecessors k << 6 | hi (k < 16) it searches. The search starts kPackLead values
// before the row, at the ring's other end, so that it begins the row in a state that suits both ends. A path that ends
// in the state it began the row with closes the ring; following the paths back finds one but for a few rows in a
// hundred, which a second search pins to one state.
constant constexpr uint kPackLead = 24;
constant constexpr float kPackFar = 1e30f;  // no path (finite: the kernels compile with fast math)
constant constexpr float kPackRms = 50.7646980f, kPackAmp = 1.25f;  // of the 1,024 values; their gain over the data
kernel void hy4_kv_pack(device const SplashKvPage *moves [[buffer(0)]], constant Hy4PackParams &p [[buffer(1)]],
                        uint3 g [[threadgroup_position_in_grid]], uint hi [[thread_index_in_threadgroup]]) {
  threadgroup float metric[2][1024];
  threadgroup ushort back[32 * 64];  // of four values each: the newest one's choice in the low 4 bits
  threadgroup uchar choice[3][64];
  threadgroup float target[128];
  threadgroup ushort code[32];       // four values each
  threadgroup float shared_sum[2];
  threadgroup uint pin;
  threadgroup bool closed;
  const uint row = g.x, token = g.y, region = g.z % p.regions, move = g.z / p.regions;
  const bool latent = row < 4;
  const uint T = latent ? 128 : 64, D = latent ? HY4_LATENT : HY4_ROPE_DIMS;
  const uint layer_offset = region * p.region_bytes;
  const Hy4PackSource source = hy4_pack_source(moves[2 * move], p, layer_offset);
  const Hy4PackPlanes to = hy4_pack_planes(moves[2 * move + 1], p.extent_pages, layer_offset);
  const uint block = token / kPackBlock;
  device const uint *means = reinterpret_cast<device const uint *>(to.means + block * kPackTokenBytes);
  const half2 mean_scales = reinterpret_cast<device const half2 *>(to.mean_scales)[block];
  const float mean_scale = float(latent ? mean_scales.x : mean_scales.y);
  const auto at = [&](uint d) {
    const int n = int(means[d / 32 * 4 + d % 4] >> (d % 32 / 4 * 4) & 15) - 8;
    return source.at(token, d) - float(n) * mean_scale;
  };
  const uint first = latent ? 0 : HY4_LATENT;
  // The part's RMS, the same in every row's threadgroup of the part.
  float s = 0.0f;
  for (uint d = hi; d < D; d += 64) { const float q = at(first + d); s += q * q; }
  s = simd_sum(s);
  if (hi % 32 == 0) shared_sum[hi / 32] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rms = sqrt((shared_sum[0] + shared_sum[1]) / float(D));
  // The scale a reader finds: no smaller than keeps the mean's ratio to it within reach (hy4_packed_token).
  const half scale = half(max(max(rms * (kPackAmp / kPackRms), mean_scale / kPackReach), 1e-4f));
  for (uint j = hi; j < T; j += 64) {
    const uint i = j % 32 / 8, k = j % 8;
    target[j] = at(first + (latent ? row * 128 : 0) + j / 32 * 32 + 4 * k + i) / float(scale);
  }
  float4 value[4];
  for (uint q = 0; q < 4; ++q) {
    const uint4 st = uint4(hi * 16 + q * 4) + uint4(0, 1, 2, 3);
    value[q] = float4(hy4_pack_values(st));
  }
  uint from = 0;
  const auto search = [&](uint lead) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < lead + T; ++u) {
      threadgroup const float *old = metric[from];
      float m = kPackFar;
      uint arg = 0;
      for (uint k = 0; k < 16; ++k) {
        const float x = old[k * 64 + hi];
        if (x < m) { m = x; arg = k; }
      }
      if (u >= lead) {
        // Where the paths of four steps come from, so that a path is followed back four steps at a time.
        const uint r = u - lead, one = hi / 16 + 4 * arg;  // the `hi` of the state before
        if (r % 2 == 0) choice[r % 4][hi] = uchar(arg);
        else {
          const uint two = arg | uint(choice[r % 4 - 1][one]) << 4;
          if (r % 4 == 1) choice[1][hi] = uchar(two);
          else back[r / 4 * 64 + hi] = ushort(two | uint(choice[1][one / 16 + 4 * (two >> 4)]) << 8);
        }
      }
      const float y = target[T - 1 - (u + T - lead) % T];
      threadgroup float4 *fresh = reinterpret_cast<threadgroup float4 *>(metric[1 - from] + hi * 16);
      for (uint q = 0; q < 4; ++q) { const float4 e = y - value[q]; fresh[q] = fma(e, e, float4(m)); }
      from = 1 - from;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };
  // The codes of the path that is in state st after the row's first `steps` values, and the state it began the row in.
  const auto follow = [&](uint st, uint steps) {
    for (uint n = steps / 4; n-- > 0;) {
      const uint choices = back[n * 64 + (st >> 4)];
      uint codes = 0;
      for (uint i = 0; i < 4; ++i) {
        codes |= (st & 15) << (4 * i);
        st = (st >> 4) + 64 * (choices >> (4 * i) & 15);
      }
      code[T / 4 - 1 - n] = ushort(codes);
    }
    return st;
  };
  for (uint k = 0; k < 16; ++k) metric[0][k * 64 + hi] = 0.0f;
  search(kPackLead);
  if (hi == 0) {
    uint st = follow(0, T / 2);
    bool same = false;
    for (uint i = 0; i < 2 && !same; ++i) { const uint end = st; st = follow(end, T); same = st == end; }
    pin = st;
    closed = same;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!closed) {
    for (uint k = 0; k < 16; ++k) metric[from][k * 64 + hi] = k * 64 + hi == pin ? 0.0f : kPackFar;
    search(0);
    if (hi == 0) follow(pin, T);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint *out = reinterpret_cast<device uint *>(to.codes + token * kPackTokenBytes + row * 64);
  if (hi < T / 8) out[hi] = uint(code[2 * hi]) | uint(code[2 * hi + 1]) << 16;
  if (hi == 0 && (row == 0 || row == 4))
    reinterpret_cast<device half *>(to.scales)[2 * token + (latent ? 0 : 1)] = scale;
}

// ---------------------------------------------------------------------------------------------------- unpacking
// One threadgroup of 32 threads a page of a request's table: a packed page decoded into its scratch page, as INT8 with
// one scale a part, and the entry a reader of this layer finds it by; any other page's entry as it is. The rows of a
// prompt chunk read nearly the same old tokens, so a chunk decodes each page once a layer instead of once a row.
kernel void hy4_kv_unpack(device const SplashKvPage *table [[buffer(0)]], device SplashKvPage *out [[buffer(1)]],
                          device uchar *scratch [[buffer(2)]], constant Hy4UnpackParams &p [[buffer(3)]],
                          uint page [[threadgroup_position_in_grid]], uint token [[thread_index_in_threadgroup]]) {
  if (page >= p.pages) return;
  const SplashKvPage entry = table[page];
  const uint first = p.pages > p.capacity ? p.pages - p.capacity : 0;
  if (!hy4_page_packed(entry) || page < first) {
    if (token == 0) out[page] = entry;
    return;
  }
  const uint slot = page - first;
  const ulong region = ulong(p.extent_pages) * kInt8LayerPage * (slot / p.extent_pages);
  const uint index = slot % p.extent_pages;
  if (token == 0) out[page] = (p.address + region - p.layer_offset) | index;
  // The scratch page's four tensors, where a reader's addressing puts them (kv_extent.h).
  device uchar *base = scratch + region;
  const ulong n = p.extent_pages;
  device uint4 *keys = reinterpret_cast<device uint4 *>(base + (ulong(index) * SplashKvPageTokens + token) * HY4_KV_SLOT);
  device uint4 *values = reinterpret_cast<device uint4 *>(reinterpret_cast<device uchar *>(keys) + n * (kPackPageCodes + 128));
  const Hy4PackedToken t = hy4_packed_token(entry, token, p.extent_pages, p.layer_offset);
  for (uint c = 0; c < 18; ++c) {
    uint4 lo, hi;
    hy4_pack_chunk(t, c, lo, hi);
    device uint4 *to = c < 9 ? keys + 2 * c : values + 2 * (c - 9);
    to[0] = lo;
    to[1] = hi;
  }
  const ulong at = ulong(index) * SplashKvPageTokens + token;
  reinterpret_cast<device float *>(base + n * kPackPageCodes)[at] = t.scales.x;
  reinterpret_cast<device float *>(base + n * (2 * kPackPageCodes + 128))[at] = t.scales.y;
}

// ---------------------------------------------------------------------------------------------------- gathering
// The rows of a decode pass read nearly the same old tokens (up to 512 groups of 4 a row), and the attention reads each
// of them four times a row (two threadgroups of 16 heads, keys and values). These two kernels decode a group once a
// layer into int8 with one scale a part; hy4_mla_attend_tc_q8lg reads it there as it reads an INT8 page.
#define HY4_LANE_PAGE_TABLES                                                                                    \
  device const SplashKvPage *table0 [[buffer(0)]], device const SplashKvPage *table1 [[buffer(1)]],            \
      device const SplashKvPage *table2 [[buffer(2)]], device const SplashKvPage *table3 [[buffer(3)]],        \
      device const SplashKvPage *table4 [[buffer(4)]], device const SplashKvPage *table5 [[buffer(5)]],        \
      device const SplashKvPage *table6 [[buffer(6)]], device const SplashKvPage *table7 [[buffer(7)]]
constant constexpr uint kNeedThreads = 128, kNeedWords = HY4_GATHER_HISTORY / HY4_INDEX_GROUP / 32;
constant constexpr uint kPageGroups = SplashKvPageTokens / HY4_INDEX_GROUP;

// The j-th group a row attends (hy4_attend_tc.metal: its selected ones, or every group before index selection starts).
inline uint hy4_need_group(Hy4RowInfo info, device const uint *selected, uint row, uint j, uint top) {
  const bool chosen = top && info.position / HY4_INDEX_GROUP > top;
  const uint g = chosen ? selected[ulong(row) * HY4_INDEX_LIST + j] : j;
  return g < min((info.history + HY4_INDEX_GROUP - 1) / HY4_INDEX_GROUP, kNeedWords * 32) ? g : ~0u;
}

// One threadgroup of 128 threads a lane. todo[lane][0] = its distinct packed groups, then the groups ascending;
// need[row][j] = the scratch group of the row's j-th group, ~0 if the row reads it from its page.
kernel void hy4_kv_need(HY4_LANE_PAGE_TABLES, device const Hy4RowInfo *rows [[buffer(8)]],
                        device const SplashLaneRows *lanes [[buffer(9)]], device const uint *selected [[buffer(10)]],
                        device uint *todo [[buffer(11)]], device uint *need [[buffer(12)]],
                        constant Hy4KvGatherParams &p [[buffer(13)]], uint lane [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint seen[kNeedWords];
  threadgroup uint before[kNeedWords];
  threadgroup uint total[kNeedThreads / 32];
  const SplashLaneRows mine = lanes[lane];
  if (lane >= p.lanes || mine.first + mine.rows > p.rows) return;
  device const SplashKvPage *table =
      SPLASH_LANE_BINDING(lane, table0, table1, table2, table3, table4, table5, table6, table7);
  device uint *list = todo + ulong(lane) * (p.capacity + 1);
  // Histories grow within a target lane and stay constant in a draft block.
  if (!mine.rows) {
    if (!tid) list[0] = 0;
    return;
  }
  const uint history = rows[mine.first + mine.rows - 1].history;
  constexpr uint tokensPerWord = 32 * HY4_INDEX_GROUP;
  const uint words = min(kNeedWords, (history + tokensPerWord - 1) / tokensPerWord);
  for (uint w = tid; w < words; w += kNeedThreads) atomic_store_explicit(seen + w, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint entries = mine.rows * HY4_INDEX_LIST;
  for (uint i = tid; i < entries; i += kNeedThreads) {
    const uint row = mine.first + i / HY4_INDEX_LIST;
    const uint g = hy4_need_group(rows[row], selected, row, i % HY4_INDEX_LIST, p.top);
    if (g != ~0u && hy4_page_packed(table[g / kPageGroups]))
      atomic_fetch_or_explicit(seen + g / 32, 1u << (g % 32), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each word's rank: the groups in the words before it.
  const uint wordsPerThread = (words + kNeedThreads - 1) / kNeedThreads;
  const uint count = min(wordsPerThread, words - min(words, tid * wordsPerThread));
  uint own = 0;
  for (uint k = 0; k < count; ++k) {
    before[tid * wordsPerThread + k] = own;
    own += popcount(atomic_load_explicit(seen + tid * wordsPerThread + k, memory_order_relaxed));
  }
  const uint inclusive = simd_prefix_inclusive_sum(own);
  if (tid % 32 == 31) total[tid / 32] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = inclusive - own;
  for (uint t = 0; t < tid / 32; ++t) base += total[t];
  for (uint k = 0; k < count; ++k) {
    const uint w = tid * wordsPerThread + k;
    before[w] += base;
    uint n = before[w];
    for (uint bits = atomic_load_explicit(seen + w, memory_order_relaxed); bits; bits &= bits - 1, ++n)
      if (n < p.capacity) list[1 + n] = w * 32 + ctz(bits);
  }
  if (tid == kNeedThreads - 1) list[0] = min(base + own, p.capacity);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < entries; i += kNeedThreads) {
    const uint row = mine.first + i / HY4_INDEX_LIST, j = i % HY4_INDEX_LIST;
    const uint g = hy4_need_group(rows[row], selected, row, j, p.top);
    uint at = ~0u;
    if (g != ~0u && hy4_page_packed(table[g / kPageGroups])) {
      const uint bits = atomic_load_explicit(seen + g / 32, memory_order_relaxed);
      const uint rank = before[g / 32] + popcount(bits & ((1u << (g % 32)) - 1));
      if (rank < p.capacity) at = lane * p.capacity + rank;
    }
    need[ulong(row) * HY4_INDEX_LIST + j] = at;
  }
}

// Threadgroups (32 listed groups each, a lane) of 512 threads, four per token. A packed page is whole and older than the
// window: every token of it is there.
kernel void hy4_kv_gather(HY4_LANE_PAGE_TABLES, device const uint *todo [[buffer(8)]],
                          device uchar *scratch [[buffer(9)]], constant Hy4KvGatherParams &p [[buffer(10)]],
                          uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint lane = group.y;
  if (lane >= p.lanes) return;
  device const uint *list = todo + ulong(lane) * (p.capacity + 1);
  const uint token = tid / 4, part = tid % 4;
  const uint k = group.x * (kNeedThreads / HY4_INDEX_GROUP) + token / HY4_INDEX_GROUP;
  if (k >= list[0]) return;
  device const SplashKvPage *table =
      SPLASH_LANE_BINDING(lane, table0, table1, table2, table3, table4, table5, table6, table7);
  const uint slot = list[1 + k] * HY4_INDEX_GROUP + token % HY4_INDEX_GROUP;
  const uint at = (lane * p.capacity + k) * HY4_INDEX_GROUP + token % HY4_INDEX_GROUP;
  if (at >= HY4_GATHER_TOKENS) return;
  const Hy4PackedToken t =
      hy4_packed_token(table[slot / SplashKvPageTokens], slot % SplashKvPageTokens, p.extent_pages, p.layer_offset);
  device uint4 *to = reinterpret_cast<device uint4 *>(scratch + ulong(at) * 2 * HY4_KV_SLOT);
  for (uint c = part; c < 18; c += 4) {
    uint4 lo, hi;
    hy4_pack_chunk(t, c, lo, hi);
    to[2 * c] = lo;
    to[2 * c + 1] = hi;
  }
  if (!part)
    reinterpret_cast<device float2 *>(scratch + ulong(HY4_GATHER_TOKENS) * 2 * HY4_KV_SLOT)[at] = t.scales;
}
