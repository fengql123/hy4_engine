// The q8 'hq' / 'l' attention kernel template (hy4_attend_tc.metal), included twice: once with the 8 per-lane page
// tables bound (Splash's lane bindings, table1..table7 at 11..17) as mla_attend_tc_q8hq, once with the lanes' page
// tables reached through one address table (HY4_LANE_TABLE: constant ulong lane_table[width] at 11) as
// mla_attend_tc_q8lt. The includer defines HY4_Q8HQ_FN (the template's name), HY4_Q8HQ_LANE_ARGS (the arguments
// after the parameters, each ending in a comma) and HY4_Q8HQ_PICK(lane) (that lane's page table). Not guarded (included twice).
// Pack: a layer no window bounds may hold packed pages (kv_pack.h); their chunks are decoded into the stage.
// A third inclusion defines HY4_Q8HQ_GATHERED: the packed groups a row attends lie decoded in a scratch (hy4_kv_need,
// hy4_kv_gather; need, scratch among its lane arguments), and a slot with kGathered set is a token of it.
#ifdef HY4_Q8HQ_GATHERED
#define HY4_Q8HQ_KEY(s, scales) tc_key8_gathered(s, table, kv, p.extent_pages, p.layer_offset, scales, scratch)
#else
#define HY4_Q8HQ_KEY(s, scales) tc_key8<Pack>(s, table, kv, p.extent_pages, p.layer_offset, scales)
#endif
template <int Tag, bool HalfQ = true, bool Skip = true, bool Lanes = false, bool Pack = false>
kernel void HY4_Q8HQ_FN(device const float *q_latent [[buffer(0)]],
                               device const Hy4Act *q [[buffer(1)]],
                               device const Hy4RowInfo *rows [[buffer(2)]],
                               device const SplashKvPage *table0 [[buffer(3)]],
                               device const float *sinks [[buffer(4)]],
                               device float *o_latent [[buffer(5)]],
                               device const SplashLaneRows *lanes [[buffer(6)]],
                               device const uint *selected [[buffer(7)]],
                               device float *part_o [[buffer(8)]],
                               device float2 *part_ml [[buffer(9)]],
                               constant Hy4AttendParams &p [[buffer(10)]],
                               HY4_Q8HQ_LANE_ARGS
                               uint3 group [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort tid [[thread_index_in_threadgroup]]) {
  threadgroup half qh[HalfQ ? kTcHeads * HY4_Q_LATENT : 1];
  threadgroup float scores[kTcHeads * kTcBlock];
  threadgroup int8_t stages[kTcSimdgroups][kTcKeys * kTcStep];
  threadgroup uint slots[kTcBlock];
  threadgroup float key_scale[kTcBlock], value_scale[kTcBlock];
  threadgroup float scale_by[kTcHeads];
  threadgroup uint grew;  // a block raised some head's running max: the accumulators need rescaling
  threadgroup half *probk = reinterpret_cast<threadgroup half *>(scores);
  device const SplashKvPage *table = table0;
  uint row;
  if constexpr (Lanes) {
    if (group.x >= p.rows || p.rows > HY4_MAX_COMMAND_ROWS) return;
    row = group.x;
  } else {
    if (p.lane >= HY4_MAX_LANES) return;
    const SplashLaneRows mine = lanes[p.lane];
    if (group.x >= mine.rows || mine.first + mine.rows > HY4_MAX_COMMAND_ROWS) return;
    row = mine.first + group.x;
  }
  const uint h0 = group.y * kTcHeads;
  const Hy4RowInfo info = rows[row];
  if (info.history > HY4_MAX_HISTORY || popcount(info.ancestors) > 32) return;
  if constexpr (Lanes) {
    if (info.lane >= HY4_MAX_LANES) return;
    table = HY4_Q8HQ_PICK(info.lane);
  }
  const uint splits = clamp(p.splits, 1u, 64u), split = group.z;
  if (split >= splits) return;
  const uint first_visible = p.window && info.position + 1 > p.window ? min(info.position + 1 - p.window, info.history) : 0;
  const uint lo = max(first_visible, min(p.draft_begin, info.history));
  const bool chosen = p.top && info.position / HY4_INDEX_GROUP > p.top;
  device const uint *groups = selected + ulong(row) * HY4_INDEX_LIST;
  const uint spans = chosen ? HY4_INDEX_LIST * HY4_INDEX_GROUP : info.history - lo;
  const uint keys_seen = spans + popcount(info.ancestors);
  const TcAddressing8 kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
  if (HalfQ) {
    device const float4 *src = reinterpret_cast<device const float4 *>(q_latent + (ulong(row) * p.heads + h0) * HY4_Q_LATENT);
    threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(qh);
    for (uint i = tid; i < kTcHeads * HY4_Q_LATENT / 4; i += kTcSimdgroups * 32) dst[i] = half4(src[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto ds = matmul2d_descriptor(kTcHeads, kTcKeys, kTcStep, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<ds, execution_simdgroups<1>> op_s;
  constexpr auto dv = matmul2d_descriptor(kTcHeads, kTcStep, kTcKeys, false, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dv, execution_simdgroups<1>> op_v;
  threadgroup int8_t *stage = stages[sg];
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> st(stage, dextents<int, 2>{int(kTcStep), int(kTcKeys)},
                                                                 array<int, 2>{1, int(kTcStep)});
  auto kb = st.slice<kTcStep, kTcKeys>(0, 0);
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> qh_t(qh, dextents<int, 2>{int(HY4_Q_LATENT), int(kTcHeads)},
                                                                 array<int, 2>{1, int(HY4_Q_LATENT)});
  auto qd_t = tensor(const_cast<device float *>(q_latent) + (ulong(row) * p.heads + h0) * HY4_Q_LATENT,
                     dextents<int, 2>{int(HY4_Q_LATENT), int(kTcHeads)}, array<int, 2>{1, int(HY4_Q_LATENT)});
  auto qa = [&]() { if constexpr (HalfQ) return qh_t; else return qd_t; }();
  auto qa0 = qa.template slice<kTcStep, kTcHeads>(0, 0);
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> pt(probk, dextents<int, 2>{int(kTcBlock), int(kTcHeads)},
                                                               array<int, 2>{1, int(kTcBlock)});
  auto pa0 = pt.slice<kTcKeys, kTcHeads>(0, 0);
  auto s_acc = op_s.get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto s_val = op_s.get_destination_cooperative_tensor<decltype(qa0), decltype(kb), float>();
  auto o0 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o1 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o2 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  auto o3 = op_v.get_destination_cooperative_tensor<decltype(pa0), decltype(kb), float>();
  tc_zero(o0); tc_zero(o1); tc_zero(o2); tc_zero(o3);

  const uint sh = tid / kTcPerHead, part = tid % kTcPerHead;
  float m = split == 0 ? sinks[h0 + sh] : -INFINITY, l = split == 0 ? 1.0f : 0.0f;
  const uint per = (keys_seen + kTcBlock * splits - 1) / (kTcBlock * splits) * kTcBlock;
  const uint first = split * per, end = min(keys_seen, first + per);
  constexpr uint kChunks = 2 * HY4_KV_SLOT / kTcStep;  // 18: 9 of K, 9 of V
  static_assert(SplashKvPageTokens == kTcKeys && HY4_KV_SLOT % kTcStep == 0);

  for (uint base = first; base < end; base += kTcBlock) {
    {
      const uint i = base + sg * kTcKeys + lane;
      uint s = ~0u;
      if (i < end) {
        if (chosen && i < spans) {
          const uint t = groups[i / HY4_INDEX_GROUP] * HY4_INDEX_GROUP + i % HY4_INDEX_GROUP;
          if (t < info.history) s = t;
        } else if (i < spans) {
          s = lo + i;
        } else {
          uint bits = info.ancestors, k = i - spans;
          for (; k; --k) bits &= bits - 1;
          s = info.block_slot + ctz(bits);
        }
      }
#ifdef HY4_Q8HQ_GATHERED
      if (s != ~0u && i < spans && i / HY4_INDEX_GROUP < HY4_INDEX_LIST) {
        const uint at = need[ulong(row) * HY4_INDEX_LIST + i / HY4_INDEX_GROUP];
        if (at != ~0u) s = kGathered | (at * HY4_INDEX_GROUP + i % HY4_INDEX_GROUP);
      }
#endif
      slots[sg * kTcKeys + lane] = s;
      if (tid == 0) grew = 0;  // read last after the previous block's final barrier
      float ks = 0.0f, vs = 0.0f;
      const TcKey8<Pack> key8 = HY4_Q8HQ_KEY(s, true);
      ks = key8.scales.x;
      vs = key8.scales.y;
      const uint start = lo + base + sg * kTcKeys;
      const bool direct = !chosen && base + (sg + 1) * kTcKeys <= spans && fullPlane(table, start) &&
                          !(Pack && (hy4_page_packed(table[start / SplashKvPageTokens]) ||
                                     hy4_page_packed(table[(start + kTcKeys - 1) / SplashKvPageTokens])));
      tc_zero(s_acc);
      tc_zero(s_val);
      if (direct) {
        const auto page = kv.page(table[start / SplashKvPageTokens]);
        const uint off = start % SplashKvPageTokens * HY4_KV_SLOT;
        auto kt = tensor(page.keys + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kTcKeys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        auto vt = tensor(page.values + off, dextents<int, 2>{int(HY4_KV_SLOT), int(kTcKeys)}, array<int, 2>{1, int(HY4_KV_SLOT)});
        for (uint d0 = 0; d0 < HY4_KV_SLOT; d0 += kTcStep) {
          auto qk = qa.template slice<kTcStep, kTcHeads>(int(d0), 0);
          auto dk = kt.slice<kTcStep, kTcKeys>(int(d0), 0);
          op_s.run(qk, dk, s_acc);
          auto qv = qa.template slice<kTcStep, kTcHeads>(int(d0 + HY4_KV_SLOT), 0);
          auto dv8 = vt.slice<kTcStep, kTcKeys>(int(d0), 0);
          if (d0 + HY4_KV_SLOT < HY4_LATENT) op_s.run(qv, dv8, s_acc); else op_s.run(qv, dv8, s_val);
        }
      } else {
        threadgroup uint4 *mine8 = reinterpret_cast<threadgroup uint4 *>(stage + lane * kTcStep);
        uint4 n0, n1;
        key8.chunk(0, n0, n1);
        for (uint c = 0; c < kChunks; ++c) {
          mine8[0] = n0; mine8[1] = n1;
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (c + 1 < kChunks) key8.chunk(c + 1, n0, n1);
          auto qk = qa.template slice<kTcStep, kTcHeads>(int(c * kTcStep), 0);
          if (c * kTcStep < HY4_LATENT) op_s.run(qk, kb, s_acc); else op_s.run(qk, kb, s_val);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      key_scale[sg * kTcKeys + lane] = ks;
      value_scale[sg * kTcKeys + lane] = vs;
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort e = 0; e < s_acc.get_capacity(); ++e) {
        if (!s_acc.is_valid_element(e)) continue;
        const auto idx = s_acc.get_multidimensional_index(e);
        const uint key = sg * kTcKeys + uint(idx[0]);
        scores[uint(idx[1]) * kTcBlock + key] = float(s_acc[e]) * key_scale[key] + float(s_val[e]) * value_scale[key];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup float *srow = scores + sh * kTcBlock + part * kTcSpan;
      float w[kTcSpan];
      float top = -INFINITY;
      for (uint j = 0; j < kTcSpan; ++j) {
        w[j] = srow[j] * p.scale;
        if (slots[part * kTcSpan + j] != ~0u) top = max(top, w[j]);
      }
      for (ushort o = 1; o < kTcPerHead; o <<= 1) top = max(top, simd_shuffle_xor(top, o));
      const float next = max(m, top);
      const bool had = m != -INFINITY;  // empty accumulators need no rescaling
      const float correction = had ? exp(m - next) : 0.0f;
      float sum = 0.0f;
      for (uint j = 0; j < kTcSpan; ++j) {
        w[j] = slots[part * kTcSpan + j] != ~0u ? exp(w[j] - next) : 0.0f;
        sum += w[j];
      }
      for (ushort o = 1; o < kTcPerHead; o <<= 1) sum += simd_shuffle_xor(sum, o);
      l = l * correction + sum;
      m = next;
      if (part == 0) scale_by[sh] = correction;
      if (part == 0 && had && correction != 1.0f) grew = 1;
      // The probabilities overwrite the scores (half over float): every thread's scores are read first.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup half *krow = probk + sh * kTcBlock + part * kTcSpan;
      for (uint j = 0; j < kTcSpan; ++j) {
        const uint key = part * kTcSpan + j;
        krow[j] = half(w[j] * key_scale[key]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!Skip || grew)
#pragma unroll
    for (ushort e = 0; e < o0.get_capacity(); ++e) {
      if (!o0.is_valid_element(e)) continue;
      const float c = scale_by[uint(o0.get_multidimensional_index(e)[1])];
      o0[e] = float(o0[e]) * c; o1[e] = float(o1[e]) * c; o2[e] = float(o2[e]) * c; o3[e] = float(o3[e]) * c;
    }
    threadgroup uint4 *mine8 = reinterpret_cast<threadgroup uint4 *>(stage + lane * kTcStep);
    for (uint b = 0; b < kTcSimdgroups; ++b) {
      const uint s = slots[b * kTcKeys + lane];
      auto pk = pt.slice<kTcKeys, kTcHeads>(int(b * kTcKeys), 0);
      const TcKey8<Pack> r = HY4_Q8HQ_KEY(s, false);
      const uint c0 = sg * kTcOwn;
      uint4 x[2 * kTcOwn];
#pragma unroll
      for (uint j = 0; j < kTcOwn; ++j) {
        r.chunk(c0 + j, x[2 * j], x[2 * j + 1]);
      }
#define HY4_TC8HQ_PV(acc, j)                                                                       \
  {                                                                                                \
    mine8[0] = x[2 * (j)]; mine8[1] = x[2 * (j) + 1];                                              \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    op_v.run(pk, kb, acc);                                                                         \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
  }
      HY4_TC8HQ_PV(o0, 0)
      HY4_TC8HQ_PV(o1, 1)
      HY4_TC8HQ_PV(o2, 2)
      HY4_TC8HQ_PV(o3, 3)
#undef HY4_TC8HQ_PV
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (splits > 1 && part == 0) part_ml[(ulong(row) * splits + split) * p.heads + h0 + sh] = float2(m, l);
  if (part == 0) scale_by[sh] = splits > 1 ? 1.0f : 1.0f / l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *out = (splits > 1 ? part_o + ((ulong(row) * splits + split) * p.heads + h0) * HY4_LATENT
                                  : o_latent + (ulong(row) * p.heads + h0) * HY4_LATENT) +
                      sg * kTcOwn * kTcStep;
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e) {
    if (!o0.is_valid_element(e)) continue;
    const auto idx = o0.get_multidimensional_index(e);
    const uint h = uint(idx[1]), d = uint(idx[0]);
    const float inv = scale_by[h];
    device float *o = out + ulong(h) * HY4_LATENT + d;
    o[0] = float(o0[e]) * inv;
    o[kTcStep] = float(o1[e]) * inv;
    o[2 * kTcStep] = float(o2[e]) * inv;
    o[3 * kTcStep] = float(o3[e]) * inv;
  }
}
#undef HY4_Q8HQ_KEY
