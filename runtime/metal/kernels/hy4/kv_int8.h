// The int8 KV write kernel template (hy4_core.metal), included twice: with the 8 per-lane page tables bound
// (table1..table7 at 6..12, Splash's lane bindings) as kv_int8_t, and with the lanes' page tables in one address
// table (HY4_LANE_TABLE: constant ulong lane_table[width] at 6) as kv_int8_lt. The includer defines
// HY4_KV8_FN, HY4_KV8_LANE_ARGS (ending in a comma) and HY4_KV8_PICK(lane). Not guarded (included twice).
template <bool Dequantised, bool Lanes = false>
kernel void HY4_KV8_FN(device const Hy4Act *latent [[buffer(0)]],
                                                 device const Hy4Act *rope_key [[buffer(1)]],
                                                 device const Hy4RowInfo *rows [[buffer(2)]],
                                                 device const SplashKvPage *table0 [[buffer(3)]],
                                                 device const SplashLaneRows *lanes [[buffer(4)]],
                                                 constant Hy4KvWriteParams &p [[buffer(5)]],
                                                 HY4_KV8_LANE_ARGS
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint d [[thread_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Groups = HY4_KV_SLOT / 32;
  threadgroup float maxima[2 * Groups];
  device const SplashKvPage *table = table0;
  uint row;
  if constexpr (Lanes) {
    if (group.y >= p.rows || group.y >= HY4_MAX_COMMAND_ROWS) return;
    row = group.y;
    const uint which = rows[row].lane;
    if (which >= HY4_MAX_LANES) return;
    table = HY4_KV8_PICK(which);
  } else {
    const SplashLaneRows mine = lanes[p.lane];
    if (group.y >= mine.rows) return;
    row = mine.first + group.y;
  }
  const uint slot = rows[row].slot;
  const uint token = slot % SplashKvPageTokens, vd = HY4_KV_SLOT + d;
  const float key = float(bfloat(latent[ulong(row) * p.latent_stride + d]));
  const float value = float(bfloat(vd < HY4_LATENT ? latent[ulong(row) * p.latent_stride + vd]
                                                   : rope_key[ulong(row) * p.rope_stride + vd - HY4_LATENT]));
  // key_scales is the latent's scale (all 512, across the K and V tensors), value_scales the rope key's: the rope
  // values are several times the normed latent's, and one scale over both left the latent few codes.
  const bool roped = vd >= HY4_LATENT;
  const float km = simd_max(max(abs(key), roped ? 0.0f : abs(value))), vm = simd_max(roped ? abs(value) : 0.0f);
  if (lane == 0) {
    maxima[sg] = km;
    maxima[Groups + sg] = vm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 maximum = 0.0f;
  for (uint g = 0; g < Groups; ++g) maximum = max(maximum, float2(maxima[g], maxima[Groups + g]));
  const char kc = hy4_int8_code(key, maximum.x), vc = hy4_int8_code(value, roped ? maximum.y : maximum.x);
  const float ks = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f, vs = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
  if constexpr (Dequantised) {
    // Benchmark-only check (HY4_KV_QDQ=1 on BF16 pages): the INT8 format's values q x s, stored as BF16.
    const SplashKvAddressing<1, HY4_KV_SLOT, bfloat> kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
    const SplashKvPageTensors<bfloat> page = kv.page(table[slot / SplashKvPageTokens]);
    page.keys[token * HY4_KV_SLOT + d] = bfloat(float(kc) * ks);
    page.values[token * HY4_KV_SLOT + d] = bfloat(float(vc) * (roped ? vs : ks));
  } else {
    const SplashKvAddressing<1, HY4_KV_SLOT, int8_t> kv(SplashKvLayer{p.extent_pages, p.layer_offset}, 0);
    const SplashKvPageTensors<int8_t> page = kv.page(table[slot / SplashKvPageTokens]);
    page.keys[token * HY4_KV_SLOT + d] = kc;
    page.values[token * HY4_KV_SLOT + d] = vc;
    if (d == 0) {
      page.key_scales[token] = ks;
      page.value_scales[token] = vs;
    }
  }
}
