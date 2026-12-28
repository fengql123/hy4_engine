// Parts adapted from Sushi (https://github.com/beamivalice/sushi), MIT License: see THIRD_PARTY_NOTICES.
// The steps between the branches of a prompt pass: a branch's update of the rows' streams and the next one's inputs from them (the
// hyper-connections of reference.metal). They wait for the memory, so the streams [rows][HY4_STREAMS][HY4_HIDDEN], what the branches take and
// give [rows][HY4_HIDDEN] and the mixing weights are halves here. A group has a row: 384 threads, two columns of four values each.
#include "seven.h"
#include "hy4_abi.h"
constant constexpr uint WIDTH = HY4_HIDDEN / 4, THREADS = 384, COLUMNS = WIDTH / THREADS, GROUPS = THREADS / 32;

// What brings a row's values to size 1, from the sum of each thread's squares.
static inline float to_size(float squares, float eps, uint lane, uint sg, threadgroup float *parts) {
  squares = simd_sum(squares);
  if (lane == 0u) parts[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return precise::rsqrt(simd_sum(lane < GROUPS ? parts[lane] : 0.0f) / float(HY4_HIDDEN) + eps);
}
// What a branch adds to the streams before their factors: its values, or the sums of x and other, at size 1 and times the norm after it.
template <typename X>
static inline void branch_of(device const X *x, device const X *other, device const float4 *w, constant Hy4AdvanceParams &p, uint row, uint t,
                             uint lane, uint sg, threadgroup float *parts, thread float4 (&add)[COLUMNS]) {
  float squares = 0.0f;
  EACH(i, COLUMNS) {
    const size_t at = size_t(row) * WIDTH + t + i * THREADS;
    add[i] = float4(x[at]);
    if (p.residual > 1u) add[i] += float4(other[at]);
    squares += dot(add[i], add[i]);
  }
  const float size = to_size(squares, p.norm_eps, lane, sg, parts);
  EACH(i, COLUMNS) add[i] = w[t + i * THREADS] * (add[i] * size);
}
// A stream with it, as it is kept: the same in both kernels, as the results must not depend on where the layers are cut into commands.
static inline half4 updated(half4 z, float factor, float4 add) { return half4(fma(add, factor, float4(z))); }

// The update alone. Grid (rows) x 384.
template <typename X>
kernel void p1_update(device const X *x [[buffer(0)]], device const X *other [[buffer(1)]], device const float4 *w [[buffer(2)]],
                      device const float *post [[buffer(3)]], device half4 *h [[buffer(4)]], constant Hy4AdvanceParams &p [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[GROUPS];
  float4 add[COLUMNS];
  branch_of(x, other, w, p, row, t, lane, sg, parts, add);
  EACH(i, COLUMNS) EACH(s, HY4_STREAMS) {
    device half4 *at = h + (size_t(row) * HY4_STREAMS + s) * WIDTH + t + i * THREADS;
    *at = updated(*at, post[row * HY4_STREAMS + s], add[i]);
  }
}
template [[host_name("p1_update")]] kernel void p1_update<half4>(device const half4 *, device const half4 *, device const float4 *,
  device const float *, device half4 *, constant Hy4AdvanceParams &, uint, uint, uint, uint);
template [[host_name("p1_update_f32")]] kernel void p1_update<float4>(device const float4 *, device const float4 *, device const float4 *,
  device const float *, device half4 *, constant Hy4AdvanceParams &, uint, uint, uint, uint);

// The update and the next branch's inputs: the streams mixed by M sets of weights fn over all their values; from the first HY4_STREAMS mixes the
// streams' factors in the inputs, which are then brought to size 1 and multiplied by a norm, from the others their factors `post` for the update
// after the branch. The model's end has none of these. Grid (rows) x 384.
template <uint M, typename Y>
kernel void p1_advance(device const half4 *x [[buffer(0)]], device const half4 *other [[buffer(1)]], device const float4 *w [[buffer(2)]],
                       device float *post [[buffer(3)]], device half4 *h [[buffer(4)]], device const half4 *fn [[buffer(5)]],
                       device const float *base [[buffer(6)]], device const float *scale [[buffer(7)]], device const float4 *norm [[buffer(8)]],
                       device Y *y [[buffer(9)]], constant Hy4AdvanceParams &p [[buffer(10)]], uint row [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint all = HY4_STREAMS * WIDTH;
  threadgroup float parts[(M + 1u) * GROUPS], pre[HY4_STREAMS];
  float4 v[COLUMNS];
  if (p.residual) branch_of(x, other, w, p, row, t, lane, sg, parts, v);
  device half4 *streams = h + size_t(row) * all;
  float sums[M + 1u] = {};   // the mixes, then the squares
  // Loops: unrolled, with all their reads at once, the kernel takes 1.8 times as long.
  #pragma clang loop unroll(disable)
  for (uint i = 0u; i < COLUMNS; ++i) {
    #pragma clang loop unroll(disable)
    for (uint s = 0u; s < HY4_STREAMS; ++s) {
      const uint c = s * WIDTH + t + i * THREADS;
      half4 kept = streams[c];
      if (p.residual) streams[c] = kept = updated(kept, post[row * HY4_STREAMS + s], v[i]);
      const float4 z = float4(kept);
      EACH(j, M) sums[j] += dot(z, float4(fn[j * all + c]));
      sums[M] += dot(z, z);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  EACH(j, M + 1u) {
    const float sum = simd_sum(sums[j]);
    if (lane == 0u) parts[j * GROUPS + sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < M) {
    float2 sum = 0.0f;
    for (uint i = 0u; i < GROUPS; ++i) sum += float2(parts[t * GROUPS + i], parts[M * GROUPS + i]);
    const float mix = sum.x * precise::rsqrt(sum.y / float(4u * all) + p.norm_eps);
    const float gate = 1.0f / (1.0f + precise::exp(-(mix * scale[t / HY4_STREAMS] + base[t])));
    if (t < HY4_STREAMS) pre[t] = gate + p.hc_eps;
    else post[row * HY4_STREAMS + t - HY4_STREAMS] = gate * p.post_magnitude + p.hc_eps;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float squares = 0.0f;
  EACH(i, COLUMNS) {
    v[i] = 0.0f;
    EACH(s, HY4_STREAMS) v[i] += pre[s] * float4(streams[s * WIDTH + t + i * THREADS]);
    squares += dot(v[i], v[i]);
  }
  const float size = to_size(squares, p.norm_eps, lane, sg, parts);
  EACH(i, COLUMNS) y[size_t(row) * WIDTH + t + i * THREADS] = Y(norm[t + i * THREADS] * (v[i] * size));
}
#define ADVANCE(NAME, M, Y) template [[host_name(NAME)]] kernel void p1_advance<M, Y>(device const half4 *, device const half4 *, \
  device const float4 *, device float *, device half4 *, device const half4 *, device const float *, device const float *, device const float4 *, \
  device Y *, constant Hy4AdvanceParams &, uint, uint, uint, uint);
ADVANCE("p1_advance", 2u * HY4_STREAMS, half4)
ADVANCE("p1_advance_f32", 2u * HY4_STREAMS, float4) ADVANCE("p1_advance_head", HY4_STREAMS, float4)   // for steps that take floats
