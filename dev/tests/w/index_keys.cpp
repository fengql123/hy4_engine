// Run build/index_keys-test. No weights or model installation needed.
#include "hy4/Rotary.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/KvExtent.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace splash;
using namespace splash::metal;

namespace {
constexpr uint32_t dim = 128, slots = 4;
constexpr uint32_t positions[] = {0, 2048, 65532, 262140};
constexpr uint32_t count = std::size(positions);
constexpr float eps = 1e-6f;
static_assert(dim == HY4_INDEX_DIM && slots == HY4_INDEX_GROUP && HY4_ROPE_DIMS == 64);
using Vector = std::array<double, dim>;

uint16_t bf16(double x) {
  const auto b = std::bit_cast<uint32_t>(float(x));
  return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

float value(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }

// Independent model equations. Round the normalized key before rotation, just
// like the BF16 query. Neither reference reads the engine's frequency table.
Vector pool(const uint16_t *keys, const float *weights) {
  const float *gate = weights + dim * dim, *bias = gate + dim * dim;
  const float *norm = bias + slots * dim;
  Vector key{};
  double squares = 0;
  for (uint32_t d = 0; d < dim; ++d) {
    double numerator = 0, denominator = 0;
    for (uint32_t j = 0; j < slots; ++j) {
      double v = 0, g = bias[j * dim + d];
      for (uint32_t k = 0; k < dim; ++k) {
        const double x = value(keys[j * dim + k]);
        v += weights[d * dim + k] * x;
        g += gate[d * dim + k] * x;
      }
      numerator += std::exp(g) * v;
      denominator += std::exp(g);
    }
    key[d] = numerator / denominator;
    squares += key[d] * key[d];
  }
  const double rms = std::sqrt(squares / dim + eps);
  for (uint32_t d = 0; d < dim; ++d) key[d] = value(bf16(norm[d] * key[d] / rms));
  return key;
}

Vector rotate(Vector x, uint32_t position) {
  for (int i = 0; i < 32; ++i) {
    const double angle = position * std::pow(10000000.0, -2.0 * i / 64);
    const int d = 64 + 2 * i;
    const double a = x[d], b = x[d + 1];
    x[d] = a * std::cos(angle) - b * std::sin(angle);
    x[d + 1] = b * std::cos(angle) + a * std::sin(angle);
  }
  return x;
}

int ordered(uint16_t bits) { return (bits & 0x8000) ? -int(bits & 0x7fff) : int(bits); }

bool check(const char *kernel, uint32_t position, const uint16_t *out, const Vector &reference) {
  int worst = 0;
  uint32_t index = 0;
  for (uint32_t d = 0; d < dim; ++d) {
    const int error = std::abs(ordered(out[d]) - ordered(bf16(reference[d])));
    if (error > worst || !std::isfinite(value(out[d]))) {
      worst = std::isfinite(value(out[d])) ? error : 65536;
      index = d;
    }
  }
  std::printf("%s position %u max_bf16_ulp %d dim %u got %.8g expected %.8g\n",
              kernel, position, worst, index, value(out[index]), value(bf16(reference[index])));
  return worst <= 2;
}
} // namespace

int main() try {
  MetalBackend gpu;
  auto buffer = [&](size_t bytes) {
    return gpu.allocateBuffer(bytes, BufferStorage::Shared, "index-keys");
  };
  auto keys = buffer(count * slots * dim * sizeof(uint16_t));
  auto query = buffer(count * dim * sizeof(uint16_t));
  auto weights = buffer(HY4_INDEX_POOL_FLOATS * sizeof(float));
  auto frequencies = buffer(HY4_ROPE_DIMS * sizeof(float));
  auto pos = buffer(sizeof(positions));
  std::copy_n(positions, count, static_cast<uint32_t *>(pos.contents()));
  hy4::fillRotaryFrequencies(static_cast<float *>(frequencies.contents()), 10000000.f, 10000.f);

  auto *k = static_cast<uint16_t *>(keys.contents());
  auto *q = static_cast<uint16_t *>(query.contents());
  auto *w = static_cast<float *>(weights.contents());
  // A fixed, well-conditioned sample: rounding only the RoPE phase to FP32
  // must not swamp the BF16 spacing near a zero of a rotated component.
  std::mt19937 rng(3336);
  auto draw = [&] { return (int(rng() >> 16) - 32768) / 32768.f; };
  for (uint32_t i = 0; i < count * slots * dim; ++i) k[i] = bf16(draw());
  for (uint32_t i = 0; i < count * dim; ++i) q[i] = bf16(draw());
  for (uint32_t i = 0; i < HY4_INDEX_POOL_FLOATS; ++i)
    w[i] = i < 2 * dim * dim ? draw() / 8 : i < HY4_INDEX_POOL_FLOATS - dim ? draw() : 1 + draw() / 4;

  // Only the four touched pages need backing. The two pool dispatches
  // write separate planes so that neither can hide a missing write.
  constexpr uint32_t block = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t groups = block / slots, plane = count * groups * dim;
  auto output = gpu.allocateBuffer(2 * plane * sizeof(uint16_t), BufferStorage::Shared,
                                   "index planes", BufferReach::Addressed);
  if (output.gpuAddress() & SPLASH_KV_PAGE_INDEX_MASK) throw std::runtime_error("unaligned index plane");
  auto *out = static_cast<uint16_t *>(output.contents());
  std::fill_n(out, 2 * plane, uint16_t(0x7fc0));
  auto table = buffer((positions[count - 1] / block + 1) * sizeof(SplashKvPage));
  auto items = buffer(count * 4 * sizeof(uint32_t));
  auto *item = static_cast<uint32_t *>(items.contents());
  CommandGraph graph;
  std::array<Vector, count> keyRef, queryRef;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t p = positions[i];
    static_cast<SplashKvPage *>(table.contents())[p / block] = output.gpuAddress() | i;
    *item++ = i;
    *item++ = p / slots;
    *item++ = p;
    *item++ = i * slots;
    graph.add("hy4_index_pool", {keys, keys, weights, frequencies, table},
              Hy4IndexPoolParams{p / slots, 1, p, i * slots, 0, eps, 0, 0}, {1, 1, 1}, {dim, 1, 1});
    keyRef[i] = rotate(pool(k + i * slots * dim, w), p);
    Vector x;
    for (uint32_t d = 0; d < dim; ++d) x[d] = value(q[i * dim + d]);
    queryRef[i] = rotate(x, p);
  }
  gpu.setTableReach(table, std::span(&output, 1));
  // Full groups, so the eight pending-key bindings are unused.
  std::vector<MetalBuffer> lanes{keys, weights, frequencies, items};
  lanes.insert(lanes.end(), 8, keys);
  lanes.insert(lanes.end(), 8, table);
  graph.add("hy4_index_pool_lanes", std::move(lanes), {count, 1, 1}, {dim, 1, 1});
  graph.parameterAt(4, Hy4LaneIndexParams{count, plane * sizeof(uint16_t), eps, 0});
  graph.add("hy4_rope", {query, pos, frequencies}, Hy4RopeParams{count, 1, dim, dim, 64, 0, 0, 0},
            {1, 1, count}, {32, 1, 1});
  (void)gpu.submitCommandAsync(graph.command()).wait();

  bool ok = true;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t p = positions[i], offset = (i * groups + (p % block) / slots) * dim;
    ok &= check("hy4_index_pool", p, out + offset, keyRef[i]);
    ok &= check("hy4_index_pool_lanes", p, out + plane + offset, keyRef[i]);
    ok &= check("hy4_rope", p, q + i * dim, queryRef[i]);
  }
  std::puts(ok ? "PASS index keys" : "FAIL index keys");
  return ok ? 0 : 1;
} catch (const std::exception &e) {
  std::fprintf(stderr, "index keys: %s\n", e.what());
  return 2;
}
