// Derived from Splash (Apache-2.0): runtime/ops/PagedAttention.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once
#include "metal/CommandGraph.hpp"
#include "ops/PagedKv.hpp"

namespace splash::ops {
struct AttentionBlocks final {
  metal::MetalBuffer lists;
  metal::MetalBuffer counts;
  uint32_t stride = 0;
  uint32_t list = 0;
  metal::MetalBuffer locations{};
  metal::MetalBuffer locationPages{};
  metal::MetalBuffer rowMasks{};
};

class PagedAttention final {
public:
  static void addStageLayer(metal::CommandGraph &graph, SplashKvLayer poolLayer, metal::MetalBuffer poolTable,
                            SplashKvLayer stagedLayer, metal::MetalBuffer stagedTable, uint32_t firstPage,
                            uint32_t pages, kv::Layout layout);
};
} // namespace splash::ops
