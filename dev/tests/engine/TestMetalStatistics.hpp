// Derived from Splash (Apache-2.0): dev/tests/engine/TestMetalStatistics.hpp at upstream commit d40c250f. Unchanged.
#pragma once

#include "metal/MetalBackend.hpp"

namespace splash::test {

// The memory statistics the stand-in backend (TestMetalMemory.hpp) reports.
[[nodiscard]] inline metal::MetalMemoryStats &metalStatistics() noexcept {
  static metal::MetalMemoryStats statistics;
  return statistics;
}

} // namespace splash::test
