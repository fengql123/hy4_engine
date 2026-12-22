// Derived from Splash (Apache-2.0): dev/tests/engine/TestModel.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once

#include "engine/MemoryPlan.hpp"

#include <stdexcept>
#include <utility>

namespace splash::test {

// Synthetic nonzero allocations for planner/status tests. Production obtains
// these values from the loaded model and plannedRuntimeMemory().
[[nodiscard]] inline engine::ModelMemoryFootprint
modelMemoryFootprint(uint64_t targetWeightsBytes,
                     uint64_t draftWeightsBytes,
                     uint64_t extraResidentBytes) {
  return {targetWeightsBytes + extraResidentBytes, draftWeightsBytes,
          {350'224'384, 734'396'416, 160'669'696}, 0};
}

[[nodiscard]] inline engine::ModelMemoryProfile
modelMemoryProfile(uint64_t targetWeightsBytes,
                   uint64_t draftWeightsBytes,
                   uint64_t extraResidentBytes) {
  // test-layout's native window.
  return {"test-layout", 262'144,
          kv::Layout{16, 4, 256},
          modelMemoryFootprint(targetWeightsBytes, draftWeightsBytes,
                               extraResidentBytes)};
}

[[nodiscard]] constexpr kv::Layout sparseKvLayout() noexcept {
  return {12, 2, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks};
}
[[nodiscard]] constexpr model::SparseKvShape sparseKvShape() noexcept {
  return {.blockTokens = 4,
          .selectedBlocks = 512,
          .verifyRows = model::ExecutionLimits::targetVerifyRows,
          .denseHistoryTokens = 2048};
}
static_assert(sparseKvLayout().spillable());

// The plan for a profile the test expects to fit; throws with the planner's
// verdict otherwise.
[[nodiscard]] inline engine::EngineMemoryPlan
requireMemoryPlan(const DeviceCapabilities &device,
                  const engine::ModelMemoryProfile &model,
                  uint64_t maximumMemoryBytes = 0) {
  engine::EngineMemoryPlanResult result =
      engine::evaluateEngineMemoryPlan(device, model, maximumMemoryBytes);
  if (!result.plan)
    throw std::runtime_error(result.status.describe());
  return std::move(*result.plan);
}

} // namespace splash::test
