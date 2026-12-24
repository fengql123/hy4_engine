// Derived from Splash (Apache-2.0): runtime/ops/KernelCalibration.hpp at upstream commit d40c250f. Modified for the Hy4 engine.
#pragma once

// Every measured constant of kernel selection, by GPU class and, where a
// measurement says so, by core range. The rules that read them are in
// KernelSelection.cpp. KernelCalibration::of selects the device row.
#include "device/WeightPolicy.hpp"

namespace splash::ops {

struct KernelCalibration final {
  GpuClass gpu;
  uint32_t firstCore, lastCore;
  std::string_view status;
  std::string_view passLog, draftLog, proposalLog, overheadLog;
  std::string_view promotedLog;
  metal::WeightPolicy weights;
  struct DraftKernels {
    uint32_t pageKeysTwoRows, pageKeysManyRows;
    std::string_view evidence;
  } draftKernels;

  [[nodiscard]] static const KernelCalibration &of(const DeviceCapabilities &device) noexcept;
};

} // namespace splash::ops
