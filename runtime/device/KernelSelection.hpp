// Derived from Splash (Apache-2.0): runtime/ops/KernelSelection.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once

#include "device/KernelCalibration.hpp"

namespace splash::ops {

// The default proposer and its measured work curve use the same row as the
// target. Explicit overrides affect this request policy only.
[[nodiscard]] hy4::DraftMode defaultDraftMode(const DeviceCapabilities &device) noexcept;
[[nodiscard]] const DraftCosts &draftCosts(const DeviceCapabilities &device) noexcept;

} // namespace splash::ops
