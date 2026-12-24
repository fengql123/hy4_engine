// Derived from Splash (Apache-2.0): runtime/ops/KernelSelection.cpp at upstream commit d40c250f. Modified for the Hy4 engine.
#include "device/KernelCalibration.hpp"

namespace splash::ops {
namespace {
// M4 Pro, 20 GPU cores. The pass log checks the frozen Hy4 arithmetic.
constexpr metal::WeightPolicy apple9{
    16,8,128,8192,64,512,{9,17,16},16};

constexpr KernelCalibration row(GpuClass gpu, uint32_t lo, uint32_t hi, std::string_view status) {
  return {gpu,lo,hi,status,"M4 Pro","M4 Pro",
          "M4 Pro","M4 Pro",
          "M4 Pro",apple9,
          {32768,4096,"M4 Pro"}};
}
// one seed for every device. The apple9 values were measured on one M4 Pro (20 GPU cores);
// the per-chip copies marked "unmeasured" (Apple9 1-19 and 21+ cores, Apple10, Apple11) are removed. The kernel
// variant of every decode decision is measured on the running device at start-up (hy4/Target.cpp
// calibrateKernels, device/KernelTable.hpp); this row only answers a decision before it has a measurement and
// under HY4_KERNEL_SELECT=compiled.
constexpr auto seed=row(GpuClass::Apple9,1,UINT32_MAX,"seed");
} // namespace

const KernelCalibration &KernelCalibration::of(const DeviceCapabilities &device) noexcept {
  (void)device;
  return seed;
}

} // namespace splash::ops

namespace splash::metal {
WeightPolicy WeightPolicy::select(const DeviceCapabilities &device) {
  return ops::KernelCalibration::of(device).weights;
}
} // namespace splash::metal
