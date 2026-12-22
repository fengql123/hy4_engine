// Derived from Splash (Apache-2.0): runtime/ops/KernelSelection.cpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#include "device/KernelSelection.hpp"

namespace splash::ops {
namespace {
// M4 Pro, 20 GPU cores. The pass log checks the frozen F4s arithmetic.
// Proposal costs are inherited measurements, before the F4s baseline.
constexpr metal::WeightPolicy apple9{
    false,16,8,128,8192,8,4,16,64,64,512,true,true,true,{9,17,16,true},
    false,false,false,true,true, true,true,true,16};
constexpr DraftCosts prices{34.3729,10.913,63.4239,47.8403,
                            {47.8403+12.2098,68.7394,89.9527,98.3748,105.3992,118.2323}};

constexpr KernelCalibration row(GpuClass gpu, uint32_t lo, uint32_t hi, std::string_view status) {
  return {gpu,lo,hi,status,"M4 Pro","M4 Pro",
          "M4 Pro","M4 Pro",
          "M4 Pro",apple9,hy4::DraftMode::Priced,prices,
          {true,32768,4096,"M4 Pro"}};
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

hy4::DraftMode defaultDraftMode(const DeviceCapabilities &device) noexcept {
  return KernelCalibration::of(device).draft;
}

const DraftCosts &draftCosts(const DeviceCapabilities &device) noexcept {
  return KernelCalibration::of(device).costs;
}

} // namespace splash::ops

namespace splash::metal {
WeightPolicy WeightPolicy::select(const DeviceCapabilities &device,bool enableInteger) {
    auto policy=ops::KernelCalibration::of(device).weights;
    policy.integerPrefill &= enableInteger;
    if (const char *v=std::getenv("HY4_KVB_DIRECT"))
      policy.directKV=std::string_view(v)=="1";
    if (const char *v=std::getenv("HY4_VERIFY_MMA")) {
      policy.verifyByShape=std::string_view(v)=="shape";
      policy.verifyMatrix=policy.verifyByShape || std::string_view(v)=="8";
    }
    if (const char *v=std::getenv("HY4_VERIFY_TC16"))
      policy.splitAttentionRows=std::string_view(v)=="1"?16:8;
    if (const char *flag=std::getenv("HY4_ARITHMETIC"); flag && std::string_view(flag)=="splash")
      policy.matrixRouter=policy.verifyMatrix=false;
    if (const char *flag=std::getenv("HY4_GATHER_BLOCKS"))
      policy.gatherBlocks=std::string_view(flag)=="1";
    if (const char *flag=std::getenv("HY4_SHARED_MIX"))
      policy.sharedMix=std::string_view(flag)=="1";
    if (const char *flag=std::getenv("HY4_EXPERT_16"))
      policy.pairFragments=std::string_view(flag)=="1";
    if (const char *flag=std::getenv("HY4_EXPERT_FOLD"))
      policy.foldExpert=std::string_view(flag)=="1";
    if (const char *flag=std::getenv("HY4_MLA_TILES")) {
      auto mode=std::string_view(flag);
      policy.matrixRouter=mode=="ref" || mode=="edge";
      if (!policy.matrixRouter) policy.projection.matrixEdge=0;
      if (mode=="edge") {
        policy.projection.matrixEdge=policy.narrowLate+1;
        policy.projection.linearEdge=policy.narrowEarly+1;
      }
    }
    // R11 width switches (benchmark and tuning): the late layers' narrow
    // expert product up to 16 rows, the vector trunk for 9-16 rows, and the
    // first row count of the matrix latent projections.
    if (const char *v=std::getenv("HY4_NARROW_LATE")) {
      const uint32_t n=uint32_t(std::strtoul(v,nullptr,10));
      if (n<8 || n>64) std::terminate();
      policy.narrowLate=n;
    }
    if (const char *v=std::getenv("HY4_WIDE_VECTOR"))
      policy.wideVector=std::string_view(v)=="1";
    if (const char *v=std::getenv("HY4_ROUTER_FROM"))  // first matrix-router row count; 16 restores the old choice
      policy.routerFrom=std::max<uint32_t>(1,uint32_t(std::strtoul(v,nullptr,10)));
    if (const char *v=std::getenv("HY4_KVB_ROWS"))  // first decode row count on t_kvb_mma; 0 off
      policy.kvbRows=uint32_t(std::strtoul(v,nullptr,10));
    if (const char *v=std::getenv("HY4_KVB_FRAG")) {  // 0 t_kvb_mma, 1 t_kvb_mmd at heights 8 / 16
      policy.kvbFrag=uint32_t(std::strtoul(v,nullptr,10));
      if (policy.kvbFrag>1) throw std::invalid_argument("HY4_KVB_FRAG must be 0 or 1");
    }
    if (const char *v=std::getenv("HY4_TRUNK_TG"))  // TRUNK: threadgroup target of <= 16-row matrix trunk tiles; 0 off
      policy.trunkGroups=uint32_t(std::strtoul(v,nullptr,10));
    if (const char *v=std::getenv("HY4_TRUNK_CHAINS")) {  // TRUNK: t_xmmb accumulator sets and unroll (SU); 0 off
      const uint32_t c=uint32_t(std::strtoul(v,nullptr,10));
      if (c!=0 && c!=12 && c!=14 && c!=18 && c!=21 && c!=22 && c!=42 && c!=24) std::terminate();
      policy.trunkChains=c;
    }
    if (const char *v=std::getenv("HY4_TRUNK_STEP"))  // 8 restores the 16/24/32-row trunk tiles
      policy.trunkStep=uint32_t(std::strtoul(v,nullptr,10));
    if (const char *v=std::getenv("HY4_TRUNK_TAIL"))  // most tail rows a trunk tile runs as vectors (0-6)
      policy.trunkTail=std::min<uint32_t>(6,uint32_t(std::strtoul(v,nullptr,10)));
    if (const char *v=std::getenv("HY4_TALL_TRUNK"))
      policy.tallTrunk=std::string_view(v)=="1";
    if (const char *v=std::getenv("HY4_LINEAR_EDGE"))
      policy.projection.linearEdge=uint32_t(std::strtoul(v,nullptr,10));
    if (const char *v=std::getenv("HY4_WIDE_BATCH"))
      policy.projection.wideBatch=std::string_view(v)=="1";
    if (const char *v=std::getenv("HY4_PAD_ODD"))
      policy.projection.padOdd=std::string_view(v)=="1";
    if (const char *v=std::getenv("HY4_MATRIX_EDGE"))
      policy.projection.matrixEdge=uint32_t(std::strtoul(v,nullptr,10));
    policy.fixedStripSplits=!policy.matrixRouter && policy.prefillRows>policy.stripRows;
    if (const char *flag=std::getenv("HY4_FIXED_REDUCTION"))
      policy.fixedStripSplits=std::string_view(flag)=="1";
    return policy;
  }
} // namespace splash::metal
