// Derived from Splash (Apache-2.0): dev/tests/engine/engine_memory_plan_test.cpp at upstream commit d40c250f. Modified for the Hy4 engine.
#include "TestChecks.hpp"
#include "TestJson.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/StreamedMemoryPlan.hpp"
#include "TestModel.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>

using namespace splash;
using namespace splash::engine;

namespace {

using splash::test::require;

DeviceCapabilities device(uint64_t workingSet = 12 * kGiB) {
  DeviceCapabilities result;
  result.deviceName = "test";
  result.appleGpuFamily = 9;
  result.macosMajor = 26;
  result.macosMinor = 4;
  result.physicalMemoryBytes = 16 * kGiB;
  result.recommendedMaxWorkingSetBytes = workingSet;
  result.maxBufferLengthBytes = 8 * kGiB;
  result.maxThreadgroupMemoryBytes = 32 * 1024;
  result.maxThreadgroupWidth = 1024;
  result.hasUnifiedMemory = true;
  return result;
}

ModelMemoryProfile model() {
  return test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB);
}

// The pages the budget holds for one request's KV beside one lane's state,
// each with its tokens' lookup index on the host.
uint64_t budgetPages(const EngineMemoryBreakdown &budget) {
  return (budget.dynamicBudgetBytes - budget.laneStateBytes) /
         budget.kvPageBytes;
}

void testUnifiedElasticBudget() {
  EngineMemoryPlan plan = test::requireMemoryPlan(device(), model());
  const auto &budget = plan.breakdown();
  require(budget.kvPageTokens == 32 && budget.maximumBatchWidth == 4 &&
              budget.kvExtentPages == 128,
          "execution geometry did not reach memory planning");
  require(budget.fixedRuntimeBytes == model().fixedRuntimeBytes(),
          "active state was incorrectly precharged as fixed memory");
  require(budget.dynamicBudgetBytes ==
              budget.hardBudgetBytes - budget.fixedRuntimeBytes,
          "state and KV do not share one dynamic budget");
  require(budget.minimumDynamicBytes ==
                  budget.laneStateBytes + budget.kvExtentBytes &&
              budget.minimumRequiredBytes ==
                  budget.fixedRuntimeBytes + budget.minimumDynamicBytes,
          "minimum B1 plus the KV runway is incorrect");
  require(budget.kvCapacityPages % 128 == 0 && budget.kvCapacityPages >= 128 &&
              budget.kvCapacityPages == budgetPages(budget) - budgetPages(budget) % 128 &&
              budget.kvCapacityBytes ==
                  uint64_t{budget.kvCapacityPages} * budget.kvPageBytes &&
              budget.kvCapacityTokens == uint64_t{budget.kvCapacityPages} * 32,
          "one request's KV capacity is not the budget's whole extents");
  require(plan.maximumContextTokens() ==
              std::min<uint64_t>(model().maximumContextTokens,
                                 budget.kvCapacityTokens -
                                     model::ExecutionLimits::speculativeScratchTokens),
          "advertised context exceeds elastic KV capacity");
  const std::string json = test::jsonOf(plan);
  require(json.find("\"dynamic_budget_bytes\"") != std::string::npos &&
              json.find("\"kv_extent_pages\":128") != std::string::npos,
          "elastic state/KV budget is missing from memory status");
  require(json.find("\"working_set_margin_bytes\":" +
                    std::to_string(budget.workingSetMarginBytes)) !=
                  std::string::npos &&
              json.find("\"headroom_bytes\"") == std::string::npos,
          "memory status did not name the working-set margin");
}

void testBf16BudgetAndStatus() {
  auto profile = model();
  profile.targetKvLayout.format = kv::Format::BFloat16;
  const auto bf16 = test::requireMemoryPlan(device(), profile);
  const auto int8 = test::requireMemoryPlan(device(), model());
  const auto &budget = bf16.breakdown();
  require(budget.kvPageBytes == profile.targetKvLayout.bytesPerModelPage() &&
              budget.kvPageBytes > int8.breakdown().kvPageBytes &&
              budget.kvExtentPages ==
                  profile.targetKvLayout.extentPagesFor(budgetPages(budget)) &&
              budget.kvCapacityPages % budget.kvExtentPages == 0,
          "BF16 planning did not use its payload size and its pool's extent size");
  require(budget.kvCapacityBytes <= budget.dynamicBudgetBytes &&
              budget.kvCapacityPages < int8.breakdown().kvCapacityPages,
          "BF16 KV capacity exceeded the shared budget");
  const auto json = test::jsonOf(bf16);
  require(json.find("\"kv_format\":\"bf16\"") != std::string::npos &&
              json.find("\"kv_scale_value_bytes\"") == std::string::npos &&
              json.find("\"kv_quantization_bits\"") == std::string::npos,
          "BF16 memory status restated its format");
  const uint64_t minimum = budget.minimumRequiredBytes;
  require(!evaluateEngineMemoryPlan(device(), profile, minimum - 1).plan,
          "BF16 startup admitted less than its minimum footprint");
}

// The minimum holds the KV runway, the whole smallest extents that hold the
// pages startup warmup runs on: two of the 27B's 32-page BF16 extents.
void testMinimumHoldsTheWarmupRunway() {
  auto profile = model();
  profile.targetKvLayout.format = kv::Format::BFloat16;
  require(profile.targetKvLayout.minimumExtentPages() == 32,
          "the BF16 fixture's smallest extent changed");
  const EngineMemoryPlan plan = test::requireMemoryPlan(device(), profile);
  const auto &budget = plan.breakdown();
  require(budget.minimumDynamicBytes ==
              budget.laneStateBytes + 64 * budget.kvPageBytes,
          "the minimum does not hold the warmup runway");
  const auto refused =
      evaluateEngineMemoryPlan(device(), profile, budget.minimumRequiredBytes - 1);
  require(!refused.plan && refused.status.code == BudgetErrorCode::KvPoolDoesNotFit,
          "a budget short of the warmup runway was accepted");
}

// The pre-load fit check and the plan share one minimum: the fixed bytes,
// one lane's state and the KV runway.
void testMinimumRequiredBytesIsThePlans() {
  for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
    ModelMemoryProfile profile = model();
    profile.targetKvLayout.format = format;
    const EngineMemoryPlan plan = test::requireMemoryPlan(device(), profile);
    const EngineMemoryBreakdown &budget = plan.breakdown();
    require(minimumRequiredBytes(budget.fixedRuntimeBytes, budget.laneStateBytes, profile.targetKvLayout,
                                 budget.maximumBatchWidth) == budget.minimumRequiredBytes,
            "the minimum differs from the plan's");
  }
  require(!minimumRequiredBytes(std::numeric_limits<uint64_t>::max(), 1, model().targetKvLayout,
                                model::ExecutionLimits::defaultLanes),
          "an overflowing minimum was not refused");
}

void testUserCeilingAndFailure() {
  EngineMemoryPlan automatic = test::requireMemoryPlan(device(), model());
  const uint64_t ceiling =
      automatic.breakdown().minimumRequiredBytes + 64 * kMiB;
  EngineMemoryPlan limited =
      test::requireMemoryPlan(device(), model(), ceiling);
  require(limited.breakdown().hardBudgetBytes == ceiling,
          "explicit memory ceiling was ignored");
  require(test::requireMemoryPlan(device(), model(), 16 * kGiB)
                  .breakdown().hardBudgetBytes ==
              automatic.breakdown().hardBudgetBytes,
          "explicit memory ceiling overrode the safe working set");

  auto failed = evaluateEngineMemoryPlan(
      device(), model(), automatic.breakdown().minimumRequiredBytes - 1);
  require(!failed.plan &&
              failed.status.code == BudgetErrorCode::KvPoolDoesNotFit,
          "budget smaller than B1 plus one extent was accepted");
}

// A state's write to the disk tier stages through one state-sized buffer the
// plan sets aside beside the weights, so one lone request still reaches the
// advertised context.
void testDiskTierStateStagingIsBudgeted() {
  const EngineMemoryPlan without = test::requireMemoryPlan(device(), model());
  ModelMemoryProfile tiered = model();
  // One test-layout state (docs/server.md, SSD cache).
  const uint64_t staging = 187 * kMiB;
  tiered.footprint.stateStagingBytes = staging;
  const EngineMemoryPlan with = test::requireMemoryPlan(device(), tiered);
  const auto &budget = with.breakdown();
  require(without.breakdown().fixedRuntimeBytes + staging +
                  budget.laneStateBytes + budget.kvCapacityBytes <=
              budget.hardBudgetBytes,
          "the advertised context cannot be allocated beside the state staging buffer");
  require(with.maximumContextTokens() < without.maximumContextTokens(),
          "a budget-limited context did not shrink by the state staging buffer");
  require(budget.stateStagingBytes == staging &&
              budget.fixedRuntimeBytes ==
                  without.breakdown().fixedRuntimeBytes + staging,
          "state staging was not planned as fixed runtime memory");
  // A budget that fits everything but the staging buffer is refused by the
  // plan, not by a warmup allocation.
  const auto tight = evaluateEngineMemoryPlan(
      device(), tiered, without.breakdown().minimumRequiredBytes);
  require(!tight.plan &&
              tight.status.code == BudgetErrorCode::KvPoolDoesNotFit,
          "a budget without room for the state staging buffer was accepted");
  // The room the host held back of the streamed stores, none here, follows
  // the staging among the fixed parts.
  const std::string field = "\"state_staging_bytes\":" + std::to_string(staging);
  require(test::jsonOf(with).find(field + ",\"host_held_back_bytes\":0,\"fixed_runtime_bytes\"") !=
                  std::string::npos &&
              test::jsonOf(with).find(field + "}}") != std::string::npos &&
              budget.describe().find("SSD cache state staging: " +
                                     std::to_string(staging)) != std::string::npos,
          "state staging is missing from the memory plan status");
  require(without.breakdown().stateStagingBytes == 0 &&
              test::jsonOf(without).find("\"state_staging_bytes\":0,") !=
                  std::string::npos,
          "a plan without the disk tier reported state staging");
}

// The prefill FFN's Neural Engine split is fixed runtime memory of its own
// category, which the KV cache gives up, so the context it leaves is the
// plan's to state; the status and description report it.
void testNeuralEngineSplitIsBudgeted() {
  const EngineMemoryPlan without = test::requireMemoryPlan(device(), model());
  ModelMemoryProfile split = model();
  // test-layout's split at the M6's share (docs/internals.md, Neural Engine prefill).
  const uint64_t surfaces = 508 * kMiB;
  split.footprint.aneFfnBytes = surfaces;
  const EngineMemoryPlan with = test::requireMemoryPlan(device(), split);
  const auto &budget = with.breakdown();
  require(budget.aneFfnBytes == surfaces &&
              budget.fixedRuntimeBytes == without.breakdown().fixedRuntimeBytes + surfaces &&
              with.maximumContextTokens() < without.maximumContextTokens(),
          "the split was not planned as fixed runtime memory out of the KV cache");
  require(test::jsonOf(with).find("\"ane_ffn_bytes\":" + std::to_string(surfaces) +
                                   ",\"state_staging_bytes\"") != std::string::npos &&
              budget.describe().find("Neural Engine split: " + std::to_string(surfaces)) !=
                  std::string::npos &&
              test::jsonOf(without).find("\"ane_ffn_bytes\":0,") != std::string::npos,
          "the split is missing from the memory plan status");
}

// A streamed table's host memory (--ple-memory) is fixed runtime memory
// of its own category, which the KV cache gives up; the status and the
// description report it.
void testStreamedTableIsBudgeted() {
  const EngineMemoryPlan without = test::requireMemoryPlan(device(), model());
  ModelMemoryProfile streamed = model();
  const uint64_t cache = 2 * kGiB;
  streamed.footprint.streamedTableBytes = cache;
  const EngineMemoryPlan with = test::requireMemoryPlan(device(), streamed);
  const auto &budget = with.breakdown();
  require(budget.streamedTableBytes == cache &&
              budget.fixedRuntimeBytes == without.breakdown().fixedRuntimeBytes + cache &&
              with.maximumContextTokens() <= without.maximumContextTokens(),
          "a streamed table's cache was not planned as fixed runtime memory");
  require(test::jsonOf(with).find("\"streamed_table_bytes\":" + std::to_string(cache) + ",\"ane_ffn_bytes\"") !=
                  std::string::npos &&
              budget.describe().find("streamed table cache: " + std::to_string(cache)) != std::string::npos,
          "a streamed table's cache is missing from the memory plan status");
}

// The pipeline and runtime reserves are the model constants rather than part
// of a model's plan, and a model's plan without one of its arenas is refused.
void testReservesAreTheModelConstants() {
  const EngineMemoryPlan plan = test::requireMemoryPlan(device(), model());
  require(plan.breakdown().pipelineReserveBytes == model::kPipelineReserveBytes &&
              plan.breakdown().runtimeOverheadReserveBytes ==
                  model::kRuntimeOverheadReserveBytes,
          "the plan's reserves are not the model constants");
  ModelMemoryProfile withoutDecode = model();
  withoutDecode.footprint.runtime.sharedDecodePlannedAllocatedBytes = 0;
  const EngineMemoryPlanResult refused =
      evaluateEngineMemoryPlan(device(), withoutDecode, 0);
  require(!refused.plan &&
              refused.status.code == BudgetErrorCode::InvalidModelSpec &&
              refused.status.message == "shared_decode_bytes_required",
          "a model plan without its decode arena was accepted");
}

void testHardBudgetBoundaries() {
  require(EngineMemoryPolicy::hardBudgetBytes(12 * kGiB, 0, 16 * kGiB) == 11 * kGiB &&
              EngineMemoryPolicy::hardBudgetBytes(12 * kGiB, 8 * kGiB, 16 * kGiB) ==
                  8 * kGiB &&
              EngineMemoryPolicy::hardBudgetBytes(12 * kGiB, 16 * kGiB, 16 * kGiB) ==
                  11 * kGiB,
          "preflight ceiling disagrees with automatic or explicit policy");
  require(EngineMemoryPolicy::hardBudgetBytes(0, 0, 0) == 0 &&
              EngineMemoryPolicy::hardBudgetBytes(kGiB, 1, 16 * kGiB) == 0,
          "insufficient working set underflowed the preflight ceiling");
  constexpr uint64_t maximum = std::numeric_limits<uint64_t>::max();
  require(EngineMemoryPolicy::hardBudgetBytes(maximum, maximum, maximum) ==
              maximum - EngineMemoryPolicy::workingSetMarginBytes(maximum),
          "maximum working set overflowed the preflight ceiling");
}

// A recommendation raised past 90% of the Mac's memory (iogpu.wired_limit_mb, #735's 124,518 MiB on a 128 GB M5 Max)
// leaves the automatic budget at the Mac's memory less a tenth; an explicit --max-memory is the user's, capped by the
// recommendation alone. On the Macs measured (recommendations as Metal reports them, no raised limit), nothing
// changes: the budget is the recommendation less its margin.
void testTheAutomaticBudgetLeavesATenthUnwired() {
  constexpr uint64_t memory = 128 * kGiB, raised = 124'518ULL << 20;
  const uint64_t recommended = raised - EngineMemoryPolicy::workingSetMarginBytes(raised);
  require(EngineMemoryPolicy::hardBudgetBytes(raised, 0, memory) == memory - memory / 100 * 10,
          "the automatic budget of a Mac with a raised wired limit left less than a tenth of its memory unwired: " +
              std::to_string(EngineMemoryPolicy::hardBudgetBytes(raised, 0, memory)));
  require(EngineMemoryPolicy::hardBudgetBytes(raised, 120 * kGiB, memory) == recommended &&
              EngineMemoryPolicy::hardBudgetBytes(raised, 116 * kGiB, memory) == 116 * kGiB,
          "an explicit --max-memory was held to the unwired floor, or past the recommendation");
  struct Measured {
    const char *mac;
    uint64_t memory, recommendation;
  };
  constexpr Measured measured[] = {{"M4 16 GB", 16 * kGiB, 12'713'115'648},
                                   {"M6 24 GB", 24 * kGiB, 19'069'665'280},
                                   {"M5 Max 36 GB", 36 * kGiB, 30'150'672'384},
                                   {"M5 Pro 48 GB", 48 * kGiB, 40'200'896'512},
                                   {"M5 Pro 64 GB", 64 * kGiB, 55'662'788'608}};
  for (const Measured &each : measured)
    require(EngineMemoryPolicy::hardBudgetBytes(each.recommendation, 0, each.memory) ==
                each.recommendation - EngineMemoryPolicy::workingSetMarginBytes(each.recommendation),
            std::string("the unwired floor changed the budget of the ") + each.mac);
}

void testModelProvidedKvGeometry() {
  ModelMemoryProfile compact = model();
  compact.name = "compact-test-model";
  compact.targetKvLayout = {10, 2, 256};
  EngineMemoryPlan plan = test::requireMemoryPlan(device(), compact);
  const auto &budget = plan.breakdown();
  require(budget.kvPageTokens == 32 && budget.kvPageBytes == 332'800 &&
              budget.kvExtentPages ==
                  compact.targetKvLayout.extentPagesFor(budgetPages(budget)) &&
              budget.kvExtentPages % 256 == 0,
          "memory plan ignored model-provided Q8 geometry");
  require(test::jsonOf(plan).find("\"attention_layers\":10") !=
              std::string::npos &&
              test::jsonOf(plan).find("\"kv_heads\":2") !=
                  std::string::npos,
          "model-provided Q8 geometry is missing from status");
}

// The pool's extents leave the fewest of the budget's pages unused, the size
// nearest the 128 MiB target on a tie, and a budget below the smallest
// extent holds no pool.
void testExtentSizeFollowsThePool() {
  ModelMemoryProfile compact = model();
  compact.targetKvLayout = {10, 2, 256};
  const EngineMemoryBreakdown reference =
      test::requireMemoryPlan(device(), compact).breakdown();
  const auto planFor = [&](uint64_t pages) {
    return evaluateEngineMemoryPlan(
        device(), compact,
        reference.fixedRuntimeBytes + reference.laneStateBytes +
            pages * reference.kvPageBytes);
  };
  for (const auto [pages, extent] :
       std::array<std::array<uint64_t, 2>, 4>{{{10'240, 512}, {10'496, 256},
                                              {10'751, 256}, {511, 256}}}) {
    const auto result = planFor(pages);
    require(result.plan && result.plan->breakdown().kvExtentPages == extent &&
                result.plan->breakdown().kvCapacityPages == pages - pages % extent &&
                result.plan->breakdown().kvExtentBytes == extent * 332'800,
            "the extent size does not leave the fewest pool pages over");
  }
  const auto tooSmall = planFor(255);
  require(!tooSmall.plan && tooSmall.status.code == BudgetErrorCode::KvPoolDoesNotFit &&
              tooSmall.status.breakdown.minimumDynamicBytes ==
                  reference.laneStateBytes + 256 * 332'800,
          "a budget below the smallest extent was accepted");
}

// A disk bound below the resident context leaves the resident context, and
// names what bounds the maximum.
void testContextBoundNames() {
  require(ContextBounds{.window = 262'144, .resident = 300'000}.bound() == std::string_view("model") &&
              ContextBounds{.window = 262'144, .resident = 100'000}.bound() == std::string_view("memory") &&
              ContextBounds{.window = 1'010'000, .resident = 60'000, .spilled = 1'010'000, .disk = 400'000}.bound() ==
                  std::string_view("disk") &&
              ContextBounds{.window = 1'010'000, .resident = 60'000, .spilled = 500'000, .disk = 900'000}.bound() ==
                  std::string_view("memory") &&
              ContextBounds{.window = 1'010'000, .resident = 60'000, .spilled = 500'000, .disk = 9'000}
                      .maximum() == 60'000,
          "the context bound is misnamed");
}

// Hy4-flash's KV as hy4::pagesFor lays it out: 42 layers of one int8 head, 12 of them with full attention and an index, the
// others behind a window of 512 tokens, and the pages behind it packed to 4 bits.
kv::Layout hy4Layout() {
  kv::Layout layout;
  layout.attentionLayers = 42;
  layout.kvHeads = 1;
  layout.headDimension = 288;
  layout.format = kv::Format::Int8;
  layout.valuesTokenMajor = true;
  layout.windowTokens = 512;
  layout.indexedLayers = 0xFFF;
  layout.windowedLayers = ((uint64_t{1} << layout.attentionLayers) - 1) & ~layout.indexedLayers;
  layout.indexDimension = 128;
  layout.packedSlim = true;
  return layout;
}

// What the plan gives Hy4's experts under the limits of a 24, a 36 and a 48 GB Mac: all but the KV of one context, of which
// 85% are their floor, or all of them where that leaves the context its KV. A size is theirs exactly.
void testHy4ExpertsTakeWhatOneContextLeaves() {
  constexpr uint64_t all = 35'171'434'496, least = 1'341'423'616, rest = 5'288'148'992;
  const kv::Layout layout = hy4Layout();
  const uint32_t extentPages = layout.minimumExtentPages();
  const uint64_t extent = uint64_t{extentPages} * layout.bytesPerModelPage();
  require(layout.valid() && extentPages == 128 && extent == 103'612'416, "Hy4's KV extent changed");
  const auto planned = [&](uint64_t budget, uint32_t context, StreamedSetting setting = {}) {
    StreamedMemoryInputs in;
    in.hardBudgetBytes = budget;
    in.fixedBytes = rest + extent;
    in.kvLayout = layout;
    in.windowTokens = in.requestedContextTokens = context;
    in.experts = {all, least, setting};
    return planStreamedMemory(in);
  };
  for (const uint64_t gib : {19, 31, 36})
    for (const uint32_t context : {65'536u, 200'000u, 262'144u}) {
      const std::string what = std::to_string(gib) + " GiB, a context of " + std::to_string(context) + " tokens";
      const StreamedMemoryResult result = planned(gib * kGiB, context);
      require(result.plan && result.plan->expertBytes > least && result.plan->expertBytes < all, what + ": not streamed");
      require(!result.plan->expertFloorBytes && result.plan->expertFloorShare == 0.85, what + ": another floor");
      // Full: the window, the first four pages, two commands' and the open one.
      const uint64_t pages = (context + model::ExecutionLimits::speculativeScratchTokens + kv::kPageTokens - 1) / kv::kPageTokens;
      const uint64_t needed = kvPagesBytes(layout, pages, 16 + 4 + 2 * 64 + 1, extentPages);
      const uint64_t room = gib * kGiB - rest - result.plan->expertBytes;
      require(room >= needed && room - needed < extent, what + ": the KV's room is not one context's");
    }
  for (const uint32_t context : {65'536u, 262'144u})
    require(planned(43 * kGiB, context).plan.value().expertBytes == 0, "43 GiB do not hold every expert");
  const StreamedMemoryResult sized = planned(31 * kGiB, 65'536, {StreamedSetting::Mode::Size, 8 * kGiB});
  require(sized.plan && sized.plan->expertBytes == 8 * kGiB && sized.plan->expertFloorBytes == 8 * kGiB,
          "a size of --expert-memory is not the store's cap and floor");
  const StreamedMemoryResult small = planned(31 * kGiB, 65'536, {StreamedSetting::Mode::Size, kGiB});
  require(!small.plan && small.error.starts_with("--expert-memory of 1024 MiB is less than its smallest store"),
          "a store smaller than a layer was planned");
  const StreamedMemoryResult refused = planned(6 * kGiB, 65'536);
  require(!refused.plan && refused.requiredBytes > 6 * kGiB, "a budget below the floors was planned");
}

} // namespace

void testDeviceValidationNamesTheMacosFloor() {
  require(!device().validationError(),
          "the reference device reported a validation error");
  DeviceCapabilities older = device();
  older.macosMinor = 3;
  require(older.validationError().value_or("") == "macos_26_4_required",
          "macOS 26.3 was not refused with the macOS reason");
  // The operating system is checked before the device.
  older.appleGpuFamily = 8;
  require(older.validationError().value_or("") == "macos_26_4_required",
          "an older macOS did not take precedence over the device's reason");
  require(older.macosVersion() == "26.3.0",
          "the macOS version string is not major.minor.patch");
  DeviceCapabilities unknown = device();
  unknown.macosMajor = 0;
  unknown.macosMinor = 0;
  require(unknown.validationError().value_or("") == "macos_26_4_required",
          "an unknown macOS version was accepted");
  DeviceCapabilities newer = device();
  newer.macosMajor = 27;
  newer.macosMinor = 0;
  require(!newer.validationError(), "a newer macOS major was refused");
}

// The widest kernels dispatch threadgroups of 1024 threads.
void testDeviceValidationNamesTheThreadgroupWidth() {
  DeviceCapabilities narrow = device();
  narrow.maxThreadgroupWidth = 512;
  require(narrow.validationError().value_or("") ==
              "threadgroup_width_below_1024",
          "512-thread threadgroups were not refused for their width");
}

void testDeviceValidationMessageNamesWhatTheMacHas() {
  require(!device().validationMessage(),
          "the reference device has a validation message");
  const std::string needs =
      "Splash needs Apple GPU family 9 or newer (M3 or later) on macOS 26.4 "
      "or newer; this Mac has ";
  DeviceCapabilities m2 = device();
  m2.deviceName = "Apple M2 Max";
  m2.appleGpuFamily = 8;
  m2.macosPatch = 1;
  require(m2.validationMessage().value_or("") ==
              needs + "Apple M2 Max (Apple GPU family 8) on macOS 26.4.1 "
                      "(apple_gpu_family_9_required)",
          "a family-8 GPU was not named against the family required");
  DeviceCapabilities older = device();
  older.macosMinor = 3;
  require(older.validationMessage().value_or("") ==
              needs + "test (Apple GPU family 9) on macOS 26.3.0 "
                      "(macos_26_4_required)",
          "an older macOS was not named against the macOS required");
}

int main() {
  try {
    testHy4ExpertsTakeWhatOneContextLeaves();
    testUnifiedElasticBudget();
    testBf16BudgetAndStatus();
    testMinimumHoldsTheWarmupRunway();
    testMinimumRequiredBytesIsThePlans();
    testUserCeilingAndFailure();
    testDiskTierStateStagingIsBudgeted();
    testNeuralEngineSplitIsBudgeted();
    testStreamedTableIsBudgeted();
    testReservesAreTheModelConstants();
    testHardBudgetBoundaries();
    testTheAutomaticBudgetLeavesATenthUnwired();
    testModelProvidedKvGeometry();
    testExtentSizeFollowsThePool();
    testContextBoundNames();
    testDeviceValidationNamesTheMacosFloor();
    testDeviceValidationNamesTheThreadgroupWidth();
    testDeviceValidationMessageNamesWhatTheMacHas();
    std::cout << "elastic memory plan tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "elastic memory plan tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
