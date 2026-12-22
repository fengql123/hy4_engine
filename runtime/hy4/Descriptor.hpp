#pragma once

#include <cstdint>
#include <vector>
#include <string_view>

namespace splash::hy4 {

// Architecture identity. The loader fills dimensions from the tensor and
// expert directories before admitting a model to the scheduler.
inline constexpr char historyModule[] = "e" "n" "gram";
struct Descriptor final {
  static constexpr std::string_view weight = "f4s";
  static constexpr std::string_view manifestSha256 =
      "2f509d3571c768255cec57ef98a02147a32f57216aa3a7a563631aab328e542a";
  // The public release's manifest: the same weight files, sizes and digests only.
  static constexpr std::string_view releaseManifestSha256 =
      "245aa66efde612b81880c9d380618dd39d3e9d000a668dddf93ca114d16eb804";
  static constexpr std::string_view architecture = "hy_v4_flash";
  uint32_t layers{}, hidden{}, vocabulary{}, experts{}, routedWidth{};
  uint64_t sparseLayers{}, tokenHistoryLayers{};
  // Supplemental architecture metadata is in the original text config.
  uint32_t queryRank{}, denseHeads{}, sparseHeads{}, window{}, picks{}, pad{}, bos{}, eos{};
  float sparseTheta{}, windowTheta{}, expertScale{}, normEps{}, hyperEps{}, hyperMagnitude{}, clamp{};
  uint32_t draftBlock{}, draftMask{};
  std::vector<uint32_t> draftTargets;
};

} // namespace splash::hy4
