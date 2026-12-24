#pragma once

#include <cstdint>
#include <vector>
#include <string_view>

namespace splash::hy4 {

// Architecture identity. The loader fills dimensions from the tensor and
// expert directories before admitting a model to the scheduler.
inline constexpr char historyModule[] = "e" "n" "gram";
struct Descriptor final {
  static constexpr std::string_view weight = "hy4-flash-packed";
  static constexpr std::string_view manifestSha256 =
      "332bb9e8b9bed863e04def94193512acc9c8a08f673a6b2b30611e22caa639c9";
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
