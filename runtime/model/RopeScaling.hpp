// Derived from Splash (Apache-2.0): runtime/model/RopeScaling.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>

namespace splash::model {

struct RopeScaling final {
  double factor = 1.0;
  // The window YaRN stretches, original_max_position_embeddings; zero
  // without YaRN.
  uint32_t originalContextTokens = 0;

  [[nodiscard]] bool yarn() const noexcept { return factor != 1.0; }
  [[nodiscard]] float attentionFactor() const noexcept {
    return yarn() ? static_cast<float>(0.1 * std::log(factor) + 1.0) : 1.0F;
  }
  bool operator==(const RopeScaling &) const = default;
};

// The inverse frequencies of `pairs` rotated pairs of base `theta`, each
// theta^(-i / pairs), as YaRN scales them where `scaling` asks for it.
inline void rotaryInverseFrequencies(float theta, uint32_t pairs, const RopeScaling &scaling,
                                     std::span<float> frequencies) {
  if (!pairs || frequencies.size() < pairs)
    throw std::invalid_argument("invalid rotary inverse frequency table");
  for (uint32_t pair = 0; pair < pairs; ++pair)
    frequencies[pair] = std::pow(theta, -static_cast<float>(pair) / pairs);
  if (!scaling.yarn())
    return;
  if (!(scaling.factor > 1.0) || !scaling.originalContextTokens)
    throw std::invalid_argument("invalid YaRN scaling");
  // The correction range over the rotated dimensions, from the rotations
  // the native window holds at each wavelength, and the linear ramp across
  // it over the pairs.
  const double dimensions = 2.0 * pairs;
  const auto correction = [&](double rotations) {
    return dimensions *
           std::log(scaling.originalContextTokens / (rotations * 2.0 * std::numbers::pi)) /
           (2.0 * std::log(double{theta}));
  };
  const double low = std::max(std::floor(correction(32.0)), 0.0);
  double high = std::min(std::ceil(correction(1.0)), dimensions - 1.0);
  if (low == high)
    high += 0.001;
  for (uint32_t pair = 0; pair < pairs; ++pair) {
    const float ramp = std::clamp(static_cast<float>((static_cast<double>(pair) - low) / (high - low)), 0.0F, 1.0F);
    const float extrapolation = frequencies[pair];
    const float interpolation = extrapolation / static_cast<float>(scaling.factor);
    frequencies[pair] = interpolation * ramp + extrapolation * (1.0F - ramp);
  }
}

} // namespace splash::model
