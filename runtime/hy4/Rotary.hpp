#pragma once

#include "metal/kernels/hy4/hy4_abi.h"
#include <cmath>

namespace splash::hy4 {

// Inverse frequencies in FP32, sparse layers first, sliding layers second.
// Both the query rotations and the pooled index keys consume this table.
inline void fillRotaryFrequencies(float *f, float sparseTheta, float slidingTheta) {
  for (uint32_t t = 0; t < 2; ++t) {
    const float theta = t ? slidingTheta : sparseTheta;
    for (uint32_t i = 0; i < HY4_ROPE_DIMS / 2; ++i)
      f[t * HY4_ROPE_DIMS / 2 + i] =
          1.0F / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(HY4_ROPE_DIMS));
  }
}

} // namespace splash::hy4
