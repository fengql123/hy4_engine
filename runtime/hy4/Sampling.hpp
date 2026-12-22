#pragma once
#include "model/Model.hpp"
#include <random>
#include <unordered_map>

namespace splash::hy4 {
// Per-request state survives suspension and is independent of lane order.
struct Sampling {
    SamplingParameters params;
    std::mt19937_64 rng;
    std::unordered_map<uint32_t,uint32_t> counts;
    std::optional<ThinkingBudget> budget;
    std::vector<uint32_t> mask;
    uint32_t generated{}, closing{};
    void begin(const ModelRequest &r);
    uint32_t next(std::span<const float> logits);
};
} // namespace splash::hy4
