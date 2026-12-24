#pragma once
#include "metal/kernels/hy4/draw.h"
#include "model/Model.hpp"
#include <optional>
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
    // How the GPU draws the token at place `at` of the sequence (draw.h), if the request takes one of the whole softmax or
    // the best: no penalty, no mask, no cut of the distribution.
    std::optional<Hy4Draw> draw(uint32_t at) const;
    // The next token: the one the GPU drew, or the one of place `at` drawn here from the row's logits.
    uint32_t take(uint32_t drawn);
    uint32_t next(std::span<const float> logits,uint32_t at);
private:
    uint32_t count(uint32_t token);
};
} // namespace splash::hy4
