#pragma once

#include "model/WeightSource.hpp"

#include <array>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::format {
using Source = std::shared_ptr<model::WeightSource>;
// A class of weights: pair, n, window, multiplier, rotation, masks and factor (as a float's bits), what the kernels take (definitions()); and the exponent k
// by which its values before the factor times 2^k are whole numbers of 8 bits.
using Case = std::array<uint32_t, 9>;
using Pair = std::array<uint32_t, 2>;
using ExpertDescriptor = std::array<uint32_t, 8>;

// File-relative extents for the read stream. GPU addresses are relative to
// dataOffset(), then rebased in 32-bit words to the chosen cache slot.
struct Record {
  uint32_t width{}, size{};
  uint64_t offset{};
  uint32_t scaleBytes{}, gateBytes{}, upBytes{}, downBytes{};
  explicit operator bool() const { return size != 0; }
};

struct Layer {
  uint32_t index{}, hidden{};
  Source source;
  std::vector<Case> cases;
  std::vector<ExpertDescriptor> desc;
  std::vector<Pair> items;
  std::vector<Record> records;
  std::string definitions() const;
  uint32_t rebase(uint32_t id, uint64_t slot) const;
};

Layer readLayer(const Source &file);
} // namespace splash::format
