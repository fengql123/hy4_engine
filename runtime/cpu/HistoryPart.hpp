#pragma once

#include "cpu/ProductPart.hpp"

namespace splash::cpu {

// At most kRows rows of token history, cut into tasks as a ProductPart is: the rows' norms and panels, then the products, the keys' items first.
struct HistoryPart : MatrixUnits::History, RowsPart {
  static constexpr uint32_t kRows = 512, kOf = kOutputs / kItem, kItems = (kKeys + 1) * kOf;   // items of a matrix, of all five
  static constexpr size_t kPanel = size_t{16} * kInputs * 2;   // bytes of a panel, of rows or of outputs

  void inputPanel(uint32_t panel) const override;
  void unpack(uint32_t item, uint32_t count, int8_t *const *weights, bool hurried) const override;
  void multiply(const int8_t *weights, uint32_t panel, uint32_t end, int32_t *sums) const override;
  void output(const int32_t *sums, uint32_t item) const override;
};

} // namespace splash::cpu
