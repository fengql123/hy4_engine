#pragma once

#include "cpu/MatrixUnits.hpp"

namespace splash::cpu {

// Rows of a product, and each step's arithmetic, cut into tasks as an ExpertPart is: the inputs into panels of 16 rows, the product into items of
// kItem outputs, of which two make a run: they share the cache's lines.
struct RowsPart {
  static constexpr uint32_t kItem = 64, kRun = 2;

  int8_t *panels = nullptr;   // the rows' inputs, 16 rows each (cpu/Panels.hpp)

  virtual void inputPanel(uint32_t panel) const = 0;
  // The weights of an item or of a run, each item's as four panels of 16 outputs, like the inputs'. Hurried, it is done sooner but slows the
  // matrix unit down.
  virtual void unpack(uint32_t item, uint32_t count, int8_t *const *weights, bool hurried) const = 0;
  virtual void multiply(const int8_t *weights, uint32_t panel, uint32_t end, int32_t *sums) const = 0;   // the rows of panels, from an even one on
  virtual void output(const int32_t *sums, uint32_t item) const = 0;                                     // from sums [rows][kItem]

protected:
  ~RowsPart() = default;
};

// At most kRows rows of a product with a fixed matrix.
struct ProductPart : MatrixUnits::Product, RowsPart {
  static constexpr uint32_t kRows = 512, kInputs = 8192;

  [[nodiscard]] uint32_t allInputs() const { return inputs * segments; }
  void inputPanel(uint32_t panel) const override;
  void unpack(uint32_t item, uint32_t count, int8_t *const *weights, bool hurried) const override;
  void multiply(const int8_t *weights, uint32_t panel, uint32_t end, int32_t *sums) const override;
  void output(const int32_t *sums, uint32_t item) const override;
};

} // namespace splash::cpu
