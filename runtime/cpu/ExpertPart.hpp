#pragma once

#include <cstddef>
#include <cstdint>

namespace splash::cpu {

// Rows of a routed expert on their way through its three products, and each step's arithmetic. The steps are cut into tasks for several
// threads: the inputs into panels of 16 rows, the products into items of 64 outputs (32 each of gate and up, or of down), the hidden
// outputs into the blocks of 128 that H128 mixes. Built for the M4 (Makefile): only MatrixUnits may call them.
struct ExpertPart {
  static constexpr uint32_t kHidden = 1536, kPicks = 16, kRows = 256, kOutputs = 64, kDownItems = kHidden / kOutputs, kBlock = 128;

  const uint32_t *picks = nullptr;
  const float *latents = nullptr;
  _Float16 *out = nullptr;
  uint32_t rows = 0, padded = 0;     // padded: to whole panels
  uint32_t width = 0, code = 0;      // the expert's hidden outputs, and its code in kCodes
  const __fp16 *scales = nullptr;    // [kHidden] of the inputs, [width] each of gate, up and the inputs of down, [kHidden] of the outputs
  const uint8_t *words = nullptr, *downWords = nullptr;
  // Panels of 16 rows, [inputs / 4][16][4]: the inputs of gate and up, and of down; the hidden outputs, [width][padded].
  int8_t *x = nullptr, *y = nullptr;
  float *hidden = nullptr;
  float step[kRows], downStep[kRows], peaks[kHidden / kBlock][kRows];   // a row's rounding steps; its largest hidden output of each block

  void read(const uint8_t *record);   // width to downWords, from the record's header
  [[nodiscard]] uint32_t items(bool down) const { return down ? kDownItems : width / 32; }
  [[nodiscard]] uint32_t inputs(bool down) const { return down ? width : kHidden; }

  void unpack(uint32_t item, bool down, int8_t *weights) const;                              // four panels of 16 outputs, as x and y
  void multiply(const int8_t *weights, bool down, int32_t *sums) const;                      // [kOutputs][padded], of down [padded][kOutputs]
  void inputPanel(uint32_t panel);                                                           // latents times scale, rounded
  void activate(const int32_t *sums, uint32_t item);                                         // silu(gate) * up
  void transform(uint32_t block);
  void downInputs();                                                                         // all of them, rounded
  void output(const int32_t *sums, uint32_t item) const;                                     // of 32 outputs, o at 4 (o mod 8) + o / 8, as e_out's
};

} // namespace splash::cpu
