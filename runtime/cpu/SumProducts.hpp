#pragma once

#include <cstddef>
#include <cstdint>

namespace splash::cpu {

// The products of some rows of x with 64 outputs' weights on the matrix unit of the calling thread's cluster, as whole numbers. Both come in
// panels, of 16 rows and of 16 outputs, [inputs / 4][16][4]. The rows are a multiple of 16; the sums lie as [64][rows], or by rows as [rows][64].
// Built for the M4 (Makefile).
void sumProducts(const int8_t *weights, const int8_t *x, size_t inputs, size_t rows, bool byRow, int32_t *sums);
// Those of halves, in panels [inputs / 2][16][2], as floats by rows: at half the rate.
void sumHalves(const int8_t *weights, const int8_t *x, size_t inputs, size_t rows, float *sums);

} // namespace splash::cpu
