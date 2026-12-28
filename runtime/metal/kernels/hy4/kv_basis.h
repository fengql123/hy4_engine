#pragma once
#include <metal_stdlib>
using namespace metal;
// The signs of the basis a packing layer keeps its K/V in: y = H (s . x) / sqrt(D) on a latent (dimensions 0 to 511) and on its rotary
// key (512 to 575), H the Walsh-Hadamard matrix in its natural order.
constant uint kBasisSigns[18] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5cedc834u, 0x1082276bu, 0xf3a27251u, 0xf86c6a11u, 0xd0c18e95u, 0x2767f0b1u,
    0x53d27b7fu, 0x0347045bu, 0x5bf1827fu, 0x01886f09u, 0x28403002u, 0xc1d64ba4u, 0x0f335e36u, 0xf06ad7aeu, 0x9717877eu};
inline float basis_sign(uint d) { return (kBasisSigns[d / 32] >> (d % 32) & 1) ? -1.0f : 1.0f; }
