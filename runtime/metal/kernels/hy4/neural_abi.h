#pragma once
// Parameters of the GPU's steps around the products on the Neural Engine (w/hy4cd_neural.metal, hy4/Neural.cpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <cstdint>
using uint = uint32_t;
#endif
#include "hy4_abi.h"
#define HY4_NEURAL_SUM 16384.0f   // the Neural Engine's sums are those of the whole numbers over this
// `unit` of a product: what one of its sums stands for, before the row's step and the output scales.
struct Hy4NeuralWeights { uint inputs, outputs, segment, part; float scale; };      // scale: of the code values, to whole numbers
struct Hy4NeuralInputs { uint inputs, rows, matrices, segment, capacity; };
struct Hy4NeuralSums { uint rows, outputs, units, apart; float unit; };             // apart: from one unit's sums to the next's, in elements
struct Hy4NeuralQueries { uint rows, heads, turn; float unit; };
struct Hy4NeuralKeys { uint rows, outputs, part, apart, slot, mask; float unit; };
struct Hy4NeuralGated { float gate, up; Hy4NeuralInputs to; };                      // the units of the gate's and up's sums
struct Hy4NeuralMixed { uint rows, inputs, part, apart, segment, capacity, each; float unit; };   // each: inputs of an evaluation
struct Hy4NeuralWide { Hy4NeuralMixed gate; float up; };                            // the units of the gate's and up's sums
// n_between: the last product's sums and the unit of those that add to them, the streams, the next products' inputs, and whether the rows' stay too.
struct Hy4NeuralBetween { Hy4NeuralSums sums; float more; Hy4AdvanceParams streams; Hy4NeuralInputs to; uint keep; };
#define HY4_ROUTED_WIDTH 1536u   // of a routed expert's inputs and outputs
// A piece of a batch of routed experts: `rows` picks of one, from `first` on in the pass's sorted picks, at place `place` of the batch, whose pieces have
// room for `capacity` picks and `channels` hidden outputs. unit: what one of its products' sums stands for, before the row's step and the
// scales; middle: see whole_weights (w/hy4cd_experts.metal).
struct Hy4NeuralPiece { uint expert, first, rows, place, capacity, channels; float unit, middle; };
