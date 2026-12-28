#pragma once

#include "cpu/MatrixUnits.hpp"

#include <cstddef>
#include <cstdint>

namespace splash::cpu {

// The attention of a sparse layer's row over the tokens of its chosen groups (kernels/hy4/picked.metal), with the products on the matrix unit:
// 32 heads' queries with the tokens' codes, the softmax with a sink, and the weighted sums of the latents. Queries as whole numbers of 8 bits, with a
// step for a head's 512 numbers of the latent and one for the 64 of the rotary key; weights of 16, whose low halves the matrix unit takes and whose
// high ones, mostly 0, the core.
struct PickPart {
  static constexpr uint32_t kHeads = 32, kGroups = 512, kTokens = 4 * kGroups, kLatent = 512, kRope = 64, kPageTokens = 32;
  static constexpr uint32_t kHalf = 288;                                      // codes of a token in the keys, and as many in the values
  static constexpr uint32_t kBlock = 8, kBlocks = kGroups / kBlock;           // groups whose tokens' sums are made together
  static constexpr uint32_t kLines = (kLatent + kRope) / 16;                  // of 64 bytes, of a group: [16 inputs][4 tokens]
  static constexpr uint32_t kQueryHead = 256, kTurned = kQueryHead - kRope;   // a query, whose last numbers are the rotary part

  using Page = MatrixUnits::Sparse::Page;

  // A row under way. The tokens come in blocks of 32; of 16 of these, first the first token of each of four groups, then their second ones, ...
  struct alignas(128) Row {
    int8_t codes[kBlocks][kLines][kBlock][64];
    int16_t sums[2][kBlocks][kHeads][32];           // of the latent's products over 256, of the rotary key's over 32
    uint8_t weights[kGroups][kHeads][4];            // the low halves
    int32_t out[kHeads][kLatent];
    int8_t queries[(kLatent + kRope) / 4][kHeads][4];
    int16_t shares[kBlocks][kHeads][32];            // the weights
    float steps[2][kTokens];
    float stepOf[2][kHeads], unit[kHeads];          // of the queries' two parts, of the weighted sums
    struct High { uint16_t head, group; int8_t of[4]; } high[kHeads * kGroups];
    uint32_t highs;
  };

  // The row's codes from the pages of its groups, `list`, of which its own is the last there is, and its queries: half [kHeads][kLatent], already
  // multiplied by the keys' part of kv_b, and the turned ones [kHeads][kQueryHead]. The list and a Row lie in the pass's memory, where others may
  // write once a pass has failed: what is read there leads to no other place than a row's own.
  static void gather(const Page *pages, const uint32_t *list, uint32_t own, const _Float16 *latents, const _Float16 *turned, Row &);
  static void score(Row &);    // on the matrix unit
  // `seen`: of its tokens those before the first that the row does not see.
  static void soften(Row &, const float *sinks, uint32_t seen);
  static void weigh(Row &);    // on the matrix unit
  static void output(Row &, _Float16 *to);   // [kHeads][kLatent]
};

} // namespace splash::cpu
