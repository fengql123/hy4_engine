#pragma once

#include <cstddef>
#include <cstdint>

namespace splash::cpu {

// The indexer of a sparse layer (kernels/hy4/hy4_index.metal) for the matrix unit. What a row gives a group of four tokens is the sum over its heads
// of a share times the product of the head's query with the group's key, where that is positive. Queries and keys as whole numbers of 8 bits, each
// with a step of its own.
struct IndexPart {
  static constexpr uint32_t kHeads = 16, kWidth = 128, kList = 512, kPageGroups = 8;
  static constexpr uint32_t kPanel = 64;   // groups whose keys lie together
  static constexpr size_t kPanelBytes = size_t{kPanel} * kWidth, kRowBytes = size_t{kHeads} * kWidth, kPanelSums = size_t{kPanel} * kHeads;

  // The keys of at most kPanel groups, bf16 [kPageGroups][kWidth] of each page, to [kWidth / 4][kPanel][4], and their steps.
  static void keys(const uint16_t *const *pages, uint32_t groups, int8_t *to, float *steps);
  // A row's queries, bf16 [kHeads][kWidth], to [kWidth / 4][kHeads][4], and its shares times their steps, relative to the largest of these.
  static void queries(const uint16_t *from, const uint16_t *shares, int8_t *to, _Float16 *weights);
  // On the matrix unit: the products over 32, [panels][kHeads][kPanel], and 0 for negative ones.
  static void multiply(const int8_t *queries, const int8_t *keys, size_t panels, uint16_t *sums);
  // What the row gives the groups, but for the keys' steps and a factor of the row.
  static void weigh(const uint16_t *sums, uint32_t panels, const _Float16 *weights, float *scores);
  // The kList - 1 groups with the largest scores times steps, ascending, and behind them the row's own, which is the one after all these. Of equal
  // ones the first. Needs the scores' memory, and as much again and half as much in `room`, all up to the next multiple of 16 groups. If others write
  // there meanwhile, in a pass that has failed, the list is of any groups before the row's own.
  static void choose(float *scores, const float *steps, uint32_t groups, float *room, uint32_t *list);
};

} // namespace splash::cpu
