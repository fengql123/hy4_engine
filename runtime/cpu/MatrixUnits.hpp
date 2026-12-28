#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::cpu {

// The processor's matrix units (SME2), one of which every cluster of performance cores has, and the threads that feed them, for four kinds of jobs:
// routed experts, products with fixed matrices, rows of a sparse layer, and token history. Jobs may be handed over at any time, those of a sparse
// layer one after the other's end. Those of the first two kinds are done in that order; token history is needed much later and has the units while
// they have nothing else to do. The same job gives the same bits, whichever threads took part, in whatever order.
class MatrixUnits final {
public:
  static constexpr uint32_t kHidden = 1536, kPicks = 16;
  // An expert and its rows: their outputs from its packed record, all steps of e_in, e_act, e_had and e_out (kernels/w/hy4cd_experts.metal), but with
  // the inputs of both products rounded to 8 bits with a step for each row.
  struct Piece {
    const uint8_t *record;   // from its first byte, as it lies in the expert store
    const uint32_t *picks;   // row * kPicks + k of each row
    uint32_t rows;
  };
  // Rows of a product with a fixed matrix, both in whole numbers of 8 bits, as the Neural Engine computes it (hy4/Neural.hpp):
  // y [rows][outputs] = the sum over s and i of x [s * xNext + row * inputs + i] * w [(s * inputs + i) * outputs + o], over 16384 and rounded once.
  struct Product {
    const int8_t *x;
    size_t xNext;
    const int8_t *w;
    _Float16 *y;
    uint32_t rows, inputs, segments, outputs;   // inputs: of one of the segments, a multiple of 32, at most 8192 in all; outputs: a multiple of 64
  };
  // Rows of token history (hy4/Target.cpp, addTokenHistory): each of a row's heads is brought to the size of its norm's weights, and the row
  // multiplied by the matrices of four keys and a value, all in halves, whose sums are floats. The results are not normed yet: of the keys whole
  // numbers of 8 bits with a step for each 64 of a row's, of the value halves.
  struct History {
    static constexpr uint32_t kHeads = 16, kHead = 96, kInputs = kHeads * kHead, kOutputs = 3072, kKeys = 4;
    const uint16_t *x;                                  // bf16 [rows][kHeads][kHead]
    const float *norms;                                 // [kHeads][kHead]
    float eps;                                          // of these norms
    std::array<const uint16_t *, kKeys + 1> w, bias;    // bf16 [kOutputs][kInputs] and [kOutputs], the value's last
    int8_t *keys;                                       // [rows][kKeys][kOutputs]
    _Float16 *steps;                                    // [kKeys][kOutputs / 64][capacity]
    _Float16 *values;                                   // [rows][kOutputs]
    uint32_t rows, capacity;
  };

  // The last rows of a prompt pass in a sparse layer (hy4/Target.cpp, passIndexer and latentAttention), of one request: what they choose to attend,
  // and of the last ones of these the attention, both but for rounding to 8 bits as the GPU computes them.
  struct Sparse {
    // The tokens of a page as the cache holds them: whole numbers of 8 bits [32][288] in the keys and in the values, together 512 of the latent and
    // 64 of the rotary key, and the steps of both parts [32].
    struct Page { const int8_t *keys = nullptr, *values = nullptr; const float *latent = nullptr, *rope = nullptr; };
    uint32_t position = 0, rows = 0;                          // the token of the pass's first row; the pass's rows
    uint32_t choose = 0, attend = 0;                          // the first row that chooses here, and the first of these that attends here
    const uint16_t *queries = nullptr, *shares = nullptr;     // of the indexer, bf16 [rows][16][128] and [rows][16]
    std::vector<const uint16_t *> keys;                       // bf16 [8][128] of each page: a group of four tokens each
    uint32_t *lists = nullptr;                                // [rows][512], as hy4_index_select writes them
    std::vector<uint32_t> marks;                              // rows, ascending up to all of them:
    std::function<void(uint32_t)> chosen;                     // called with 0, 1, ... when the rows before that mark have their lists
    // For the attention, from attend() on:
    const _Float16 *latents = nullptr, *turned = nullptr;     // the queries [rows - attend][32], [512] into the latent and [256] as they were
    std::vector<Page> pages;
    const float *sinks = nullptr;
    _Float16 *out = nullptr;                                  // the weighted latents [rows - attend][32][512]
    std::vector<uint32_t> ends;                               // of the rows that attend here, up to all; none if there are none
    std::function<void(uint32_t)> attended;                   // as `chosen`
    std::span<std::byte> room;                                // memory for the while
  };

  [[nodiscard]] static bool available();
  // One thread a cluster multiplies, the others unpack weights and compute what lies between the products. 0: one fewer than there are
  // performance cores, which leaves one to the engine's own threads.
  explicit MatrixUnits(uint32_t threads = 0);
  ~MatrixUnits();
  MatrixUnits(const MatrixUnits &) = delete;
  MatrixUnits &operator=(const MatrixUnits &) = delete;

  // All return at once; `done` is called on one of the threads when the job's last output is written. Until then the memory behind the pointers must
  // stay as it is.
  // Computes out [pick][kHidden], in the places of e_out, for every pick of the pieces from latents [row][kHidden].
  void start(std::span<const Piece> pieces, const float *latents, _Float16 *out, std::function<void()> done);
  void start(std::span<const Product> products, std::function<void()> done);
  // In steps of 0.05 ms, none of which begins while a job of the other kinds is there.
  void start(const History &, std::function<void()> done);
  // The last job of this kind has called all it had to. Its rows' attention begins once attend() is called.
  void start(Sparse);
  void attend();
  void endSparse();   // waits for the last job's end; an attention that was not asked for is left out
  // The memory for so many rows that choose, the last of which has so many groups before its own.
  [[nodiscard]] static size_t sparseRoom(uint32_t rows, uint32_t groups);

  // Readies the threads for the first of a series of jobs, 20 ms ahead: they sleep when none has come for 0.2 s, and once asleep they are
  // slow to get back to the performance cores. Until then they wait on those cores, at little power.
  bool wake();   // whether they were awake

  // For a planner: how long both units together need for `rows` rows of an expert of width K whose code has n bits for 16 weights, and for a
  // product. A job takes the sum over what it has.
  [[nodiscard]] static double milliseconds(uint32_t rows, uint32_t width, uint32_t n);
  [[nodiscard]] static double milliseconds(const Product &);

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace splash::cpu
