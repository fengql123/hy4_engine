#pragma once

#include "cpu/IndexPart.hpp"
#include "cpu/Lock.hpp"
#include "cpu/MatrixUnits.hpp"
#include "cpu/PickPart.hpp"

#include <atomic>
#include <vector>

namespace splash::cpu {

// A MatrixUnits::Sparse in pieces that hand on to each other: a row's scores are multiplied, weighed and chosen from; then its tokens are gathered,
// scored, weighed and added up. The threads of a cluster keep a few rows under way for its matrix unit, in its cache.
class SparseRows final {
public:
  static constexpr uint32_t kLanes = 2;

  // The memory a job takes.
  static size_t bytes(uint32_t rows, uint32_t groups);
  void start(MatrixUnits::Sparse &&);
  void attend() { asked.store(true, std::memory_order_release); }
  void end();   // as MatrixUnits::endSparse
  [[nodiscard]] bool busy() const { return open.load(std::memory_order_acquire); }
  // Does a piece for a lane, if there is one: the thread that has the cluster's matrix unit, and any on one of its cores.
  bool multiply(uint32_t lane);
  bool help(uint32_t lane);

private:
  static constexpr uint32_t kPanels = 64;                       // of keys, of a piece
  static constexpr uint32_t kSums = 8, kChoices = 8, kRows = 4; // under way in a lane
  struct Choice {
    uint32_t row = 0, left = 0;   // pieces whose sums are not weighed yet; 0: free
    float *scores = nullptr;
  };
  struct Sums {
    enum { Free, Taken, Made } state = Free;
    Choice *of = nullptr;
    uint32_t panel = 0, panels = 0;
    uint16_t *at = nullptr;
  };
  struct Attending {
    enum State { Free, Gathering, Gathered, Scoring, Scored, Softening, Softened, Weighing, Weighed, Writing } state = Free;
    uint32_t row = 0;
    PickPart::Row *at = nullptr;
  };
  struct alignas(kLine) Lane {
    std::atomic<bool> lock{false};   // for all of this, and to read the job without a piece of it
    Choice choices[kChoices];
    Sums sums[kSums];
    Attending rows[kRows];
    Choice *current = nullptr;       // whose products come next
    uint32_t given = 0;              // panels of these
  };

  static uint32_t panelsFor(uint32_t groups) { return (groups + IndexPart::kPanel - 1) / IndexPart::kPanel; }
  static size_t scoreFloats(uint32_t groups) { return size_t{panelsFor(groups)} * IndexPart::kPanel * 5 / 2; }
  [[nodiscard]] uint32_t groupsOf(uint32_t row) const { return (job.position + row) / 4; }
  bool prepare(Lane &);
  Sums *product(Lane &);
  Attending *take(Lane &, Attending::State, Attending::State);
  bool chooses(Lane &);
  // Rows' lists or latents up to each of the job's marks, reported in order.
  struct Marks {
    std::atomic<bool> lock{false};
    std::vector<uint32_t> missing;   // of the rows between two
    uint32_t reached = 0;
    void start(const std::vector<uint32_t> &marks, uint32_t from);
    void done(const std::vector<uint32_t> &marks, uint32_t row, const std::function<void(uint32_t)> &report);
  };

  MatrixUnits::Sparse job;
  int8_t *keys = nullptr, *queries = nullptr;
  float *steps = nullptr;
  _Float16 *weights = nullptr;
  uint32_t panels = 0, pieces = 0;
  Lane lanes[kLanes];
  alignas(kLine) std::atomic<uint32_t> nextPiece{0}, unready{0};   // of the keys and queries
  alignas(kLine) std::atomic<uint32_t> nextChoice{0}, nextRow{0};  // the rows that choose and attend next
  std::atomic<uint32_t> unlisted{0};                            // of the rows that attend here
  std::atomic<bool> asked{false};
  alignas(kLine) Marks lists, latents;
  alignas(kLine) std::atomic<uint32_t> open{0};                 // rows to choose and to attend
};

} // namespace splash::cpu
