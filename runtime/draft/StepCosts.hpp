// Derived from Splash (Apache-2.0): runtime/model/StepCosts.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once


#include "metal/abi/ExecutionGeometry.h"
#include "ops/LaneRows.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

class StepCosts final {
public:
  // Single-lane target-only and proposal-only milliseconds, indexed by
  // actual verify rows and launched guesses respectively. d[0] is free.
  struct Native {
    std::array<double, 9> c{}, d{};
    double h = 0;
    [[nodiscard]] double cycle(unsigned rows, unsigned guesses) const {
      return c.at(rows) + d.at(guesses) + h;
    }
  };
  // Target reads this bound while encoding one synchronous draft graph.
  // Restore the caller's setting on all exits, including an encoding error.
  class DraftScope {
    inline static thread_local std::optional<uint32_t> selected_;
    std::optional<uint32_t> previous_;
    friend class StepCosts;
  public:
    explicit DraftScope(std::optional<uint32_t> w) : previous_(selected_) { selected_=w; }
    DraftScope(const DraftScope &) = delete;
    DraftScope &operator=(const DraftScope &) = delete;
    ~DraftScope() { selected_=previous_; }
  };
  [[nodiscard]] static uint32_t draftWindow();
  [[nodiscard]] static Native native(uint32_t history);
  // Automatic-pool engine pass and host costs (nearest measured history).
  [[nodiscard]] static Native engine(uint32_t history);
  // Substitute the measured proposal price for this history and key window.
  [[nodiscard]] static Native windowed(uint32_t history, uint32_t window);

  // One copy per runtime, updated on the queue which owns the request.
  // A pass observes exactly one target width, at most one draft width,
  // and the residual clock. Nothing ages an unused entry.
  class Online {
  public:
    static constexpr std::array<uint32_t,6> windows{0,512,1024,2048,4096,8192};
    using Table=std::array<Native,windows.size()>;
    // ESTIMATE from the ABBA calibration and stationary bootstrap in
    // an offline price replay. Count uses of this entry, not all passes.
    static constexpr unsigned halfLife=24;
    explicit Online(double half=halfLife);
    static unsigned bucket(uint32_t history);
    static unsigned slot(uint32_t window);
    static Table compiled(uint32_t history);
    // Also used by replay to test a different initial price table.
    void start(uint32_t history,const Table &initial);
    [[nodiscard]] const Table &prices(uint32_t history);
    void observe(uint32_t history,uint32_t rows,uint32_t window,uint32_t launched,
                 double busyMs,double draftMs,double wallMs);
  private:
    struct Mean {
      double sum=0, weight=0;
      void add(double ms,double keep);
    };
    template<unsigned N> struct Family {
      std::array<Mean,N> samples{};
      void update(unsigned entry,double ms,double keep,const std::array<double,9> &initial,
                  std::array<double,9> &out);
    };
    struct State {
      Table initial, current;
      Family<9> target;
      std::array<Family<6>,windows.size()> drafts;
      Mean overhead;
    };
    State &state(uint32_t history);
    std::map<uint32_t,State> states_;
    double keep_;
  };

  static constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  // The narrow lane cap, a draft's block, and the wide one, a verify block.
  static constexpr uint32_t kNarrowCap = ops::kNarrowLaneRows;
  static constexpr uint32_t kWideCap = SPLASH_TARGET_VERIFY_ROWS;
  static constexpr uint32_t kReplays = 3;
  static constexpr double kStale = 0.2;
  static constexpr double kContextDecay = 1.0 - 1.0 / 64.0;

  // A lane count's steps over `classes`, the fewest rows of each class of a
  // decode step's kernels (ops::ExecutionPlans::decodeRowClasses), of up to
  // `mostRows` rows, the rows a step runs in one pass, a verify block a lane
  // (a streamed-expert store's cycles take no table: CostLine); `rising`
  // where a class's cost rises with its rows (a MoE target's).
  StepCosts(std::span<const uint32_t> classes, uint32_t mostRows, bool rising);

  // A class of a lane count's steps, or of a rising class the rows past its
  // first: its rows from `first` to `last`, at the lane cap `cap` its last
  // rows need, and its point's cost, the wall milliseconds of a step of its
  // last rows (none until measured). Where it `rises`, a step inside it costs
  // the line from the point before it, its class's first rows, to its own.
  // From two lanes, one more point is the wide cap's at a draft's block a
  // lane.
  struct Point final {
    uint32_t first = 0;
    uint32_t last = 0;
    uint32_t cap = 0;
    double milliseconds = 0.0;
    bool rises = false;
  };
  // A lane count's points, in rising rows and, at equal rows, rising caps.
  [[nodiscard]] std::span<const Point> points(uint32_t lanes) const;
  // The steps that measure a lane count's points, in the points' order.
  [[nodiscard]] std::vector<ops::StepRows> steps(uint32_t lanes) const;
  // The KV pages of a lane of a measurement of `points` points
  // (Runtime::measureDecodeSteps), or of a level check's kReplays steps:
  // its prompt's token, a verify block a point and one more.
  static uint32_t lanePages(size_t points);
  // Throws where the measurement of a lane count up to `lanes`, its lanes laid
  // from page `first`, runs past the `runway` pages it is measured on.
  void requireRunway(uint32_t first, uint32_t runway, uint32_t lanes) const;
  // A lane count's points' costs from its steps' replays: `replays[r][p]`
  // the wall milliseconds of replay r of point p's step.
  void measure(uint32_t lanes, std::span<const std::vector<double>> replays);
  // A measured lane count's level: the cost of its largest step,
  // steps(lanes).back(), over the median of `replays`, that step's wall
  // milliseconds now. A table of a level more than kStale past 1 is stale.
  [[nodiscard]] double level(uint32_t lanes, std::span<const double> replays) const;
  [[nodiscard]] static bool stale(double level) noexcept { return level > 1.0 + kStale; }
  // Every lane count unmeasured, as before a first start.
  void forget();
  // Whether a lane count's points are measured.
  [[nodiscard]] bool measured(uint32_t lanes) const;
  // A measured lane count's points as a line of text, each point's last
  // rows, lane cap and cost, which recall() takes back.
  [[nodiscard]] std::string text(uint32_t lanes) const;
  // A lane count's costs from a line text() gave, if it names the lane
  // count's points, each at a cost above none; a line of another build's
  // classes leaves them unmeasured.
  void recall(uint32_t lanes, std::string_view line);

  // A cycle's step and what the choice weighed: the step's expected accepted
  // tokens and its cost (none before the lane count is measured, and none
  // where a floor sizes the cycle); and its floor, the estimate below which
  // its lanes take no row of the step past their anchors (VerifyRowsParams;
  // none but a streamed-expert target's, CostLine).
  struct Choice final {
    ops::StepRows step;
    double expected = 0.0;
    double milliseconds = 0.0;
    float floor = 0.0F;
  };
  // The step of a cycle of `chances.size()` lanes, each lane's chances best
  // first (VerifyBudget::laneChances): of the steps that fill a class as far
  // as the lanes' chances go, the one with the most expected accepted tokens
  // per cost, and among equals the fewest rows; before its lane count is
  // measured, a draft's block a lane at the narrow cap, --verify-rows all's
  // step, as far as the lanes' chances fill it. `contexts`, each lane's
  // history in tokens, where given, adds each step's passes over history at
  // k (contextCost).
  [[nodiscard]] Choice choose(std::span<const std::span<const float>> chances,
                              std::span<const uint64_t> contexts = {}) const;
  // A cycle of `step` that could give a sample, in `milliseconds` from its
  // plan to its results, its lanes' rows `laneRows` and histories `contexts`:
  // where its lane count is measured, its wall, at most twice its predicted
  // cost, less the table's price on its passes over history teaches k.
  void observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                      std::span<const uint64_t> contexts, double milliseconds);
  // k: milliseconds a pass over a thousand tokens of history (none before a
  // cycle observed one).
  [[nodiscard]] double contextCost() const noexcept { return perPass_; }
  // A cycle's step under --verify-rows all: a draft's block a lane, no more
  // than each lane holds (`holds`, its anchor and the rows past it it may
  // verify), at the narrow cap, so that its outputs repeat.
  [[nodiscard]] static ops::StepRows block(std::span<const uint32_t> holds);
  // A forced step of `rows` rows over `lanes` lanes, a row a lane to a
  // verify block's, at `laneCap` where given (the start's measured points,
  // RuntimeInstrumentation::forceStepRows), else at the cap its rows need
  // (ops::verifyLaneCap).
  [[nodiscard]] static ops::StepRows forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap);

private:
  [[nodiscard]] std::vector<Point> &table(uint32_t lanes);
  [[nodiscard]] const std::vector<Point> &table(uint32_t lanes) const;

  std::array<std::vector<Point>, kLanes> tables_;
  // The table's price of a step of `rows` rows at `cap` over `lanes` lanes,
  // as choose weighs it: its class's point, or a rising class's line, plus
  // what the wide cap adds at a draft's block a lane where a narrow class's
  // step takes it.
  [[nodiscard]] double price(uint32_t lanes, uint32_t rows, uint32_t cap) const;
  // The decayed sums of passes over history times wall less price, and of
  // its square, and their slope k.
  double passesTimesExcess_ = 0.0;
  double passesSquared_ = 0.0;
  double perPass_ = 0.0;
};

class CostLine final {
public:
  static constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint32_t kBlockRows = StepCosts::kNarrowCap;
  // Every kExploreCycles-th cycle of a lane count verifies every row, which
  // keeps the rows of the cost fit spread.
  static constexpr uint32_t kExploreCycles = 32;
  // Each cycle weighs kDecay times the next (about the last 33 cycles), as
  // what a row costs follows the requests served.
  static constexpr double kDecay = 0.97;
  // The slope shrinks toward the seed's as much as kPriorCycles spread
  // cycles would pull it.
  static constexpr double kPriorCycles = 5.0;

  explicit CostLine(std::span<const uint32_t> classes);

  // The shape of a cycle's cost by its rows (a cycle of every row costs 1),
  // whose slope the line's shrinks toward.
  [[nodiscard]] static double seed(uint32_t lanes, uint32_t rows);
  // The line of a lane count's cycles, constrained or not: its intercept and
  // slope, none before a sample.
  [[nodiscard]] std::optional<std::pair<double, double>> line(uint32_t lanes, bool constrained) const;
  // The floor of the next cycle of `lanes` lanes, constrained or not: its
  // line's slope, at most its latest cycles' time a row, times their tokens
  // per ms, the tokens they retained over their times as the line counted
  // them, so at most their tokens a row; before the line has a sample, the
  // seed's slope times a cycle of the anchors alone's tokens per cost by the
  // seed; and none where the cycle explores.
  [[nodiscard]] double floor(uint32_t lanes, bool constrained) const;
  // The step of a cycle of `chances.size()` lanes, constrained or not, each
  // lane's chances best first (VerifyBudget::laneChances), each holding
  // `holds` rows (its anchor and the rows past it it may verify), and its
  // floor: the last rows of the class that holds the lanes' anchors and
  // their chances the floor passes, or a draft's block of rows where they
  // are fewer, at most a draft's block a lane; without a floor, a draft's
  // block a lane. It weighs no expected tokens and no cost.
  [[nodiscard]] StepCosts::Choice choose(std::span<const std::span<const float>> chances,
                                         std::span<const uint32_t> holds, bool constrained) const;
  // A target each of whose verify rows costs its own reads (Hy4-flash: its rows route experts the store reads,
  // about 38 ms a row): choose then verifies the lanes' anchors and the chances the floor passes alone, with no
  // draft's block at least and no rounding up to a class's last rows (its kernels have no classes).
  void verifyEachRow() noexcept { eachRow_ = true; }
  // A cycle of `lanes` lanes, constrained or not, that committed, whose lanes
  // verified `rows` rows in all and retained `tokens` tokens, in
  // `milliseconds` from its plan to its results less its learning: it counts
  // toward its lane count's explorations and is a sample of its line, at
  // most twice the larger of its line's price and the mean (a stall's
  // bound).
  void observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds);

private:
  // The weighted sums of the latest cycles' rows R, times t and tokens.
  struct Cost final {
    double weight = 0.0;
    double rows = 0.0;
    double rowsSquared = 0.0;
    double time = 0.0;
    double rowsTime = 0.0;
    double tokens = 0.0;
  };

  // The seed's slope: what a row adds to a cycle's cost, from a row a lane
  // to a draft's block a lane.
  [[nodiscard]] static double seedSlope(uint32_t lanes);
  [[nodiscard]] const Cost &table(uint32_t lanes, bool constrained) const;

  std::vector<uint32_t> classes_;
  bool eachRow_ = false;
  std::array<std::array<Cost, kLanes>, 2> tables_{};
  std::array<std::array<uint64_t, kLanes>, 2> cycles_{};
};

} // namespace splash::model
