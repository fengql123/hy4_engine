// Derived from Splash (Apache-2.0): runtime/model/StepCosts.cpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#include "draft/StepCosts.hpp"

#include <algorithm>
#include <charconv>
#include <bit>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace splash::model {

uint32_t StepCosts::draftWindow() {
  if (DraftScope::selected_) return *DraftScope::selected_;
  const char *value=std::getenv("HY4_DRAFT_WINDOW");
  if (!value || !*value) return 0;
  const auto end=value+std::string_view(value).size();
  uint32_t width=0;
  const auto parsed=std::from_chars(value,end,width);
  if (parsed.ec!=std::errc{} || parsed.ptr!=end)
    throw std::invalid_argument("HY4_DRAFT_WINDOW must be an unsigned decimal integer");
  return width;
}

static StepCosts::Native basePrices(uint32_t history) {
  // Internal SSD, automatic pool, 256-token engine width sweeps.
  // The other histories retain the
  // 1/2/4/8 interpolation, using the nearest observed d and h.
  constexpr double low[] = {0,32.91002586,37.76559529,44.86390723,48.22269633,57.90542720,62.68050658,73.50259642,73.35070000};
  constexpr double longContext[] = {0,31.44397614,36.68039773,46.86190159,48.48606991,60.53503771,66.82970823,77.31792623,74.62795664};
  constexpr double middle[] = {29.381,34.614,46.319,71.092};
  constexpr double high[] = {30.066,35.180,46.838,73.412};
  StepCosts::Native result;
  if (history<2048 || (history>=18432 && history<81920)) {
    std::copy_n(history<2048 ? low : longContext,9,result.c.begin());
  } else {
    const auto *ms=history<18432 ? middle : high;
    for (unsigned j=0; j<3; ++j) {
      const unsigned first=1u<<j;
      for (unsigned r=first; r<=2*first; ++r)
        result.c[r]=std::lerp(ms[j],ms[j+1],double(r-first)/first);
    }
  }
  // The native block permits five proposals. Leave unavailable slots
  // at a prohibitive cost, with no extrapolation of proposal latency.
  constexpr double unavailable = 1.e6;
  if (history<18432) {
    result.h = 7.35509913;
    result.d = {0,4.24497429,5.55037500,6.84178386,8.29200215,9.64674121,unavailable,unavailable,unavailable};
  } else {
    result.h = 7.29600959;
    result.d = {0,10.54942045,13.62079350,16.68800005,18.36999600,23.44713818,unavailable,unavailable,unavailable};
  }
  return result;
}

// MEASURED m-r3win1-prices.csv, one, three and five slots. Interpolate
// the two unmeasured widths. A zero window reads all committed keys.
static void priceWindow(StepCosts::Native &result,uint32_t history,uint32_t window) {
  struct Price { uint32_t window; double one,three,five; };
  static constexpr Price prices[][6]={
    {
      {0,4.783041675,7.423083330,10.474500000},
      {512,3.927291660,6.229895835,8.819958355},
      {1024,4.099083350,6.459999990,9.084999985},
      {2048,4.348687505,6.750833330,9.632625005},
      {4096,4.781541675,7.424833340,10.455604165},
      {8192,4.779416660,7.411833325,10.469291680},
    },
    {
      {0,10.054833345,16.019687505,21.793729175},
      {512,3.875312510,6.160395830,8.729062495},
      {1024,4.020354155,6.362312490,8.982458340},
      {2048,4.256749995,6.668250005,9.566041670},
      {4096,4.660270830,7.347458330,10.382958320},
      {8192,5.435937510,8.630020835,12.044854170},
    },
    {
      {0,28.801749985,45.756645820,61.132874995},
      {512,3.882583335,6.147500000,8.737062485},
      {1024,4.035624995,6.375500000,8.990895820},
      {2048,4.260000005,6.667208335,9.537958320},
      {4096,4.662729175,7.380291660,10.391083325},
      {8192,5.446770840,8.650374995,12.046979175},
    },
  };
  for (const auto &p:prices[history<18432 ? 0 : history<81920 ? 1 : 2]) {
    if (p.window!=window) continue;
    result.d[1]=p.one;
    result.d[2]=(p.one+p.three)*0.5;
    result.d[3]=p.three;
    result.d[4]=(p.three+p.five)*0.5;
    result.d[5]=p.five;
    return;
  }
}

StepCosts::Native StepCosts::native(uint32_t history) {
  auto result=basePrices(history);
  if (history>=18432) priceWindow(result,history,draftWindow());
  return result;
}

StepCosts::Native StepCosts::engine(uint32_t history) {
  return basePrices(history<16384 ? 0 : 32768);
}

StepCosts::Native StepCosts::windowed(uint32_t history,uint32_t window) {
  auto result=engine(history);
  if (history>=2048) priceWindow(result,history,window);
  return result;
}

StepCosts::Online::Online(double half) : keep_(std::exp2(-1./half)) {
  if (!(half>0 && std::isfinite(half))) throw std::invalid_argument("invalid price half-life");
}

unsigned StepCosts::Online::bucket(uint32_t history) {
  return history<2048 ? 0 : std::bit_floor(history);
}

unsigned StepCosts::Online::slot(uint32_t window) {
  auto it=std::find(windows.begin(),windows.end(),window);
  if (it==windows.end()) throw std::invalid_argument("unknown price window");
  return unsigned(it-windows.begin());
}

StepCosts::Online::Table StepCosts::Online::compiled(uint32_t history) {
  Table table;
  for (unsigned w:windows) table[slot(w)]=StepCosts::windowed(bucket(history),w);
  return table;
}

void StepCosts::Online::start(uint32_t history,const Table &initial) {
  State s{};
  s.initial=s.current=initial;
  states_.insert_or_assign(bucket(history),s);
}

StepCosts::Online::State &StepCosts::Online::state(uint32_t history) {
  const auto key=bucket(history);
  auto [it,fresh]=states_.try_emplace(key);
  auto &s=it->second;
  if (fresh) s.initial=s.current=compiled(key);
  return s;
}

const StepCosts::Online::Table &StepCosts::Online::prices(uint32_t history) {
  return state(history).current;
}

void StepCosts::Online::Mean::add(double ms,double keep) {
  sum=keep*sum+ms;
  weight=keep*weight+1;
}

template<unsigned N>
void StepCosts::Online::Family<N>::update(unsigned entry,double ms,double keep,
                                         const std::array<double,9> &initial,
                                         std::array<double,9> &out) {
  samples.at(entry).add(ms,keep);
  double elapsed=0, predicted=0;
  for (unsigned i=1;i<N;++i) {
    elapsed+=samples[i].sum;
    predicted+=initial[i]*samples[i].weight;
  }
  const double scale=elapsed/predicted;
  for (unsigned i=1;i<N;++i) {
    const auto &s=samples[i];
    out[i]=s.weight ? s.sum/s.weight : initial[i]*scale;
  }
}

void StepCosts::Online::observe(uint32_t history,uint32_t rows,uint32_t window,uint32_t launched,
                                double busyMs,double draftMs,double wallMs) {
  if (!rows || rows>8 || launched>5) throw std::invalid_argument("bad observed widths");
  const unsigned w=slot(window);
  // Invalid or absent timestamps cannot be evidence for a free pass.
  if (!(busyMs>0 && (launched ? draftMs>0 : draftMs==0) && wallMs>=busyMs+draftMs &&
        std::isfinite(wallMs))) return;
  auto &s=state(history);
  s.target.update(rows,busyMs,keep_,s.initial[0].c,s.current[0].c);
  if (launched)
    s.drafts[w].update(launched,draftMs,keep_,s.initial[w].d,s.current[w].d);
  // The ledger's stall is the intersection of a store wait and a GPU
  // gap. Busy excludes it already. Keep it once in wall - busy - draft.
  s.overhead.add(wallMs-busyMs-draftMs,keep_);
  for (auto &t:s.current) {
    t.c=s.current.front().c;
    t.h=s.overhead.sum/s.overhead.weight;
  }
}

namespace {

// A step of each rows T over `chances.size()` lanes of up to `cap` rows a
// lane, each lane's chances its first cap - 1 (which its tree took in
// order): T's expected accepted tokens, its anchors and its T - lanes
// largest chances, expected[T - lanes]; and the most rows a lane of it
// holds, its anchor and its chances among them, widest[T - lanes].
struct Pool final {
  std::vector<double> expected;
  std::vector<uint32_t> widest;
  // Its passes over history, the sum over lanes of a lane's history in
  // thousands of tokens times the passes its rows take (`contexts` given).
  std::vector<double> passes;
};

// The passes a lane of `rows` rows takes, a pass a draft's block of rows.
uint32_t passesOf(uint32_t rows) { return (rows + StepCosts::kNarrowCap - 1) / StepCosts::kNarrowCap; }

Pool poolOf(std::span<const std::span<const float>> chances, uint32_t cap, std::span<const uint64_t> contexts = {}) {
  const auto history = [&](size_t lane) { return lane < contexts.size() ? double(contexts[lane]) / 1000.0 : 0.0; };
  double anchors = 0.0;
  for (size_t lane = 0; lane < chances.size(); ++lane)
    anchors += history(lane);
  Pool pool{{double(chances.size())}, {1}, {anchors}};
  std::vector<uint32_t> held(chances.size(), 1);
  const auto next = [&](size_t lane) { return chances[lane][held[lane] - 1]; };
  for (;;) {
    // The lane whose next chance is the largest; among equal ones, the lane
    // holding the fewest rows, then the earlier: a forced chain's certain
    // rows beside a first cycle's take the narrow cap where they fit it.
    std::optional<size_t> taker;
    for (size_t lane = 0; lane < chances.size(); ++lane)
      if (held[lane] < std::min<size_t>(chances[lane].size() + 1, cap) &&
          (!taker || next(lane) > next(*taker) || (next(lane) == next(*taker) && held[lane] < held[*taker])))
        taker = lane;
    if (!taker)
      return pool;
    pool.expected.push_back(pool.expected.back() + std::clamp(double(next(*taker)), 0.0, 1.0));
    ++held[*taker];
    pool.widest.push_back(std::max(pool.widest.back(), held[*taker]));
    pool.passes.push_back(pool.passes.back() +
                          (passesOf(held[*taker]) - passesOf(held[*taker] - 1)) * history(*taker));
  }
}

} // namespace

StepCosts::StepCosts(std::span<const uint32_t> classes, uint32_t mostRows, bool rising) {
  if (classes.empty() || classes.front() != 1 || !std::ranges::is_sorted(classes) || !mostRows)
    throw std::invalid_argument("invalid step classes");
  for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
    std::vector<Point> &points = tables_[lanes - 1];
    // The narrow cap's last step: a draft's block a lane, or the most rows
    // where they hold less (the tables of more lanes than a runtime of few
    // runs, whose steps hold its most rows), where the wide cap's point is
    // measured too.
    const uint32_t most = std::min(lanes * kWideCap, mostRows), narrow = std::min(lanes * kNarrowCap, most);
    if (most <= lanes)
      throw std::invalid_argument("a step's most rows hold nothing past its lanes' anchors");
    // A class starts where the kernels change and where the cap does.
    std::vector<uint32_t> starts(classes.begin(), classes.end());
    starts.push_back(narrow + 1);
    std::ranges::sort(starts);
    const auto [end, last] = std::ranges::unique(starts);
    starts.erase(end, last);
    for (size_t i = 0; i < starts.size(); ++i) {
      const uint32_t first = std::max(starts[i], lanes);
      const uint32_t lastRow = std::min(i + 1 < starts.size() ? starts[i + 1] - 1 : most, most);
      // A class of the anchors alone yields a token a lane: the next class
      // beats it wherever a lane's best row has a chance of a few percent.
      if (first > lastRow || lastRow == lanes)
        continue;
      const uint32_t cap = lastRow <= narrow ? kNarrowCap : kWideCap;
      if (rising && first < lastRow) {
        points.push_back({.first = first, .last = first, .cap = cap});
        points.push_back({.first = first + 1, .last = lastRow, .cap = cap, .rises = true});
      } else {
        points.push_back({.first = first, .last = lastRow, .cap = cap});
      }
    }
    // What the wide cap adds to a step of a draft's block a lane, where a
    // lane takes more than a draft's block: from two lanes, after the narrow
    // cap's point there.
    const auto atNarrow = std::ranges::find(points, narrow, &Point::last);
    if (lanes > 1 && atNarrow != points.end())
      points.insert(atNarrow + 1, {.first = narrow, .last = narrow, .cap = kWideCap});
  }
}

std::vector<StepCosts::Point> &StepCosts::table(uint32_t lanes) {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid step lane count");
  return tables_[lanes - 1];
}

const std::vector<StepCosts::Point> &StepCosts::table(uint32_t lanes) const {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid step lane count");
  return tables_[lanes - 1];
}

std::span<const StepCosts::Point> StepCosts::points(uint32_t lanes) const { return table(lanes); }

std::vector<ops::StepRows> StepCosts::steps(uint32_t lanes) const {
  std::vector<ops::StepRows> steps;
  for (const Point &point : table(lanes))
    steps.push_back({lanes, point.last, point.cap});
  return steps;
}

uint32_t StepCosts::lanePages(size_t points) {
  return static_cast<uint32_t>((1 + (points + 1) * kWideCap + SPLASH_TARGET_KV_BLOCK_TOKENS - 1) /
                               SPLASH_TARGET_KV_BLOCK_TOKENS);
}

void StepCosts::requireRunway(uint32_t first, uint32_t runway, uint32_t lanes) const {
  for (uint32_t count = 1; count <= lanes; ++count)
    if (first + count * lanePages(table(count).size()) > runway)
      throw std::logic_error("a lane count's step costs take more pages than the startup runway");
}

namespace {

double median(std::vector<double> times) {
  std::ranges::sort(times);
  const size_t half = times.size() / 2;
  return times.size() % 2 ? times[half] : 0.5 * (times[half - 1] + times[half]);
}

bool timed(double ms) { return std::isfinite(ms) && ms > 0.0; }

} // namespace

void StepCosts::measure(uint32_t lanes, std::span<const std::vector<double>> replays) {
  std::vector<Point> &points = table(lanes);
  if (replays.empty() || std::ranges::any_of(replays, [&](const std::vector<double> &replay) {
        return replay.size() != points.size() ||
               !std::ranges::all_of(replay, timed);
      }))
    throw std::invalid_argument("invalid step replays");
  for (size_t point = 0; point < points.size(); ++point) {
    std::vector<double> times;
    for (const std::vector<double> &replay : replays)
      times.push_back(replay[point]);
    points[point].milliseconds = median(std::move(times));
  }
}

double StepCosts::level(uint32_t lanes, std::span<const double> replays) const {
  if (!measured(lanes) || replays.empty() || !std::ranges::all_of(replays, timed))
    throw std::invalid_argument("invalid level check");
  return table(lanes).back().milliseconds / median({replays.begin(), replays.end()});
}

void StepCosts::forget() {
  for (std::vector<Point> &points : tables_)
    for (Point &point : points) point.milliseconds = 0.0;
}

std::string StepCosts::text(uint32_t lanes) const {
  if (!measured(lanes))
    throw std::logic_error("an unmeasured lane count has no costs to keep");
  std::ostringstream line;
  line << std::setprecision(9);
  const char *separator = "";
  for (const Point &point : table(lanes)) {
    line << separator << point.last << ':' << point.cap << ':' << point.milliseconds;
    separator = " ";
  }
  return line.str();
}

void StepCosts::recall(uint32_t lanes, std::string_view line) {
  std::vector<Point> &points = table(lanes);
  std::istringstream text{std::string(line)};
  std::vector<double> costs;
  for (const Point &point : points) {
    uint32_t last = 0, cap = 0;
    double milliseconds = 0.0;
    char colon = 0, second = 0;
    if (!(text >> last >> colon >> cap >> second >> milliseconds) || colon != ':' || second != ':' ||
        last != point.last || cap != point.cap || !std::isfinite(milliseconds) || milliseconds <= 0.0)
      return;
    costs.push_back(milliseconds);
  }
  if (!(text >> std::ws).eof())
    return;
  for (size_t point = 0; point < points.size(); ++point)
    points[point].milliseconds = costs[point];
}

ops::StepRows StepCosts::block(std::span<const uint32_t> holds) {
  ops::StepRows step{.lanes = uint32_t(holds.size()), .rows = 0, .laneCap = kNarrowCap};
  for (const uint32_t held : holds)
    step.rows += std::min(held, kNarrowCap);
  ops::requireStepRows(step);
  return step;
}

ops::StepRows StepCosts::forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap) {
  const uint32_t clamped = std::clamp(rows, lanes, lanes * laneCap.value_or(kWideCap));
  return {lanes, clamped, laneCap.value_or(ops::verifyLaneCap(clamped, lanes))};
}

bool StepCosts::measured(uint32_t lanes) const {
  const std::vector<Point> &points = table(lanes);
  return !points.empty() && std::ranges::all_of(points, [](const Point &point) { return point.milliseconds > 0.0; });
}

double StepCosts::price(uint32_t lanes, uint32_t rows, uint32_t cap) const {
  const std::vector<Point> &points = table(lanes);
  const uint32_t narrow = std::min(lanes * kNarrowCap, points.back().last);
  const auto atNarrow = [&](uint32_t c) {
    return std::ranges::find_if(points, [&](const Point &p) { return p.last == narrow && p.cap == c; });
  };
  const double wider = atNarrow(kWideCap) == points.end()
                           ? 0.0
                           : std::max(atNarrow(kWideCap)->milliseconds - atNarrow(kNarrowCap)->milliseconds, 0.0);
  // The anchors alone, a class no table measures, cost at most the lowest
  // point.
  if (rows <= lanes)
    return points.front().milliseconds;
  auto point = points.begin();
  while (point != points.end() && point->last < rows)
    ++point;
  if (point == points.end())
    throw std::invalid_argument("a step of more rows than its lane count's table");
  // A rising class's step costs the line from its first rows' point.
  const double atRows = point->rises && point != points.begin()
                            ? std::prev(point)->milliseconds +
                                  (point->milliseconds - std::prev(point)->milliseconds) *
                                      (double(rows) - std::prev(point)->last) / (point->last - std::prev(point)->last)
                            : point->milliseconds;
  return atRows + (cap > point->cap ? wider : 0.0);
}

void StepCosts::observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                               std::span<const uint64_t> contexts, double milliseconds) {
  if (!std::isfinite(milliseconds) || milliseconds <= 0.0 || laneRows.size() != step.lanes ||
      contexts.size() != step.lanes)
    throw std::invalid_argument("invalid step sample");
  if (!measured(step.lanes))
    return;
  double passes = 0.0;
  for (size_t lane = 0; lane < step.lanes; ++lane)
    passes += passesOf(std::max(laneRows[lane], 1U)) * double(contexts[lane]) / 1000.0;
  // A stall counts at twice the cycle's predicted cost, as 1.6.2's line
  // counted one: dropped, every cycle at a history whose passes the table
  // lacks would read as a stall from a k of none, which would never learn.
  const double table = price(step.lanes, step.rows, step.laneCap);
  const double wall = std::min(milliseconds, 2.0 * (table + perPass_ * passes));
  passesTimesExcess_ = kContextDecay * passesTimesExcess_ + passes * (wall - table);
  passesSquared_ = kContextDecay * passesSquared_ + passes * passes;
  perPass_ = passesSquared_ > 0.0 ? std::max(passesTimesExcess_ / passesSquared_, 0.0) : 0.0;
}

StepCosts::Choice StepCosts::choose(std::span<const std::span<const float>> chances,
                                    std::span<const uint64_t> contexts) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const std::vector<Point> &points = table(lanes);
  if (!measured(lanes)) {
    // A draft's block a lane at the narrow cap, --verify-rows all's step, as
    // far as the lanes' chances fill it.
    const Pool block = poolOf(chances, kNarrowCap);
    const uint32_t rows = std::min(lanes - 1 + uint32_t(block.expected.size()), points.back().last);
    return {.step = {lanes, rows, kNarrowCap}, .expected = block.expected[rows - lanes]};
  }
  const Pool pool = poolOf(chances, kWideCap, contexts);
  // The most rows the lanes' chances fill.
  const auto bound = static_cast<uint32_t>(lanes - 1 + pool.expected.size());
  // A step of `rows` rows takes the wide cap where a lane of it holds more
  // than a draft's block.
  const auto capOf = [&](uint32_t rows) { return pool.widest[rows - lanes] > kNarrowCap ? kWideCap : kNarrowCap; };
  // Every step the chances fill, at its price and its passes over history.
  Choice best{.step = {lanes, lanes, kNarrowCap},
              .expected = double(lanes),
              .milliseconds = price(lanes, lanes, kNarrowCap) + perPass_ * pool.passes[0]};
  for (uint32_t rows = lanes + 1; rows <= std::min(bound, points.back().last); ++rows) {
    const uint32_t cap = capOf(rows);
    const double milliseconds = price(lanes, rows, cap) + perPass_ * pool.passes[rows - lanes];
    if (pool.expected[rows - lanes] / milliseconds > best.expected / best.milliseconds)
      best = {.step = {lanes, rows, cap}, .expected = pool.expected[rows - lanes], .milliseconds = milliseconds};
  }
  return best;
}

namespace {

constexpr std::array<std::array<double, 4>, CostLine::kLanes> kSeed{{
    {0.60, 0.69, 0.85, 1.0},
    {0.50, 0.58, 0.74, 1.0},
    {0.45, 0.52, 0.70, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
}};

} // namespace

CostLine::CostLine(std::span<const uint32_t> classes) : classes_(classes.begin(), classes.end()) {
  if (classes_.empty() || classes_.front() != 1 || !std::ranges::is_sorted(classes_))
    throw std::invalid_argument("invalid step classes");
}

double CostLine::seed(uint32_t lanes, uint32_t rows) {
  if (!lanes || lanes > kLanes || rows < lanes || rows > lanes * kBlockRows)
    throw std::invalid_argument("invalid cost line rows");
  const double perLane = double(rows) / lanes;
  const std::array<double, 4> knots{1.0, 2.0, 4.0, 8.0};
  const std::array<double, 4> &shape = kSeed[lanes - 1];
  uint32_t upper = 1;
  while (upper < 3 && perLane > knots[upper])
    ++upper;
  const double t = (perLane - knots[upper - 1]) / (knots[upper] - knots[upper - 1]);
  return shape[upper - 1] + t * (shape[upper] - shape[upper - 1]);
}

double CostLine::seedSlope(uint32_t lanes) {
  const uint32_t first = lanes, last = lanes * kBlockRows;
  return (seed(lanes, last) - seed(lanes, first)) / double(last - first);
}

const CostLine::Cost &CostLine::table(uint32_t lanes, bool constrained) const {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid cost line lane count");
  return tables_[constrained ? 1 : 0][lanes - 1];
}

std::optional<std::pair<double, double>> CostLine::line(uint32_t lanes, bool constrained) const {
  const Cost &cost = table(lanes, constrained);
  if (cost.weight <= 0.0)
    return std::nullopt;
  const double meanRows = cost.rows / cost.weight, meanTime = cost.time / cost.weight;
  const double spread = std::max(cost.rowsSquared / cost.weight - meanRows * meanRows, 0.0);
  const double covariance = cost.rowsTime / cost.weight - meanRows * meanTime;
  // The seed's slope at the cycles' level, worth kPriorCycles cycles whose
  // rows spread by a row a lane.
  const double priorSlope =
      seedSlope(lanes) * meanTime / seed(lanes, static_cast<uint32_t>(std::lround(meanRows)));
  const double priorSpread = double(lanes) * lanes;
  const double slope = std::max(
      (cost.weight * covariance + kPriorCycles * priorSpread * priorSlope) /
          (cost.weight * spread + kPriorCycles * priorSpread),
      0.0);
  return std::pair{meanTime - slope * meanRows, slope};
}

double CostLine::floor(uint32_t lanes, bool constrained) const {
  const Cost &cost = table(lanes, constrained);
  if (cycles_[constrained ? 1 : 0][lanes - 1] % kExploreCycles == kExploreCycles - 1)
    return 0.0;
  // Before a sample, the seed's slope at the rate of the one cycle whose
  // tokens need none: the anchors alone, a token a lane at the seed's cost of
  // a row a lane.
  const auto fit = line(lanes, constrained);
  if (!fit)
    return seedSlope(lanes) * lanes / seed(lanes, lanes);
  // A cycle of no rows costs no less than nothing, so a row costs at most the
  // cycles' time a row. A slope past that (after a stall, or a cold start at
  // many rows) would put the floor over the cycles' tokens a row, and over 1
  // where they retained every row, which leaves out a forced chain's rows,
  // estimated 1, that the target is certain to accept.
  return std::min(fit->second, cost.time / cost.rows) * cost.tokens / cost.time;
}

StepCosts::Choice CostLine::choose(std::span<const std::span<const float>> chances, std::span<const uint32_t> holds,
                                   bool constrained) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const auto floor = static_cast<float>(this->floor(lanes, constrained));
  if (holds.size() != chances.size())
    throw std::invalid_argument("a step's lanes hold no rows of their own");
  // Without a floor, a draft's block a lane.
  StepCosts::Choice choice{.step = StepCosts::block(holds), .floor = floor};
  if (!(floor > 0.0F))
    return choice;
  // The lanes' anchors and their chances the floor passes, no more of a lane
  // than the block gives it, or a draft's block of rows in all where they
  // are fewer, and the last rows of the class that holds them.
  uint32_t passed = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto above = std::ranges::count_if(chances[lane], [&](float chance) { return chance >= floor; });
    passed += std::min({1 + static_cast<uint32_t>(above), holds[lane], kBlockRows});
  }
  if (eachRow_) {
    choice.step.rows = std::min(choice.step.rows, std::max(passed, lanes));
    return choice;
  }
  passed = std::max(passed, kBlockRows);
  if (const auto next = std::ranges::upper_bound(classes_, passed); next != classes_.end())
    choice.step.rows = std::min(choice.step.rows, *next - 1);
  return choice;
}

void CostLine::observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds) {
  static_cast<void>(table(lanes, constrained));
  if (rows < lanes || rows > lanes * kBlockRows || tokens < lanes || tokens > rows || !std::isfinite(milliseconds) ||
      milliseconds <= 0.0)
    throw std::invalid_argument("invalid cost line cycle");
  const size_t policy = constrained ? 1 : 0;
  ++cycles_[policy][lanes - 1];
  Cost &cost = tables_[policy][lanes - 1];
  // A cycle counts at most twice the larger of its line's price and the
  // mean: the mean keeps the bound up where a stall tilted the line to next
  // to nothing, since a bound at the line alone would hold it there, and a
  // cycle the bound cuts still counts, so that costs that step up and stay
  // up move the line.
  double counted = milliseconds;
  if (const auto fit = line(lanes, constrained))
    counted = std::min(counted, 2.0 * std::max(fit->first + fit->second * rows, cost.time / cost.weight));
  cost.weight = kDecay * cost.weight + 1.0;
  cost.rows = kDecay * cost.rows + rows;
  cost.rowsSquared = kDecay * cost.rowsSquared + double(rows) * rows;
  cost.time = kDecay * cost.time + counted;
  cost.rowsTime = kDecay * cost.rowsTime + rows * counted;
  cost.tokens = kDecay * cost.tokens + tokens;
}

} // namespace splash::model
