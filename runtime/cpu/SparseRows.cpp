#include "cpu/SparseRows.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::cpu {
namespace {
constexpr uint32_t kReadyPanels = 8, kReadyRows = 32;   // of a piece of keys or of queries: some 7 us
constexpr size_t aligned(size_t bytes) { return (bytes + 4095) / 4096 * 4096; }
} // namespace

size_t SparseRows::bytes(uint32_t rows, uint32_t groups) {
  const size_t panels = panelsFor(groups);
  const size_t lane = kSums * aligned(kPanels * IndexPart::kPanelSums * sizeof(uint16_t)) + kChoices * aligned(scoreFloats(groups) * sizeof(float)) +
                      kRows * aligned(sizeof(PickPart::Row));
  return aligned(panels * IndexPart::kPanelBytes) + aligned(panels * IndexPart::kPanel * sizeof(float)) + aligned(rows * IndexPart::kRowBytes) +
         aligned(size_t{rows} * IndexPart::kHeads * sizeof(_Float16)) + kLanes * lane + 4096;
}

void SparseRows::start(MatrixUnits::Sparse &&next) {
  end();   // the last one's results are out, but not yet its last thread
  const Lock a(lanes[0].lock), b(lanes[1].lock);
  job = std::move(next);
  const uint32_t groups = groupsOf(job.rows - 1), rows = job.rows - job.choose;
  const auto good = [&](const std::vector<uint32_t> &marks) { return !marks.empty() && std::ranges::is_sorted(marks) && marks.back() == job.rows; };
  if (job.attend < job.choose || job.choose >= job.rows || groupsOf(job.choose) < IndexPart::kList || !good(job.marks) ||
      (job.attend < job.rows && !good(job.ends)) || job.keys.size() * IndexPart::kPageGroups < groups || job.room.size() < bytes(rows, groups))
    throw std::invalid_argument("rows of a sparse layer that the matrix units do not take");
  auto *at = reinterpret_cast<int8_t *>(aligned(reinterpret_cast<uintptr_t>(job.room.data())));
  const auto room = [&](size_t n) { return std::exchange(at, at + aligned(n)); };
  const auto floats = [&](size_t n) { return reinterpret_cast<float *>(room(n * sizeof(float))); };
  panels = panelsFor(groups);
  keys = room(size_t{panels} * IndexPart::kPanelBytes);
  steps = floats(size_t{panels} * IndexPart::kPanel);
  queries = room(size_t{rows} * IndexPart::kRowBytes);
  weights = reinterpret_cast<_Float16 *>(room(size_t{rows} * IndexPart::kHeads * sizeof(_Float16)));
  job.keys.resize(size_t{panels} * IndexPart::kPanel / IndexPart::kPageGroups);
  for (Lane &l : lanes) {
    for (Sums &s : l.sums) s.at = reinterpret_cast<uint16_t *>(room(kPanels * IndexPart::kPanelSums * sizeof(uint16_t)));
    for (Choice &c : l.choices) c.scores = floats(scoreFloats(groups));
    for (Attending &r : l.rows) r.at = reinterpret_cast<PickPart::Row *>(room(sizeof(PickPart::Row)));
  }
  lists.start(job.marks, job.choose);
  latents.start(job.ends, job.attend);
  pieces = (panels + kReadyPanels - 1) / kReadyPanels + (rows + kReadyRows - 1) / kReadyRows;
  unready.store(pieces, std::memory_order_relaxed);
  nextPiece.store(0, std::memory_order_relaxed);
  nextChoice.store(job.choose, std::memory_order_relaxed);
  nextRow.store(job.attend, std::memory_order_relaxed);
  unlisted.store(job.rows - job.attend, std::memory_order_relaxed);
  asked.store(false, std::memory_order_relaxed);
  open.store(rows + (job.rows - job.attend), std::memory_order_release);
}

void SparseRows::end() {
  {
    const Lock a(lanes[0].lock), b(lanes[1].lock);
    if (!asked.exchange(true)) open.fetch_sub(job.rows - nextRow.exchange(job.rows));
  }
  while (busy()) __builtin_arm_yield();
}

bool SparseRows::prepare(Lane &l) {
  uint32_t n;
  {
    const Lock hold(l.lock);
    if (nextPiece.load(std::memory_order_relaxed) >= pieces || (n = nextPiece.fetch_add(1, std::memory_order_relaxed)) >= pieces) return false;
  }
  const uint32_t ofKeys = (panels + kReadyPanels - 1) / kReadyPanels, groups = groupsOf(job.rows - 1);
  if (n < ofKeys) {
    for (uint32_t p = n * kReadyPanels; p < std::min((n + 1) * kReadyPanels, panels); ++p)
      IndexPart::keys(&job.keys[size_t{p} * IndexPart::kPanel / IndexPart::kPageGroups], std::min(IndexPart::kPanel, groups - p * IndexPart::kPanel),
                      keys + p * IndexPart::kPanelBytes, steps + size_t{p} * IndexPart::kPanel);
  } else {
    const uint32_t rows = job.rows - job.choose, from = (n - ofKeys) * kReadyRows;
    for (uint32_t r = from; r < std::min(from + kReadyRows, rows); ++r) {
      const size_t row = job.choose + r;
      IndexPart::queries(job.queries + row * IndexPart::kRowBytes, job.shares + row * IndexPart::kHeads, queries + r * IndexPart::kRowBytes,
                         weights + size_t{r} * IndexPart::kHeads);
    }
  }
  unready.fetch_sub(1, std::memory_order_release);
  return true;
}

// A piece of the products for the row that the lane is at, or for the next.
SparseRows::Sums *SparseRows::product(Lane &l) {
  const Lock hold(l.lock);
  if (!busy() || unready.load(std::memory_order_acquire)) return nullptr;
  Sums *const s = std::ranges::find(l.sums, Sums::Free, &Sums::state);
  if (s == std::end(l.sums)) return nullptr;
  if (!l.current) {
    Choice *const c = std::ranges::find(l.choices, 0u, &Choice::left);
    if (c == std::end(l.choices) || nextChoice.load(std::memory_order_relaxed) >= job.rows) return nullptr;
    c->row = nextChoice.fetch_add(1, std::memory_order_relaxed);
    if (c->row >= job.rows) return nullptr;
    c->left = (panelsFor(groupsOf(c->row)) + kPanels - 1) / kPanels;
    l.current = c;
    l.given = 0;
  }
  const uint32_t all = panelsFor(groupsOf(l.current->row));
  s->state = Sums::Taken;
  s->of = l.current;
  s->panel = l.given;
  s->panels = std::min(kPanels, all - l.given);
  l.given += s->panels;
  if (l.given == all) l.current = nullptr;
  return s;
}

SparseRows::Attending *SparseRows::take(Lane &l, Attending::State from, Attending::State to) {
  const Lock hold(l.lock);
  Attending *best = nullptr;
  for (Attending &r : l.rows) if (r.state == from && (!best || r.row < best->row)) best = &r;
  if (!best) return nullptr;
  if (from == Attending::Free) {
    if (!busy() || !asked.load(std::memory_order_acquire) || unlisted.load(std::memory_order_acquire) ||
        nextRow.load(std::memory_order_relaxed) >= job.rows) return nullptr;
    const uint32_t row = nextRow.fetch_add(1, std::memory_order_relaxed);
    if (row >= job.rows) return nullptr;
    best->row = row;
  }
  best->state = to;
  return best;
}

bool SparseRows::multiply(uint32_t lane) {
  Lane &l = lanes[lane];
  if (Sums *const s = product(l)) {
    IndexPart::multiply(queries + size_t{s->of->row - job.choose} * IndexPart::kRowBytes, keys + s->panel * IndexPart::kPanelBytes, s->panels, s->at);
    const Lock hold(l.lock);
    s->state = Sums::Made;
    return true;
  }
  const auto step = [&](Attending::State from, Attending::State during, Attending::State then, void (*work)(PickPart::Row &)) {
    Attending *const r = take(l, from, during);
    if (!r) return false;
    work(*r->at);
    const Lock hold(l.lock);
    r->state = then;
    return true;
  };
  return step(Attending::Softened, Attending::Weighing, Attending::Weighed, PickPart::weigh) ||
         step(Attending::Gathered, Attending::Scoring, Attending::Scored, PickPart::score);
}

bool SparseRows::chooses(Lane &l) {
  Sums *s = nullptr;
  {
    const Lock hold(l.lock);
    for (Sums &one : l.sums) if (one.state == Sums::Made && (!s || one.of->row < s->of->row)) s = &one;   // the first rows are waited for
    if (!s) return false;
    s->state = Sums::Taken;
  }
  Choice &c = *s->of;
  const uint32_t row = c.row;
  IndexPart::weigh(s->at, s->panels, weights + size_t{row - job.choose} * IndexPart::kHeads, c.scores + size_t{s->panel} * IndexPart::kPanel);
  bool last;
  {
    const Lock hold(l.lock);
    s->state = Sums::Free;
    last = c.left == 1;
    if (!last) --c.left;
  }
  if (last) {
    const uint32_t groups = groupsOf(row);
    IndexPart::choose(c.scores, steps, groups, c.scores + size_t{panelsFor(groups)} * IndexPart::kPanel, job.lists + size_t{row} * IndexPart::kList);
    {
      const Lock hold(l.lock);
      c.left = 0;
    }
    if (row >= job.attend) unlisted.fetch_sub(1, std::memory_order_release);
    lists.done(job.marks, row, job.chosen);
  }
  if (last) open.fetch_sub(1, std::memory_order_release);
  return true;
}

void SparseRows::Marks::start(const std::vector<uint32_t> &marks, uint32_t from) {
  missing.clear();
  for (const uint32_t to : marks) missing.push_back(to - std::exchange(from, to));
  reached = 0;
}
void SparseRows::Marks::done(const std::vector<uint32_t> &marks, uint32_t row, const std::function<void(uint32_t)> &report) {
  const Lock hold(lock);
  --missing[size_t(std::ranges::upper_bound(marks, row) - marks.begin())];
  while (reached < missing.size() && !missing[reached]) report(reached++);
}

bool SparseRows::help(uint32_t lane) {
  Lane &l = lanes[lane];
  if (prepare(l) || chooses(l)) return true;
  const auto done = [&](Attending &r, Attending::State state) {
    const Lock hold(l.lock);
    r.state = state;
  };
  if (Attending *const r = take(l, Attending::Weighed, Attending::Writing)) {
    const uint32_t row = r->row;
    PickPart::output(*r->at, job.out + size_t{row - job.attend} * PickPart::kHeads * PickPart::kLatent);
    done(*r, Attending::Free);
    latents.done(job.ends, row, job.attended);
    open.fetch_sub(1, std::memory_order_release);
  } else if (Attending *const s = take(l, Attending::Scored, Attending::Softening)) {
    PickPart::soften(*s->at, job.sinks, PickPart::kTokens - 3 + (job.position + s->row) % 4);
    done(*s, Attending::Softened);
  } else if (Attending *const t = take(l, Attending::Free, Attending::Gathering)) {
    const size_t n = t->row - job.attend;
    PickPart::gather(job.pages.data(), job.lists + size_t{t->row} * IndexPart::kList, groupsOf(t->row),
                     job.latents + n * PickPart::kHeads * PickPart::kLatent, job.turned + n * PickPart::kHeads * PickPart::kQueryHead, *t->at);
    done(*t, Attending::Gathered);
  } else return false;
  return true;
}

} // namespace splash::cpu
