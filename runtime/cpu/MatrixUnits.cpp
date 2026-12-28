#include "cpu/MatrixUnits.hpp"

#include "cpu/ExpertPart.hpp"
#include "cpu/HistoryPart.hpp"
#include "cpu/Lock.hpp"
#include "cpu/ProductPart.hpp"
#include "cpu/SparseRows.hpp"

#include <pthread.h>
#include <signal.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

namespace splash::cpu {
namespace {
constexpr uint32_t kSlots = 8, kParts = 4, kLanes = SparseRows::kLanes;

uint64_t ticks() { return __builtin_arm_rsr64("cntvct_el0"); }
uint64_t control(const char *name) {
  uint64_t value = 0;
  size_t size = sizeof value;
  return sysctlbyname(name, &value, &size, nullptr, 0) ? 0 : value;
}

// Parts of at most so many rows: calls each(first row, rows).
template<class F> void cut(uint32_t rows, uint32_t most, F each) {
  if (!rows) return;
  const uint32_t cuts = (rows + most - 1) / most, size = ((rows + cuts - 1) / cuts + 31) / 32 * 32;
  for (uint32_t at = 0; at < rows; at += size) each(at, std::min(size, rows - at));
}

// Rests until another core writes the word, if it still holds `value`; the system's clock ends the rest after about a microsecond at the latest.
template<class T> void await(const std::atomic<T> &word, T value) {
  if (__builtin_arm_ldaex(reinterpret_cast<const volatile T *>(&word)) == value) __builtin_arm_wfe();
  else __builtin_arm_clrex();
}

// A job in the queue, and until its last output is written. An expert's part goes to one lane, a product's items to both, a run at a time. Token
// history is a product here, for each of its parts.
struct Job {
  std::vector<MatrixUnits::Piece> pieces;
  const float *latents = nullptr;
  _Float16 *out = nullptr;
  std::vector<MatrixUnits::Product> products;
  std::vector<MatrixUnits::History> history;
  std::function<void()> done;
  std::atomic<uint32_t> left{0};   // pieces, or items of the products
  // Under Queue::lock:
  uint32_t part = 0, item = 0;     // the next to be given to a lane
  uint64_t first = 0;              // the number of its first product among all jobs', from 1 on
  Job *next = nullptr;
  [[nodiscard]] bool fixed() const { return pieces.empty(); }
  [[nodiscard]] uint32_t parts() const { return uint32_t(pieces.size() + products.size() + history.size()); }   // of one kind
  [[nodiscard]] uint32_t items(uint32_t p) const {
    return !pieces.empty() ? 1 : products.empty() ? HistoryPart::kItems : products[p].outputs / RowsPart::kItem;
  }
};

// Rows in a lane, and what is still to do of them.
struct Part {
  Job *job = nullptr;
  ExpertPart expert;
  ProductPart product;
  HistoryPart history;
  const RowsPart *fixed = nullptr;   // the one of these two whose rows it has; none: an expert's
  uint32_t rows = 0;
  uint64_t sequence = 0;
  uint32_t count = 0;   // panels of 16 rows
  alignas(kLine) std::atomic<bool> busy{false};
  alignas(kLine) std::atomic<uint64_t> panels{0};   // of x, as tasks: sequence << 32 | count << 16 | the next
  alignas(kLine) std::atomic<uint32_t> itemsLeft[ExpertPart::kHidden / ExpertPart::kBlock] = {}, blocksLeft{0};
  std::atomic<uint32_t> left{0};   // down items; of a product the items given to the lane, and one while more may come
  alignas(kLine) std::atomic<uint32_t> xReady{0}, yReady{0};   // a bit for each panel that is complete

  static bool some(uint64_t panels) { return (panels & 0xffff) < (panels >> 16 & 0xffff); }
  [[nodiscard]] bool wantsPanels() const { return some(panels.load(std::memory_order_acquire)); }
  void inputPanel(uint32_t panel) { fixed ? fixed->inputPanel(panel) : expert.inputPanel(panel); }
  void multiply(const int8_t *weights, bool down, uint32_t panel, uint32_t end, int32_t *sums) const {
    fixed ? fixed->multiply(weights, panel, end, sums) : expert.multiply(weights, down, sums);
  }
  void output(const int32_t *sums, uint32_t item) const { fixed ? fixed->output(sums, item) : expert.output(sums, item); }
};

// The place of an item of 64 outputs: free for item i while state is 2 i; 2 i + 1 once a thread has unpacked its weights; free for item
// i + kSlots when its sums, which the unit's thread left here, have been used.
struct Slot {
  alignas(kLine) std::atomic<uint64_t> state{0};
  Part *of = nullptr;
  uint32_t item = 0;
  bool down = false, hurried = false;
  int8_t *weights = nullptr;
  int32_t *sums = nullptr;
};

// A cluster of cores.
struct Cluster {
  alignas(kLine) std::atomic<bool> unit{false};     // its matrix unit, held by the thread that multiplies
  alignas(kLine) std::atomic<uint64_t> news{0};     // grows when there is something to do
  alignas(kLine) std::atomic<uint64_t> manned{0};   // when a thread on one of its cores last looked for work, to within 20 us
  void tell() { news.fetch_add(1, std::memory_order_release); }
};

struct Queue;
// What the threads of a cluster do for a queue's jobs. The items of its parts come in an order that keeps the unit busy while the other threads bring
// an expert's part from its first products to the last: gate and up of part 0, of part 1, down of 0, gate and up of 2, down of 1, ... A product's
// items count as down items; they come when none of an expert are owed.
struct Lane {
  Cluster *cluster = nullptr;
  Queue *queue = nullptr;
  alignas(kLine) std::atomic<bool> lock{false};     // for the order of the items:
  enum Stage { Between, GateUp, Down } stage = Between;
  uint64_t opened = 0, current = 0;                 // parts so far; the one whose items come now
  uint32_t item = 0, end = 0;                       // the next, and the end of these
  bool owed = false;                                // the down items of the last part opened
  uint64_t product = 0;                             // the number of the product that the last part opened has rows of; 0: an expert's
  std::atomic<uint64_t> unpacking{0};               // items given to a thread so far
  alignas(kLine) std::atomic<uint64_t> multiplied{0};
  alignas(kLine) std::atomic<uint64_t> used{0};     // multiplied items whose sums a thread took
  Slot slots[kSlots];
  Part parts[kParts];
  void turn(Stage s, uint64_t part, uint32_t from, uint32_t to) { stage = s; current = part; item = from; end = to; }
};

// Jobs that are done in the order in which they came.
struct Queue {
  std::atomic<bool> lock{false};       // held for the order:
  std::atomic<Job *> first{nullptr};   // of those with something to give
  Job *newest = nullptr;
  uint64_t numbers = 0;                // of the products so far
  alignas(kLine) std::atomic<uint32_t> unfinished{0};   // jobs
  Lane lanes[kLanes];
  [[nodiscard]] bool noneLeft() const { return !first.load(std::memory_order_relaxed); }
};
} // namespace

struct MatrixUnits::State {
  explicit State(uint32_t count) {
    // A part takes over the panels and hidden outputs of the part before the last. An expert's first products follow that part's; a product, of which
    // the lane may have had few items, waits until that part has ended. Most of the room is for the widest products: untouched, it is no memory.
    constexpr size_t panels = size_t{ExpertPart::kRows} * kHidden, hidden = 4 * panels, wide = size_t{ProductPart::kRows} * ProductPart::kInputs;
    constexpr size_t weights = size_t{RowsPart::kItem} * ProductPart::kInputs, sums = size_t{RowsPart::kItem} * ProductPart::kRows * 4;
    constexpr size_t history = HistoryPart::kPanel * HistoryPart::kRows / 16, matrices = HistoryPart::kPanel * RowsPart::kItem / 16;
    constexpr size_t rows = 2 * panels + hidden + wide + history, items = weights + matrices + 2 * sums;   // for both queues
    if (posix_memalign(&room, 16384, kLanes * (2 * rows + kSlots * items))) throw std::bad_alloc();
    auto *next = static_cast<int8_t *>(room);
    const auto take = [&](size_t bytes) { return std::exchange(next, next + bytes); };
    for (Queue *q : {&jobs, &later}) for (uint32_t i = 0; i < kLanes; ++i) { q->lanes[i].queue = q; q->lanes[i].cluster = clusters + i; }
    for (Lane &l : jobs.lanes) {
      for (uint32_t i = 0; i < kParts; ++i) {
        ExpertPart &e = l.parts[i].expert, &other = l.parts[i % 2].expert;
        e.x = i < 2 ? take(panels) : other.x;
        e.y = i < 2 ? take(panels) : other.y;
        e.hidden = i < 2 ? reinterpret_cast<float *>(take(hidden)) : other.hidden;
        l.parts[i].product.panels = i < 2 ? take(wide) : l.parts[i % 2].product.panels;
      }
    }
    for (Lane &l : later.lanes)
      for (uint32_t i = 0; i < kParts; ++i) l.parts[i].history.panels = i < 2 ? take(history) : l.parts[i % 2].history.panels;
    for (Queue *q : {&jobs, &later}) for (Lane &l : q->lanes) for (uint32_t i = 0; i < kSlots; ++i) {
      l.slots[i].state = 2 * i;
      l.slots[i].weights = take(q == &later ? matrices : weights);
      l.slots[i].sums = reinterpret_cast<int32_t *>(take(sums));
    }
    for (uint32_t i = 0; i < count; ++i) threads.emplace_back([this] { work(); });
  }
  ~State() {
    stopping = true;
    calls.fetch_add(1);
    calls.notify_all();
    for (std::thread &t : threads) t.join();
    std::free(room);
  }

  // The lane of the cluster this thread runs on; kLanes on an efficiency core. The system numbers those first.
  uint32_t here() const {
    size_t cpu = 0;
    pthread_cpu_number_np(&cpu);
    return cpu < efficient ? kLanes : uint32_t(cpu - efficient) / cluster % kLanes;
  }
  // Whether a lane's jobs may go on: the later ones only while there is none of the others.
  bool turnOf(const Lane &l) const { return l.queue == &jobs || !(jobs.unfinished.load(std::memory_order_acquire) || sparse.busy()); }
  static bool last(std::atomic<uint32_t> &left) { return left.fetch_sub(1, std::memory_order_acq_rel) == 1; }

  void add(Queue &q, std::unique_ptr<Job> job) {
    for (uint32_t p = 0; p < job->parts(); ++p) job->left += job->items(p);
    if (!job->left) return job->done();
    {
      const Lock hold(q.lock);
      job->first = q.numbers + 1;
      if (job->fixed()) q.numbers += job->parts();
      if (q.noneLeft()) q.first.store(job.get(), std::memory_order_relaxed);
      else q.newest->next = job.get();
      q.newest = job.release();
      q.unfinished.fetch_add(1, std::memory_order_relaxed);
    }
    wake();
  }
  bool wake() {
    const uint64_t now = ticks();
    const bool were = now - called.exchange(now, std::memory_order_relaxed) < awake;
    calls.fetch_add(1, std::memory_order_release);
    calls.notify_all();
    return were;
  }
  void finish(Queue &q, Job *job) {   // a piece of it, or an item
    if (!last(job->left)) return;
    const std::unique_ptr<Job> end(job);
    job->done();
    q.unfinished.fetch_sub(1, std::memory_order_release);
  }

  // What comes next in the queue, if the lane has a place for it or it is more of the lane's product.
  struct Taken { Job *job = nullptr; uint32_t part = 0, from = 0, to = 0; };
  static Taken take(Queue &q, bool expert, bool product, uint64_t same) {
    const Lock hold(q.lock);
    Job *job = q.first.load(std::memory_order_relaxed);
    if (!job || !(job->fixed() ? product || same == job->first + job->part : expert)) return {};
    // The last items go one by one, so that both lanes end at about the same time.
    const uint32_t items = job->items(job->part), run = job->item + 2 * RowsPart::kRun < items ? RowsPart::kRun : 1;
    const Taken t{job, job->part, job->item, job->item + run};
    job->item = t.to % items;
    if (!job->item && ++job->part == job->parts()) q.first.store(job->next, std::memory_order_relaxed);
    return t;
  }
  bool release(Lane &l, Part &p) {
    if (!last(p.left)) return false;
    p.busy.store(false, std::memory_order_release);
    l.cluster->tell();
    return true;
  }
  // Under l.lock: a new part for the lane.
  void open(Lane &l, const Taken &t, uint64_t product) {
    if (l.product) release(l, l.parts[(l.opened - 1) % kParts]);
    l.product = product;
    Part &p = l.parts[l.opened % kParts];
    p.job = t.job;
    p.fixed = nullptr;
    if (product) {
      if (t.job->products.empty()) {
        static_cast<History &>(p.history) = t.job->history[t.part];
        p.fixed = &p.history; p.rows = p.history.rows;
      } else {
        static_cast<Product &>(p.product) = t.job->products[t.part];
        p.fixed = &p.product; p.rows = p.product.rows;
      }
      p.left.store(1, std::memory_order_relaxed);
    } else {
      const std::vector<Piece> &pieces = t.job->pieces;
      if (t.part + 1 < pieces.size()) __builtin_prefetch(pieces[t.part + 1].record);
      ExpertPart &e = p.expert;
      p.rows = e.rows = pieces[t.part].rows;
      e.picks = pieces[t.part].picks; e.latents = t.job->latents; e.out = t.job->out;
      e.read(pieces[t.part].record);
      e.padded = (e.rows + 15) / 16 * 16;
      const uint32_t blocks = e.width / e.kBlock;
      for (uint32_t b = 0; b < blocks; ++b) p.itemsLeft[b].store(e.kBlock / 32, std::memory_order_relaxed);
      p.blocksLeft.store(blocks, std::memory_order_relaxed);
      p.left.store(e.kDownItems, std::memory_order_relaxed);
    }
    p.sequence = l.opened++;
    p.count = (p.rows + 15) / 16;
    p.busy.store(true, std::memory_order_relaxed);
    p.xReady.store(0, std::memory_order_relaxed);
    p.yReady.store(0, std::memory_order_relaxed);
    p.panels.store(p.sequence << 32 | uint64_t{p.count} << 16, std::memory_order_release);
    l.cluster->tell();
  }
  // Under l.lock: what the lane's next items are of.
  bool next(Lane &l) {
    const auto free = [&](uint64_t part) { return !l.parts[part % kParts].busy.load(std::memory_order_acquire); };
    const bool expert = free(l.opened);
    const Taken t = take(*l.queue, expert, expert && free(l.opened + 2) && !l.owed, l.product);
    if (t.job) {
      const bool fixed = t.job->fixed();
      const uint64_t product = fixed ? t.job->first + t.part : 0;
      if (!fixed || product != l.product) open(l, t, product);
      Part &p = l.parts[(l.opened - 1) % kParts];
      if (fixed) p.left.fetch_add(t.to - t.from, std::memory_order_relaxed);
      if (fixed) l.turn(Lane::Down, p.sequence, t.from, t.to);
      else l.turn(Lane::GateUp, p.sequence, 0, p.expert.items(false));
    } else if (l.owed) {
      l.owed = false;
      l.turn(Lane::Down, l.opened - 1, 0, ExpertPart::kDownItems);
    } else return false;
    return true;
  }
  static bool free(const Lane &l, uint64_t i) { return l.slots[i % kSlots].state.load(std::memory_order_acquire) == 2 * i; }
  // Under l.lock: the next item, or what is left of a run, for the slots from i on. The number of items.
  uint32_t give(Lane &l, uint64_t i) {
    if (!free(l, i) || (l.stage == Lane::Between && !next(l))) return 0;
    Part &p = l.parts[l.current % kParts];
    const bool down = l.stage == Lane::Down;
    // An item that the unit would come to before a run is unpacked goes alone.
    const bool hurried = p.fixed && (i - l.multiplied.load(std::memory_order_relaxed)) * p.rows < ProductPart::kRows;
    const uint32_t count = p.fixed && !hurried ? l.end - l.item : 1;
    if (count > 1 && !free(l, i + 1)) return 0;
    for (uint32_t k = 0; k < count; ++k) {
      Slot &s = l.slots[(i + k) % kSlots];
      s.of = &p; s.item = l.item++; s.down = down; s.hurried = hurried;
    }
    if (l.item == l.end) {
      if (!down && l.owed) l.turn(Lane::Down, l.current - 1, 0, ExpertPart::kDownItems);
      else { l.stage = Lane::Between; l.owed |= !down; }
    }
    return count;
  }
  bool unpack(Lane &l) {
    if (!free(l, l.unpacking.load(std::memory_order_relaxed))) return false;
    uint64_t i;
    uint32_t count;
    {
      const Lock hold(l.lock);
      // The unit needs the panels of a part that another thread has just opened sooner than weights for later.
      if (std::ranges::any_of(l.parts, &Part::wantsPanels)) return true;
      i = l.unpacking.load(std::memory_order_relaxed);
      count = give(l, i);
      if (!count) return false;
      l.unpacking.store(i + count, std::memory_order_release);
    }
    const Slot &s = l.slots[i % kSlots];
    if (s.of->fixed) {
      int8_t *const weights[RowsPart::kRun] = {s.weights, l.slots[(i + 1) % kSlots].weights};
      s.of->fixed->unpack(s.item, count, weights, s.hurried);
    } else s.of->expert.unpack(s.item, s.down, s.weights);
    for (uint64_t k = i; k < i + count; ++k) l.slots[k % kSlots].state.store(2 * k + 1, std::memory_order_release);
    return true;
  }
  bool prepare(Lane &l) {
    for (Part &p : l.parts) {
      uint64_t w = p.panels.load(std::memory_order_acquire);
      while (Part::some(w)) {
        if (!p.panels.compare_exchange_weak(w, w + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
        p.inputPanel(uint32_t(w & 0xffff));
        p.xReady.fetch_or(1u << (w & 0xffff), std::memory_order_release);
        return true;
      }
    }
    return false;
  }
  bool useSums(Lane &l) {
    uint64_t i = l.used.load(std::memory_order_relaxed);
    do {
      // The processor may read `multiplied` before `used`, which then can be the larger one.
      if (i >= l.multiplied.load(std::memory_order_acquire)) return false;
    } while (!l.used.compare_exchange_weak(i, i + 1, std::memory_order_relaxed));
    Slot &s = l.slots[i % kSlots];
    Part &p = *s.of;
    const uint32_t block = s.item * 32 / ExpertPart::kBlock;
    const bool down = s.down;
    if (down) p.output(s.sums, s.item);
    else p.expert.activate(s.sums, s.item);
    s.state.store(2 * (i + kSlots), std::memory_order_release);
    l.cluster->tell();
    if (down) {
      Job *const job = p.job;   // once released, the part may be another job's
      const bool fixed = p.fixed;
      if (release(l, p) || fixed) finish(*l.queue, job);
    } else if (last(p.itemsLeft[block])) {
      p.expert.transform(block);
      if (last(p.blocksLeft)) { p.expert.downInputs(); p.yReady.store(~0u, std::memory_order_release); }
    }
    return true;
  }
  // Multiplies until the lane has nothing left or not its turn, or the thread has moved to another cluster. When it must wait, it does what nobody
  // else does.
  void useUnit(Lane &l) {
    const uint32_t home = here();
    do {
      const uint64_t i = l.multiplied.load(std::memory_order_relaxed);
      Slot &s = l.slots[i % kSlots];
      for (uint64_t state; (state = s.state.load(std::memory_order_acquire)) != 2 * i + 1;) {
        if (l.unpacking.load(std::memory_order_acquire) > i) await(s.state, state);
        else if (!turnOf(l) || (!useSums(l) && !prepare(l) && !unpack(l))) return;
      }
      const Part &p = *s.of;
      const auto &ready = s.down && !p.fixed ? p.yReady : p.xReady;
      for (uint32_t at = 0; at < p.count;) {
        const uint32_t seen = ready.load(std::memory_order_acquire);
        uint32_t to = std::min(at + uint32_t(std::countr_one(seen >> at)), p.count);
        if (to < p.count) to = p.fixed ? to / 2 * 2 : 0;   // a product's rows need not wait for all panels
        if (to > at) p.multiply(s.weights, s.down, at, to, s.sums);
        else if (!useSums(l) && !prepare(l)) await(ready, seen);
        at = std::max(at, to);
      }
      l.multiplied.store(i + 1, std::memory_order_release);
      l.cluster->tell();
    } while (home < kLanes && here() == home && turnOf(l));
  }
  bool help(Lane &l) {
    std::atomic<bool> &unit = l.cluster->unit;
    if (!unit.load(std::memory_order_relaxed) && !unit.exchange(true, std::memory_order_acquire)) {
      useUnit(l);
      unit.store(false, std::memory_order_release);
    }
    return useSums(l) || prepare(l) || unpack(l);
  }
  // Does something for a queue's jobs, if there is anything: for the thread's own cluster, or for the other one, when that may still have something
  // to give and the queue has not.
  bool serve(Queue &q, uint32_t lane) {
    Lane &own = q.lanes[lane];
    return turnOf(own) && (help(own) || (q.noneLeft() && help(q.lanes[1 - lane])));
  }
  // The same for a sparse layer's rows, of which either cluster takes the next.
  bool serve(uint32_t lane) {
    if (!sparse.busy()) return false;
    Cluster &c = clusters[lane];
    bool did = false;
    if (!c.unit.load(std::memory_order_relaxed) && !c.unit.exchange(true, std::memory_order_acquire)) {
      for (; here() == lane && sparse.multiply(lane); did = true) c.tell();
      c.unit.store(false, std::memory_order_release);
    }
    if (did) return true;
    if (!sparse.help(lane)) return false;
    c.tell();
    return true;
  }
  // Until a job comes. Threads that sleep in the kernel start on efficiency cores, and the system takes 5 to 30 ms to move them, so they
  // sleep only when none has come for a while.
  void rest(int64_t seen) const {
    for (const uint64_t since = ticks(); calls.load(std::memory_order_acquire) == seen;) {
      if (ticks() - since > awake) return calls.wait(seen, std::memory_order_acquire);
      await(calls, seen);
    }
  }
  // The lane that the thread is to help. One on an efficiency core would hold up the others: it only stays busy, for the system to move it,
  // unless no other is at work; kLanes.
  uint32_t post() {
    const uint32_t lane = here();
    const uint64_t now = ticks();
    const auto left = [&](const Cluster &c, uint64_t time) { return int64_t(now - c.manned.load(std::memory_order_relaxed)) > int64_t(time); };
    if (lane == kLanes) return left(clusters[0], unmanned) && left(clusters[1], unmanned) ? 0 : kLanes;
    if (left(clusters[lane], unmanned / 5)) clusters[lane].manned.store(now, std::memory_order_relaxed);
    return lane;
  }
  void work() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_setname_np("hy4 matrix units");
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, nullptr);   // no handler meets the matrix unit's state
    for (int64_t seen = 0;;) {
      rest(seen);
      seen = calls.load(std::memory_order_acquire);
      if (stopping) return;
      while (jobs.unfinished.load(std::memory_order_acquire) || later.unfinished.load(std::memory_order_acquire) || sparse.busy()) {
        const uint32_t lane = post();
        const Cluster &c = clusters[lane % kLanes];
        const uint64_t news = c.news.load(std::memory_order_acquire);
        if (lane < kLanes && (serve(jobs, lane) || serve(lane) || serve(later, lane))) continue;
        await(c.news, news);
      }
    }
  }

  const uint64_t awake = __builtin_arm_rsr64("cntfrq_el0") / 5, unmanned = __builtin_arm_rsr64("cntfrq_el0") / 10000;   // 0.2 s, 0.1 ms
  const uint32_t efficient = uint32_t(control("hw.perflevel1.logicalcpu")), cluster = std::max(1u, uint32_t(control("hw.perflevel0.cpusperl2")));
  Cluster clusters[kLanes];
  Queue jobs, later;
  SparseRows sparse;
  void *room = nullptr;
  alignas(kLine) std::atomic<int64_t> calls{0};   // to wake up
  std::atomic<uint64_t> called{0};                // the last time
  std::atomic<bool> stopping{false};
  std::vector<std::thread> threads;
};

bool MatrixUnits::available() { return control("hw.optional.arm.FEAT_SME2") && control("hw.optional.arm.sme_max_svl_b") == 64; }

MatrixUnits::MatrixUnits(uint32_t threads) {
  if (!available()) throw std::runtime_error("this processor has no matrix units");
  state_ = std::make_unique<State>(threads ? threads : std::max(1u, uint32_t(control("hw.perflevel0.logicalcpu")) - 1));
}
MatrixUnits::~MatrixUnits() = default;

bool MatrixUnits::wake() { return state_->wake(); }

double MatrixUnits::milliseconds(uint32_t rows, uint32_t width, uint32_t n) {
  // Picoseconds a weight, measured on an M4 Pro with nine threads while the GPU and the Neural Engine were busy: the products take a line in the
  // rows, unpacking a time of its own.
  double each = 0;
  cut(rows, ExpertPart::kRows, [&](uint32_t, uint32_t part) { each += std::max(1.3 + 0.279 * ((part + 15) / 16 * 16), n < 52 ? 8.4 : 16.5); });
  return each * 3 * kHidden * width * 1e-9;
}
double MatrixUnits::milliseconds(const Product &p) {
  double each = 0;   // as above; for 128 rows and more within 7%
  cut(p.rows, ProductPart::kRows, [&](uint32_t, uint32_t part) { each += 4.0 + 0.275 * ((part + 15) / 16 * 16); });
  return each * p.inputs * p.segments * p.outputs * 1e-9;
}

void MatrixUnits::start(std::span<const Piece> pieces, const float *latents, _Float16 *out, std::function<void()> done) {
  auto job = std::make_unique<Job>();
  for (const Piece &p : pieces)
    cut(p.rows, ExpertPart::kRows, [&](uint32_t at, uint32_t rows) { job->pieces.push_back({p.record, p.picks + at, rows}); });
  std::ranges::stable_sort(job->pieces, std::greater{}, &Piece::rows);   // the short ones last, so that both units end at about the same time
  job->latents = latents; job->out = out; job->done = std::move(done);
  state_->add(state_->jobs, std::move(job));
}
void MatrixUnits::start(std::span<const Product> products, std::function<void()> done) {
  auto job = std::make_unique<Job>();
  for (const Product &p : products) {
    if (p.inputs % 32 || p.outputs % RowsPart::kItem || size_t{p.inputs} * p.segments > ProductPart::kInputs)
      throw std::invalid_argument("a product that the matrix units do not take");
    cut(p.rows, ProductPart::kRows, [&](uint32_t at, uint32_t rows) {
      Product part = p;
      part.x += size_t{at} * p.inputs; part.y += size_t{at} * p.outputs; part.rows = rows;
      job->products.push_back(part);
    });
  }
  job->done = std::move(done);
  state_->add(state_->jobs, std::move(job));
}
void MatrixUnits::start(const History &h, std::function<void()> done) {
  auto job = std::make_unique<Job>();
  cut(h.rows, HistoryPart::kRows, [&](uint32_t at, uint32_t rows) {
    History part = h;
    part.x += size_t{at} * h.kInputs; part.keys += size_t{at} * h.kKeys * h.kOutputs; part.steps += at; part.values += size_t{at} * h.kOutputs;
    part.rows = rows;
    job->history.push_back(part);
  });
  job->done = std::move(done);
  state_->add(state_->later, std::move(job));
}
void MatrixUnits::start(Sparse rows) {
  state_->sparse.start(std::move(rows));
  state_->wake();
}
void MatrixUnits::attend() {
  state_->sparse.attend();
  state_->wake();
}
void MatrixUnits::endSparse() { state_->sparse.end(); }
size_t MatrixUnits::sparseRoom(uint32_t rows, uint32_t groups) { return SparseRows::bytes(rows, groups); }

} // namespace splash::cpu
