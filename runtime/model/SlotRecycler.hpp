// Derived from Splash (Apache-2.0): runtime/model/SlotRecycler.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once

// The order the slots of a store are recycled in, and which key each holds:
// which slot a load's missing key takes, never one of a key the same load
// uses. The stores are an expert size's slots (model::ExpertStore), whose
// keys are experts, and a layer of the hot block cache of spilled K/V
// (model::KvBlockCache), whose keys are blocks' tier copies. A load is a
// number that grows from load to load; a long prefill chunk's (`chunk`)
// routes nearly every expert of its block, a scan of them.
//
// Adaptive replacement (ARC, Megiddo and Modha, FAST 2003): the slots of
// keys used once lately (T1) and of those used again since (T2), each
// recycled least recently used first, and the keys each recently gave up
// (ghosts, B1 and B2, as many as the slots). A miss of a key T1 gave up
// lately grows T1's target share, one T2 gave up shrinks it, and a slot is
// recycled from T1 while T1 holds more than its target, else from T2. So a
// set of keys used again and again stays while new keys pass through T1:
// decode cycles whose experts outnumber the slots keep hitting the ones they
// route most, where recycling the least recently used slot over the loop of
// layers would keep none (each cycle's experts of a layer gone before the
// next cycle routes them again). A long chunk's routes are a scan: its
// misses enter T1 at its least recently used end and leave no ghost, and its
// hits move nothing, so a prompt does not flush what decode steps route.
//
// The keys of the slots and of the ghosts are in flat tables, and the ghosts
// in lists over arrays as many as the slots: a claim allocates nothing, and
// only resize() and compact() do.
//
// One thread at a time uses it (no locking): the store's own, or the engine's
// between commands, which the store's mutex orders.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace splash::model {

class SlotRecycler final {
public:
  // `slots` slots, every one free.
  explicit SlotRecycler(uint32_t slots);

  // The slot that holds `key`, if any.
  [[nodiscard]] std::optional<uint32_t> find(uint64_t key) const noexcept;
  // Load `load` uses the key in `slot`.
  void touch(uint32_t slot, uint64_t load, bool chunk);
  // Whether load `load` touched or claimed `slot`, which it then never
  // recycles.
  [[nodiscard]] bool pinned(uint32_t slot, uint64_t load) const noexcept { return lastLoad_[slot] == load; }
  // The slot load `load`'s missing key `key` (unique in the store) takes:
  // free, or the one whose key to evict; then it holds `key` and is the
  // load's. Throws std::runtime_error when every slot holds a key the load
  // uses.
  [[nodiscard]] uint32_t claim(uint64_t key, uint64_t load, bool chunk);
  // `slot` holds no key (a failed load claimed it): the first claimed.
  void free(uint32_t slot);
  // Every slot free, and no ghost.
  void reset();
  // `slots` slots: those added are free, and those past it are gone with
  // their keys. The ghosts stay, as many as the slots at most: fewer keep the
  // newest, those of T1 within what T1 leaves of the slots.
  void resize(uint32_t slots);
  // `slots` slots, at most size(), keeping the keys that fit: while the keys
  // of the slots past them outnumber the free slots below them, the slot
  // ARC's REPLACE recycles gives its key up (`evicted`), without a ghost, as
  // resize() drops keys; then each key past them moves to the lowest free
  // slot below them, keeping its place in its list (`moved`, from and to),
  // and the slots past them go as resize() takes them. No load is under way,
  // so no slot is pinned.
  void compact(uint32_t slots, const std::function<void(uint32_t)> &evicted,
               const std::function<void(uint32_t, uint32_t)> &moved);

  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(list_.size()); }
  // The claims, not a scan's, of a key T1 or T2 gave up lately.
  [[nodiscard]] uint64_t ghostHits() const noexcept { return ghostHits_; }
  // The keys T1 and T2 gave up lately (|B1| + |B2|), at most size().
  [[nodiscard]] uint32_t ghosts() const noexcept { return recentGhosts_.count + frequentGhosts_.count; }

  // A decayed-frequency victim (ExpertStore's HY4_CC_STORE_FREQ), off until set, which only the expert store's
  // recyclers set (the KV block cache's stay ARC): each key keeps a count, kept after its eviction too, to which each
  // use (a touch or claim not a scan's) adds 1 after it decays by 2^(-d / halfLife), d the steps of `*step` (the
  // caller's count of decode steps) since its last use. A key's score at step t is log1p(its count decayed to t) -
  // log1p(min(steps since its last use, 10^6)), kept as its exponential (1 + count now) / (1 + steps idle), with
  // 2^(-s / halfLife) from a table. A claim recycles a free slot (the lowest) or else the slot not pinned by the load
  // whose key scores lowest; a scan's claim enters below every counted key (the oldest load's first) and a scan's
  // touch changes nothing. Equal scores: the one set by the earliest load (least recently used among equals), then
  // the lowest slot. The occupied slots are scored again (and the heap rebuilt) at the first victim search of each
  // step (touches and claims before it only update their keys), in a min-heap of slots with lazy updates. Keys index
  // (key >> 32) * stride + (key & 0xFFFFFFFF) below `keys`. ARC's lists are kept as before (the shrink path's order),
  // but no ghost is made.
  void setDecayedFrequency(double halfLife, const uint64_t *step, uint32_t stride, uint32_t keys);
  // What the frequency rule did: its victims, heap entries pushed and popped stale or pinned, and heap rebuilds.
  struct Counts final {
    uint64_t freqVictims = 0, freqPushes = 0, freqStale = 0, freqPinned = 0, freqRebuilds = 0;
  };
  [[nodiscard]] const Counts &counts() const noexcept { return counts_; }
  // Idleness counted in visits of the expert's own block (ExpertStore's HY4_CC_STORE_FREQ_OWNBLOCK, with the
  // frequency rule): at a victim search of a decode load of block j, a counted slot of block b > j (its block not
  // loaded yet in this step) is one step less idle than the steps since its last use: s = the loads of its own block
  // since its last use. A prompt load's search takes no step off. The caller announces each load before its touches and
  // claims (freqVisit: its block, decode or not). The heap keeps a lower bound of each slot's score: the step's
  // rescoring gives every slot its full idleness, which the rule can only raise; a search takes the top, scores it
  // under the rule, and if that is higher pushes it again at its score and looks on (the top is the victim once its
  // score is its stored one); a decode visit pushes its block's slots raised in this step again at full idleness (their
  // block is loaded now). The same victims as scoring every slot at every search.
  void freqVisit(uint32_t block, bool decode);

private:
  enum List : uint8_t { Free, Recent, Frequent };
  // A flat map from keys to values below UINT32_MAX: open addressing with
  // linear probing over at least twice as many buckets as it holds keys at
  // most (reserve), deletion by backward shift.
  class KeyIndex final {
  public:
    static constexpr uint32_t kAbsent = UINT32_MAX;
    // Holds up to `keys` keys from now on, with those it holds.
    void reserve(uint32_t keys);
    [[nodiscard]] uint32_t find(uint64_t key) const noexcept;
    // `key` is not held.
    void insert(uint64_t key, uint32_t value) noexcept;
    void erase(uint64_t key) noexcept;
    void clear() noexcept;

  private:
    [[nodiscard]] size_t home(uint64_t key) const noexcept {
      return static_cast<size_t>((key * 0x9e3779b97f4a7c15ull) >> shift_);
    }
    [[nodiscard]] size_t next(size_t bucket) const noexcept { return (bucket + 1) & (keys_.size() - 1); }

    std::vector<uint64_t> keys_;
    std::vector<uint32_t> values_;
    uint32_t shift_ = 63;
  };
  // A list of indices of the arrays `previous` and `next` link, least
  // recently used at its head.
  struct Order final {
    uint32_t head = UINT32_MAX, tail = UINT32_MAX, count = 0;
  };
  struct Links final {
    std::vector<uint32_t> previous, next;
    void unlink(Order &order, uint32_t at) noexcept;
    void append(Order &order, uint32_t at) noexcept;
    void prepend(Order &order, uint32_t at) noexcept;
    // `by` takes `at`'s place in the list.
    void replace(Order &order, uint32_t at, uint32_t by) noexcept;
  };

  [[nodiscard]] Order &slots(List list) noexcept { return list == Recent ? recent_ : frequent_; }
  [[nodiscard]] Order &ghosts(List list) noexcept { return list == Recent ? recentGhosts_ : frequentGhosts_; }
  void unlink(uint32_t slot);
  void append(uint32_t slot, List list);
  void prepend(uint32_t slot, List list);
  // The least recently used slot of `list` the load does not use, or none.
  [[nodiscard]] uint32_t oldest(List list, uint64_t load) const;
  // The frequency rule (setDecayedFrequency): a slot's place in the order (a scan's: below every counted key, by
  // load); a use now and a key's score now; the occupied slots scored again at a new step; the slot of the lowest
  // score not pinned by `load`; a claim.
  struct FreqEntry final {
    uint8_t counted = 0;
    double value = 0;
    uint64_t load = 0; // the load that set it (ties: the earlier first)
    uint32_t slot = 0, version = 0;
  };
  [[nodiscard]] double freqUseTwo(uint64_t key);
  [[nodiscard]] double freqScore(uint64_t index, int64_t now) const;
  void freqSync();
  void freqSet(uint32_t slot, bool counted, double value, uint64_t load);
  [[nodiscard]] uint32_t freqVictim(uint64_t load);
  [[nodiscard]] uint32_t freqClaim(uint64_t key, uint64_t load, bool chunk);
  void freqRebuild();
  // Recycles a slot of T1 or T2 (ARC's REPLACE, `frequentGhost` when the
  // key T2 gave up claims it): its key becomes a ghost, unless a scan brought
  // it.
  [[nodiscard]] uint32_t replace(uint64_t load, bool frequentGhost);
  // `slot` leaves its list and gives its key up, as a ghost or not.
  void evict(uint32_t slot, bool ghost);
  void addGhost(uint64_t key, List list);
  void dropGhost(uint32_t ghost);
  void forgetGhosts();
  // Before the arrays shrink to `slots`: drops the oldest ghosts past ARC's
  // bounds there (|T1| + |B1| and |B1| + |B2| at most the slots), and moves
  // those past `slots` to free places below it.
  void keepGhosts(uint32_t slots);

  std::vector<uint8_t> list_, scan_;
  Links links_;
  std::vector<uint32_t> free_;
  std::vector<uint64_t> key_, lastLoad_;
  Order recent_, frequent_;
  KeyIndex slotOf_;
  // The ghosts: each a key of B1 or B2 (ghostList_) in a list of its own, at
  // most as many as the slots; the unused ones are freeGhosts_.
  std::vector<uint64_t> ghostKey_;
  std::vector<uint8_t> ghostList_;
  Links ghostLinks_;
  std::vector<uint32_t> freeGhosts_;
  Order recentGhosts_, frequentGhosts_;
  KeyIndex ghostOf_;
  // T1's target size.
  uint64_t target_ = 0;
  uint64_t ghostHits_ = 0;
  // The frequency rule (setDecayedFrequency) and its counts.
  bool freq_ = false;
  const uint64_t *freqStep_ = nullptr;
  uint32_t freqStride_ = 0;
  double freqHalf_ = 0;
  std::vector<int64_t> freqLast_;            // the step of a key's last use
  std::vector<double> freqShort_;            // and its count then
  uint64_t freqHeapStep_ = UINT64_MAX;       // the step the heap's scores are of
  std::vector<double> freqDecay_;            // by steps idle: 2^(-s / H)
  std::vector<FreqEntry> freqSlot_; // a slot's current place (version: the heap entry that is current)
  std::vector<FreqEntry> freqHeap_, freqPinned_;
  uint64_t freqPinnedLoad_ = 0;
  // The load under way's block, and whether its searches take a step off later blocks (freqVisit).
  uint32_t freqVisitBlock_ = 0;
  bool freqVisitOwn_ = false;
  // A slot's score now: one step less idle for a key of a block after the visit's (freqVisit).
  [[nodiscard]] double freqScoreNow(uint64_t key, int64_t now) const;
  // The step (+1) in which a slot's heap entry was raised to its score under the rule (0: never; freqVictim).
  std::vector<uint64_t> freqRaised_;
  std::vector<uint32_t> freqRaisedList_; // the slots raised in this step (some since pushed again or reclaimed)
  Counts counts_;
};

} // namespace splash::model
