// Derived from Splash (Apache-2.0): runtime/model/SlotRecycler.cpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#include "model/SlotRecycler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kNone = UINT32_MAX;

// The frequency rule's heap order: a scan's entries below counted ones, then the lower value, then the entry set by
// the earlier load, then the lower slot (a min-heap through the standard heap functions, which keep the largest
// first).
struct FreqAbove final {
  template <class Entry> bool operator()(const Entry &a, const Entry &b) const noexcept {
    if (a.counted != b.counted) return a.counted > b.counted;
    if (a.value != b.value) return a.value > b.value;
    if (a.load != b.load) return a.load > b.load;
    return a.slot > b.slot;
  }
};

} // namespace

void SlotRecycler::KeyIndex::reserve(uint32_t keys) {
  const size_t buckets = std::bit_ceil(std::max<size_t>(2, 2 * size_t{keys}));
  std::vector<uint64_t> heldKeys = std::move(keys_);
  std::vector<uint32_t> heldValues = std::move(values_);
  keys_.assign(buckets, 0);
  values_.assign(buckets, kAbsent);
  shift_ = static_cast<uint32_t>(64 - std::countr_zero(buckets));
  for (size_t bucket = 0; bucket < heldValues.size(); ++bucket)
    if (heldValues[bucket] != kAbsent) insert(heldKeys[bucket], heldValues[bucket]);
}

uint32_t SlotRecycler::KeyIndex::find(uint64_t key) const noexcept {
  if (values_.empty()) return kAbsent;
  size_t bucket = home(key);
  while (values_[bucket] != kAbsent && keys_[bucket] != key) bucket = next(bucket);
  return values_[bucket];
}

void SlotRecycler::KeyIndex::insert(uint64_t key, uint32_t value) noexcept {
  size_t bucket = home(key);
  while (values_[bucket] != kAbsent) bucket = next(bucket);
  keys_[bucket] = key;
  values_[bucket] = value;
}

void SlotRecycler::KeyIndex::erase(uint64_t key) noexcept {
  if (values_.empty()) return;
  size_t hole = home(key);
  while (values_[hole] != kAbsent && keys_[hole] != key) hole = next(hole);
  if (values_[hole] == kAbsent) return;
  // Each key after the hole in its run moves into it unless its home lies
  // after the hole, up to the key: probing from its home would not reach it.
  for (size_t bucket = next(hole); values_[bucket] != kAbsent; bucket = next(bucket)) {
    const size_t from = home(keys_[bucket]);
    const bool homeAfterHole = hole <= bucket ? hole < from && from <= bucket : hole < from || from <= bucket;
    if (homeAfterHole) continue;
    keys_[hole] = keys_[bucket];
    values_[hole] = values_[bucket];
    hole = bucket;
  }
  values_[hole] = kAbsent;
}

void SlotRecycler::KeyIndex::clear() noexcept { std::ranges::fill(values_, kAbsent); }

void SlotRecycler::Links::unlink(Order &order, uint32_t at) noexcept {
  (previous[at] == kNone ? order.head : next[previous[at]]) = next[at];
  (next[at] == kNone ? order.tail : previous[next[at]]) = previous[at];
  --order.count;
}

void SlotRecycler::Links::append(Order &order, uint32_t at) noexcept {
  previous[at] = order.tail;
  next[at] = kNone;
  (order.tail == kNone ? order.head : next[order.tail]) = at;
  order.tail = at;
  ++order.count;
}

void SlotRecycler::Links::prepend(Order &order, uint32_t at) noexcept {
  next[at] = order.head;
  previous[at] = kNone;
  (order.head == kNone ? order.tail : previous[order.head]) = at;
  order.head = at;
  ++order.count;
}

void SlotRecycler::Links::replace(Order &order, uint32_t at, uint32_t by) noexcept {
  previous[by] = previous[at];
  next[by] = next[at];
  (previous[at] == kNone ? order.head : next[previous[at]]) = by;
  (next[at] == kNone ? order.tail : previous[next[at]]) = by;
}

SlotRecycler::SlotRecycler(uint32_t slots) { resize(slots); }

void SlotRecycler::unlink(uint32_t slot) {
  links_.unlink(slots(List(list_[slot])), slot);
  list_[slot] = Free;
}

void SlotRecycler::append(uint32_t slot, List list) {
  list_[slot] = list;
  links_.append(slots(list), slot);
}

void SlotRecycler::prepend(uint32_t slot, List list) {
  list_[slot] = list;
  links_.prepend(slots(list), slot);
}

uint32_t SlotRecycler::oldest(List list, uint64_t load) const {
  uint32_t slot = list == Recent ? recent_.head : frequent_.head;
  while (slot != kNone && lastLoad_[slot] == load) slot = links_.next[slot];
  return slot;
}

void SlotRecycler::addGhost(uint64_t key, List list) {
  // ARC keeps |B1| + |B2| at most the slots: a ghost's claim drops it before
  // a slot is recycled, and a recycling past the target drops one first.
  if (freeGhosts_.empty()) throw std::logic_error("a slot recycler holds more ghosts than slots");
  const uint32_t ghost = freeGhosts_.back();
  freeGhosts_.pop_back();
  ghostKey_[ghost] = key;
  ghostList_[ghost] = list;
  ghostLinks_.append(ghosts(list), ghost);
  ghostOf_.insert(key, ghost);
}

void SlotRecycler::dropGhost(uint32_t ghost) {
  ghostLinks_.unlink(ghosts(List(ghostList_[ghost])), ghost);
  ghostOf_.erase(ghostKey_[ghost]);
  freeGhosts_.push_back(ghost);
}

void SlotRecycler::keepGhosts(uint32_t slots) {
  while (recentGhosts_.count && recent_.count + recentGhosts_.count > slots) dropGhost(recentGhosts_.head);
  while (recentGhosts_.count + frequentGhosts_.count > slots)
    dropGhost(frequentGhosts_.count ? frequentGhosts_.head : recentGhosts_.head);
  // As many places below `slots` are free as ghosts lie past it.
  std::erase_if(freeGhosts_, [slots](uint32_t ghost) { return ghost >= slots; });
  for (Order *order : {&recentGhosts_, &frequentGhosts_}) {
    for (uint32_t ghost = order->head; ghost != kNone;) {
      const uint32_t next = ghostLinks_.next[ghost];
      if (ghost >= slots) {
        const uint32_t place = freeGhosts_.back();
        freeGhosts_.pop_back();
        ghostKey_[place] = ghostKey_[ghost];
        ghostList_[place] = ghostList_[ghost];
        ghostLinks_.replace(*order, ghost, place);
        ghostOf_.erase(ghostKey_[ghost]);
        ghostOf_.insert(ghostKey_[place], place);
      }
      ghost = next;
    }
  }
}

void SlotRecycler::forgetGhosts() {
  recentGhosts_ = frequentGhosts_ = {};
  ghostOf_.clear();
  freeGhosts_.clear();
  for (uint32_t ghost = static_cast<uint32_t>(ghostKey_.size()); ghost-- > 0;) freeGhosts_.push_back(ghost);
}

void SlotRecycler::evict(uint32_t slot, bool ghost) {
  const List list = List(list_[slot]);
  if (freq_) ++freqSlot_[slot].version;
  unlink(slot);
  slotOf_.erase(key_[slot]);
  if (ghost && !scan_[slot]) addGhost(key_[slot], list);
  scan_[slot] = 0;
}

void SlotRecycler::setDecayedFrequency(double halfLife, const uint64_t *step, uint32_t stride, uint32_t keys) {
  freq_ = halfLife > 0 && step;
  if (!freq_) return;
  freqStep_ = step;
  freqStride_ = stride;
  freqHalf_ = halfLife;
  freqHeapStep_ = UINT64_MAX;
  // Never used = last use 10^6 steps before the clock's start, count 0.
  freqLast_.assign(keys, -1000000);
  freqShort_.assign(keys, 0.0);
  constexpr size_t kTable = 8192;
  freqDecay_.resize(kTable);
  for (size_t idle = 0; idle < kTable; ++idle) freqDecay_[idle] = std::exp2(-double(idle) / freqHalf_);
  freqSlot_.assign(size(), {});
  for (uint32_t slot = 0; slot < size(); ++slot) freqSlot_[slot].slot = slot;
  freqRaised_.assign(size(), 0);
  freqHeap_.clear();
  freqPinned_.clear();
}

double SlotRecycler::freqUseTwo(uint64_t key) {
  // v = v x 2^(-d / h) + 1, d = now - last; then last = now.
  const uint64_t index = (key >> 32) * freqStride_ + (key & 0xFFFFFFFFu);
  const int64_t now = static_cast<int64_t>(*freqStep_);
  const double d = double(now - freqLast_[index]);
  freqShort_[index] = freqShort_[index] * std::exp2(-d / freqHalf_) + 1.0;
  freqLast_[index] = now;
  return freqScore(index, now);
}

double SlotRecycler::freqScore(uint64_t index, int64_t now) const {
  // log1p(v x 2^(-s / H)) - log1p(min(s, 10^6)), as its exponential: (1 + v x 2^(-s / H)) / (1 + min(s, 10^6)), the
  // same order up to rounding.
  const int64_t idle = now - freqLast_[index];
  if (idle >= 0 && size_t(idle) < freqDecay_.size())
    return (1.0 + freqShort_[index] * freqDecay_[size_t(idle)]) / (1.0 + double(idle));
  const double capped = std::min(double(idle), 1e6);
  return (1.0 + freqShort_[index] * std::exp2(-double(idle) / freqHalf_)) / (1.0 + capped);
}

double SlotRecycler::freqScoreNow(uint64_t key, int64_t now) const {
  const uint64_t index = (key >> 32) * freqStride_ + (key & 0xFFFFFFFFu);
  // A key of a block the step has not loaded yet is one step less idle (never below none).
  if (freqVisitOwn_ && (key >> 32) > freqVisitBlock_)
    return freqScore(index, std::max<int64_t>(now - 1, freqLast_[index]));
  return freqScore(index, now);
}

void SlotRecycler::freqVisit(uint32_t block, bool decode) {
  freqVisitBlock_ = block;
  freqVisitOwn_ = decode && freq_;
  // Slots raised in this step whose block is loaded by now (all of them at a prompt load) go back to full idleness
  // from this load on; a heap not of this step yet is scored whole at the step's first victim search (freqSync).
  if (freqHeapStep_ != *freqStep_) return;
  if (freqRaisedList_.empty()) return;
  const int64_t now = static_cast<int64_t>(*freqStep_);
  for (size_t at = 0; at < freqRaisedList_.size();) {
    const uint32_t slot = freqRaisedList_[at];
    const bool raised = slot < size() && freqRaised_[slot] == *freqStep_ + 1;
    if (raised && freqVisitOwn_ && (key_[slot] >> 32) > block) {
      ++at;
      continue;
    }
    freqRaisedList_[at] = freqRaisedList_.back();
    freqRaisedList_.pop_back();
    if (!raised || list_[slot] == Free || !freqSlot_[slot].counted) continue;
    freqRaised_[slot] = 0;
    FreqEntry &entry = freqSlot_[slot];
    const uint64_t key = key_[slot];
    entry.value = freqScore((key >> 32) * freqStride_ + (key & 0xFFFFFFFFu), now);
    ++entry.version;
    freqHeap_.push_back(entry);
    std::push_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
  }
  if (freqHeap_.size() > 4 * size_t{size()} + 1024) freqRebuild();
}

void SlotRecycler::freqSync() {
  if (*freqStep_ == freqHeapStep_) return;
  freqHeapStep_ = *freqStep_;
  freqRaisedList_.clear();
  const int64_t now = static_cast<int64_t>(*freqStep_);
  for (uint32_t slot = 0; slot < size(); ++slot) {
    FreqEntry &entry = freqSlot_[slot];
    if (list_[slot] == Free || !entry.counted) continue;
    entry.value = freqScore((key_[slot] >> 32) * freqStride_ + (key_[slot] & 0xFFFFFFFFu), now);
    ++entry.version;
  }
  freqRebuild();
}

void SlotRecycler::freqSet(uint32_t slot, bool counted, double value, uint64_t load) {
  if (slot < freqRaised_.size()) freqRaised_[slot] = 0;
  FreqEntry &entry = freqSlot_[slot];
  entry.counted = counted;
  entry.value = value;
  entry.load = load;
  ++entry.version;
  // Before the step's first victim search the heap is of the step before; its rescoring takes this entry up then.
  if (freqHeapStep_ != *freqStep_) return;
  freqHeap_.push_back(entry);
  std::push_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
  ++counts_.freqPushes;
  if (freqHeap_.size() > 4 * size_t{size()} + 1024) freqRebuild();
}

void SlotRecycler::freqRebuild() {
  freqHeap_.clear();
  freqPinned_.clear();
  for (uint32_t slot = 0; slot < size(); ++slot)
    if (list_[slot] != Free) freqHeap_.push_back(freqSlot_[slot]);
  std::make_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
  ++counts_.freqRebuilds;
}

uint32_t SlotRecycler::freqVictim(uint64_t load) {
  freqSync();
  const auto current = [&](const FreqEntry &entry) {
    return entry.slot < size() && list_[entry.slot] != Free && freqSlot_[entry.slot].version == entry.version;
  };
  // The slots a load pins leave the heap while it claims, and come back at the next load's first claim.
  if (freqPinnedLoad_ != load) {
    for (const FreqEntry &entry : freqPinned_)
      if (current(entry)) {
        freqHeap_.push_back(entry);
        std::push_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
      }
    freqPinned_.clear();
    freqPinnedLoad_ = load;
  }
  while (!freqHeap_.empty()) {
    const FreqEntry top = freqHeap_.front();
    if (!current(top)) {
      std::pop_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
      freqHeap_.pop_back();
      ++counts_.freqStale;
      continue;
    }
    if (lastLoad_[top.slot] == load) {
      std::pop_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
      freqHeap_.pop_back();
      freqPinned_.push_back(top);
      ++counts_.freqPinned;
      continue;
    }
    // The top's score under the own-block idleness (freqVisit); higher than its lower bound, it goes back at its score
    // and the search looks on.
    if (freqVisitOwn_ && top.counted) {
      const double value = freqScoreNow(key_[top.slot], static_cast<int64_t>(*freqStep_));
      if (value != top.value) {
        std::pop_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
        freqHeap_.pop_back();
        FreqEntry &entry = freqSlot_[top.slot];
        entry.value = value;
        ++entry.version;
        if (freqRaised_[top.slot] != *freqStep_ + 1) freqRaisedList_.push_back(top.slot);
        freqRaised_[top.slot] = *freqStep_ + 1;
        freqHeap_.push_back(entry);
        std::push_heap(freqHeap_.begin(), freqHeap_.end(), FreqAbove{});
        continue;
      }
    }
    ++counts_.freqVictims;
    return top.slot;
  }
  throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
}

uint32_t SlotRecycler::freqClaim(uint64_t key, uint64_t load, bool chunk) {
  uint32_t slot;
  if (!free_.empty()) {
    slot = free_.back();
    free_.pop_back();
  } else {
    slot = freqVictim(load);
    evict(slot, false);
  }
  key_[slot] = key;
  lastLoad_[slot] = load;
  scan_[slot] = chunk;
  slotOf_.insert(key, slot);
  // ARC's lists only order the shrink path here: a new key enters T1 (a scan's at its cold end).
  if (chunk) prepend(slot, Recent);
  else append(slot, Recent);
  freqSet(slot, !chunk, chunk ? double(load) : freqUseTwo(key), load);
  return slot;
}

uint32_t SlotRecycler::replace(uint64_t load, bool frequentGhost) {
  const bool fromRecent =
      recent_.count && (recent_.count > target_ || (frequentGhost && recent_.count == target_));
  uint32_t slot = oldest(fromRecent ? Recent : Frequent, load);
  if (slot == kNone) slot = oldest(fromRecent ? Frequent : Recent, load);
  if (slot == kNone) throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
  evict(slot, true);
  return slot;
}

std::optional<uint32_t> SlotRecycler::find(uint64_t key) const noexcept {
  const uint32_t slot = slotOf_.find(key);
  if (slot == KeyIndex::kAbsent) return std::nullopt;
  return slot;
}

void SlotRecycler::touch(uint32_t slot, uint64_t load, bool chunk) {
  lastLoad_[slot] = load;
  // A scan moves nothing; another use makes a key of T1 frequent.
  if (chunk) return;
  if (freq_) {
    freqSet(slot, true, freqUseTwo(key_[slot]), load);
  }
  unlink(slot);
  scan_[slot] = 0;
  append(slot, Frequent);
}

uint32_t SlotRecycler::claim(uint64_t key, uint64_t load, bool chunk) {
  if (freq_) return freqClaim(key, load, chunk);
  const uint64_t slots = size();
  const uint32_t ghost = ghostOf_.find(key);
  const List gaveUp = ghost == KeyIndex::kAbsent ? Free : List(ghostList_[ghost]);
  const auto take = [&](bool frequentGhost) {
    if (free_.empty()) return replace(load, frequentGhost);
    const uint32_t slot = free_.back();
    free_.pop_back();
    return slot;
  };
  uint32_t slot = kNone;
  bool frequent = false;
  if (!chunk && gaveUp != Free) {
    // The list that gave the key up lately grows its share; then the key
    // stops being a ghost before a slot is recycled, which may add one.
    const Order &mine = ghosts(gaveUp), &other = ghosts(gaveUp == Recent ? Frequent : Recent);
    const uint64_t step = std::max<uint64_t>(1, other.count / mine.count);
    target_ = gaveUp == Recent ? std::min<uint64_t>(slots, target_ + step) : target_ > step ? target_ - step : 0;
    ++ghostHits_;
    dropGhost(ghost);
    slot = take(gaveUp == Frequent);
    frequent = true;
  } else {
    if (gaveUp != Free) dropGhost(ghost);
    if (free_.empty()) {
      const uint64_t recent = recent_.count + recentGhosts_.count;
      const uint64_t all = recent + frequent_.count + frequentGhosts_.count;
      if (recent >= slots) {
        if (recent_.count < slots && recentGhosts_.count) {
          dropGhost(recentGhosts_.head);
          slot = replace(load, false);
        } else {
          // T1 holds every slot: its oldest goes without a ghost.
          slot = oldest(Recent, load);
          if (slot == kNone) throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
          evict(slot, false);
        }
      } else {
        if (all >= 2 * slots && frequentGhosts_.count) dropGhost(frequentGhosts_.head);
        slot = replace(load, false);
      }
    } else {
      slot = take(false);
    }
  }
  key_[slot] = key;
  lastLoad_[slot] = load;
  scan_[slot] = chunk;
  slotOf_.insert(key, slot);
  if (frequent) append(slot, Frequent);
  else if (chunk) prepend(slot, Recent);
  else append(slot, Recent);
  return slot;
}

void SlotRecycler::free(uint32_t slot) {
  if (freq_) ++freqSlot_[slot].version;
  if (list_[slot] != Free) {
    unlink(slot);
    slotOf_.erase(key_[slot]);
    free_.push_back(slot);
  }
  scan_[slot] = 0;
  lastLoad_[slot] = 0;
}

void SlotRecycler::reset() {
  if (freq_) {
    for (FreqEntry &entry : freqSlot_) ++entry.version;
    std::ranges::fill(freqRaised_, 0);
    freqHeap_.clear();
    freqPinned_.clear();
  }
  recent_ = frequent_ = {};
  slotOf_.clear();
  forgetGhosts();
  target_ = 0;
  free_.clear();
  for (uint32_t slot = size(); slot-- > 0;) free_.push_back(slot);
  std::ranges::fill(list_, uint8_t{Free});
  std::ranges::fill(scan_, uint8_t{0});
  std::ranges::fill(lastLoad_, 0);
}

void SlotRecycler::resize(uint32_t slots) {
  const uint32_t held = size();
  const bool fewer = slots < held;
  if (fewer) {
    for (uint32_t slot = slots; slot < held; ++slot)
      if (list_[slot] != Free) evict(slot, false);
    std::erase_if(free_, [slots](uint32_t slot) { return slot >= slots; });
    target_ = std::min<uint64_t>(target_, slots);
    keepGhosts(slots);
  }
  list_.resize(slots, Free);
  scan_.resize(slots, 0);
  if (freq_) {
    for (uint32_t slot = slots; slot < freqSlot_.size(); ++slot) ++freqSlot_[slot].version;
    freqSlot_.resize(slots);
    for (uint32_t slot = 0; slot < slots; ++slot) freqSlot_[slot].slot = slot;
    freqRaised_.resize(slots, 0);
  }
  links_.previous.resize(slots);
  links_.next.resize(slots);
  key_.resize(slots);
  lastLoad_.resize(slots, 0);
  for (uint32_t slot = slots; slot-- > held;) free_.push_back(slot);
  slotOf_.reserve(slots);
  // As many ghosts as slots: more add free ones.
  ghostKey_.resize(slots);
  ghostList_.resize(slots);
  ghostLinks_.previous.resize(slots);
  ghostLinks_.next.resize(slots);
  if (!fewer)
    for (uint32_t ghost = slots; ghost-- > held;) freeGhosts_.push_back(ghost);
  ghostOf_.reserve(slots);
}

void SlotRecycler::compact(uint32_t slots, const std::function<void(uint32_t)> &evicted,
                           const std::function<void(uint32_t, uint32_t)> &moved) {
  const uint32_t held = size();
  if (slots > held) throw std::invalid_argument("a slot recycler compacts to more slots than it holds");
  uint32_t past = 0;
  for (uint32_t slot = slots; slot < held; ++slot) past += list_[slot] != Free;
  std::erase_if(free_, [slots](uint32_t slot) { return slot >= slots; });
  // REPLACE's choice: T1's least recently used slot while T1 holds more than
  // its target, else T2's; a victim below the slots frees one there, and one
  // past them takes a key less to move.
  while (past > free_.size()) {
    const bool fromRecent = recent_.count > target_;
    uint32_t slot = fromRecent ? recent_.head : frequent_.head;
    if (slot == kNone) slot = fromRecent ? frequent_.head : recent_.head;
    evict(slot, false);
    lastLoad_[slot] = 0;
    if (slot < slots) free_.push_back(slot);
    else --past;
    evicted(slot);
  }
  // The lowest free slot first, here and for the claims after.
  std::ranges::sort(free_, std::ranges::greater{});
  for (uint32_t from = slots; from < held; ++from) {
    if (list_[from] == Free) continue;
    const uint32_t to = free_.back();
    free_.pop_back();
    const List list = List(list_[from]);
    links_.replace(this->slots(list), from, to);
    list_[to] = list;
    list_[from] = Free;
    key_[to] = key_[from];
    lastLoad_[to] = lastLoad_[from];
    scan_[to] = scan_[from];
    scan_[from] = 0;
    if (freq_) {
      ++freqSlot_[from].version;
      freqSet(to, freqSlot_[from].counted, freqSlot_[from].value, freqSlot_[from].load);
      freqRaised_[to] = freqRaised_[from];
      if (freqStep_ && freqRaised_[to] == *freqStep_ + 1) freqRaisedList_.push_back(to);
    }
    slotOf_.erase(key_[to]);
    slotOf_.insert(key_[to], to);
    moved(from, to);
  }
  resize(slots);
}

} // namespace splash::model
