#pragma once

#include <atomic>
#include <cstddef>

namespace splash::cpu {

inline constexpr size_t kLine = 128;   // of the cache: what different threads write lies in different ones

// Held for some ten nanoseconds.
struct Lock {
  std::atomic<bool> &held;
  explicit Lock(std::atomic<bool> &l) : held(l) { while (held.exchange(true, std::memory_order_acquire)) {} }
  ~Lock() { held.store(false, std::memory_order_release); }
  Lock(const Lock &) = delete;
  Lock &operator=(const Lock &) = delete;
};

} // namespace splash::cpu
