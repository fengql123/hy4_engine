#pragma once
// the kernel variant of each decode product family by row count, measured on the running
// device at start-up (hy4/Target.cpp calibrateKernels) instead of the compiled table row. The compiled rule
// (WeightPolicy's seed, from the one M4 Pro it was measured on) only answers a decision that has no measurement
// yet, and every decision when HY4_KERNEL_SELECT=compiled.
//
// A unit is one decision: a family and, for the trunk, one projection shape. Its variant at a row count is a
// small code (0 = the seed's rule); WeightPolicy decodes it and falls back to the seed when the code does not
// apply at that row count. The table is written once before serving and read-only afterwards, so a choice that
// changes results is fixed for the whole engine run.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace splash::metal {

enum class KernelFamily : uint8_t { Trunk = 1, Router = 2, Expert = 3, KvB = 4 };

class KernelTable final {
public:
  static constexpr uint32_t kMaxRows = 64;
  static KernelTable &instance() noexcept;

  static constexpr uint64_t key(KernelFamily f, uint64_t shape) noexcept {
    return (uint64_t(f) << 56) | (shape & ((uint64_t{1} << 56) - 1));
  }
  static constexpr uint64_t trunkKey(uint32_t k, uint32_t n, uint32_t block, bool readout, uint32_t rate) noexcept {
    return key(KernelFamily::Trunk, (uint64_t(k) << 36) ^ (uint64_t(n) << 14) ^ (uint64_t(block) << 4) ^
                                        (uint64_t(rate & 0x3ff) << 46) ^ uint64_t(readout));
  }
  static constexpr uint64_t routerKey(uint32_t k, uint32_t n) noexcept {
    return key(KernelFamily::Router, (uint64_t(k) << 20) | n);
  }
  // Expert groups: 0 = layers 2-17 (early), 1 = layers 18+ (late), 2 = layer 1 (the first routed layer).
  static constexpr uint32_t expertGroup(uint32_t layer) noexcept { return layer == 1 ? 2u : layer < 18 ? 0u : 1u; }
  static constexpr uint64_t expertKey(uint32_t group) noexcept { return key(KernelFamily::Expert, group); }
  static constexpr uint64_t kvbKey() noexcept { return key(KernelFamily::KvB, 0); }

  // The variant for (unit, rows): a calibration probe first, then a family force (HY4_KERNEL_FORCE, check
  // runs), then the measured table; 0 (the seed) otherwise.
  int16_t choice(uint64_t unit, uint32_t rows) const noexcept {
    if (probe_.active && probe_.unit == unit && probe_.rows == rows) return probe_.variant;
    if (forced_) {
      const int16_t f = forceOf(KernelFamily(unit >> 56));
      if (f) return f;
    }
    if (!measured_ || rows > kMaxRows) return 0;
    for (const auto &e : entries_)
      if (e.unit == unit) return e.variant[rows];
    return 0;
  }
  void set(uint64_t unit, uint32_t rows, int16_t variant);
  // The calibration's probe: (unit, rows) answers `variant` until clear().
  void probe(uint64_t unit, uint32_t rows, int16_t variant) noexcept { probe_ = {true, unit, rows, variant}; }
  void clearProbe() noexcept { probe_.active = false; }
  // HY4_KERNEL_SELECT=measured (default) | compiled.
  bool measuredMode() const noexcept { return mode_; }
  void activate() noexcept { measured_ = mode_; }
  bool active() const noexcept { return measured_; }
  // Units whose measured choice differs from the seed somewhere (the cache namespace changes only then).
  uint32_t departures() const noexcept;
  // A short digest of the whole table (cache namespace, logs).
  std::string digest() const;
  // Saved table: one line a unit, keyed by `fingerprint` (device, OS build, engine build, weight file).
  bool load(const std::string &path, const std::string &fingerprint);
  bool save(const std::string &path, const std::string &fingerprint) const;
  void clear() noexcept { entries_.clear(); }
  size_t units() const noexcept { return entries_.size(); }

private:
  KernelTable();
  int16_t forceOf(KernelFamily f) const noexcept {
    const auto i = uint32_t(f);
    return i < force_.size() ? force_[i] : int16_t(0);
  }
  struct Entry {
    uint64_t unit;
    std::array<int16_t, kMaxRows + 1> variant{};
  };
  struct Probe {
    bool active = false;
    uint64_t unit = 0;
    uint32_t rows = 0;
    int16_t variant = 0;
  } probe_;
  std::vector<Entry> entries_;
  std::array<int16_t, 8> force_{};
  bool forced_ = false, mode_ = true, measured_ = false;
};

// Trunk variant codes (0 = the seed's rule).
//   kind 1: vector t_gemvc; kind 2: vector t_staged; kind 3: matrix tile with
//   height (0 law, 1 next multiple of 8, 2 next even count, 3 next multiple of 4),
//   chains (0 law, 1 t_xmma, 2.. (S,U) from kTrunkChains) and K splits (0 law, s = 2^(s-1)).
struct TrunkVariant {
  uint8_t kind = 0, height = 0, chains = 0, splits = 0;
  static constexpr int16_t pack(uint8_t kind, uint8_t height = 0, uint8_t chains = 0, uint8_t splits = 0) noexcept {
    return int16_t(kind | (height << 2) | (chains << 4) | (splits << 8));
  }
  static constexpr TrunkVariant of(int16_t v) noexcept {
    return {uint8_t(v & 3), uint8_t((v >> 2) & 3), uint8_t((v >> 4) & 15), uint8_t((v >> 8) & 7)};
  }
};
// The t_xmmb (accumulator sets, unroll) pairs hy4cd_trunk.metal instantiates (X8_CHS; (1,8) at 8 and 16 rows).
inline constexpr std::array<std::array<uint8_t, 2>, 7> kTrunkChains{
    {{1, 2}, {2, 1}, {2, 2}, {4, 2}, {2, 4}, {1, 4}, {1, 8}}};
// Router codes: 1 r_gemv, 2 r10mma (matrix), 3 r_full. Expert codes: 1 narrow, 2 wide.
// kv_b codes: 1 packed t_kvb_R, 2 t_kvb_mma / mmd tiles, 3 the bf16 absorb / expand kernels.

} // namespace splash::metal
