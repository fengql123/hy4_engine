#pragma once
// HY4_AHEAD_ADAPT=1, default off; the default reads every forecast proposal, as the fork: the read-ahead
// depth is learned while running, per layer and proposal rank (1 = the highest forecast score among the layer's
// non-resident proposals). No compiled depth and no byte constant:
//  - per (layer, rank) a decayed sum of read-ahead bytes read and of those bytes a demand used (ReadStream credits);
//  - the break-even used share b = (cost of one unused read) / (cost of one blocking miss avoided), both measured in
//    the run: unused read = mean missed-record MB x the slope of store stall (ms) on read-ahead MB over passes
//    (decayed least squares); miss = decayed stall ms / decayed blocking misses;
//  - rank r of a layer is read while it has no label yet (optimistic start), while its used share is at least b,
//    or once every `explore` passes after it was last read (so its share stays estimated).
// Parameters: the decay a pass and the exploration period in passes (HY4_AHEAD_DECAY, HY4_AHEAD_EXPLORE).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::prefetch {

class AheadAdapt final {
public:
    AheadAdapt(uint32_t layers, uint32_t ranks, double decay, uint64_t explore)
        : layers_(layers), ranks_(ranks), decay_(decay), explore_(explore), cells_(size_t(layers) * ranks),
          readNew_(new std::atomic<uint64_t>[size_t(layers) * ranks]()),
          usedNew_(new std::atomic<uint64_t>[size_t(layers) * ranks]()),
          totalRead_(ranks, 0), totalUsed_(ranks, 0) {
        if (!(decay > 0 && decay < 1) || !explore || !layers || !ranks) throw std::invalid_argument("ahead adapt");
    }
    static std::unique_ptr<AheadAdapt> fromEnvironment(uint32_t layers, uint32_t ranks) {
        const char *on = std::getenv("HY4_AHEAD_ADAPT");
        if (!on || std::string(on) != "1") return nullptr;
        const char *d = std::getenv("HY4_AHEAD_DECAY");
        const char *x = std::getenv("HY4_AHEAD_EXPLORE");
        return std::make_unique<AheadAdapt>(layers, ranks, d && *d ? std::strtod(d, nullptr) : 0.98,
                                            x && *x ? std::strtoull(x, nullptr, 10) : 32);
    }
    // Host step of the forecast: whether to read the rank-th (1-based) non-resident proposal of the layer.
    bool read(uint32_t layer, uint32_t rank) {
        std::lock_guard guard(lock_);
        auto &c = cell(layer, rank);
        const bool labelled = c.read > 0 && recordBytes_ > 0;
        const bool keep = !labelled || c.used >= breakEven_ * c.read || pass_ - c.last >= explore_;
        if (keep) c.last = pass_;
        else ++skipped_;
        return keep;
    }
    // Reader threads: bytes read ahead for (layer, rank), and bytes of them a demand used.
    void creditRead(uint32_t layer, uint32_t rank, uint64_t bytes) {
        if (rank && layer < layers_) readNew_[index(layer, rank)] += bytes;
    }
    void creditUsed(uint32_t layer, uint32_t rank, uint64_t bytes) {
        if (rank && layer < layers_) usedNew_[index(layer, rank)] += bytes;
    }
    // After a decode pass: its stall (ms) and the store's cumulative counters.
    void endPass(double stallMs, uint64_t misses, uint64_t speculative, uint64_t missBytes) {
        std::lock_guard guard(lock_);
        const double m = double(misses - lastMisses_), x = double(speculative - lastSpec_) / 1e6,
                     mb = double(missBytes - lastMissBytes_);
        lastMisses_ = misses; lastSpec_ = speculative; lastMissBytes_ = missBytes;
        for (size_t i = 0; i < cells_.size(); ++i) {
            const uint64_t r = readNew_[i].exchange(0), u = usedNew_[i].exchange(0);
            cells_[i].read = cells_[i].read * decay_ + double(r);
            cells_[i].used = cells_[i].used * decay_ + double(u);
            totalRead_[i % ranks_] += r;
            totalUsed_[i % ranks_] += u;
        }
        auto fade = [&](double &s, double v) { s = s * decay_ + v; };
        fade(sw_, 1); fade(sx_, x); fade(sy_, stallMs); fade(sxx_, x * x); fade(sxy_, x * stallMs);
        fade(stall_, stallMs); fade(misses_, m); fade(missBytes_, mb);
        const double den = sw_ * sxx_ - sx_ * sx_;
        slope_ = den > 0 ? std::max(0.0, (sw_ * sxy_ - sx_ * sy_) / den) : 0.0;
        recordBytes_ = misses_ > 0 ? missBytes_ / misses_ : 0;
        missMs_ = misses_ > 0 ? stall_ / misses_ : 0;
        breakEven_ = missMs_ > 0 ? slope_ * (recordBytes_ / 1e6) / missMs_ : 0;
        ++pass_;
    }
    // Leading ranks read in a layer: the first labelled rank below break-even, less one.
    uint32_t depth(uint32_t layer) const {
        for (uint32_t r = 1; r < ranks_; ++r) {
            const auto &c = cells_[index(layer, r)];
            if (c.read > 0 && recordBytes_ > 0 && c.used < breakEven_ * c.read) return r - 1;
        }
        return ranks_ - 1;
    }
    std::string summary() {
        std::lock_guard guard(lock_);
        char line[256];
        std::snprintf(line, sizeof line, "pass %llu slope_ms_per_MB %.4f miss_ms %.3f record_MB %.3f break_even %.4f skipped %llu depth",
                      (unsigned long long)pass_, slope_, missMs_, recordBytes_ / 1e6, breakEven_, (unsigned long long)skipped_);
        std::string s = line;
        // Mean depth over the layers of each quarter of the model (reporting only).
        for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t a = layers_ * q / 4, b = layers_ * (q + 1) / 4;
            double d = 0; uint32_t n = 0;
            for (uint32_t l = std::max(a, 1u); l < b; ++l) { d += depth(l); ++n; }
            std::snprintf(line, sizeof line, " %.2f", n ? d / n : 0.0);
            s += line;
        }
        return s;
    }
    std::string ranks(uint32_t most) const {
        std::string s;
        char line[96];
        for (uint32_t r = 1; r < std::min(most + 1, ranks_); ++r) {
            std::snprintf(line, sizeof line, " %u:%.1f/%.1f", r, totalRead_[r] / 1e6, totalUsed_[r] / 1e6);
            s += line;
        }
        return s;
    }
    uint64_t passes() const { return pass_; }

private:
    struct Cell { double read = 0, used = 0; uint64_t last = 0; };
    size_t index(uint32_t layer, uint32_t rank) const { return size_t(layer) * ranks_ + std::min(rank, ranks_ - 1); }
    Cell &cell(uint32_t layer, uint32_t rank) { return cells_[index(std::min(layer, layers_ - 1), rank)]; }
    const uint32_t layers_, ranks_;
    const double decay_;
    const uint64_t explore_;
    std::mutex lock_;
    std::vector<Cell> cells_;
    std::unique_ptr<std::atomic<uint64_t>[]> readNew_, usedNew_;
    std::vector<uint64_t> totalRead_, totalUsed_;
    uint64_t pass_ = 0, skipped_ = 0, lastMisses_ = 0, lastSpec_ = 0, lastMissBytes_ = 0;
    double sw_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0, stall_ = 0, misses_ = 0, missBytes_ = 0;
    double slope_ = 0, recordBytes_ = 0, missMs_ = 0, breakEven_ = 0;
};

} // namespace splash::prefetch
