#pragma once
#include <cstdint>
#include <optional>
#include <span>

namespace splash::benchmark {
// Benchmark only. Keep examples inside the process. The real draft block
// covers one to five guesses; a sweep row above the request's rows is
// clamped to them. `continuation` only marks the sweep active.
struct RowSweep {
    std::span<const uint32_t> continuation;
    uint32_t cycle=0;
    uint32_t next() {
        const auto i=cycle++;
        return i%16<8 ? 1+i%8 : 8-i%8;
    }
};
inline RowSweep sweep;
// Measure all five DFly2 guesses, including work discarded at the output cap.
inline bool verifyFive=false;
// Unset lets v2 search its usual range. Zero forces full history.
inline std::optional<uint32_t> draftSpan;
// A dense control in the same process must skip both capture and reuse.
inline std::optional<bool> shareIndex;
} // namespace splash::benchmark
