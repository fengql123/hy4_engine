#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <span>

namespace hy4 {
// Optional numbers-only trace. Keep a single writer and check fclose. Emit one
// line per physical layer in order, including empty loads. For verification
// batches, buffer until the number of committed output tokens is known.
// Mark the first step of each prompt once (repeat that flag on every layer).
struct RouteRecorder {
    std::FILE *file;
    bool header(unsigned first = 1, unsigned last = 41, unsigned width = 512) const {
        return std::fprintf(file, "F2ROUTES 1 %u %u %u\n", first, last, width) > 0;
    }
    bool layer(std::uint64_t step, unsigned physicalLayer, bool newPrompt, bool decode,
               unsigned rows, unsigned tokens, bool warmup, std::span<const std::uint32_t> unique) const {
        if (std::fprintf(file, "%llu %u %d %d %u %u %d %zu",
                         static_cast<unsigned long long>(step), physicalLayer, int(newPrompt),
                         int(decode), rows, tokens, int(warmup), unique.size()) < 0) return false;
        for (auto expert : unique)
            if (std::fprintf(file, " %u", unsigned(expert)) < 0) return false;
        return std::fputc('\n', file) != EOF;
    }
};
} // namespace hy4
