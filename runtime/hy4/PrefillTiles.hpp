#pragma once

#include <algorithm>
#include <cstdint>

namespace splash::hy4 {

// Late e_wide kernels bin at most 4,096 routes per workgroup. They
// accept a partial window or exactly two full windows. Split a larger
// remainder before launch so it cannot leave any routes unbinned.
struct PrefillTiles {
    struct Tile { uint32_t index, first, rows; };
    uint32_t rows, capacity;
    static constexpr uint32_t window=256;
    // Keep the last partial strip separate. A larger preceding batch
    // would change its K splits and which experts get scalar tails.
    uint32_t strip=window;

    constexpr uint32_t count() const {
        const auto remainder=rows%capacity;
        return rows/capacity+remainder/window+(remainder%window+strip-1)/strip;
    }
    constexpr Tile operator[](uint32_t i) const {
        const auto full=rows/capacity;
        if (i<full) return {i,i*capacity,capacity};
        const auto whole=(rows%capacity)/window;
        if (i<full+whole) return {i,full*capacity+(i-full)*window,window};
        const auto first=full*capacity+whole*window+(i-full-whole)*strip;
        return {i,first,std::min(strip,rows-first)};
    }
    constexpr uint32_t slots() const {
        const auto smallest=std::min({capacity,window,strip});
        return (rows+smallest-1)/smallest;
    }
};
} // namespace splash::hy4
