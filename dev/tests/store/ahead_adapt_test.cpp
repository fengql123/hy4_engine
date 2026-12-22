// AheadAdapt (HY4_AHEAD_ADAPT) logic on the host. Build: g++ -std=c++20 -Iruntime dev/tests/store/ahead_adapt_test.cpp
#include "store/AheadAdapt.hpp"
#include <cstdio>
#include <cstdlib>

using splash::prefetch::AheadAdapt;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

int main() {
    const uint64_t rec = 2000000;
    {   // Unlabelled ranks are read (optimistic start); no break-even before the first pass.
        AheadAdapt a(4, 9, 0.98, 32);
        for (uint32_t r = 1; r < 9; ++r) CHECK(a.read(1, r));
    }
    {   // Rank 1 always used, rank 2 used half the time, rank 3 never; stall grows with read-ahead MB.
        AheadAdapt a(4, 9, 0.98, 32);
        uint64_t misses = 0, spec = 0, missB = 0, skipped3 = 0, read3 = 0;
        for (int pass = 0; pass < 400; ++pass) {
            uint64_t x = 0;
            for (uint32_t r = 1; r <= 3; ++r) {
                if (!a.read(1, r)) { if (r == 3 && pass > 100) ++skipped3; continue; }
                if (r == 3 && pass > 100) ++read3;
                a.creditRead(1, r, rec); x += rec;
                if (r == 1 || (r == 2 && pass % 2)) a.creditUsed(1, r, rec);
            }
            const uint64_t m = 10 + pass % 5;           // blocking misses this pass
            misses += m; spec += x; missB += m * rec;
            const double stall = 0.5 * m + 0.04 * (x / 1e6) * (1 + pass % 3);  // ms
            a.endPass(stall, misses, spec, missB);
        }
        // break-even ~ slope x 2 MB / (stall a miss) is well below 0.5: ranks 1 and 2 kept, rank 3 dropped and explored.
        CHECK(a.read(1, 1));
        CHECK(a.read(1, 2));
        CHECK(skipped3 > 200);
        std::printf("rank 3 after pass 100: read %llu skipped %llu\n", (unsigned long long)read3, (unsigned long long)skipped3);
        CHECK(read3 > 0 && read3 < 100);  // exploration, and passes where the slope estimate falls to 0
        std::printf("%s\n", a.summary().c_str());
    }
    {   // No stall growth with read-ahead MB (slope 0): break-even 0, every rank read.
        AheadAdapt a(4, 9, 0.98, 32);
        uint64_t misses = 0, spec = 0, missB = 0;
        for (int pass = 0; pass < 200; ++pass) {
            uint64_t x = 0;
            for (uint32_t r = 1; r <= 3; ++r) if (a.read(2, r)) { a.creditRead(2, r, rec); x += rec; }
            misses += 10; spec += x; missB += 10 * rec;
            a.endPass(5.0, misses, spec, missB);
        }
        for (uint32_t r = 1; r <= 3; ++r) CHECK(a.read(2, r));
    }
    if (failures) { std::printf("ahead adapt tests: %d failed\n", failures); return 1; }
    std::printf("ahead adapt tests passed\n");
}
