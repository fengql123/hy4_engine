#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace splash::hy4 {

// R12: one request's commit chances for the pass chooser of several lanes.
// For each depth d of the drafting rows the pass chose for this lane (d = 0
// the first drafting row), decayed counts of chosen rows that reached depth
// d and of those that committed. A chosen row the drafter's confidence trim
// dropped, or one the drafter had no proposal for, counts as not committed,
// so the chances are those of a chosen row, the quantity the chooser
// prices. Each depth's rate is shrunk toward the lane's pooled rate (worth
// kShrink labels), which has a prior of 0.6 worth two labels. A lane priced
// out to its sure row learns nothing; after kRelease such passes in a row
// its counts decay toward the prior each further pass, so it cannot stay
// out on a stale low estimate for good.
struct LaneAcceptance {
    static constexpr double kDecay=0.9, kShrink=4.0;
    static constexpr uint32_t kRelease=8, kDepths=8;
    std::array<double,kDepths> hits{},trials{};
    uint32_t undrafted=0;

    [[nodiscard]] double pooled() const {
        double h=0,t=0;
        for (uint32_t d=0;d<kDepths;++d) {h+=hits[d];t+=trials[d];}
        return (h+1.2)/(t+2.0);
    }
    // The chance that the chosen drafting row at depth d commits given the
    // rows before it did.
    [[nodiscard]] double rate(uint32_t d) const {
        d=std::min(d,kDepths-1);
        const double m=pooled();
        return (hits[d]+kShrink*m)/(trials[d]+kShrink);
    }
    // Chance that the j-th chosen drafting row (j >= 1) commits.
    [[nodiscard]] double chance(uint32_t j) const {
        double c=1;
        for (uint32_t d=0;d<j;++d) c*=rate(d);
        return c;
    }
    // One decode pass: `chosen` drafting rows chosen for this lane, `taken`
    // of them committed (accepted drafts, at most chosen).
    void observe(uint32_t chosen,uint32_t taken) {
        if (!chosen) {
            if (++undrafted>kRelease) for (uint32_t d=0;d<kDepths;++d) {hits[d]*=kDecay;trials[d]*=kDecay;}
            return;
        }
        undrafted=0;
        taken=std::min(taken,chosen);
        for (uint32_t d=0;d<kDepths;++d) {hits[d]*=kDecay;trials[d]*=kDecay;}
        for (uint32_t d=0;d<=taken && d<chosen;++d) {
            const uint32_t i=std::min(d,kDepths-1);
            trials[i]+=1;
            hits[i]+=d<taken;
        }
    }
};

} // namespace splash::hy4
