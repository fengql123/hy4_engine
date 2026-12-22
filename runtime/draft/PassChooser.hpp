#pragma once
// the decode pass chooser for several lanes. No fixed pass total: the
// bound is min(32 rows (Splash's expert-store round), lanes x rows a lane).
// HY4_PASS_CHOOSER=model is the cost model (chooseModel, end of this file); the split (R12: 8 rows a pass in
// all, min(6, 8/N) a request, 1 above 8 requests) is HY4_PASS_CHOOSER=split.
//   HY4_PASS_CHOOSER=splash: Splash's rule for Hy4-flash with
//     streamed experts (fork runtime/model/StepCosts.cpp CostLine::floor /
//     choose / observe with verifyEachRow, Runtime.cpp:812-815): a lane
//     verifies its anchor and every drafting row whose chance is at least the
//     floor = min(slope, time/rows) x tokens/time of an online line per lane
//     count; every 32nd pass of a lane count explores full blocks.
//   HY4_PASS_CHOOSER=argmax: expected committed tokens / expected pass wall
//     over every prefix of the drafting rows ranked by chance. its
//     prices are the measured table of PassPrices.inc (pass wall by lanes and
//     rows, one batched drafter forward for all drafting requests), bound
//     lanes x 6 rows (no fixed pass total).
//   HY4_PASS_CHOOSER=0 / split: the fixed split of the narrow width (R12).
//   HY4_PASS_CHOOSER=model: the cost model (chooseModel).
// Both rules take the chances from PassAcceptance (our native drafter's
// acceptance by depth), since a lane's rows are chosen before it drafts.
#include "draft/RowChooser.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::hy4 {

// the default (unset / empty / adaptive) is the adaptive chooser (draft/AdaptiveChooser.hpp), for one
// request and several: no compiled device number in its path. HY4_PASS_CHOOSER=split (or 0) is the fixed split, kept
// only as the reference for A/B cells (one request: the RowChooserV2 path of HY4_ROW_CHOOSER); model / splash / argmax
// are the earlier table-priced rules, switches only.
enum class PassRule { Split, Splash, Argmax, Model, Adaptive };
inline PassRule passRule(const char *value) {
    if (!value || !*value) return PassRule::Adaptive;
    const std::string_view v=value;
    if (v=="adaptive") return PassRule::Adaptive;
    if (v=="model") return PassRule::Model;
    if (v=="0" || v=="split") return PassRule::Split;
    if (v=="1" || v=="splash") return PassRule::Splash;
    if (v=="argmax") return PassRule::Argmax;
    throw std::invalid_argument("HY4_PASS_CHOOSER must be adaptive, split (0), model, splash or argmax");
}

// Splash's step bound under a streamed expert store (ExpertStore::cycleRows).
inline constexpr uint32_t kPassStoreRound=32;

// One request's drafter acceptance by depth j (0 = its first drafting row):
// the training rates of RowChooser (no-match bins by the last pass's accepted
// drafts, RowChooser::suffixes) as the prior, plus this request's own
// verified labels. A depth this request has not verified keeps the training
// prior. Labels are the verified rows up to and including the first
// rejection; rows past it, rows the pass did not verify, and a pass without
// drafting rows teach nothing.
struct PassAcceptance {
    static constexpr unsigned kDepths=5;
    // The training rate is the prior mean, worth this many labels (the
    // training counts themselves, 300-1,700 a cell, would outweigh a whole
    // request's labels).
    static constexpr double kPriorLabels=8.0;
    std::array<std::array<unsigned,kDepths>,3> hits{},trials{};
    unsigned previous=2;

    [[nodiscard]] double rate(unsigned j) const {
        const unsigned g=RowChooser::bucket(previous);
        j=std::min(j,kDepths-1);
        const double prior=RowChooser::suffixes[g].probability(j,0,0);
        return (kPriorLabels*prior+hits[g][j])/(kPriorLabels+trials[g][j]);
    }
    // Chance that the j-th drafting row (j >= 1) commits.
    [[nodiscard]] double chance(unsigned j) const {
        double c=1;
        for (unsigned d=0;d<j;++d) c*=rate(d);
        return c;
    }
    void observe(unsigned verified,unsigned accepted) {
        if (!verified) {previous=2; return;}
        accepted=std::min(accepted,verified);
        const unsigned g=RowChooser::bucket(previous);
        for (unsigned j=0;j<verified && j<=accepted && j<kDepths;++j) {
            ++trials[g][j];
            hits[g][j]+=j<accepted;
        }
        previous=accepted;
    }
};

// MEASURED seeds (draft/PassPrices.inc, from forced-shape
// passes, HY4_PASS_FORCE_ROWS, 2,048 tokens of history, with lane batching, batched TokenHistory staging, the
// batched drafter and HY4_KVB_ROWS=16): the pass wall less drafting by lane count 1/2/4/8 and rows a lane 1-6, and the host
// wall of ONE batched drafter forward for all drafting requests.
#include "draft/PassPrices.inc"
struct PassSeed {
    // The base of a pass of `lanes` lanes (seeded counts) and `rows` rows in all: piecewise linear in rows a lane,
    // extrapolated from the end segments outside 1-6.
    static double curve(size_t i,double rows) {
        const auto &b=kSeedBase[i];
        const double r=rows/double(kSeedLanes[i]);
        if (r<=1) return b[0]-(1-r)*(b[1]-b[0]);
        if (r>=6) return b[5]+(r-6)*(b[5]-b[4]);
        const auto k=size_t(r);
        return k>=6 ? b[5] : std::lerp(b[k-1],b[k],r-double(k));
    }
    // Pass wall without drafting (target GPU, expert stalls, encode, sampling) for `lanes` lanes and `rows` rows
    // in all; a lane count between the seeded ones is interpolated at the same total rows.
    static double base(uint32_t lanes,uint32_t rows) {
        constexpr size_t last=std::size(kSeedLanes)-1;
        lanes=std::max(lanes,1u);
        size_t i=0;
        while (i+1<last && kSeedLanes[i+1]<lanes) ++i;
        const double w=(double(lanes)-kSeedLanes[i])/double(kSeedLanes[i+1]-kSeedLanes[i]);
        return std::max(1.0,(1-w)*curve(i,rows)+w*curve(i+1,rows));
    }
    // One batched drafter forward (host wall) for `lanes` drafting requests, `proposals` drafted rows in all and
    // at most `widest` a request (fit to the 20 drafting shapes).
    static double draft(uint32_t lanes,uint32_t proposals,uint32_t widest) {
        if (!lanes) return 0;
        return kSeedDraftFit[0]+kSeedDraftFit[1]*proposals+kSeedDraftFit[2]*widest+kSeedDraftFit[3]*lanes;
    }
    // Time from a pass's end to the next pass's start (median over the shapes, about 0.2 ms).
    static constexpr double kGap=0.2;
    // A pass of `rows` over `n` lanes with its extra rows spread one lane at a time: the wall the seeds give
    // (Splash's line seed shape).
    static double wall(uint32_t n,uint32_t rows) {
        const uint32_t extra=rows>n?rows-n:0, drafting=std::min(n,extra);
        return base(n,rows)+draft(drafting,extra,drafting?(extra+drafting-1)/drafting:0);
    }
};

// argmax's pass wall: a table by total rows for each lane count (pass wall less drafting), seeded from
// PassSeed::base and corrected online from measured passes, plus ONE batched drafter forward for all drafting
// lanes (PassSeed::draft, times a factor learned from the measured drafting wall), plus the gap to the next pass.
class PassWallModel {
public:
    PassWallModel()=default;
    PassWallModel(uint32_t lanes,uint32_t maxRows)
        :rows_(lanes+1,std::vector<double>(maxRows+1)),seen_(lanes+1,std::vector<bool>(maxRows+1,false)) {
        for (uint32_t n=1;n<=lanes;++n)
            for (uint32_t t=0;t<=maxRows;++t) rows_[n][t]=PassSeed::base(n,std::max(t,n));
    }
    // A lane's passes over its history for `rows` rows, in thousands of
    // tokens (a pass a block of 8 rows).
    static double passes(uint64_t history,uint32_t rows) {return double(history)/1000.0*double((rows+7)/8);}
    // Pass wall without drafting. An unmeasured row count adds the seed's difference to the nearest measured count
    // below it of the same lane count.
    [[nodiscard]] double table(uint32_t lanes,uint32_t rows) const {
        const auto seedOf=[&](uint32_t t){return PassSeed::base(lanes,std::max(t,lanes));};
        if (!lanes || lanes>=rows_.size() || rows>=rows_[lanes].size()) return seedOf(rows);
        const auto &w=rows_[lanes];
        const auto &seen=seen_[lanes];
        uint32_t from=rows;
        while (from && !seen[from]) --from;
        return std::max(from ? w[from]+seedOf(rows)-seedOf(from) : seedOf(rows),1.0);
    }
    // One batched drafter forward: draftLanes requests, draftRows proposals in all, at most widest a request.
    [[nodiscard]] double drafting(uint32_t draftLanes,uint32_t draftRows,uint32_t widest) const {
        return draftFactor_*PassSeed::draft(draftLanes,draftRows,widest);
    }
    [[nodiscard]] double predict(uint32_t lanes,uint32_t rows,uint32_t draftLanes,uint32_t draftRows,uint32_t widest,
                                 double passes) const {
        static_cast<void>(passes);
        return table(lanes,rows)+drafting(draftLanes,draftRows,widest)+PassSeed::kGap;
    }
    // One measured decode pass: its wall, the measured drafting wall in it and its passes over history. The
    // drafter factor moves 5% a pass toward measured / seed (kept in [0.5, 2]); the table takes the wall less
    // drafting (a first sample averaged with its price; a pass over twice its
    // prediction counted at twice it); see the round-2 note below. No history term.
    void observe(uint32_t lanes,uint32_t rows,uint32_t draftLanes,uint32_t draftRows,uint32_t widest,double passes,
                 double wallMs,double draftMs) {
        if (!lanes || lanes>=rows_.size() || !rows || rows>=rows_[lanes].size() || !(wallMs>0)) return;
        if (draftLanes && draftMs>0) {
            const double seed=PassSeed::draft(draftLanes,draftRows,widest);
            draftFactor_=std::clamp(0.95*draftFactor_+0.05*std::clamp(draftMs/seed,0.5,2.0),0.5,2.0);
        }
        const double predicted=predict(lanes,rows,draftLanes,draftRows,widest,passes);
        const double ms=std::min(wallMs,2.0*predicted)-std::max(0.0,draftMs);
        const double prior=table(lanes,rows);
        // one stalled pass must not reprice a shape (c2 N=8: one 161 ms pass priced 8 rows out of
        // use for the rest of the run): samples clamped to [0.8, 1.25] x the price, 0.9 / 0.1 average; the other
        // measured cells of this lane count relax 2% a pass toward their seed, so a shape the chooser left is
        // offered again at its measured price.
        const double sample=std::clamp(ms,0.8*prior,1.25*prior);
        auto &w=rows_[lanes][rows];
        w=seen_[lanes][rows]?0.9*w+0.1*sample:0.5*(prior+sample);
        seen_[lanes][rows]=true;
        for (uint32_t t=lanes;t<rows_[lanes].size();++t)
            if (t!=rows && seen_[lanes][t]) rows_[lanes][t]+=0.02*(PassSeed::base(lanes,t)-rows_[lanes][t]);
    }
    [[nodiscard]] double draftEntry() const {return draftFactor_;}
    [[nodiscard]] double historyK() const {return 0.0;}
private:
    std::vector<std::vector<double>> rows_;
    std::vector<std::vector<bool>> seen_;
    double draftFactor_=1.0;
};

// Splash's CostLine for one policy (unconstrained), lane counts 1..lanes:
// per lane count, the decayed sums of the latest passes' rows R, wall t and
// committed tokens; a line t = a + bR shrunk toward the seed's slope. The
// line's intercept carries the lanes' history and drafting as they move
// (Splash: "the cost of passes over history (StepCosts' k) does not apply").
// Ported from fork runtime/model/StepCosts.cpp:300-442, with our seed shape
// (PassSeed::wall over its full block) in place of Splash's kSeed.
class SplashLine {
public:
    static constexpr uint32_t kExploreCycles=32;
    static constexpr double kDecay=0.97, kPriorCycles=5.0;
    SplashLine()=default;
    SplashLine(uint32_t lanes,uint32_t blockRows):block_(blockRows),tables_(lanes),cycles_(lanes,0) {}
    // The shape of a pass's cost by its rows (a pass of every row costs 1).
    [[nodiscard]] double seed(uint32_t lanes,uint32_t rows) const {
        rows=std::clamp(rows,lanes,lanes*block_);
        return PassSeed::wall(lanes,rows)/PassSeed::wall(lanes,lanes*block_);
    }
    [[nodiscard]] double seedSlope(uint32_t lanes) const {
        const uint32_t first=lanes,last=lanes*block_;
        return (seed(lanes,last)-seed(lanes,first))/double(last-first);
    }
    [[nodiscard]] std::optional<std::pair<double,double>> line(uint32_t lanes) const {
        const Cost &cost=tables_.at(lanes-1);
        if (cost.weight<=0.0) return std::nullopt;
        const double meanRows=cost.rows/cost.weight, meanTime=cost.time/cost.weight;
        const double spread=std::max(cost.rowsSquared/cost.weight-meanRows*meanRows,0.0);
        const double covariance=cost.rowsTime/cost.weight-meanRows*meanTime;
        const double priorSlope=seedSlope(lanes)*meanTime/seed(lanes,uint32_t(std::lround(meanRows)));
        const double priorSpread=double(lanes)*lanes;
        const double slope=std::max((cost.weight*covariance+kPriorCycles*priorSpread*priorSlope)/
                                    (cost.weight*spread+kPriorCycles*priorSpread),0.0);
        return std::pair{meanTime-slope*meanRows,slope};
    }
    [[nodiscard]] bool explores(uint32_t lanes) const {
        return cycles_.at(lanes-1)%kExploreCycles==kExploreCycles-1;
    }
    // The floor of the next pass of `lanes` lanes: its line's slope, at most
    // its latest passes' time a row, times their tokens per ms; before a
    // sample the seed's slope at the rate of the anchors alone; none where
    // the pass explores.
    [[nodiscard]] double floor(uint32_t lanes) const {
        if (explores(lanes)) return 0.0;
        const Cost &cost=tables_.at(lanes-1);
        const auto fit=line(lanes);
        if (!fit) return seedSlope(lanes)*lanes/seed(lanes,lanes);
        return std::min(fit->second,cost.time/cost.rows)*cost.tokens/cost.time;
    }
    // The line's price of a pass of `rows` rows (the seed wall before a
    // sample).
    [[nodiscard]] double predict(uint32_t lanes,uint32_t rows) const {
        const auto fit=line(lanes);
        if (!fit) return PassSeed::wall(lanes,rows);
        return fit->first+fit->second*rows;
    }
    void observe(uint32_t lanes,uint32_t rows,uint32_t tokens,double milliseconds) {
        if (!lanes || lanes>tables_.size() || rows<lanes || tokens<lanes || !std::isfinite(milliseconds) ||
            milliseconds<=0.0) return;
        ++cycles_[lanes-1];
        Cost &cost=tables_[lanes-1];
        double counted=milliseconds;
        if (const auto fit=line(lanes))
            counted=std::min(counted,2.0*std::max(fit->first+fit->second*rows,cost.time/cost.weight));
        cost.weight=kDecay*cost.weight+1.0;
        cost.rows=kDecay*cost.rows+rows;
        cost.rowsSquared=kDecay*cost.rowsSquared+double(rows)*rows;
        cost.time=kDecay*cost.time+counted;
        cost.rowsTime=kDecay*cost.rowsTime+rows*counted;
        cost.tokens=kDecay*cost.tokens+tokens;
    }
private:
    struct Cost {double weight=0,rows=0,rowsSquared=0,time=0,rowsTime=0,tokens=0;};
    uint32_t block_=6;
    std::vector<Cost> tables_;
    std::vector<uint64_t> cycles_;
};

// The choice for one pass: rows per lane (sure row included) and the model's
// prediction for it.
struct PassChoice {
    std::vector<uint32_t> rows;
    uint32_t total=0,extra=0,draftLanes=0,candidates=0;
    double expected=0,wall=0,floor=-1,passes=0;
    bool explore=false;
};

namespace pass_detail {
struct Row {double chance; uint32_t lane,depth;};
// The drafting rows (lane i, depth j < cap_i) ranked by chance, highest first
// (a lane's chances do not rise with depth; ties go to the shallower row).
inline std::vector<Row> ranked(std::span<const PassAcceptance *const> lanes,std::span<const uint32_t> caps) {
    std::vector<Row> rows;
    for (size_t i=0;i<lanes.size();++i) {
        double c=1;
        for (uint32_t j=1;j<caps[i];++j) {
            c*=lanes[i]->rate(j-1);
            rows.push_back({c,uint32_t(i),j});
        }
    }
    std::stable_sort(rows.begin(),rows.end(),[](const Row &a,const Row &b) {
        return a.chance>b.chance || (a.chance==b.chance && a.depth<b.depth);
    });
    return rows;
}
inline uint32_t widestOf(std::span<const uint32_t> rows) {
    uint32_t w=0;
    for (auto r:rows) w=std::max(w,r-1);
    return w;
}
inline double passesOf(std::span<const uint64_t> history,std::span<const uint32_t> rows) {
    double p=0;
    for (size_t i=0;i<rows.size();++i) p+=PassWallModel::passes(i<history.size()?history[i]:0,rows[i]);
    return p;
}
}

// argmax: every lane its sure row; every prefix k = 0..K of the ranked
// drafting rows priced (the scan does not stop at a decline: the wall has
// steps at 9, 17, 25 and 33 rows); the best expected committed tokens per
// expected wall ms; equal rates keep the shorter pass. With explore, one
// more ranked row is added to the best prefix; with exploreDown, its last
// row is left out, so smaller widths keep being measured too.
inline PassChoice choosePassRows(std::span<const PassAcceptance *const> lanes,std::span<const uint32_t> caps,
                                 std::span<const uint64_t> history,const PassWallModel &wall,uint32_t bound,
                                 bool explore=false,bool exploreDown=false,bool exploreNone=false) {
    const size_t n=lanes.size();
    auto ranked=pass_detail::ranked(lanes,caps);
    if (n+ranked.size()>bound) ranked.resize(bound>n?bound-n:0);
    PassChoice best;
    best.rows.assign(n,1);
    best.total=uint32_t(n);
    best.expected=double(n);
    best.passes=pass_detail::passesOf(history,best.rows);
    best.wall=wall.predict(uint32_t(n),uint32_t(n),0,0,0,best.passes);
    best.candidates=uint32_t(ranked.size());
    std::vector<uint32_t> rows(n,1);
    double expected=double(n),bestRate=best.expected/best.wall;
    uint32_t draftLanes=0,widest=0;
    for (size_t k=0;k<ranked.size();++k) {
        auto &r=rows[ranked[k].lane];
        if (r==1) ++draftLanes;
        ++r;
        widest=std::max(widest,r-1);
        expected+=ranked[k].chance;
        const uint32_t total=uint32_t(n+k+1);
        const double passes=pass_detail::passesOf(history,rows);
        const double w=wall.predict(uint32_t(n),total,draftLanes,uint32_t(k+1),widest,passes);
        if (expected/w>bestRate*1.0001) {
            bestRate=expected/w;
            best.rows=rows;
            best.total=total;
            best.extra=uint32_t(k+1);
            best.expected=expected;
            best.wall=w;
            best.passes=passes;
            best.draftLanes=draftLanes;
        }
    }
    // exploreNone re-measures the shape without drafting rows (a wrongly priced cell cannot lock
    // the choice away from it).
    if (exploreNone && best.extra) {
        best.rows.assign(n,1);
        best.total=uint32_t(n);
        best.extra=best.draftLanes=0;
        best.expected=double(n);
        best.passes=pass_detail::passesOf(history,best.rows);
        best.wall=wall.predict(uint32_t(n),uint32_t(n),0,0,0,best.passes);
        best.explore=true;
        return best;
    }
    // Exploration up: one ranked row past the best; down: one row fewer.
    if ((explore || exploreDown) && (exploreDown ? best.extra>0 : best.extra<ranked.size())) {
        const auto &x=ranked[exploreDown ? best.extra-1 : best.extra];
        if (exploreDown) {
            --best.rows[x.lane];
            if (best.rows[x.lane]==1) --best.draftLanes;
            --best.extra;
            --best.total;
            best.expected-=x.chance;
        } else {
            if (best.rows[x.lane]==1) ++best.draftLanes;
            ++best.rows[x.lane];
            ++best.extra;
            ++best.total;
            best.expected+=x.chance;
        }
        best.passes=pass_detail::passesOf(history,best.rows);
        best.wall=wall.predict(uint32_t(n),best.total,best.draftLanes,best.extra,pass_detail::widestOf(best.rows),best.passes);
        best.explore=true;
    }
    return best;
}

// HY4_SPLIT_TOTAL=table: the split's rows a request for `lanes` lanes (2 or more) from the price table
// instead of a fixed 8-row pass total: the uniform shape r = 1..laneBound with the highest predicted committed
// tokens per ms, priced as argmax prices a pass (PassWallModel::predict: target wall by lanes and rows, one batched
// drafter forward, the gap) with the drafter's acceptance prior (PassAcceptance with no labels). The confidence
// trim after drafting runs on top, as with the fixed total.
inline uint32_t splitTableRows(uint32_t lanes,uint32_t laneBound,const PassWallModel &wall,double *rate=nullptr) {
    const PassAcceptance prior;
    uint32_t best=1;
    double bestRate=double(lanes)/wall.predict(lanes,lanes,0,0,0,0);
    double perLane=1;
    for (uint32_t r=2;r<=std::max(laneBound,1u);++r) {
        perLane+=prior.chance(r-1);
        const double w=wall.predict(lanes,lanes*r,lanes,lanes*(r-1),r-1,0);
        const double x=double(lanes)*perLane/w;
        if (x>bestRate*1.0001) {bestRate=x; best=r;}
    }
    if (rate) *rate=bestRate;
    return best;
}

// splash: each lane its anchor and every drafting row whose chance is at
// least the line's floor, at most its cap (CostLine::choose with
// verifyEachRow); with no floor (exploring), each lane its full cap. Past the
// bound (the store's round), the lowest-chance rows are left out.
inline PassChoice chooseSplash(std::span<const PassAcceptance *const> lanes,std::span<const uint32_t> caps,
                               const SplashLine &line,uint32_t bound) {
    const size_t n=lanes.size();
    const double floor=line.floor(uint32_t(n));
    const auto ranked=pass_detail::ranked(lanes,caps);
    PassChoice c;
    c.floor=floor;
    c.explore=!(floor>0.0);
    c.candidates=uint32_t(ranked.size());
    c.rows.assign(n,1);
    c.expected=double(n);
    for (const auto &r:ranked) {
        if (floor>0.0 && !(r.chance>=floor)) break;
        if (n+c.extra>=bound) break;
        if (c.rows[r.lane]==1) ++c.draftLanes;
        ++c.rows[r.lane];
        ++c.extra;
        c.expected+=r.chance;
    }
    c.total=uint32_t(n)+c.extra;
    c.wall=line.predict(uint32_t(n),c.total);
    return c;
}


// ---------------------------------------------------------------------------------------------------------------
// the cost-model chooser (HY4_PASS_CHOOSER=model, the default). Per decode pass of several requests it
// chooses k_r rows for every ready request r (1 = its next real token, rows 2..k_r verify r's drafts) to maximise
// E[committed tokens] / E[pass ms] for the whole pass; no fixed pass total and no rows-a-request rule. Every ready
// request keeps k_r >= 1; bounds: k_r <= its cap (6, the drafter's block), total <= kModelRowBound.
//   E[tokens] = sum_r (1 + sum_{j < k_r} P_r(j)), P_r(j) = chance that r's first j drafts are all accepted.
//   E[ms]     = PassWallModel: pass wall less drafting by lanes and total rows (measured table PassPrices.inc,
//               corrected online from measured passes; it holds the target GPU, expert stalls and host time) +
//               the batched drafter forward (lanes that draft, their proposals; 0 when nobody drafts) + the gap.
// The drafter runs inside the same pass, before verification (Runtime::submit: one batched forward, then the
// verification command), so its cost is paid by the pass whose proposals it makes; nothing is carried to the next.
// Two stages, because the drafter's confidences exist only after it ran:
//   A (before drafting): which requests draft and how many rows, with P_r(j) = the product of r's realised
//     conditional rates of drafted rows by depth (RequestChosen, shrunk to the shared AcceptCalibration::chosenRate;
//     a row stage B dropped counts as a miss, so stage A prices what it gets); the drafter's price is part of E[ms].
//     (c1 used the calibrated mean survival x r's correction: +16% over realised at 2,048 N=8.)
//   B (after drafting): the same objective with P_r(j) from this step's confidences through the calibration
//     (AcceptCalibration) x r's correction (RequestCorrection), the drafter now a sunk constant (its measured wall):
//     drafted rows may be dropped, none added.
// Search: greedy by marginal E[tokens] (the next row of the request whose next row has the highest chance), scanned
// to the bound, keeping the best prefix by E[tokens] / E[ms] (the drafter's first-row lump and steps in the wall
// make the ratio non-monotone, so the scan does not stop at the first decline); equal rates keep the shorter pass.
inline constexpr uint32_t kModelRowBound=32;
inline constexpr double kModelMarginA=1.01;
#include "draft/PassCalib.inc"

// The drafter's probability for its j-th proposal (a conditional acceptance) mapped to a measured conditional
// acceptance: decayed counts per probability decile and draft position, shared by all requests, seeded from
// PassCalib.inc (worth kPrior labels). Also the mean survival by depth of drafted rows (stage A's chance).
struct AcceptCalibration {
    static constexpr unsigned kBuckets=10, kDepths=5;
    static constexpr double kPrior=20.0, kDecay=0.995;
    std::array<std::array<double,kDepths>,kBuckets> hits{},trials{};
    std::array<double,kDepths+1> survivalSum{},survivalWeight{};
    // Stage A: the realised conditional rate of a drafted row by depth, the quantity stage A prices: a
    // drafted row counts as accepted only if verified and accepted, so a row stage B dropped counts as a miss
    // (labels up to and including the first miss), seeded from kSeedSurvival's ratios (worth kPrior labels).
    std::array<double,kDepths> chosenHits{},chosenTrials{};
    [[nodiscard]] double chosenRate(unsigned depth) const {  // depth 0 = the first proposal
        depth=std::min(depth,kDepths-1);
        const double seed=depth ? kSeedSurvival[depth]/kSeedSurvival[depth-1] : kSeedSurvival[0];
        return (kPrior*seed+chosenHits[depth])/(kPrior+chosenTrials[depth]);
    }
    void chosen(unsigned depth,bool hit) {
        depth=std::min(depth,kDepths-1);
        chosenTrials[depth]+=1.0;
        chosenHits[depth]+=hit;
    }
    static unsigned bucket(double p) {
        if (!(p>0)) return 0;
        return std::min(kBuckets-1,unsigned(p*kBuckets));
    }
    [[nodiscard]] double rate(unsigned b,unsigned depth) const {  // depth 0 = the first proposal
        b=std::min(b,kBuckets-1);
        depth=std::min(depth,kDepths-1);
        return (kPrior*kSeedCalib[b][depth]+hits[b][depth])/(kPrior+trials[b][depth]);
    }
    // Stage A: mean survival at depth j >= 1 of recent drafted rows (calibrated), shrunk to the seed's
    // (kSeedSurvival, worth 3 drafted rows); never rising with depth.
    [[nodiscard]] double survival(unsigned j) const {
        double s=1.0;
        for (unsigned d=1;d<=j && d<=kDepths;++d) {
            const double w=survivalWeight[d];
            s=std::min(s,(survivalSum[d]+3.0*kSeedSurvival[d-1])/(w+3.0));
        }
        // past the measured depths: the last depth's conditional rate again
        if (j>kDepths) {
            const double last=survival(kDepths),before=survival(kDepths-1);
            for (unsigned d=kDepths;d<j;++d) s*=before>0 ? last/before : 0.0;
        }
        return s;
    }
    void decay() {
        for (auto &row:hits) for (auto &x:row) x*=kDecay;
        for (auto &row:trials) for (auto &x:row) x*=kDecay;
        for (auto &x:survivalSum) x*=kDecay;
        for (auto &x:survivalWeight) x*=kDecay;
        for (auto &x:chosenHits) x*=kDecay;
        for (auto &x:chosenTrials) x*=kDecay;
    }
    void label(unsigned b,unsigned depth,bool hit) {
        b=std::min(b,kBuckets-1);
        depth=std::min(depth,kDepths-1);
        trials[b][depth]+=1.0;
        hits[b][depth]+=hit;
    }
    void drafted(unsigned j,double survival) {
        if (!j || j>kDepths) return;
        survivalSum[j]+=survival;
        survivalWeight[j]+=1.0;
    }
};

// One request's correction to the shared estimate: decayed realised accepted drafts / predicted (with the shared
// estimate) by depth (decay 0.97 a drafting pass), shrunk to the request's pooled ratio (worth kShrink predicted rows), which is shrunk to 1
// (worth 2). Applied as a factor on P_r(j). A request that has not drafted for kRelease passes relaxes toward 1.
struct RequestCorrection {
    static constexpr unsigned kDepths=6;
    static constexpr double kDecay=0.97, kShrink=4.0;
    static constexpr uint32_t kRelease=8;
    std::array<double,kDepths> real{},predicted{};
    uint32_t idle=0;
    [[nodiscard]] double pooled() const {
        double r=0,p=0;
        for (unsigned d=0;d<kDepths;++d) {r+=real[d]; p+=predicted[d];}
        return (r+2.0)/(p+2.0);
    }
    [[nodiscard]] double factor(unsigned depth) const {  // depth 0 = the first proposal
        depth=std::min(depth,kDepths-1);
        return std::clamp((real[depth]+kShrink*pooled())/(predicted[depth]+kShrink),0.4,1.6);
    }
    void decay() {for (unsigned d=0;d<kDepths;++d) {real[d]*=kDecay; predicted[d]*=kDecay;}}
    // A pass: `verified` drafts verified, `accepted` of them accepted, base[j] the shared estimate's P(j+1).
    void observe(uint32_t verified,uint32_t accepted,std::span<const float> base) {
        if (!verified) {
            if (++idle>kRelease) decay();
            return;
        }
        idle=0;
        decay();
        for (uint32_t j=0;j<verified && j<kDepths && j<base.size();++j) {
            real[j]+=j<accepted;
            predicted[j]+=base[j];
        }
    }
};

// one request's realised conditional rate of its drafted rows by depth (as AcceptCalibration::chosen),
// decayed 0.97 a drafting pass, shrunk to the shared rate (worth kShrink labels): stage A's P_r(j) is the product.
struct RequestChosen {
    static constexpr unsigned kDepths=5;
    static constexpr double kDecay=0.97, kShrink=4.0;
    std::array<double,kDepths> hits{},trials{};
    [[nodiscard]] double rate(unsigned depth,double shared) const {
        depth=std::min(depth,kDepths-1);
        return (hits[depth]+kShrink*shared)/(trials[depth]+kShrink);
    }
    void observe(uint32_t drafted,uint32_t accepted,AcceptCalibration &shared) {
        if (!drafted) return;
        for (unsigned d=0;d<kDepths;++d) {hits[d]*=kDecay; trials[d]*=kDecay;}
        for (uint32_t j=1;j<=drafted && j<=accepted+1;++j) {
            const unsigned d=std::min(j-1,kDepths-1);
            trials[d]+=1.0;
            hits[d]+=j<=accepted;
            shared.chosen(j-1,j<=accepted);
        }
    }
};

// One request of a pass for chooseModel: chance[j] = P(first j drafts accepted) for j = 1..cap-1 (non-increasing).
struct ModelLane {
    std::array<double,8> chance{};
    uint32_t cap=1;
    // the value of this request's draft rows a token (1: full). See modelBalance.
    double weight=1.0;
};

// HY4_MODEL_BALANCE=S tokens (off by default: at 32 tokens only the request furthest behind
// kept drafting at 2,048 N=4 / N=2, 65.21 against 70.73 / 72.19 and 48.64 against 52.87 / 52.96 tok/s): a draft row's tokens count fully only for a request
// that is not ahead of the request with the most tokens left (all requests the runtime holds, those still in their
// prompt included): weight = clamp(1 - (most left - this request's left) / S, 0, 1). The model's per-pass objective
// counts a token of a request that is ahead as a gain, but in a batch whose requests end together it only makes that
// request finish earlier and leaves the last passes with fewer lanes (c1 / c2, 2,048 A: drafting concentrated on the
// confident requests, absent 'finished' lane-passes 119 against 28-35 at N=8, 189-208 against 165-180 at N=16, and
// N=16's passes of 9-15 lanes 50 against 45). The sure row of every request is not weighted.
inline double modelBalance(uint32_t left,uint32_t mostLeft,double span) {
    if (!(span>0) || left>=mostLeft) return 1.0;
    return std::clamp(1.0-double(mostLeft-left)/span,0.0,1.0);
}

// The best prefix of the greedy order under price(total rows, drafting lanes, proposals, widest proposals a lane)
// in ms. exploreUp: one row past the best prefix.
template<class Price>
inline PassChoice chooseModelWith(std::span<const ModelLane> lanes,uint32_t bound,const Price &price,bool exploreUp=false,
                                  double margin=1.0001) {
    const size_t n=lanes.size();
    PassChoice best;
    best.rows.assign(n,1);
    best.total=uint32_t(n);
    best.expected=double(n);
    best.wall=price(best.total,0u,0u,0u);
    std::vector<uint32_t> rows(n,1);
    // value: expected tokens with each draft row weighted by its request's ModelLane::weight (the ratio's numerator);
    // expected: unweighted (the prediction logged against realised commits).
    double expected=double(n),value=double(n),bestRate=best.expected/best.wall;
    uint32_t draftLanes=0,widest=0,total=uint32_t(n),extra=0;
    uint32_t candidates=0;
    for (const auto &l:lanes) candidates+=l.cap>1 ? l.cap-1 : 0;
    best.candidates=candidates;
    struct Step {size_t lane; double chance;};
    std::optional<Step> pendingExplore;
    while (total<bound) {
        // The next row with the highest chance; ties: the request with fewer rows, then the lower index.
        std::optional<Step> next;
        for (size_t i=0;i<n;++i) {
            if (rows[i]>=lanes[i].cap) continue;
            const double c=lanes[i].chance[rows[i]]*lanes[i].weight;
            if (!(c>0)) continue;
            if (!next || c>next->chance || (c==next->chance && rows[i]<rows[next->lane])) next=Step{i,c};
        }
        if (!next) break;
        auto &r=rows[next->lane];
        if (r==1) ++draftLanes;
        ++r;
        widest=std::max(widest,r-1);
        ++total;
        ++extra;
        expected+=lanes[next->lane].chance[r-1];
        value+=next->chance;
        const double w=price(total,draftLanes,extra,widest);
        if (value/w>bestRate*margin) {
            bestRate=value/w;
            best.rows=rows;
            best.total=total;
            best.extra=extra;
            best.expected=expected;
            best.wall=w;
            best.draftLanes=draftLanes;
            pendingExplore.reset();
        } else if (!pendingExplore && extra==best.extra+1) {
            pendingExplore=next;
        }
    }
    if (exploreUp && pendingExplore) {
        auto &r=best.rows[pendingExplore->lane];
        if (r==1) ++best.draftLanes;
        ++r;
        ++best.total;
        ++best.extra;
        best.expected+=lanes[pendingExplore->lane].chance[r-1];
        best.wall=price(best.total,best.draftLanes,best.extra,pass_detail::widestOf(best.rows));
        best.explore=true;
    }
    return best;
}

// The engine's prices: stage A (no sunkDraftMs) the pass wall model with the batched drafter; stage B (sunkDraftMs:
// the drafter already ran, its measured wall a constant of the pass; a lane's cap is its drafted block).
// Stage A takes a longer prefix only if it beats the incumbent by kModelMarginA (1%): the measured pass prices are
// within about 2% (c1 at 2,048 N=8: predicted 96.85 against 98.88 ms a pass) and an uneven drafting pass costs the
// passes after it lanes (a request that drafted finishes early); stage B (the drafter paid) by 0.01%.
inline PassChoice chooseModel(std::span<const ModelLane> lanes,const PassWallModel &wall,uint32_t bound,
                              std::optional<double> sunkDraftMs=std::nullopt,bool exploreUp=false) {
    const uint32_t n=uint32_t(lanes.size());
    return chooseModelWith(lanes,bound,[&](uint32_t total,uint32_t draftLanes,uint32_t proposals,uint32_t widest) {
        if (sunkDraftMs) return wall.table(n,total)+*sunkDraftMs+PassSeed::kGap;
        return wall.predict(n,total,draftLanes,proposals,widest,0);
    },exploreUp,sunkDraftMs ? 1.0001 : kModelMarginA);
}

} // namespace splash::hy4
