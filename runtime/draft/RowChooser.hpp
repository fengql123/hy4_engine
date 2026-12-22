#pragma once

#include "draft/StepCosts.hpp"
#include "draft/VerifyBudget.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace splash::hy4 {

// One chooser per greedy request. Forecasts and verified feedback are
// separate so a launch can never depend on its own confidence or outcome.
class RowChooser {
public:
    using Fit = model::VerifyBudget;
    using Cost = model::StepCosts::Native;
    using Rates = std::array<double,8>;
    struct Bin {
        std::array<unsigned,5> trials{},hits{};
        double probability(unsigned j,unsigned accepted,unsigned observed) const {
            return (hits.at(j)+accepted+1.)/(trials.at(j)+observed+2.);
        }
        bool operator==(const Bin &) const = default;
    };
    // Training counts of the drafter's j-th proposal by bin. Bins 0-2 are
    // the no-match bins (history suffix under 3 tokens) by last accepted
    // prefix; bins 3-6 (suffix matches of 3+ tokens) only enter the pooled
    // totals of conditioned(). With no history index, every step takes a
    // no-match bin.
    using SuffixTable=std::array<Bin,7>;
    static constexpr SuffixTable suffixes{{
        {{1245,735,438,273,185},{740,441,275,185,125}},
        {{903,592,409,279,188},{598,410,282,188,155}},
        {{1704,1325,1013,762,592},{1332,1020,769,594,480}},
        {{53,43,31,23,14},{43,32,23,14,4}},
        {{105,81,49,36,27},{84,49,36,27,25}},
        {{701,619,525,444,371},{627,526,447,374,320}},
        {{84,79,74,71,60},{82,77,72,62,58}}
    }};
    // The no-match bin by last accepted prefix, with a new request in the
    // same group as a successful round.
    static unsigned bucket(unsigned previous) {
        return std::min(previous,2u);
    }
    using Prior=Fit::Acceptance;
    // ESTIMATE first-half native prior, calibrated on sequential starts.
    static constexpr Prior nativePrior() {
        return {.8377881f,{-.2816249f,-.2298406f,-.2344767f,-.2426621f,-.0962272f}};
    }
    // Only the top score and a rank-two hit at first mismatch were saved.
    // Estimate rank two given rejection within bins of the top confidence.
    static constexpr std::array<unsigned,16> rejected{3,19,78,194,285,441,604,713,861,937,958,885,943,850,762,594};
    static constexpr std::array<unsigned,16> rescued{0,4,11,26,55,76,147,169,247,296,385,407,494,468,424,306};
    static unsigned confidenceBin(double q) { return std::min(15u,unsigned(16*std::clamp(q,0.,1.))); }
    explicit RowChooser(Prior prior=nativePrior()):fit_(prior) {}
    struct Choice {
        unsigned paid=0, primary=0, siblings=0;
        double expected=1;
        unsigned rows() const { return 1+primary+std::popcount(siblings); }
    };

    static float feature(double q) {
        q=std::clamp(q,1.e-6,1-1.e-6);
        return float(std::log(q/(1-q)));
    }

    // Suffix and recent-success bins are observable before dispatch.
    // Apply their training likelihood ratios to a request-local posterior.
    double conditioned(double mean,unsigned j) const {
        const auto &b=suffixes[bucket(previous_)];
        unsigned hits=0,trials=0;
        for (const auto &row:suffixes) {
            hits+=row.hits[j];
            trials+=row.trials[j];
        }
        const double yes=mean*(b.hits[j]+1.)/(hits+1.);
        const double no=(1-mean)*(b.trials[j]-b.hits[j]+1.)/(trials-hits+1.);
        return yes/(yes+no);
    }

    static bool faster(const Choice &a,const Choice &b,const Cost &cost) {
        return a.expected*cost.cycle(b.rows(),b.paid)>b.expected*cost.cycle(a.rows(),a.paid);
    }

    // Top candidates form a chain. Each alternate is a leaf sharing the
    // corresponding top candidate's parent. No alternate has descendants.
    static Choice select(const Rates &top, const Rates &alternate, unsigned n,
                         unsigned cap, unsigned paid, const Cost &cost) {
        if (!cap || cap>8 || n>8 || paid>8) throw std::invalid_argument("bad row cap");
        Choice x{paid},winner=x;
        while (x.rows()<cap) {
            double best=x.primary<n ? top[x.primary] : 0;
            unsigned other=n;
            for (unsigned j=0;j<n && j<=x.primary;++j)
                if (!(x.siblings&(1u<<j)) && alternate[j]>best) {
                    best=alternate[j];
                    other=j;
                }
            if (!(best>0)) break;
            if (other==n) ++x.primary;
            else x.siblings|=1u<<other;
            x.expected+=best;
            // A later, wider kernel can cost less. Keep scanning after a loss.
            if (faster(x,winner,cost)) winner=x;
        }
        return winner;
    }

    // Widths in a launch quote include the incremental draft cost. Once
    // scored, the entire paid width is sunk, including discarded rows.
    static Choice propose(unsigned cap,unsigned n,const Rates &neural,const Cost &cost) {
        if (cap<=1) return {};
        if (cap>8 || n>=cap) throw std::invalid_argument("invalid launch quote");
        Choice plan{std::min(n,1u)},prefix;
        Rates survival{};
        double path=1;
        for (unsigned j=0;j<n;++j) {
            survival[j]=path*=neural[j];
            prefix.paid=prefix.primary=j+1;
            prefix.expected+=path;
            if (faster(prefix,plan,cost)) plan=prefix;
        }
        // Buy through the first slot beyond the optimal forecast prefix
        // (if available). Its confidence can change the verification choice.
        plan.paid=std::min(n,plan.primary+1);
        // On a price spike, judge the cheaper following increment at its
        // own path probability. If it can repay itself at the plan's rate,
        // expose both scores. Otherwise skip the isolated expensive slot.
        // The verifier must still beat the ratio over the *entire* block.
        if (plan.primary && plan.paid<n) {
            const unsigned r=plan.paid+1;
            const auto joint=[&](unsigned rows) { return cost.cycle(rows,rows-1); };
            const double extra=joint(r+1)-joint(r);
            if (joint(r)-joint(r-1)>extra+1.e-10) {
                if (survival[plan.paid]*joint(plan.primary+1)>extra*plan.expected) ++plan.paid;
                else --plan.paid;
            }
        }
        return plan;
    }

    Choice launch(unsigned cap, unsigned limit, const Cost &cost,
                  std::span<const double> extension={}) {
        cap=std::min(8u,cap);
        if (cap<=1) return {};
        const unsigned n=std::min({cap-1,limit,5u+unsigned(extension.size())});
        const unsigned group=bucket(previous_);
        Rates neural{};
        for (unsigned j=0;j<n;++j) {
            const auto c=counts_[group][j];
            neural[j]=j<5 ? suffixes[group].probability(j,c.hits,c.total) : extension[j-5];
        }
        return propose(cap,n,neural,cost);
    }

    Choice verify(std::span<const double> confidence, unsigned cap, const Cost &cost, bool siblings=false) {
        if (confidence.size()>8) throw std::invalid_argument("too many proposals");
        Rates top{},second{};
        const auto &model=fit_.acceptance(false);
        double path=1;
        unsigned j=0;
        for (double q:confidence) {
            if (!std::isfinite(q)) break;
            features_[j]=feature(q);
            double p=1/(1+std::exp(-double(model.slope)*features_[j]-model.intercepts[j]));
            if (siblings) {
                const unsigned bin=confidenceBin(q);
                bins_[j]=bin;
                double conditional=rate((rescued[bin]+1.)/(rejected[bin]+2.),rescues_[bin]);
                second[j]=path*std::min(p,(1-p)*conditional);
            }
            top[j]=path*=p;
            ++j;
        }
        return select(top,second,j,cap,unsigned(confidence.size()),cost);
    }

    // R12: the recent-success input after a step that drafted nothing is
    // unknown; take the new-request value, as a request that just started.
    void forgetPrevious() { previous_=2; }
    [[nodiscard]] unsigned previous() const { return previous_; }

    void observe(const Choice &x, unsigned matched, bool rescued=false) {
        if (matched>x.primary) throw std::logic_error("unverified match");
        Fit::Lane lane;
        const unsigned group=bucket(previous_);
        for (unsigned j=0;j<x.primary && j<=matched;++j) {
            bool hit=j<matched;
            lane.labels.push_back({j,features_[j],hit});
            counts_[group][j].add(hit);
            if (!hit && (x.siblings&(1u<<j))) rescues_[bins_[j]].add(rescued);
        }
        previous_=matched+rescued;
        fit_.observe({&lane,1});
    }

private:
    struct Count {
        unsigned hits=0,total=0;
        void add(bool ok) { hits+=ok; ++total; }
    };
    static double rate(double prior,Count c) {
        // A prior worth four labels (the former lookup table's weight).
        constexpr double weight=4.0;
        return (weight*prior+c.hits)/(weight+c.total);
    }
    unsigned previous_=2;
    Fit fit_;
    std::array<std::array<Count,8>,3> counts_{};
    std::array<Count,16> rescues_{};
    std::array<unsigned,8> bins_{};
    std::array<float,8> features_{};
};

// Online conditional acceptance, independent for each committed-key window.
// The chooser sees scores only after the proposal has been paid for.
class RowChooserV2 {
public:
    using Choice=RowChooser::Choice;
    using Prices=model::StepCosts;
    using Table=Prices::Online::Table;
    static Prices::Native price(unsigned history,unsigned w,const Table *quote) {
        return quote ? (*quote)[Prices::Online::slot(w)] : Prices::windowed(history,w);
    }
    static constexpr unsigned windows[]={0,512,1024,2048,4096,8192};
    static constexpr unsigned positions=5;
    static constexpr unsigned allWindows=~0u;
    // ESTIMATE from the native logit refit, marginalised over reached
    // training positions. Half-life and effective trials are selected by
    // prequential log loss in an offline replay.
    static constexpr std::array<double,positions> prior{
        .8000650752910887,.8011775067946055,.8011876241376525,.8044482233770489,.8226727883850989};
    static constexpr unsigned halfLife=128, priorTrials=4, maxRetry=512;
    struct Decision {
        Choice plan;
        unsigned window=0;
    };

    [[nodiscard]] double mean(unsigned window,unsigned j) const {
        return state_[index(window)].at(j).mean(prior.at(j),relaxation_);
    }
    [[nodiscard]] unsigned retryHalfLife() const { return retry_; }
    [[nodiscard]] unsigned recentSuccess() const { return scores_.previous(); }

    // The non-default variants isolate the contributions in the replay.
    enum class Launch { Posterior, Conditioned, Wide, Adaptive };
    [[nodiscard]] Decision decide(unsigned history,unsigned cap,unsigned limit,
                                  unsigned restrictTo=allWindows,
                                  Launch launch=Launch::Adaptive,const Table *quote=nullptr) {
        cap=std::min(8u,cap);
        if (cap<=1) return {};
        const unsigned maximum=std::min({positions,limit,cap-1});
        const auto base=quote ? quote->front() : Prices::engine(history);
        Decision best{};
        double bestRate=best.plan.expected/base.cycle(best.plan.rows(),0);
        for (unsigned w:windows) {
            if ((w && w>=history) || (restrictTo!=allWindows && restrictTo!=w)) continue;
            const auto cost=price(history,w,quote);
            double path=1,expected=1;
            for (unsigned j=0;j<maximum;++j) {
                const double m=mean(w,j);
                path*=launch==Launch::Posterior ? m : scores_.conditioned(m,j);
                expected+=path;
                // Every verified prefix can be bought at any sufficient k.
                // Equal rates keep the shortest launch and then prefix.
                for (unsigned k=j+1;k<=maximum;++k) {
                    const double rate=expected/cost.cycle(j+2,k);
                    if (rate>bestRate) {
                        bestRate=rate;
                        best={{k,j+1,0,expected},w};
                    }
                }
            }
        }
        // A broader P4 block can expose useful scores that would
        // otherwise be censored. Keep the window and plain
        // decisions intact. Only pay for the extra scores if even full
        // verification at the current forecast would beat serial.
        if (best.plan.paid && (launch==Launch::Wide || (launch==Launch::Adaptive && supportsWide()))) {
            const auto cost=price(history,best.window,quote);
            const unsigned k=scores_.launch(cap,maximum,cost).paid;
            if (k>best.plan.paid) {
                double path=1,expected=1;
                for (unsigned j=0;j<k;++j) {
                    path*=scores_.conditioned(mean(best.window,j),j);
                    expected+=path;
                }
                if (expected*cost.cycle(1,0)>=cost.cycle(k+1,k)) best.plan.paid=k;
            }
        }
        return best;
    }

    // The launched width is sunk. Compare every feasible verification
    // width again using only the scores returned by this proposal.
    void trim(Decision &decision,unsigned history,std::span<const double> q,const Table *quote=nullptr) {
        if (decision.plan.paid!=q.size() || !decision.plan.paid)
            throw std::invalid_argument("wrong number of native confidence scores");
        decision.plan=scores_.verify(q,decision.plan.paid+1,price(history,decision.window,quote));
    }

    void observe(Decision decision,unsigned matched,
                 std::optional<bool> boundary=std::nullopt) {
        const auto &x=decision.plan;
        if (matched>x.primary || x.paid>positions || x.primary>x.paid)
            throw std::logic_error("unverified acceptance");
        if (boundary && (matched!=x.primary || matched>=x.paid))
            throw std::logic_error("unavailable boundary label");
        if (!x.paid) {
            // Leave trial counts untouched. Only the posterior mean
            // relaxes. This is the sole reason to retry a losing draft.
            relaxation_*=std::exp2(-1./retry_);
            paused_=true;
            // R12: a plain step reveals nothing about the drafter; do not
            // judge the next retry in the bin of the last rejection.
            scores_.forgetPrevious();
            return;
        }
        const double decay=std::exp2(-double(1+matched)/halfLife);
        for (auto &window:state_)
            for (auto &cell:window) cell.age(decay,relaxation_);
        relaxation_=1;
        auto &window=state_[index(decision.window)];
        for (unsigned j=0;j<x.primary && j<=matched;++j)
            window[j].add(prior[j],j<matched);
        // Verification also samples the next anchor. When trimming
        // removed a slot just beyond an entirely accepted prefix,
        // that sample reveals one more conditional trial, even at R=1.
        if (boundary) window[matched].add(prior[matched],*boundary);
        if (matched || boundary.value_or(false)) retry_=halfLife;
        else if (paused_) retry_=std::min(maxRetry,2*retry_);
        paused_=false;
        scores_.observe(x,matched);
    }

private:
    struct Beta {
        // Excess accepted trials over the prior prediction, and total
        // observed trials. Equivalent to forgetting Beta evidence while
        // retaining the prior. This representation relaxes means exactly.
        double excess=0, count=0;
        double mean(double base,double relaxation) const {
            return base+relaxation*excess/(priorTrials+count);
        }
        void age(double decay,double relaxation) {
            excess*=decay*relaxation;
            count*=decay;
        }
        void add(double base,bool accepted) {
            excess+=double(accepted)-base;
            count+=1;
        }
    };
    // MEASURED first-position rates on the first P4 repeat of each
    // F4s calibration request. Equal-odds likelihood comparison, using
    // only observed first guesses, pooled across the request. Per-window
    // posterior means still price every candidate separately.
    bool supportsWide() const {
        constexpr double natural=385./519, fixed=480./1114;
        double hits=0,total=0;
        for (const auto &window:state_) {
            const auto &first=window.front();
            total+=first.count;
            hits+=first.count*prior.front()+relaxation_*first.excess;
        }
        return hits*std::log(natural/fixed)+(total-hits)*std::log((1-natural)/(1-fixed))>=0;
    }
    static unsigned index(unsigned window) {
        for (unsigned i=0;i<std::size(windows);++i)
            if (window==windows[i]) return i;
        throw std::invalid_argument("unknown draft window");
    }
    RowChooser scores_;
    std::array<std::array<Beta,positions>,std::size(windows)> state_{};
    double relaxation_=1;
    unsigned retry_=halfLife;
    bool paused_=false;
};
} // namespace splash::hy4
