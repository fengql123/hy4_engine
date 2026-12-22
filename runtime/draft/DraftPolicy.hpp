#pragma once
#include "device/KernelSelection.hpp"
#include "draft/RowChooser.hpp"
#include <memory>
#include <limits>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace splash::hy4 {

// A single verify command selects one attention path per layer. A dense
// window may switch before sparse attention. End the block at each actual
// boundary so every retained row uses its solo attention arithmetic.
inline uint32_t verificationBlock(uint32_t position,uint32_t rows,
                                  uint32_t keys,uint32_t window) {
    for (const auto end:{keys,window})
        if (end && end<=keys && position<end) rows=std::min(rows,end-position);
    return rows;
}

inline bool usesConfidence(DraftMode mode) {
    return mode==DraftMode::Adaptive || mode==DraftMode::Priced ||
           mode==DraftMode::Confidence || mode==DraftMode::Prefix;
}
inline bool usesCostGate(DraftMode mode) {
    return mode==DraftMode::Adaptive || mode==DraftMode::Gated || mode==DraftMode::Priced || mode==DraftMode::Feedback;
}
inline DraftMode draftMode(const DeviceCapabilities &device) {
    static const char *setting=std::getenv("HY4_DRAFT_POLICY");
    if (!setting) return ops::defaultDraftMode(device);
    static const auto mode=[] {
        std::string_view value=setting;
        if (value=="full") return DraftMode::Full;
        if (value=="confidence") return DraftMode::Confidence;
        if (value=="adaptive") return DraftMode::Adaptive;
        if (value=="gated") return DraftMode::Gated;
        if (value=="feedback") return DraftMode::Feedback;
        if (value=="priced") return DraftMode::Priced;
        if (value=="prefix") return DraftMode::Prefix;
        throw std::invalid_argument("expected full, confidence, adaptive, gated, priced, prefix or feedback draft policy");
    }();
    return mode;
}

// The confidence projection predicts a conditional acceptance at each
// position. Once the survival probability drops below the cutoff no
// later position can recover it. Position zero is always the anchor.
inline uint32_t prefixRows(const uint32_t *pairs,uint32_t rows,double cutoff) {
    double survival=1;
    for (uint32_t j=1;j<rows;++j) {
        const double logit=std::bit_cast<float>(pairs[2*j-1]);
        if (!std::isfinite(logit)) return j;
        survival/=1+std::exp(-logit);
        if (survival<cutoff) return j;
    }
    return rows;
}

// Request-local feedback chooses how many rows to pay for *before*
// DFly runs. Only the accepted part of a verified prefix can restore
// the high cap. The anchor never counts as an accepted proposal.
struct DraftDepth {
    bool high=true;
    uint32_t rows(uint32_t available,uint32_t low,uint32_t full) const {
        return std::min(available,high?full:low);
    }
    void observe(uint32_t accepted,uint32_t success) {high=accepted>=success;}
};

// A block costs one draft pass plus verification. Each extra verified
// token can only be emitted if all proposals up to that point match.
// The M4 Sushi pass medians. Draft overhead
// uses the Sushi draft-attempt median. Linear interpolation
// between measured widths keeps this independent of the block length.
inline uint32_t proposalRows(const uint32_t *pairs,uint32_t rows,const ops::DraftCosts &costs) {
    const double serial=costs.serial,draft=costs.proposal,step=(costs.sixRows-serial)/5;
    double survive=1,expected=1,best=1/(serial+draft);
    uint32_t chosen=1;
    for (uint32_t j=1;j<rows;++j) {
        double logit=std::bit_cast<float>(pairs[2*j-1]);
        if (!std::isfinite(logit)) break;
        survive/=1+std::exp(-logit);
        expected+=survive;
        auto gain=expected/(serial+draft+step*j);
        if (gain>best) {chosen=j+1;best=gain;}
    }
    return chosen;
}

// Measured M4 Pro draft + verify times at each prefix including expert
// reads. The one-row price includes the proposal already paid for.
// Fall back to the interpolated curve outside the measured range.
inline uint32_t pricedRows(const uint32_t *pairs,uint32_t rows,const ops::DraftCosts &costs) {
    const auto &ms=costs.verified;
    if (rows>ms.size()) return proposalRows(pairs,rows,costs);
    double survival=1,expected=1,best=1/ms.front();
    uint32_t chosen=1;
    for (uint32_t j=1;j<rows;++j) {
        const double logit=std::bit_cast<float>(pairs[2*j-1]);
        if (!std::isfinite(logit)) break;
        survival/=1+std::exp(-logit);
        expected+=survival;
        auto rate=expected/ms[j];
        if (rate>best) {chosen=j+1;best=rate;}
    }
    return chosen;
}

// Adapter for the native contiguous, single-lane ABI. No token ids are
// retained. Only verified scores through the first mismatch become labels.
struct NativeCycle {
    RowChooser chooser;
    std::unique_ptr<RowChooserV2> adaptive;
    unsigned history=0,window=0;
    RowChooser::Cost cost;
    RowChooser::Choice plan;
    unsigned cap=0,limit=0;
    bool pending=false;

    using Online=model::StepCosts::Online;
    Online *prices=nullptr;
    const Online::Table *quote=nullptr;

    explicit NativeCycle(bool v2=false,Online *shared=nullptr):prices(shared) {
        if (v2) adaptive=std::make_unique<RowChooserV2>();
    }
    void begin(unsigned position,unsigned rows,unsigned neuralRows) {
        history=position;
        window=0;
        quote=prices ? &prices->prices(history) : nullptr;
        cost=quote ? quote->front() :
             adaptive ? model::StepCosts::engine(history) : model::StepCosts::native(history);
        cap=std::min(8u,rows);
        limit=neuralRows-1;
        plan={};
        pending=true;
    }
    std::optional<uint32_t> selectedWindow() const {
        return adaptive ? std::optional<uint32_t>(window) : std::nullopt;
    }
    void decide() {
        if (adaptive) {
            auto x=adaptive->decide(history,cap,limit,RowChooserV2::allWindows,
                                    RowChooserV2::Launch::Adaptive,quote);
            plan=x.plan;
            window=x.window;
            cost=RowChooserV2::price(history,window,quote);
        } else plan=chooser.launch(cap,limit,cost);
    }
    unsigned launchRows() {
        decide();
        return 1+plan.paid;
    }
    unsigned verifyRows(const uint32_t *pairs) {
        RowChooser::Rates q{};
        for (unsigned j=0;j<plan.paid;++j) {
            const double logit=std::bit_cast<float>(pairs[2*j+1]);
            q[j]=std::isfinite(logit) ? 1/(1+std::exp(-logit)) : std::numeric_limits<double>::quiet_NaN();
        }
        if (adaptive) {
            RowChooserV2::Decision x{plan,window};
            adaptive->trim(x,history,std::span(q).first(plan.paid),quote);
            plan=x.plan;
        } else plan=chooser.verify(std::span(q).first(plan.paid),cap,cost);
        return plan.rows();
    }
    void observeCost(double targetMs,double draftMs,double wallMs) {
        if (pending || !prices) throw std::logic_error("invalid native price feedback");
        prices->observe(history,plan.rows(),window,plan.paid,targetMs,draftMs,wallMs);
    }
    void finish(unsigned verified,unsigned accepted,std::optional<bool> boundary=std::nullopt) {
        if (!pending || verified!=plan.rows()) throw std::logic_error("verify feedback out of order");
        if (adaptive) adaptive->observe({plan,window},accepted,boundary);
        else chooser.observe(plan,accepted);
        pending=false;
    }
};

// Per-request, like the cost gate of the Sushi drafter. Only the proposal
// budget changes. The target still verifies every proposed output.
class DraftBudget {
    static constexpr unsigned probes=3,window=8,backoff=64;
    unsigned plain=probes,trials=0,tokens=0;
    double baseMs=0,roundMs=0;
    bool retired=false;
    std::unique_ptr<NativeCycle> native;
public:
    NativeCycle *beginNative(unsigned history,unsigned rows,unsigned neuralRows,
                             std::unique_ptr<NativeCycle::Online> *shared=nullptr) {
        if (!native) {
            const auto *flag=std::getenv("HY4_ROW_CHOOSER");
            const std::string_view mode=flag?flag:"";
            if (mode=="3") {
                if (!shared) throw std::logic_error("missing runtime price state");
                if (!*shared) *shared=std::make_unique<NativeCycle::Online>();
                native=std::make_unique<NativeCycle>(true,shared->get());
            } else {
                if (mode!="1" && mode!="2") return nullptr;
                native=std::make_unique<NativeCycle>(mode=="2");
            }
        }
        native->begin(history,rows,neuralRows);
        return native.get();
    }
    NativeCycle *pendingNative() const { return native && native->pending ? native.get() : nullptr; }
    bool allow() const {return !plain && !retired;}
    // Use the same work table for prefix choice and the per-request
    // backoff. The cost is independent of wall time, other lanes and
    // which expert records happened to be resident. A rejected prefix
    // still pays for the DFly2 attempt, even with only an anchor left.
    void observeWork(uint32_t drafted,uint32_t verified,uint32_t emitted,const ops::DraftCosts &costs) {
        const auto &pricedMs=costs.verified;
        if (!verified || !emitted || emitted>verified || verified>std::max(1u,drafted))
            throw std::logic_error("invalid verified work");
        const auto price=!drafted ? costs.serialWithReads : verified<=pricedMs.size() ?
            pricedMs[verified-1] : pricedMs.back()+(verified-pricedMs.size())*
            (pricedMs.back()-pricedMs[pricedMs.size()-2]);
        observe(price,emitted,false,true);
    }
    void observe(double ms,uint32_t emitted,bool cumulative=false,bool priced=false) {
        if (retired) return;
        if (plain) {
            if (plain<=probes) baseMs+=ms;
            --plain;
            return;
        }
        roundMs+=ms;
        tokens+=emitted;
        ++trials;
        if (cumulative) {
            // Every verified round buys the anchor plus its accepted prefix.
            // Once sampled, compare the running cost per committed token
            // with the measured serial baseline for this request.
            if (trials>=window && roundMs*probes>=baseMs*tokens) retired=true;
            return;
        }
        if (trials==window) {
            if (roundMs*probes>=baseMs*tokens) {
                // One or more accepted drafts per call on average can
                // still lose while filling cold expert slots. Take a
                // shorter serial sample before judging that case again.
                plain=priced && tokens>=2*window ? 2*window : backoff;
                baseMs=0;
            }
            trials=tokens=0;
            roundMs=0;
        }
    }
};
} // namespace splash::hy4
