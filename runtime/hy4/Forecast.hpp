#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::hy4 {

// Single writer on the runtime queue. Samples are indexed by the arm
// actually encoded, including the first pass of a returning request.
class Forecast {
public:
    static constexpr uint32_t epochLength=64,shortProbe=16;
    explicit Forecast(const char *value=nullptr) {
        // Default on, as Splash issues the next-layer guess.
        const std::string_view mode=value?value:"on";
        if (mode=="auto") adaptive_=true;
        else if (mode=="off") enabled_=false;
        else if (mode!="on") throw std::invalid_argument("HY4_FORECAST must be auto, on or off");
    }
    bool adaptive() const { return adaptive_; }
    bool enabled() const { return first_?best():enabled_; }
    bool endsEpoch() const { return adaptive_ && (first_ || remaining_==1); }
    uint64_t epoch() const { return epoch_; }
    double mean(bool on) const { return arms_[on].mean; }

    void beginRequest() {
        if (!arms_[false].count || !arms_[true].count) return;
        // A request arriving during a refresh starts with its learned
        // winner. Resume the outstanding probe after that first pass.
        if (epoch_%16==0) first_=true;
        else enabled_=best();
    }

    // Fill and residual stall partition gap less miss resume.
    void observe(double gapMs,double resumeMs,double forecastMs) {
        if (!adaptive_) return;
        auto &a=arms_[enabled()];
        const double cost=(gapMs>resumeMs?gapMs-resumeMs:0.)+forecastMs;
        a.mean+=(cost-a.mean)/double(++a.count);
        if (first_) { first_=false; return; }
        if (--remaining_) return;
        ++epoch_;
        remaining_=epochLength;
        // Both initialization epochs need the full sample.
        if (!arms_[false].count) { enabled_=false; return; }
        enabled_=best();
        if (epoch_%16==0) {
            if (mean(!enabled_)>1.05*mean(enabled_)) remaining_=shortProbe;
            enabled_=!enabled_;
        }
    }
private:
    bool best() const { return mean(true)<mean(false); }
    struct Arm { double mean=0.; uint64_t count=0; };
    Arm arms_[2]{};
    uint64_t epoch_=1;
    uint32_t remaining_=epochLength;
    bool adaptive_=false,enabled_=true,first_=false;
};

// References remain valid across insertions. Keys never contain request
// identities. Capacity is the governor's limit, independent of live slots.
class ForecastTable {
public:
    explicit ForecastTable(const char *value):setting_(value) {}
    bool adaptive() const { return setting_.adaptive(); }
    Forecast &fixed() { return setting_; }
    Forecast &select(unsigned bucket,uint64_t limit,bool newRequest) {
        if (!adaptive()) return setting_;
        auto &entry=table_.try_emplace({bucket,limit},"auto").first->second;
        if (newRequest) entry.beginRequest();
        return entry;
    }
private:
    Forecast setting_;
    std::map<std::pair<unsigned,uint64_t>,Forecast> table_;
};

} // namespace splash::hy4
