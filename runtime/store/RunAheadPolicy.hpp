#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace splash::prefetch {

// Keep one instance per session branch. Rows is the actual batch width.
// Distances are one-based. Guessed byte counts are packed starting at index 0.
class RunAheadPolicy {
public:
    static constexpr unsigned D = 4;
    using Bytes = std::uint64_t;
    using Guesses = std::array<Bytes, D>;
    enum class Version { V1, V2 };
    enum class Source { Cheap, Ahead };
    enum class Window { Normal, Control, Off };
    struct Priority { unsigned distance; double p; };
    enum class Flag { Free, Paid, Explore };
    struct Decision { unsigned depth; Flag flag; };

    explicit RunAheadPolicy(Version version = Version::V2) : version_(version) {}

    Window window(unsigned rows) const { return classes_[index(rows)].governor.phase; }

    // R7 uses completed step feedback only. A reservation within an
    // unfinished step cannot make more budget available for another layer.
    double explorationBudgetMs() const {
        const double wallLimit = 0.005 * stepMs_;
        return version_ == Version::V2 ? std::min(wallLimit, 0.02 * fillMs_) : wallLimit;
    }

    double theta() const {
        if (contention_.count < 8) return 0.25;
        const double penalty = contention_.value * rate_.value;
        return penalty / (1 + penalty);
    }

    // Cache the returned probability on issue. The queue compares absolute
    // need layers, then descending probability within that layer.
    Priority priority(Source source, unsigned rows, unsigned j) const {
        const auto &s = classes_[index(rows)];
        const auto &p = s.outcome(source, checked(j));
        return {j, p.probability(j)};
    }

    bool shouldIssue(Source source, unsigned rows, unsigned j) const {
        const auto key = priority(source, rows, j);
        return version_ == Version::V1 ||
               ((source == Source::Cheap || window(rows) == Window::Normal) && key.p > theta());
    }

    // With no layer sample there is no cost scale yet. Feed a startup layer
    // measurement before the first call. Reads are learned independently.
    Decision decide(unsigned rows, double windowMs, double backlogMs = 0) {
        auto &s = state(rows);
        const double w = std::max(0.0, windowMs);
        const double backlog = std::max(0.0, backlogMs);
        if (s.governor.phase == Window::Off || s.layer.value <= 0) return {0, Flag::Free};
        unsigned free = 0;
        for (unsigned d = 1; d <= D; ++d)
            if (s.cost(d) <= w) free = d;

        if (s.governor.phase == Window::Control) return {free, Flag::Free};
        unsigned best = free;
        const double base = net(s, free, w, backlog);
        double top = base;
        for (unsigned d = free + 1; d <= D; ++d) {
            const double n = net(s, d, w, backlog);
            if (n > top) {
                top = n;
                best = d;
            }
        }
        const double margin = (s.paid ? 0.5 : 1.0) * (0.1 + 0.1 * exposed(s, best, w));
        s.paid = best > free && top - base > margin;
        if (s.paid) {
            s.streak = 0;
            return {best, Flag::Paid};
        }
        if (free < D) {
            s.streak = std::min(64u, s.streak + 1);
            const double charge = exposed(s, free + 1, w);
            // Reserve until observeStep so many layers cannot spend the
            // same remaining allowance before their GPU timings arrive.
            if (s.streak == 64 && exploreMs_ + reservedMs_ + charge < explorationBudgetMs()) {
                reservedMs_ += charge;
                s.streak = 0;
                return {free + 1, Flag::Explore};
            }
        }
        return {free, Flag::Free};
    }

    void observeRun(unsigned rows, unsigned depth, double gpuMs, const Guesses &guessedBytes) {
        observeRun(rows, depth, gpuMs, guessedBytes, guessedBytes);
    }

    // When the router takes a simultaneous hit, credit it via q and
    // exclude the duplicate from the bytes added to stream backlog.
    void observeRun(unsigned rows, unsigned depth, double gpuMs,
                    const Guesses &guessedBytes, const Guesses &issuedBytes) {
        auto &s = state(rows);
        s.dist[checked(depth)].cost.add(gpuMs);
        if (s.governor.phase != Window::Normal) return;
        for (unsigned j = 1; j <= depth; ++j) {
            s.dist[j].guessed.add(double(guessedBytes[j-1]));
            s.dist[j].issued.add(double(issuedBytes[j-1]));
        }
    }

    // Report every newly guessed byte once, on first demand or expiration.
    // If the router issued a subset of useful distance-one bytes, provide
    // its measured overlap (including zero). Absent data leave q alone.
    void observeUse(unsigned rows, unsigned j, Bytes bytes, bool sameStep,
                    std::optional<Bytes> routerBytes = std::nullopt) {
        observeUse(Source::Ahead, rows, j, bytes, sameStep, routerBytes);
    }

    void observeUse(Source source, unsigned rows, unsigned j, Bytes bytes, bool sameStep,
                    std::optional<Bytes> routerBytes = std::nullopt) {
        auto &s = state(rows);
        auto &p = s.outcome(source, checked(j));
        if (!bytes) return;
        p.classify(double(bytes), sameStep ? 1 : 0, sameStep ? 0 : 1);
        if (source == Source::Ahead && j == 1 && sameStep && routerBytes) {
            s.routerUseful.add(double(bytes));
            s.routerIssued.add(double(std::min(bytes, *routerBytes)));
        }
    }

    void observeExpired(unsigned rows, unsigned j, Bytes bytes) {
        observeExpired(Source::Ahead, rows, j, bytes);
    }

    void observeExpired(Source source, unsigned rows, unsigned j, Bytes bytes) {
        if (bytes) state(rows).outcome(source, checked(j)).classify(double(bytes), 0, 0);
    }

    // A stream sample is taken only when demand does not compete. For
    // contention, compare demand with the uncontended demand cost per byte.
    void observeRead(Bytes bytes, double ms, Bytes speculativeBytesInFlight, bool isDemand) {
        if (!bytes || ms <= 0) return;
        if (!isDemand) {
            rate_.add(double(bytes) / ms);
        } else if (!speculativeBytesInFlight) {
            demandCost_.add(ms / double(bytes));
        } else if (demandCost_.count >= 8) {
            const double extra = std::max(0.0, ms - double(bytes) * demandCost_.value);
            contention_.add(extra / double(speculativeBytesInFlight));
        }
    }

    void observeLayer(unsigned rows, double gpuMs) {
        if (gpuMs > 0) state(rows).layer.add(gpuMs);
    }

    // One call per completed step, with that step's total and exposed probe time.
    void observeStep(double stepMs, double exploreMs) {
        stepMs_ += stepMs;
        exploreMs_ += exploreMs;
        reservedMs_ = 0;
    }

    // The return value applies to the next step of this row class. Paid
    // and explore are disjoint exposed GPU times. Fill excludes both.
    Window observeStep(unsigned rows, double stepMs, double fillMs, double paidMs, double exploreMs) {
        auto &s = state(rows);
        observeStep(stepMs, exploreMs);
        if (version_ == Version::V2) {
            fillMs_ += fillMs;
            s.governor.add(fillMs + paidMs + exploreMs);
            if (s.governor.phase != Window::Normal) {
                s.paid = false;
                s.streak = 0;
            }
        }
        return s.governor.phase;
    }

    void reset(unsigned rows) { state(rows) = {}; }

    // Optional for callers that do not already keep the two windows. Count
    // routed records, including hits, once per step of this class.
    bool observeMisses(unsigned rows, Bytes missed, Bytes routed) {
        auto &s = state(rows);
        s.missed += missed;
        s.routed += routed;
        if (++s.steps < 256) return false;
        const double current = s.routed ? double(s.missed) / double(s.routed) : 0;
        const bool changed = s.previous && (current > 2 * *s.previous || 2 * current < *s.previous);
        if (changed) reset(rows);
        s.previous = current;
        s.steps = 0;
        s.missed = s.routed = 0;
        return changed;
    }

    double net(unsigned rows, unsigned depth, double windowMs, double backlogMs = 0) const {
        if (depth > D) throw std::out_of_range("run-ahead depth");
        return net(classes_[index(rows)], depth, std::max(0.0, windowMs), std::max(0.0, backlogMs));
    }

private:
    struct Mean {
        double value = 0;
        unsigned count = 0;
        void add(double x) {
            value = count ? value + (x - value) / 16 : x;
            count = std::min(8u, count + 1);
        }
        double get(double prior) const { return count < 8 ? prior : value; }
    };

    struct Outcome {
        Mean total, same, later;
        double pS(unsigned j) const {
            constexpr double prior[] = {0, 0.50, 0.35, 0.25, 0.20};
            return total.count < 8 ? prior[j] : same.value / total.value;
        }
        double pL() const { return total.count < 8 ? 0.1 : later.value / total.value; }
        double probability(unsigned j) const { return pS(j) + pL(); }
        // Ratios of equally aged byte totals weight large records correctly.
        void classify(double bytes, double now, double after) {
            total.add(bytes);
            same.add(bytes * now);
            later.add(bytes * after);
        }
    };

    struct Distance {
        Mean cost, guessed, issued;
        Outcome ahead, cheap;
    };

    struct Governor {
        Window phase = Window::Normal;
        unsigned steps = 0, normalSteps = 1024, losses = 0, wins = 0;
        double sum = 0, normalMean = 0;

        void add(double ms) {
            ++steps;
            if (phase == Window::Off) {
                if (steps == 4096) *this = {};
                return;
            }
            sum += ms;
            if (phase == Window::Normal) {
                if (steps < normalSteps) return;
                normalMean = sum / steps;
                phase = Window::Control;
            } else {
                if (steps < 64) return;
                const double controlMean = sum / steps;
                losses = normalMean > 1.01 * controlMean ? losses + 1 : 0;
                wins = normalMean < controlMean ? wins + 1 : 0;
                if (wins == 4) normalSteps = 8192;
                phase = losses == 2 ? Window::Off : Window::Normal;
            }
            steps = 0;
            sum = 0;
        }
    };

    struct State {
        Governor governor;
        std::array<Distance, D+1> dist{};
        Outcome &outcome(Source source, unsigned j) {
            return source == Source::Cheap ? dist[j].cheap : dist[j].ahead;
        }
        const Outcome &outcome(Source source, unsigned j) const {
            return source == Source::Cheap ? dist[j].cheap : dist[j].ahead;
        }
        Mean layer, routerIssued, routerUseful;
        bool paid = false;
        unsigned streak = 0, steps = 0;
        Bytes missed = 0, routed = 0;
        std::optional<double> previous;

        double cost(unsigned d) const { return dist[d].cost.get(d * layer.value * 0.6); }
        double coverage() const {
            return routerUseful.count < 8 ? 0.6 : routerIssued.value / routerUseful.value;
        }
    };

    static unsigned index(unsigned rows) {
        if (rows == 0 || rows > 16) throw std::out_of_range("run-ahead row count");
        return rows <= 2 ? rows - 1 : rows <= 4 ? 2 : rows <= 8 ? 3 : 4;
    }
    State &state(unsigned rows) { return classes_[index(rows)]; }
    static unsigned checked(unsigned j) {
        if (j == 0 || j > D) throw std::out_of_range("run-ahead distance");
        return j;
    }
    static double exposed(const State &s, unsigned d, double w) {
        return std::max(0.0, s.cost(d) - w);
    }
    double net(const State &s, unsigned d, double w, double backlog) const {
        const bool v2 = version_ == Version::V2;
        const double b = rate_.get(0);
        const double cw = contention_.get(0);
        double result = -exposed(s, d, w);
        for (unsigned j = 1; j <= d; ++j) {
            const auto &a = s.dist[j];
            if (v2 && (s.governor.phase != Window::Normal || a.ahead.probability(j) <= theta()))
                continue;
            const double g = a.guessed.get(0);
            const double ps = a.ahead.pS(j);
            const double pl = a.ahead.pL();
            const double lead = std::max(w, s.cost(d)) + j * s.layer.value - s.cost(j);
            const double u = g * ps * (j == 1 ? 1 - s.coverage() : 1);
            const double available = v2 ? std::max(0.0, lead - backlog) : lead;
            const double saved = b > 0 ? std::min(u / b, available) + g * pl / b : 0;
            if (v2 && b > 0) backlog += a.issued.get(0) / b;
            const double waste = g * (1 - ps - pl) * cw;
            result += saved - waste;
        }
        return result;
    }

    Version version_;
    std::array<State, 5> classes_{};
    Mean rate_, demandCost_, contention_;
    double stepMs_ = 0, fillMs_ = 0, exploreMs_ = 0, reservedMs_ = 0;
};
} // namespace splash::prefetch
