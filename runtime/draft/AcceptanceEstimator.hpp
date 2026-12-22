#pragma once

#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace splash::model {

// A conditional probability at each one-based draft position. A trial
// exists only if all earlier proposals on this path were accepted.
class AcceptanceEstimator {
public:
    static constexpr unsigned positions = 8;
    static constexpr unsigned bins = 16;

    double estimate(unsigned position, double confidence) const {
        const auto &row = cells_.at(position - 1);
        const unsigned target = bin(confidence);
        // Pool adjacent violators on the posterior means. Include the two
        // prior trials per cell in the weights. Do not merge the observations
        // themselves: subsequent evidence can separate neighboring bins.
        struct Pool {
            double hits, weight;
            unsigned last;
        };
        std::array<Pool, bins> pools;
        unsigned n = 0;
        for (unsigned b = 0; b < bins; ++b) {
            const double prior = (b + 0.5) / bins * (position == 1 ? 1.0 : 0.9);
            pools[n++] = {row[b].accepted + 2 * prior, row[b].tried + 2, b};
            while (n >= 2) {
                auto &left = pools[n-2];
                const auto &right = pools[n-1];
                if (left.hits * right.weight <= right.hits * left.weight) break;
                left.hits += right.hits;
                left.weight += right.weight;
                left.last = right.last;
                --n;
            }
        }
        unsigned i = 0;
        while (pools[i].last < target) ++i;
        return pools[i].hits / pools[i].weight;
    }

    void observe(unsigned position, double confidence, bool accepted) {
        // Count age in tries of this cell.
        static const double decay = std::exp2(-1.0 / 4096);
        auto &cell = cells_.at(position - 1)[bin(confidence)];
        cell.accepted = cell.accepted * decay + double(accepted);
        cell.tried = cell.tried * decay + 1;
    }

    template<class Range>
    double pathEstimate(const Range &confidences) const {
        double p = 1;
        unsigned position = 1;
        for (double c : confidences) p *= estimate(position++, c);
        return p;
    }

    double pathEstimate(std::initializer_list<double> confidences) const {
        return pathEstimate<std::initializer_list<double>>(confidences);
    }

private:
    struct Cell { double accepted = 0, tried = 0; };
    std::array<std::array<Cell, bins>, positions> cells_{};

    static unsigned bin(double confidence) {
        if (!(confidence >= 0 && confidence <= 1))
            throw std::out_of_range("draft confidence must be in [0, 1]");
        return confidence == 1 ? bins - 1 : unsigned(confidence * bins);
    }
};
} // namespace splash::model
