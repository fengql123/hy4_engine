#include "runtime/draft/AcceptanceEstimator.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <span>

using Estimator = splash::model::AcceptanceEstimator;

static void near(double x, double y) { assert(std::abs(x - y) < 1e-12); }

int main() {
    Estimator e;
    near(e.estimate(1, 0), 0.5/16);
    near(e.estimate(1, 1), 15.5/16);
    near(e.estimate(8, 1), 0.9 * 15.5/16);
    near(e.estimate(2, 0.5), 0.9 * 8.5/16);
    near(e.pathEstimate({}), 1);
    near(e.pathEstimate({0, 1}), (0.5/16) * (0.9 * 15.5/16));

    e.observe(1, 0.5, true);
    e.observe(1, 9.0/16, false);
    const double pooled = (1 + 2 * (8.5 + 9.5)/16) / 6;
    near(e.estimate(1, 0.5), pooled);
    near(e.estimate(1, 9.0/16), pooled);
    near(e.estimate(2, 0.5), 0.9 * 8.5/16);
    const float path[]{0.5f, 0.5f, 1};
    near(e.pathEstimate(std::span(path)), pooled * e.estimate(2, .5) * e.estimate(3, 1));

    // Scale of the very first trial after another 4096 trials is one half.
    Estimator a, b;
    a.observe(1, 1, true);
    b.observe(1, 1, false);
    for (int j = 0; j < 4096; ++j) {
        a.observe(1, 1, true);
        b.observe(1, 1, true);
    }
    const double tries = (1 - std::exp2(-4097./4096)) / (1 - std::exp2(-1./4096));
    near(a.estimate(1, 1) - b.estimate(1, 1), .5 / (tries + 2));

    for (unsigned pos = 1; pos <= 8; ++pos) {
        for (unsigned j = 0; j < 256; ++j)
            e.observe(pos, (j % 16)/16., j%16 < 8);
        for (unsigned j = 1; j <= 16; ++j)
            assert(e.estimate(pos, (j-1)/16.) <= e.estimate(pos, j/16.));
    }
    for (auto pos : {0, 9}) {
        try { e.estimate(pos, .5); assert(false); } catch (const std::out_of_range &) {}
    }
    try {
        e.observe(1, std::numeric_limits<double>::quiet_NaN(), true);
        assert(false);
    } catch (const std::out_of_range &) {}
    std::cout << "AcceptanceEstimator OK\n";
}
