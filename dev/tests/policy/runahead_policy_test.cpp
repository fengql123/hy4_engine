#include "runtime/store/RunAheadPolicy.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

using Policy = splash::prefetch::RunAheadPolicy;
using Flag = Policy::Flag;
using Source = Policy::Source;
using Version = Policy::Version;
using Window = Policy::Window;

static void near(double value, double wanted) {
    assert(std::abs(value - wanted) < 1e-10);
}
static void prime(Policy &p, unsigned rows, double layer = 5) {
    for (int i = 0; i < 8; ++i) {
        p.observeLayer(rows, layer);
        p.observeRead(3'000'000, 1, 0, false);
    }
}

static Policy known(unsigned bytes, double ms = 1, unsigned overlap = 0,
                    Version version = Version::V1) {
    Policy p(version);
    prime(p, 1);
    for (int i = 0; i < 8; ++i) {
        p.observeRun(1, 1, ms, {bytes});
        p.observeUse(1, 1, bytes, true, overlap);
    }
    return p;
}

static void versionOne() {
    Policy p(Version::V1);
    for (unsigned rows : {1, 2, 3, 5, 9}) prime(p, rows);
    for (unsigned rows = 1; rows <= 16; ++rows) {
        for (unsigned d = 0; d <= 4; ++d) {
            const auto result = p.decide(rows, 3 * d);
            assert(result.depth == d && result.flag == Flag::Free);
        }
        for (int i = 0; i < 1000; ++i) {
            p.observeRun(rows, 1, 3, {0});
            assert(p.decide(rows, i % 14).flag != Flag::Paid);
        }
    }

    Policy cold(Version::V1);
    prime(cold, 1);
    for (int i = 0; i < 7; ++i) cold.observeRun(1, 1, 1, {12'000'000});
    near(cold.net(1, 1, 0), -3);
    assert(cold.decide(1, 3).depth == 1);
    cold.observeRun(1, 1, 1, {12'000'000});
    // g/b = 4, cold pS=.5, q=.6, pL=.1, X=1.
    near(cold.net(1, 1, 0), 4 * (0.5 * 0.4 + 0.1) - 1);

    // Example: two NEW 2.5 MB hits, q=0, pS=1, pL=0. At 3 MB/ms
    // Net = min(5/3, 5) - 3 = -4/3 ms. It cannot pay the 0.4 ms margin.
    auto example = known(5'000'000, 3);
    near(example.net(1, 1, 0), -4.0/3);
    assert(example.decide(1, 0).depth == 0);
    std::cout << "example Net(ms)=" << example.net(1, 1, 0) << " depth=0\n";

    // X=1, margin=.2. Equality is insufficient. One more byte pays.
    auto equality = known(3'600'000), above = known(3'600'001);
    near(equality.net(1, 1, 0), 0.2);
    assert(equality.decide(1, 0).depth == 0);
    assert(above.decide(1, 0).flag == Flag::Paid);
    auto covered = known(3'600'001, 1, 3'600'001);
    assert(covered.decide(1, 0).depth == 0);
    auto capped = known(30'000'000);
    near(capped.net(1, 1, 0), 4);

    Policy beyond(Version::V1);
    prime(beyond, 4);
    for (int i = 0; i < 8; ++i) {
        beyond.observeRun(3, 1, 1, {0});
        beyond.observeRun(4, 2, 2, {0, 4'500'000});
        beyond.observeUse(3, 2, 4'500'000, false);
    }
    near(beyond.net(3, 2, 1) - beyond.net(3, 1, 1), 0.5);
    auto paid = beyond.decide(3, 1);
    assert(paid.depth == 2 && paid.flag == Flag::Paid);

    Policy waste(Version::V1);
    prime(waste, 1);
    for (int i = 0; i < 8; ++i) waste.observeRead(3'000'000, 1, 0, true);
    for (int i = 0; i < 8; ++i) {
        waste.observeRead(3'000'000, 1.5, 1'000'000, true);
        waste.observeRun(1, 1, 1, {2'000'000});
        waste.observeExpired(1, 1, 2'000'000);
    }
    near(waste.net(1, 1, 1), -1);
    assert(waste.decide(1, 1).depth == 1);

    auto stable = known(3'630'000);
    assert(stable.decide(1, 0).flag == Flag::Paid);
    for (int i = 0; i < 256; ++i) {
        // Hold -5% or +5% for long enough to cross the entry margin.
        stable.observeRun(1, 1, 1, {i % 128 < 64 ? 3'448'500u : 3'811'500u});
        assert(stable.decide(1, 0).flag == Flag::Paid);
    }
    for (int i = 0; i < 100; ++i) stable.observeRun(1, 1, 1, {3'270'000});
    assert(stable.decide(1, 0).depth == 0);

    Policy explore(Version::V1);
    prime(explore, 1);
    explore.observeStep(601, 0);
    for (int i = 1; i <= 63; ++i) assert(explore.decide(1, 3).depth == 1);
    auto sample = explore.decide(1, 3);
    assert(sample.depth == 2 && sample.flag == Flag::Explore);
    double total = 601, probes = 3;
    explore.observeStep(30, 3);
    total += 30;
    for (int step = 0; step < 1000; ++step) {
        int spent = 0;
        for (int i = 0; i < 150; ++i) {
            auto d = explore.decide(1, 0);
            assert(d.flag != Flag::Paid);
            if (d.flag == Flag::Explore) {
                assert(d.depth == 1);
                spent += 3;
            }
            assert(probes + spent < total * .005);
        }
        total += 30;
        probes += spent;
        explore.observeStep(30, spent);
    }
    assert(probes > 3);
    std::cout << "explore ms=" << probes << " step ms=" << total << '\n';

    for (auto misses : {1, 2, 5}) {
        for (int i = 1; i <= 256; ++i)
            assert(beyond.observeMisses(3, misses, 10) == (misses == 5 && i == 256));
    }
    prime(beyond, 3);
    assert(beyond.decide(4, 1).depth == 0);
    std::cout << "RunAheadPolicy v1 OK\n";
}


static void issuance() {
    Policy p;
    prime(p, 1);
    // Uncontended cost 1 ms per 3 MB, then 0.5 ms extra per 1 MB.
    // theta = (0.5 * 3) / (1 + 0.5 * 3) = 0.6 after the eighth sample.
    for (int i = 0; i < 8; ++i) p.observeRead(3'000'000, 1, 0, true);
    for (int i = 0; i < 7; ++i) p.observeRead(3'000'000, 1.5, 1'000'000, true);
    near(p.theta(), 0.25);
    assert(p.shouldIssue(Source::Ahead, 1, 4));
    p.observeRead(3'000'000, 1.5, 1'000'000, true);
    near(p.theta(), 0.6);
    // Strict inequality. Both cold distance-one priors equal theta.
    assert(!p.shouldIssue(Source::Cheap, 1, 1));
    assert(!p.shouldIssue(Source::Ahead, 1, 1));
    for (int i = 0; i < 8; ++i) {
        p.observeUse(Source::Cheap, 1, 1, 100, false);
        p.observeExpired(Source::Ahead, 1, 1, 100);
        p.observeRun(1, 1, 1, {3'000'000});
    }
    near(p.priority(Source::Cheap, 1, 1).p, 1);
    near(p.priority(Source::Ahead, 1, 1).p, 0);
    near(p.priority(Source::Cheap, 2, 1).p, 0.6);
    const auto [j, prob] = p.priority(Source::Ahead, 1, 2);
    assert(j == 2);
    near(prob, 0.45);
    assert(p.shouldIssue(Source::Cheap, 1, 1));
    assert(!p.shouldIssue(Source::Ahead, 1, 1));
    // Rejected bytes contribute neither savings nor waste. Free still runs.
    near(p.net(1, 1, 1), 0);
    const auto d = p.decide(1, 1, 100);
    assert(d.flag == Flag::Free && d.depth == 1);
    std::cout << "v2 theta=" << p.theta() << " strict threshold OK\n";
}

static void backlog() {
    auto p = known(30'000'000, 1, 0, Version::V2);
    // X=1, lead=5. B=5 consumes all lead, leaving Net=-1.
    near(p.net(1, 1, 0, 0), 4);
    near(p.net(1, 1, 0, 5), -1);
    assert(p.decide(1, 0, 5).depth == 0);
    assert(p.decide(1, 0, 0).flag == Flag::Paid);
    near(known(30'000'000).net(1, 1, 0, 5), 4);
    Policy duplicate, later;
    prime(duplicate, 1);
    prime(later, 1);
    for (int i = 0; i < 8; ++i) {
        p.observeRun(1, 2, 2, {30'000'000, 30'000'000});
        p.observeUse(Source::Ahead, 1, 2, 30'000'000, true);
        duplicate.observeRun(1, 2, 2, {30'000'000, 30'000'000}, {0, 30'000'000});
        duplicate.observeUse(Source::Ahead, 1, 1, 30'000'000, true, 30'000'000);
        duplicate.observeUse(Source::Ahead, 1, 2, 30'000'000, true);
        later.observeRun(1, 1, 1, {9'000'000});
        later.observeUse(Source::Ahead, 1, 1, 9'000'000, false);
    }
    // Leads 6 and 10. Issuing 30 MB at j=1 consumes all of j=2's lead.
    near(p.net(1, 2, 0, 0), 6 - 2);
    // A router duplicate adds no incremental stream work. Later hits
    // still save time with a backlog longer than the same-step lead.
    near(duplicate.net(1, 2, 0, 0), 10 - 2);
    near(later.net(1, 1, 0, 100), 3 - 1);
    std::cout << "v2 backlog=lead net(ms)=" << p.net(1, 1, 0, 5) << '\n';
}

static void comparison(Policy &p, double fill, double paid, double probe,
                       unsigned normal = 1024) {
    for (unsigned i = 0; i < normal; ++i) {
        assert(p.window(1) == Window::Normal);
        p.observeStep(1, 120, fill, paid, probe);
    }
    assert(p.window(1) == Window::Control);
    assert(p.shouldIssue(Source::Cheap, 1, 1));
    assert(!p.shouldIssue(Source::Ahead, 1, 1));
    for (int i = 0; i < 64; ++i) {
        assert(p.window(1) == Window::Control);
        assert(p.decide(1, 0, 0).depth == 0);
        assert(p.decide(1, 3, 0).depth == 1);
        p.observeStep(1, 120, 100, 0, 0);
    }
}

static void governor() {
    Policy loss, noise, win;
    for (auto p : {&loss, &noise, &win}) prime(*p, 1);
    comparison(loss, 100, 1, 1);
    assert(loss.window(1) == Window::Normal);
    comparison(loss, 102, 0, 0);
    for (int i = 0; i < 4096; ++i) {
        assert(loss.window(1) == Window::Off && loss.window(2) == Window::Normal);
        assert(loss.decide(1, 20, 0).depth == 0);
        assert(!loss.shouldIssue(Source::Ahead, 1, 1));
        assert(loss.shouldIssue(Source::Cheap, 1, 1));
        loss.observeStep(1, 120, 100, 0, 0);
    }
    assert(loss.window(1) == Window::Normal);
    comparison(loss, 102, 0, 0);
    assert(loss.window(1) == Window::Normal);
    for (int i = 0; i < 8; ++i) {
        comparison(noise, 100.5, 0, 0);
        assert(noise.window(1) == Window::Normal);
    }
    comparison(noise, 102, 0, 0);
    comparison(noise, 101, 0, 0);
    comparison(noise, 102, 0, 0);
    assert(noise.window(1) == Window::Normal);
    for (int i = 0; i < 4; ++i) comparison(win, 99, 0, 0);
    comparison(win, 99, 0, 0, 8192);
    std::cout << "v2 governor loss, noise, retry and extended normal OK\n";
}

static void explorationBudget() {
    Policy p;
    prime(p, 1);
    p.observeStep(1, 1000, 0, 0, 0);
    near(p.explorationBudgetMs(), 0);
    for (int i = 0; i < 200; ++i) assert(p.decide(1, 0).depth == 0);
    p.observeStep(1, 200, 151, 0, 0);
    // Wall allowance 6 ms, fill allowance 3.02 ms. Reserve one 3 ms
    // probe and reject another in the same step, also across row classes.
    near(p.explorationBudgetMs(), 3.02);
    assert(p.decide(1, 0).flag == Flag::Explore);
    prime(p, 2);
    for (int i = 0; i < 100; ++i) assert(p.decide(2, 0).depth == 0);
    p.observeStep(1, 40, 0, 0, 3);
    assert(p.decide(2, 0).depth == 0);
    p.observeStep(2, 1000, 900, 0, 0);
    near(p.explorationBudgetMs(), 11.2);
    assert(p.decide(2, 0).flag == Flag::Explore);
    std::cout << "R7 zero fill, fill cap, reservations and wall cap OK\n";
}

int main() {
    versionOne();
    issuance();
    backlog();
    governor();
    explorationBudget();
    std::cout << "RunAheadPolicy v2 OK\n";
}
