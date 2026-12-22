#include "draft/DraftPolicy.hpp"
#include "draft/LaneAcceptance.hpp"
#include <cassert>
#include <iostream>
#include <random>

namespace {
using C=splash::hy4::RowChooser;
using Budget=splash::hy4::DraftBudget;
using Fit=C::Fit;
using Cost=splash::model::StepCosts;

void fit() {
    const auto prior=C::nativePrior();
    assert(prior.slope>0 && prior!=Fit::kPrior);
    assert(Fit::fit({},Fit::kPrior,prior)==prior);
    Fit estimator(prior);
    assert(estimator.acceptance(false)==prior);
    const Fit::Lane lane{false,{{0,1,true},{1,-1,false}}};
    for (unsigned j=1;j<Fit::kRefitCycles;++j) estimator.observe({&lane,1});
    assert(estimator.acceptance(false)==prior);
    estimator.observe({&lane,1});
    const auto next=estimator.acceptance(false);
    assert(next==Fit::fit(estimator.labels(false),prior,prior));
    assert(next.slope>prior.slope && next.intercepts[0]>prior.intercepts[0]);
    assert(next.intercepts[1]<prior.intercepts[1] && next.intercepts[2]==prior.intercepts[2]);
    assert(estimator.acceptance(true)==prior);
    // A first mismatch censors the following verified rows.
    C x,y;
    auto cost=Cost::native(4096);
    for (unsigned i=0;i<Fit::kRefitCycles;++i) {
        C::Rates q{.99,.99,.99};
        auto longPlan=x.verify(std::span(q).first(3),4,cost);
        auto shortPlan=y.verify(std::span(q).first(1),2,cost);
        assert(longPlan.primary==3 && shortPlan.primary==1);
        x.observe(longPlan,0);
        y.observe(shortPlan,0);
    }
    C::Rates q{.7,.7,.7};
    assert(x.verify(q,4,cost).expected==y.verify(q,4,cost).expected);
    assert(x.launch(6,5,cost).paid>=1);
}

void widths() {
    auto cost=Cost::native(32768);
    // The isolated expensive row fails, then the next width wins.
    cost.h=0;
    cost.d.fill(0);
    cost.c={0,10,21,15,16,17,18,19,20};
    auto best=C::select({.8,.6},{},2,3,2,cost);
    assert(best.rows()==3 && std::abs(best.expected-2.4)<1e-12);
    assert(C::select({.8,.6},{},2,2,2,cost).rows()==1);
    assert(C::propose(3,2,{.8,.75},cost).primary==2);
    // The next slot alone is expensive. Its cheaper successor is worth
    // exposing only when its own survival can cover that increment.
    cost.c={0,10,11,19,20};
    auto yes=C::propose(4,3,{.9,.5,.8},cost);
    auto no=C::propose(4,3,{.9,.5,.1},cost);
    assert(yes.primary==1 && yes.paid==3 && no.primary==1 && no.paid==1);
    cost.c[2]=15;
    assert(C::select({.5},{},1,2,1,cost).rows()==1); // strict tie
    cost.c.fill(1);
    auto tree=C::select({.6,.05},{.4,.2},2,3,2,cost);
    assert(tree.primary==1 && tree.siblings==1);
    assert(C::select({0,1},{0,.9},2,4,2,cost).rows()==1);
    // With seven expensive and eight cheaper, eight must still be seen.
    cost.c[7]=100;
    C::Rates full{};
    full.fill(1);
    assert(C::select(full,{},7,8,7,cost).rows()==8);
}

void properties() {
    std::mt19937 rng(42);
    for (unsigned i=0;i<10000;++i) {
        auto cost=Cost::native(rng()%140000);
        const unsigned cap=1+rng()%8;
        C::Rates top{},other{};
        double path=1;
        for (unsigned j=0;j+1<cap;++j) {
            double p=(rng()%1001)*.001;
            other[j]=path*std::min(p,1-p);
            top[j]=path*=p;
        }
        auto a=C::select(top,other,cap-1,cap,cap-1,cost);
        auto b=C::select(top,other,cap-1,cap,cap-1,cost);
        assert(a.primary==b.primary && a.siblings==b.siblings && a.expected==b.expected);
        assert(a.rows()<=cap && !(a.siblings>>(1+a.primary)));
        // A sibling at j shares the prefix of length j. All top ancestors exist.
        for (unsigned j=0;j<cap;++j)
            if (a.siblings&(1u<<j)) assert(a.primary>=j && other[j]>0);
        unsigned last=0;
        C model;
        for (unsigned step=0;step<=16;++step) {
            C::Rates confidence;
            confidence.fill(double(step)/16);
            auto choice=model.verify(std::span(confidence).first(cap-1),cap,cost);
            assert(choice.rows()>=last && choice.rows()<=cap);
            last=choice.rows();
        }
    }
}

void adapter() {
    unsetenv("HY4_ROW_CHOOSER");
    Budget gate;
    assert(!gate.beginNative(0,6,6) && !gate.allow());
    setenv("HY4_ROW_CHOOSER","0",1);
    assert(!gate.beginNative(0,6,6));
    setenv("HY4_ROW_CHOOSER","1",1);
    C reference;
    std::mt19937 rng(27);
    unsigned neural=0;
    for (unsigned i=0;i<1024;++i) {
        unsigned h=rng()%140000, cap=1+rng()%6;
        auto *cycle=gate.beginNative(h,cap,6);
        assert(cycle && gate.pendingNative()==cycle);
        auto cost=Cost::native(h);
        auto x=reference.launch(cap,5,cost);
        if (cap>1) {
            ++neural;
            assert(cycle->launchRows()==x.paid+1 && x.paid);
            std::array<uint32_t,10> pairs{};
            C::Rates q{};
            for (unsigned j=0;j<x.paid;++j) {
                float z=float(int(rng()%15)-7);
                pairs[2*j+1]=std::bit_cast<uint32_t>(z);
                q[j]=1/(1+std::exp(-double(z)));
            }
            x=reference.verify(std::span(q).first(x.paid),cap,cost);
            assert(cycle->verifyRows(pairs.data())==x.rows());
        }
        unsigned matched=rng()%(1+x.primary);
        cycle->finish(x.rows(),matched);
        reference.observe(x,matched);
        assert(!gate.pendingNative());
    }
    assert(neural);
    std::cout<<"MEASURED adapter 1024 rounds, "<<neural<<" launches\n";
}

void learnedPrices() {
    using Prices=Cost::Online;
    auto eq=[](double x,double y){assert(std::abs(x-y)<1.e-10);};
    Prices live(2);
    assert(Prices::bucket(0)==0 && Prices::bucket(2047)==0);
    for (unsigned i=11;i<24;++i) {
        unsigned h=1u<<i;
        assert(Prices::bucket(h)==h && Prices::bucket(2*h-1)==h);
    }
    unsigned h=32768;
    auto before=live.prices(h);
    unsigned w=Prices::slot(512);
    auto first=before[w];
    double c=2*first.c[4],d=.7*first.d[3];
    live.observe(h,4,512,3,c,d,c+d+5);
    const auto &a=live.prices(h+4000);
    for (unsigned i=1;i<=8;++i) eq(a[0].c[i],2*first.c[i]);
    for (unsigned k=1;k<=5;++k) {
        eq(a[w].d[k],.7*first.d[k]);
        eq(a[0].d[k],before[0].d[k]);
    }
    eq(a[w].d[0],0);
    eq(a[w].h,5);
    // Serial costs have no proposal sample. Neither ages
    // the previous observation of row four or the selected draft slot.
    for (unsigned i=0;i<100;++i) live.observe(h,1,0,0,30,0,35);
    eq(a[w].c[4],c);
    eq(a[w].d[3],d);
    live.observe(h,4,512,3,c+2,d+2,c+d+9);
    live.observe(h,4,512,3,c+4,d+4,c+d+13);
    double decay=std::sqrt(.5), delta=(2*decay+4)/(.5+decay+1);
    eq(a[w].c[4],c+delta);
    eq(a[w].d[3],d+delta);
    eq(a[0].h,5);
    eq(live.prices(h*2)[w].c[4],Cost::windowed(h*2,512).c[4]);
    live.observe(h,4,512,3,100,10,1);
    eq(a[0].c[4],c+delta);
    std::cout<<"MEASURED history buckets, per-entry forgetting and family scaling passed\n";
}

void priceReplay() {
    using V=splash::hy4::RowChooserV2;
    using Online=Cost::Online;
    setenv("HY4_ROW_CHOOSER","3",1);
    std::unique_ptr<Online> engine;
    Online reference;
    std::mt19937 rng(95);
    for (unsigned request=0;request<16;++request) {
        Budget gate;
        V direct;
        unsigned h=std::array{0u,4096u,32768u,131072u}[request%4];
        for (unsigned pass=0;pass<128;++pass) {
            auto *c=gate.beginNative(h,6,6,&engine);
            assert(c && c->prices==engine.get() && engine);
            auto *prices=&reference.prices(h);
            auto x=direct.decide(h,6,5,V::allWindows,V::Launch::Adaptive,prices);
            assert(c->launchRows()==1+x.plan.paid && c->window==x.window);
            if (x.plan.paid) {
                std::array<uint32_t,10> pairs{};
                C::Rates q{};
                for (unsigned j=0;j<x.plan.paid;++j) {
                    float value=float(int(rng()%9)-3);
                    pairs[2*j+1]=std::bit_cast<uint32_t>(value);
                    q[j]=1/(1+std::exp(-double(value)));
                }
                direct.trim(x,h,std::span(q).first(x.plan.paid),prices);
                assert(c->verifyRows(pairs.data())==x.plan.rows());
            }
            unsigned accepted=rng()%(x.plan.primary+1);
            direct.observe(x,accepted);
            c->finish(x.plan.rows(),accepted);
            auto price=Cost::windowed(h,x.window);
            double t=price.c[x.plan.rows()]*(.8+.01*(rng()%50));
            double d=price.d[x.plan.paid]*(1+.01*(rng()%25));
            c->observeCost(t,d,t+d+4);
            reference.observe(h,x.plan.rows(),x.window,x.plan.paid,t,d,t+d+4);
            assert(engine->prices(h)[0].c==reference.prices(h)[0].c);
            for (unsigned j=0;j<6;++j) assert(engine->prices(h)[j].d==reference.prices(h)[j].d);
        }
    }
    unsetenv("HY4_ROW_CHOOSER");
    std::cout<<"MEASURED v3 adapter shared prices across 16 requests and 2048 passes\n";
}

void adaptiveAdapter() {
    using V=splash::hy4::RowChooserV2;
    setenv("HY4_ROW_CHOOSER","2",1);
    setenv("HY4_DRAFT_WINDOW","8192",1);
    Budget gate;
    V direct;
    std::mt19937 rng(127);
    unsigned plain=0, launches=0;
    for (unsigned i=0;i<1024;++i) {
        unsigned history=std::array{0u,4096u,32768u,131072u}[i%4];
        unsigned cap=2+rng()%5;
        auto *cycle=gate.beginNative(history,cap,6);
        assert(cycle && cycle->adaptive && gate.pendingNative()==cycle);
        auto expected=direct.decide(history,cap,5);
        {
            assert(cycle->launchRows()==1+expected.plan.paid);
            if (!expected.plan.paid) ++plain;
            else {
                ++launches;
                assert(cycle->selectedWindow()==expected.window);
                {
                    Cost::DraftScope current(cycle->selectedWindow());
                    assert(Cost::draftWindow()==expected.window);
                    try {
                        Cost::DraftScope nested(0);
                        assert(Cost::draftWindow()==0);
                        throw 1;
                    } catch (int) {}
                    assert(Cost::draftWindow()==expected.window);
                }
                assert(Cost::draftWindow()==8192);
                std::array<uint32_t,10> pairs{};
                C::Rates q{};
                for (unsigned j=0;j<expected.plan.paid;++j) {
                    float z=float(1+rng()%5);
                    pairs[2*j+1]=std::bit_cast<uint32_t>(z);
                    q[j]=1/(1+std::exp(-double(z)));
                }
                direct.trim(expected,history,std::span(q).first(expected.plan.paid));
                assert(cycle->verifyRows(pairs.data())==expected.plan.rows());
            }
        }
        unsigned matched=i<128 ? rng()%(1+expected.plan.primary) : 0;
        std::optional<bool> boundary;
        if (matched==expected.plan.primary && matched<expected.plan.paid) boundary=i%2!=0;
        direct.observe(expected,matched,boundary);
        cycle->finish(expected.plan.rows(),matched,boundary);
        assert(!gate.pendingNative());
        for (auto w:V::windows) for (unsigned j=0;j<5;++j)
            assert(cycle->adaptive->mean(w,j)==direct.mean(w,j));
    }
    assert(plain && launches);
    unsetenv("HY4_DRAFT_WINDOW");
    unsetenv("HY4_ROW_CHOOSER");
    std::cout<<"MEASURED v2 adapter 1024 rounds, "<<launches
             <<" launches, "<<plain<<" plain, window restoration passed\n";
}

// R12: a priced-out lane's estimate returns to the prior; a plain step
// resets the single request's recent-success bin.
void releases() {
    splash::hy4::LaneAcceptance lane;
    for (unsigned i=0;i<20;++i) lane.observe(5,0);
    const double low=lane.chance(1);
    assert(low<0.2);
    for (unsigned i=0;i<splash::hy4::LaneAcceptance::kRelease;++i) lane.observe(0,0);
    assert(lane.chance(1)==low);
    for (unsigned i=0;i<200;++i) lane.observe(0,0);
    assert(std::abs(lane.chance(1)-0.6)<1e-3);
    lane.observe(4,4);
    assert(lane.undrafted==0 && lane.chance(1)>0.6);
    // Calibration: conditional rates 0.8, 0.6, 0.4 for depths 0-2 of three
    // chosen rows; the mean predicted committed drafts per pass tracks the
    // simulated mean.
    {
        splash::hy4::LaneAcceptance cal;
        std::mt19937 rng(7);
        const double truth[]={0.8,0.6,0.4};
        double predicted=0,actual=0;
        for (unsigned i=0;i<4000;++i) {
            const double e=cal.chance(1)+cal.chance(2)+cal.chance(3);
            unsigned taken=0;
            while (taken<3 && std::uniform_real_distribution<>(0,1)(rng)<truth[taken]) ++taken;
            if (i>=200) {predicted+=e;actual+=taken;}
            cal.observe(3,taken);
        }
        assert(std::abs(predicted-actual)/actual<0.05);
    }
    using V=splash::hy4::RowChooserV2;
    V x;
    x.observe({{5,5},0},0);
    assert(x.recentSuccess()==0);
    x.observe({},0);
    assert(x.recentSuccess()==2);
    std::cout<<"MEASURED lane release after "<<splash::hy4::LaneAcceptance::kRelease
             <<" undrafted passes and plain-step reset passed\n";
}

void posterior() {
    using V=splash::hy4::RowChooserV2;
    V x;
    // Two matches, the third rejection, then two censored positions.
    x.observe({{5,5},512},2);
    for (unsigned j=0;j<5;++j) {
        double expected=j<3 ? (V::priorTrials*V::prior[j]+(j<2))/(V::priorTrials+1.) : V::prior[j];
        assert(std::abs(x.mean(512,j)-expected)<1.e-12);
        assert(x.mean(0,j)==V::prior[j]);
    }
    const double p=x.mean(512,0);
    for (unsigned i=0;i<V::halfLife;++i) x.observe({},0);
    assert(std::abs(x.mean(512,0)-(p+V::prior[0])/2)<1.e-12);
    assert(x.decide(512,6,5).window==0);
    assert(x.decide(32768,6,5).window==512);
    assert(!x.decide(32768,1,5).plan.paid);

    V y;
    auto next=[&]{ return y.decide(0,2,1); };
    unsigned misses=0;
    while (next().plan.paid) {
        y.observe(next(),0);
        ++misses;
        assert(misses<100);
    }
    for (unsigned expected:{256u,512u,512u,128u}) {
        unsigned idle=0;
        while (!next().plan.paid) {
            y.observe(next(),0);
            ++idle;
            assert(idle<1000);
        }
        assert(idle);
        y.observe(next(),expected==128);
        assert(y.retryHalfLife()==expected);
    }
    // Low confidence can trim to just the anchor. Its target score
    // still compares the first proposal, so repeated misses teach plain.
    V cold;
    unsigned plain=0;
    std::array<double,5> low{};
    low.fill(.03);
    for (unsigned i=0;i<255;++i) {
        auto d=cold.decide(0,std::min(6u,255-i),5);
        if (d.plan.paid) {
            cold.trim(d,0,std::span(low).first(d.plan.paid));
            assert(d.plan.rows()==1);
            cold.observe(d,0,false);
        } else {
            ++plain;
            cold.observe(d,0);
        }
    }
    assert(plain>200 && cold.mean(0,1)==V::prior[1]);
    std::cout<<"MEASURED trimmed first misses, "<<plain<<" plain of 255 cycles\n";
    // Independently enumerate every (window, launched, verified) tuple
    // and the one-token serial action on a changing posterior.
    V z;
    for (unsigned i=0;i<512;++i) {
        unsigned history=std::array{0u,4096u,32768u,131072u}[i%4];
        unsigned cap=2+i%5;
        auto best=z.decide(history,cap,5,V::allWindows,V::Launch::Posterior);
        auto plan=best.plan;
        auto price=Cost::windowed(history,best.window);
        double rate=plan.expected/price.cycle(plan.rows(),plan.paid);
        assert(rate>=1/price.cycle(1,0));
        for (unsigned window:V::windows) if (!window || window<history) {
            auto w=Cost::windowed(history,window);
            for (unsigned k=1;k<cap;++k) {
                double path=1,e=1;
                for (unsigned j=0;j<k;++j) {
                    path*=z.mean(window,j);
                    e+=path;
                    assert(rate+1.e-12>=e/w.cycle(j+2,k));
                }
            }
        }
        z.observe(best,i%(plan.primary+1));
    }
    std::cout<<"MEASURED v2 posterior, retry and 512 price comparisons passed\n";
}
} // namespace
int main() {
    releases();
    fit();
    widths();
    properties();
    adapter();
    posterior();
    adaptiveAdapter();
    learnedPrices();
    priceReplay();
    std::cout<<"MEASURED row chooser tests passed, 10000 randomized cases\n";
}
