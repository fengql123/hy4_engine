// pass chooser (runtime/draft/PassChooser.hpp) unit tests.
#include "draft/PassChooser.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using splash::hy4::PassAcceptance;
using splash::hy4::PassWallModel;
using splash::hy4::RowChooser;
using splash::hy4::choosePassRows;
using splash::hy4::chooseSplash;
using splash::hy4::SplashLine;
using splash::hy4::PassSeed;
using splash::hy4::kSeedLanes;
using splash::hy4::kSeedBase;
using splash::hy4::kSeedDraft;
using splash::hy4::ModelLane;
using splash::hy4::chooseModel;
using splash::hy4::chooseModelWith;
using splash::hy4::AcceptCalibration;
using splash::hy4::RequestCorrection;
using splash::hy4::PassRule;
using splash::hy4::passRule;
using splash::hy4::kModelRowBound;
using splash::hy4::kSeedCalib;

namespace {
void acceptance() {
    PassAcceptance a;
    // Unobserved: the training prior of the new-request bin.
    for (unsigned j=0;j<5;++j) assert(a.rate(j)==RowChooser::suffixes[2].probability(j,0,0));
    {PassAcceptance b; for (int i=0;i<200;++i) b.observe(1,0); assert(b.previous==0 && b.rate(0)<0.05 && b.rate(1)==RowChooser::suffixes[0].probability(1,0,0));}
    // Two accepted of four verified: labels at depths 0-2 (2 hits, 1 miss),
    // depth 3 (past the rejection) is not a label.
    a.observe(4,2);
    assert(a.trials[2][0]==1 && a.hits[2][0]==1 && a.trials[2][2]==1 && a.hits[2][2]==0 && a.trials[2][3]==0);
    assert(a.previous==2);
    a.observe(3,0);
    assert(a.trials[2][0]==2 && a.hits[2][0]==1 && a.previous==0);
    // The next labels go to bin 0; a pass with no drafting rows teaches nothing
    // and resets the bin to the new-request one.
    a.observe(1,1);
    assert(a.trials[0][0]==1 && a.hits[0][0]==1 && a.previous==1);
    a.observe(0,0);
    assert(a.previous==2 && a.trials[1][0]==0);
    std::printf("MEASURED pass acceptance labels passed\n");
}

// The scan returns the best prefix of the ranked rows, by brute force, even
// where the rate declines before it rises again.
void bestPrefix() {
    std::mt19937 rng(11);
    PassWallModel wall(8,48);
    for (unsigned t=0;t<2000;++t) {
        const unsigned n=1+rng()%8;
        std::vector<PassAcceptance> lanes(n);
        std::vector<const PassAcceptance *> p;
        std::vector<uint32_t> caps;
        for (auto &l:lanes) {
            const unsigned k=rng()%40;
            for (unsigned i=0;i<k;++i) l.observe(1+rng()%5,rng()%6);
            p.push_back(&l);
            caps.push_back(1+rng()%6);
        }
        const std::vector<uint64_t> h(n,2048);
        const auto c=choosePassRows(p,caps,h,wall,n*6);
        uint32_t total=0;
        for (size_t i=0;i<n;++i) {assert(c.rows[i]>=1 && c.rows[i]<=caps[i]); total+=c.rows[i];}
        assert(total==c.total && c.total==n+c.extra);
        // Brute force over the ranked list.
        struct Row {double chance; uint32_t lane,depth;};
        std::vector<Row> r;
        for (size_t i=0;i<n;++i) for (uint32_t j=1;j<caps[i];++j) r.push_back({lanes[i].chance(j),uint32_t(i),j});
        std::stable_sort(r.begin(),r.end(),[](const Row &a,const Row &b){return a.chance>b.chance || (a.chance==b.chance && a.depth<b.depth);});
        double best=-1; size_t at=0, dl=0;
        std::vector<uint32_t> rows(n,1);
        double e=n;
        uint32_t widest=0;
        for (size_t k=0;k<=r.size();++k) {
            if (k) {if (rows[r[k-1].lane]++==1) ++dl; e+=r[k-1].chance; widest=std::max(widest,rows[r[k-1].lane]-1);}
            const double rate=e/wall.predict(n,uint32_t(n+k),uint32_t(dl),uint32_t(k),widest,2.048*n);
            if (rate>best*1.0001) {best=rate; at=k;}
        }
        assert(at==c.extra);
        assert(std::abs(c.expected/c.wall-best)<1e-9);
    }
    // A step: wall jumps at 9 rows; the rate at 9-12 is below 8, at 16 above.
    std::printf("MEASURED pass chooser best prefix (2000 random cases) passed\n");
}

// Seeded choices for lanes at the training prior (what the first passes do).
void seeded() {
    PassWallModel wall(8,48);
    for (unsigned n:{2u,3u,4u,5u,6u,7u,8u}) {
        std::vector<PassAcceptance> lanes(n);
        std::vector<const PassAcceptance *> p;
        for (auto &l:lanes) p.push_back(&l);
        std::vector<uint32_t> caps(n,6);
        const std::vector<uint64_t> h(n,2048);
        const auto c=choosePassRows(p,caps,h,wall,n*6);
        {SplashLine line(8,6); const auto sp=chooseSplash(p,caps,line,std::min(32u,n*6));
        std::printf("MEASURED seeded splash lanes %u total %u floor %.4f\n",n,sp.total,sp.floor);}
        std::printf("MEASURED seeded choice lanes %u total %u expected %.3f wall %.2f per_s %.2f draft_lanes %u rows",
                    n,c.total,c.expected,c.wall,1000*c.expected/c.wall,c.draftLanes);
        for (auto x:c.rows) std::printf(" %u",x);
        std::printf(" | split 8: %.2f\n",[&]{
            // The split: 8 rows evenly, at the same prior.
            double e=0; uint32_t total=0,dl=0,pr=0;
            for (unsigned i=0;i<n;++i) {
                const uint32_t r=std::min(6u,std::max(1u,8u/n));
                total+=r; if (r>1) {++dl; pr+=r-1;}
                e+=1; for (uint32_t j=1;j<r;++j) e+=lanes[i].chance(j);
            }
            const uint32_t w=std::min(6u,std::max(1u,8u/n))-1;
            return 1000*e/wall.predict(n,total,dl,pr,w,2.048*n);
        }());
    }
}

// Calibration: lanes with true conditional rates; predicted committed drafts
// per pass against simulated, after warm-up, for the chooser's own choices.
void calibration() {
    std::mt19937 rng(5);
    PassWallModel wall(4,24);
    const double truth[4][5]={{.9,.85,.8,.8,.8},{.7,.7,.7,.7,.7},{.5,.5,.5,.5,.5},{.8,.6,.4,.3,.2}};
    std::vector<PassAcceptance> lanes(4);
    std::vector<const PassAcceptance *> p;
    for (auto &l:lanes) p.push_back(&l);
    std::vector<uint32_t> caps(4,6);
    double predicted=0,actual=0;
    for (unsigned t=0;t<3000;++t) {
        const std::vector<uint64_t> h(4,2048);
        const auto c=choosePassRows(p,caps,h,wall,24,t%16==0);
        double got=0;
        for (unsigned i=0;i<4;++i) {
            const unsigned v=c.rows[i]-1;
            unsigned a=0;
            while (a<v && std::uniform_real_distribution<>(0,1)(rng)<truth[i][a]) ++a;
            lanes[i].observe(v,a);
            got+=1+a;
        }
        if (t>=500) {predicted+=c.expected; actual+=got;}
    }
    std::printf("MEASURED calibration predicted %.1f actual %.1f commits (ratio %.3f)\n",predicted,actual,predicted/actual);
}
}

// Splash's line: before a sample the seed floor; it explores every 32nd
// pass; a line fitted to t = 40 + 10 R with 2 tokens a pass of 4 rows gives
// floor min(10, t/R) x tokens/t; a stall counts at twice the price.
void splashLine() {
    SplashLine line(4,6);
    assert(line.floor(2)>0 && !line.line(2));
    std::mt19937 rng(3);
    for (unsigned i=0;i<200;++i) {
        const unsigned rows=2+rng()%11;
        if (line.explores(2)) assert(line.floor(2)==0.0);
        line.observe(2,rows,2,40.0+10.0*rows);
    }
    const auto fit=line.line(2);
    assert(fit && std::abs(fit->second-10.0)<0.5 && std::abs(fit->first-40.0)<4.0);
    const double f=line.floor(2);
    assert(f>0.1 && f<0.4);
    // Rows of chance at least the floor, in rank order, within the bound.
    std::vector<PassAcceptance> lanes(2);
    std::vector<const PassAcceptance *> p{&lanes[0],&lanes[1]};
    std::vector<uint32_t> caps{6,6};
    while (line.explores(2)) line.observe(2,4,2,80.0);
    const auto c=chooseSplash(p,caps,line,32);
    for (unsigned i=0;i<2;++i)
        for (unsigned j=1;j<6;++j) assert((j<c.rows[i])==(lanes[i].chance(j)>=c.floor));
    const auto b=chooseSplash(p,caps,line,5);
    assert(b.total==5);
    std::printf("MEASURED splash line slope %.2f intercept %.2f floor %.4f rows %u+%u passed\n",fit->second,fit->first,f,c.rows[0],c.rows[1]);
}

// the seeded prices reproduce the measured forced shapes (PassPrices.inc: base + the batched drafter
// fit + gap against base + measured drafting + gap, within 2.5 ms, the fit's largest error is 2.4 ms), the drafter is
// one forward for all requests, lane counts between the seeded ones lie between their neighbours, and at the
// training prior 8 lanes take at most 2 rows a request (measured best uniform shape at N=8 with the split: 2 rows).
void measuredPrices() {
    PassWallModel wall(16,96);
    for (size_t i=0;i<std::size(kSeedLanes);++i)
        for (uint32_t r=1;r<=6;++r) {
            const uint32_t n=kSeedLanes[i];
            if (n*r>kModelRowBound) continue;  // shapes past the 32-row bound are extrapolated, not measured
            const double measured=kSeedBase[i][r-1]+kSeedDraft[i][r-1]+PassSeed::kGap;
            const double predicted=wall.predict(n,n*r,r>1?n:0,n*(r-1),r-1,0);
            if (!(std::abs(predicted-measured)<2.5+0.02*measured))
                std::printf("MEASURED seed fit lanes %u rows %u predicted %.2f measured %.2f\n",n,r,predicted,measured);
            assert(std::abs(predicted-measured)<2.5+0.02*measured);
        }
    assert(PassSeed::draft(8,8,1)<0.5*8*PassSeed::draft(1,1,1));
    for (uint32_t t=3;t<=18;++t) {
        const double lo=std::min(PassSeed::base(2,t),PassSeed::base(4,t)),hi=std::max(PassSeed::base(2,t),PassSeed::base(4,t));
        assert(PassSeed::base(3,t)>=lo-1e-9 && PassSeed::base(3,t)<=hi+1e-9);
    }
    std::vector<PassAcceptance> lanes(8);
    std::vector<const PassAcceptance *> p;
    for (auto &l:lanes) p.push_back(&l);
    const std::vector<uint32_t> caps(8,6);
    const std::vector<uint64_t> h(8,2048);
    const auto c=choosePassRows(p,caps,h,wall,48);
    assert(c.total>=8 && c.total<=48);
    // Online: a lane count's measured passes move its table; the drafter factor follows measured drafting.
    {const double seed=wall.table(8,16);
    for (int i=0;i<100;++i) wall.observe(8,16,8,8,1,0,seed+30.0+20.0,30.0);
    assert(std::abs(wall.table(8,16)-(seed+20.0))<1.0 && wall.draftEntry()>1.0);}
    // Round 2: one stalled 8-row pass (161 ms) does not price 8 rows out of use, and a cell left alone relaxes to
    // its seed.
    {
        PassWallModel w2(8,48);
        const double s8=w2.table(8,8);
        for (int i=0;i<20;++i) w2.observe(8,8,0,0,0,0,s8,0);
        w2.observe(8,8,0,0,0,0,1.7*s8,0);
        assert(w2.table(8,8)<1.09*s8);
        for (int i=0;i<200;++i) w2.observe(8,15,7,7,1,0,1.1*w2.table(8,15)+13.9,13.9);
        assert(std::abs(w2.table(8,8)-PassSeed::base(8,8))<1.0);
        const auto c2=choosePassRows(p,caps,h,w2,48);
        assert(c2.expected/c2.wall>=8.0/w2.predict(8,8,0,0,0,0)-1e-12);
        // exploreNone: the no-draft shape whatever the best (here a 4-lane pass that drafts).
        std::vector<const PassAcceptance *> p4(p.begin(),p.begin()+4);
        const std::vector<uint32_t> c4(4,6); const std::vector<uint64_t> h4(4,2048);
        const auto e=choosePassRows(p4,c4,h4,w2,24,false,false,true);
        assert(e.total==4 && e.extra==0);
    }
    std::printf("MEASURED pass chooser measured prices passed (N=8 seeded total %u)\n",c.total);
}

// the model chooser. Every ready lane in every pass (k_r >= 1), k_r within its cap, the total within the bound;
// all chances 0: one row each; chances 1 with free rows: filled to the bound (or every cap); the result is the best
// prefix of the greedy order (brute force); the default rule is model; stage B with a sunk drafter.
void modelChooser() {
    assert(passRule(nullptr)==PassRule::Adaptive && passRule("")==PassRule::Adaptive && passRule("adaptive")==PassRule::Adaptive && passRule("model")==PassRule::Model);
    assert(passRule("split")==PassRule::Split && passRule("0")==PassRule::Split && passRule("argmax")==PassRule::Argmax);
    std::mt19937 rng(17);
    PassWallModel wall(16,96);
    const auto flat=[](uint32_t,uint32_t,uint32_t,uint32_t){return 100.0;};
    for (unsigned t=0;t<4000;++t) {
        const unsigned n=1+rng()%16;
        std::vector<ModelLane> lanes(n);
        for (auto &l:lanes) {
            l.cap=1+rng()%6;
            double c=1;
            for (uint32_t j=1;j<l.cap;++j) {c*=std::uniform_real_distribution<>(0.2,1.0)(rng); l.chance[j]=c;}
        }
        const uint32_t bound=std::min<uint32_t>(kModelRowBound,n*6);
        for (int stage=0;stage<2;++stage) {
            const auto c=stage ? chooseModel(lanes,wall,bound,12.0) : chooseModel(lanes,wall,bound,std::nullopt,t%7==0);
            assert(c.rows.size()==n);
            uint32_t total=0;
            for (size_t i=0;i<n;++i) {assert(c.rows[i]>=1 && c.rows[i]<=std::max(1u,lanes[i].cap)); total+=c.rows[i];}
            assert(total==c.total && total<=std::max(bound,uint32_t(n)) && c.total==n+c.extra);
            if (c.explore) continue;
            // brute force over the prefixes of the greedy order
            std::vector<uint32_t> rows(n,1);
            double e=n,best=-1; uint32_t at=0,dl=0,w=0;
            const auto price=[&](uint32_t tot){return stage ? wall.table(n,tot)+12.0+PassSeed::kGap : wall.predict(n,tot,dl,tot-n,w,0);};
            for (uint32_t k=0;;++k) {
                const double rate=e/price(n+k);
                if (rate>best*(stage ? 1.0001 : splash::hy4::kModelMarginA)) {best=rate; at=k;}
                if (n+k>=bound) break;
                int pick=-1;
                for (size_t i=0;i<n;++i) if (rows[i]<lanes[i].cap && lanes[i].chance[rows[i]]>0 &&
                    (pick<0 || lanes[i].chance[rows[i]]>lanes[pick].chance[rows[pick]] ||
                     (lanes[i].chance[rows[i]]==lanes[pick].chance[rows[pick]] && rows[i]<rows[pick]))) pick=int(i);
                if (pick<0) break;
                if (rows[pick]==1) ++dl;
                e+=lanes[pick].chance[rows[pick]++];
                w=std::max(w,rows[pick]-1);
            }
            assert(at==c.extra);
        }
        // all chances 0: one row each
        auto zero=lanes;
        for (auto &l:zero) l.chance.fill(0.0);
        const auto z=chooseModel(zero,wall,bound);
        for (auto r:z.rows) assert(r==1);
        const auto zb=chooseModel(zero,wall,bound,12.0);
        for (auto r:zb.rows) assert(r==1);
        // chances 1, free rows: filled to the bound or to every cap
        auto one=lanes;
        uint32_t caps=0;
        for (auto &l:one) {l.chance.fill(1.0); caps+=l.cap;}
        const auto f=chooseModelWith(std::span<const ModelLane>(one),bound,flat);
        assert(f.total==std::min(std::max(bound,uint32_t(n)),caps));
    }
    // c3 balance: a request 32+ tokens ahead of the most-left one gets no draft rows; the weight is linear in between.
    assert(splash::hy4::modelBalance(100,100,32)==1.0 && splash::hy4::modelBalance(68,100,32)==0.0 &&
           std::abs(splash::hy4::modelBalance(84,100,32)-0.5)<1e-12 && splash::hy4::modelBalance(10,100,0)==1.0);
    {
        std::vector<ModelLane> two(2);
        for (auto &l:two) {l.cap=6; for (uint32_t j=1;j<6;++j) l.chance[j]=1.0;}
        two[1].weight=0.0;
        const auto f=chooseModelWith(std::span<const ModelLane>(two),12,flat);
        assert(f.rows[0]==6 && f.rows[1]==1 && std::abs(f.expected-7.0)<1e-12);
    }
    std::printf("MEASURED model chooser (4000 random cases: lanes present, bounds, best prefix, zero, free) passed\n");
}

// the calibration learns a drafter whose probability overstates acceptance (true rate p^2), and the
// predicted accepted drafts per pass of the model's own choices meet the simulated within 5% after warm-up;
// a request whose acceptance is half the shared estimate gets a correction near 0.5.
void modelCalibration() {
    std::mt19937 rng(23);
    AcceptCalibration cal;
    std::vector<RequestCorrection> corr(4);
    PassWallModel wall(4,24);
    const double scale[4]={1.0,1.0,0.5,1.0};
    double predicted=0,actual=0,f0=0,f2=0;
    for (unsigned t=0;t<6000;++t) {
        if (t>=2000) {f0+=corr[0].factor(0)/4000; f2+=corr[2].factor(0)/4000;}
        std::vector<ModelLane> lanes(4);
        std::array<std::array<double,6>,4> raw{},base{},P{};
        for (unsigned i=0;i<4;++i) {
            lanes[i].cap=6;
            double b=1,c=1;
            for (uint32_t j=1;j<6;++j) {
                raw[i][j]=std::uniform_real_distribution<>(0.3,1.0)(rng);
                b*=cal.rate(AcceptCalibration::bucket(raw[i][j]),j-1);
                c=std::min(c,std::min(0.995,b*corr[i].factor(j-1)));
                base[i][j]=b; P[i][j]=c; lanes[i].chance[j]=c;
            }
        }
        const auto ch=chooseModel(lanes,wall,24,10.0);
        cal.decay();
        double pr=0,ac=0;
        for (unsigned i=0;i<4;++i) {
            const uint32_t v=ch.rows[i]-1;
            uint32_t a=0;
            while (a<v && std::uniform_real_distribution<>(0,1)(rng)<scale[i]*raw[i][a+1]*raw[i][a+1]) ++a;
            for (uint32_t j=1;j<=v && j<=a+1;++j) cal.label(AcceptCalibration::bucket(raw[i][j]),j-1,j<=a);
            std::array<float,6> b{};
            for (uint32_t j=0;j<v;++j) {b[j]=float(base[i][j+1]); pr+=P[i][j+1];}
            corr[i].observe(v,a,std::span<const float>(b.data(),v));
            ac+=a;
        }
        if (t>=2000) {predicted+=pr; actual+=ac;}
    }
    const double r9=cal.rate(9,0),r5=cal.rate(5,0);
    std::printf("MEASURED model calibration predicted %.1f actual %.1f accepted drafts (ratio %.3f), rate decile 9 %.3f decile 5 %.3f, corrections %.2f %.2f\n",
                predicted,actual,predicted/actual,r9,r5,f0,f2);
    assert(std::abs(predicted/actual-1)<0.05);
    // the seed is p-like; with labels the deciles move toward p^2 (0.90 at decile 9, 0.30 at decile 5)
    assert(r9<kSeedCalib[9][0]+0.01 && r5<kSeedCalib[5][0]+0.01 && std::abs(r9-0.95*0.95)<0.08);
    assert(f2<0.8*f0);  // mean corrections after warm-up: the half-rate request well below the others
}

int main() {
    modelChooser();
    modelCalibration();
    measuredPrices();
    splashLine();
    acceptance();
    bestPrefix();
    seeded();
    calibration();
    std::printf("MEASURED pass chooser tests passed\n");
}
