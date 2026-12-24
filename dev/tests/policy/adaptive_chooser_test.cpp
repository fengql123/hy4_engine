// unit tests and replay simulator of the adaptive pass chooser (runtime/draft/AdaptiveChooser.hpp).
// A synthetic device (random coefficients of the three price terms, 0.3x-3x of the M4 Pro's measured values, plus
// effects the price function does not model: kernel-switch steps at 8 / 16 rows, a concave row cost, noise, stall
// outliers) and a synthetic acceptance process (per-request conditional rates that drift, streaks of rejections,
// token-level chances, a drafter confidence that is optimistic by a random bias). The chooser is compared with every
// fixed uniform shape (k rows each, all verified) on the same randomness (draws indexed by pass, request and depth).
// usage: adaptive_chooser_test [devices]   (default 24; prints one line per device and N, then the summary)
#include "draft/AdaptiveChooser.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ad=splash::hy4::adaptive;

namespace {
bool gTrace=false;
// ---- unit checks ------------------------------------------------------------------------------------------------
void units() {
    for (auto [h,b]:{std::pair{0u,0u},{2047u,0u},{2048u,2048u},{4095u,2048u},{4096u,4096u},{70000u,65536u}})
        assert(ad::contextBucket(h)==b);
    // A line is identified from varied rows and keeps its slope while the rows stop varying.
    ad::Fit<2> f;
    for (int i=0;i<200;++i) {const double r=1+i%6; f.observe({1,r},25+5.6*r);}
    assert(std::fabs(f.theta[0]-25)<0.05 && std::fabs(f.theta[1]-5.6)<0.02);
    for (int i=0;i<500;++i) f.observe({1,8},25+5.6*8+3);  // only R=8, 3 ms dearer
    assert(std::fabs(f.predict({1,8})-(25+5.6*8+3))<0.1);
    assert(std::fabs(f.theta[1]-5.6)<0.8);                // the slope is not driven to anything arbitrary
    // Price: a stall outlier is clamped.
    ad::Price p;
    for (int i=0;i<100;++i) p.observe(0,{4,uint32_t(i%9),i%9?4u:0u,uint32_t(i%9)},40+5*(4+i%9),3+0.5*(i%9),2+0.3*(i%9));
    const double before=p.predict(0,{4,4,4,4}).total();
    p.observe(0,{4,4,4,4},40+5*8,5,500);
    assert(p.predict(0,{4,4,4,4}).total()<before*1.05);
    // Acceptance: labels to the first miss; past it nothing.
    ad::Acceptance acc;
    ad::Rates r;
    const float conf[5]={0.9f,0.8f,0.7f,0.6f,0.5f};
    acc.label(r,5,4,2,conf);
    assert(r.trials[0]==1 && r.hits[0]==1 && r.trials[2]==1 && r.hits[2]==0 && r.trials[3]==0);
    acc.endPass();
    // All verified accepted, two not verified: their calibrated chance as labels at depths 3 and 4.
    ad::Rates s;
    acc.label(s,5,3,3,conf);
    assert(s.trials[3]==1.0 && s.hits[3]>0 && s.hits[3]<1 && s.trials[4]>0 && s.trials[4]<1);
    std::puts("adaptive units passed");
}

// ---- synthetic device --------------------------------------------------------------------------------------------
struct Device {
    double a=25.3,b=5.6,curve=0.1,step=3.4,own=0.3;  // model: a + b R (1 - curve R / 64) + step b (R>8) + step b (R>16)
                                                     // + own b N (Mac c0-f4: step ~19 ms at b ~5.6)
    double c0=2.62,c1=0.58,c2=0.91,cw=0.31;  // drafter: c0 + c1 D + c2 P + cw widest
    double w0=1.0,w1=0.6,w2=0.5,wd=3.0;      // GPU idle: w0 + w1 N + wd D + w2 V (Mac c0-f1: a step when drafting starts)
    double gap=0.3,noise=0.03,outlier=0.02;
};
struct Ms {double model,draft,wait,gap,wall;};
Ms passMs(const Device &d,uint64_t key,uint32_t n,const std::vector<uint32_t> &verified,
          const std::vector<uint32_t> &drafted) {
    std::mt19937_64 g(key*0x9E3779B97F4A7C15ull+12345);  // the same draws for every policy at this pass
    std::normal_distribution<double> z(0,1);
    std::uniform_real_distribution<double> u(0,1);
    uint32_t v=0,p=0,dr=0,widest=0;
    for (size_t i=0;i<verified.size();++i) {v+=verified[i]; p+=drafted[i]; dr+=drafted[i]>0; widest=std::max(widest,drafted[i]);}
    const double R=n+v;
    const auto jitter=[&]{return std::max(0.5,1+d.noise*z(g));};
    const double jm=jitter(),jd=jitter(),jw=jitter();
    const bool out=u(g)<d.outlier;
    Ms m{};
    m.model=(d.a+d.b*R*(1-d.curve*R/64)+d.step*d.b*((R>8)+(R>16)+(R>24))+d.own*d.b*n)*jm;
    m.draft=dr ? (d.c0+d.c1*dr+d.c2*p+d.cw*widest)*jd : 0.0;
    m.wait=(d.w0+d.w1*n+d.wd*dr+d.w2*v)*jw;
    if (out) m.wait+=2*(m.model+m.draft);
    m.gap=d.gap;
    m.wall=m.model+m.draft+m.wait;
    return m;
}
Device randomDevice(std::mt19937_64 &g) {
    std::uniform_real_distribution<double> lg(std::log(0.3),std::log(3.0)),u(0,1);
    const auto f=[&]{return std::exp(lg(g));};
    Device d;
    const double fm=f(),fd=f(),fw=f();
    d.a*=f(); d.b*=fm; d.curve=0.3*u(g); d.step=u(g);
    d.step*=4.0; d.own=u(g);
    d.c0*=fd; d.c1*=fd*std::sqrt(f()); d.c2*=fd*std::sqrt(f()); d.cw*=fd;
    d.w0*=fw; d.w1*=fw; d.w2=0.2*u(g)*d.b; d.wd*=fw*std::sqrt(f());  // w2: Mac causal ~1 ms a row at b ~6 (split vs adaptive cells)  // includes a slow SSD (w x 3) and draft rows that miss more
    d.gap*=f();
    if (std::getenv("ADT_LINEAR")) {d.step=0; d.curve=0; d.own=0;}
    return d;
}

// ---- synthetic acceptance (indexed by pass, request, depth: the same draws for every policy) ----------------------
struct Workload {
    uint32_t n=1,passes=3000;
    double base=0.75,decline=0.03,spread=0.1,drift=0.01,streak=0.01,bias=0.3,kappa=6;
    uint64_t seed=1;
    double forcedStreak=0;  // passes from 0 with every request's rates x 0.05 (a cold streak of rejections)
    uint32_t slow=0;        // passes from 0 on a disturbed machine: the GPU at half speed, every wait x 60
    // per pass and request: conditional rates by depth
    std::vector<std::vector<std::array<double,ad::kDepths>>> q;
    // per pass, request, depth: the token's true chance, its draw, the drafter's confidence
    std::vector<std::vector<std::array<double,ad::kDepths>>> pt,u,conf;
    void build() {
        std::mt19937_64 g(seed);
        std::normal_distribution<double> z(0,1);
        std::uniform_real_distribution<double> uu(0,1);
        std::vector<double> level(n),home(n),bad(n,0);
        for (uint32_t i=0;i<n;++i) home[i]=level[i]=std::clamp(base+spread*(2*uu(g)-1),0.05,0.98);
        q.assign(passes,std::vector<std::array<double,ad::kDepths>>(n));
        pt=u=conf=q;
        for (uint32_t t=0;t<passes;++t)
            for (uint32_t i=0;i<n;++i) {
                // drift: mean-reverting to the request's own level (100-pass reversion, stationary sd ~ 7 x drift)
                level[i]=std::clamp(level[i]+0.01*(home[i]-level[i])+drift*z(g),0.05,0.98);
                if (bad[i]>0) --bad[i];
                else if (uu(g)<streak) bad[i]=10+30*uu(g);
                const double f=(bad[i]>0 || t<forcedStreak) ? 0.05 : 1.0;
                for (unsigned d=0;d<ad::kDepths;++d) {
                    const double m=std::clamp((level[i]-decline*d)*f,0.01,0.99);
                    q[t][i][d]=m;
                    std::gamma_distribution<double> ga(m*kappa,1),gb((1-m)*kappa,1);
                    const double x=ga(g),y=gb(g),p=x/(x+y);
                    pt[t][i][d]=p;
                    u[t][i][d]=uu(g);
                    const double lp=std::log(std::max(p,1e-6)/std::max(1-p,1e-6));
                    conf[t][i][d]=1/(1+std::exp(-(lp+bias+0.5*z(g))));
                }
            }
    }
};

// Pass t of the workload on the device.
Ms passAt(const Device &d,const Workload &w,uint32_t t,const std::vector<uint32_t> &verified,const std::vector<uint32_t> &drafted) {
    Ms m=passMs(d,w.seed*100000+t,w.n,verified,drafted);
    if (t<w.slow) {
        m.model*=2; m.draft*=2; m.wait*=60;
        m.wall=m.model+m.draft+m.wait;
    }
    return m;
}

struct Result {double tokens=0,ms=0; std::vector<double> passTok,passMs; uint32_t longestIdle=0; uint64_t probes=0;
    uint64_t verified=0,accepted=0,drafted=0; double predErr=0; uint64_t predN=0; double expA=0,expB=0;};

// fixed: k rows each, all verified; k=0: the adaptive chooser.
Result run(const Device &dev,const Workload &w,uint32_t k,uint64_t seed) {
    std::mt19937_64 g(seed);
    ad::Chooser ch(!std::getenv("ADT_NOEXPLORE"));
    Result res;
    std::vector<ad::Ask> asks(w.n);
    for (uint32_t i=0;i<w.n;++i) asks[i]={i+1,6,2048};
    uint32_t idleRun=0;
    for (uint32_t t=0;t<w.passes;++t) {
        std::vector<uint32_t> drafted(w.n),verified(w.n),accepted(w.n);
        std::vector<std::vector<float>> confs(w.n);
        ad::Plan a;
        if (k) for (uint32_t i=0;i<w.n;++i) drafted[i]=std::min(k,6u)-1;
        else {
            a=ch.stageA(asks);
            for (uint32_t i=0;i<w.n;++i) drafted[i]=a.rows[i]-1;
        }
        for (uint32_t i=0;i<w.n;++i)
            for (uint32_t j=0;j<drafted[i];++j) confs[i].push_back(float(w.conf[t][i][j]));
        std::vector<std::span<const float>> cs(confs.begin(),confs.end());
        // The drafter runs: its time is part of the pass (measured below with the rest).
        if (k) verified=drafted;
        else {
            std::vector<uint32_t> none(w.n,0);
            Ms probe=passAt(dev,w,t,none,drafted);  // the drafter's wall as the engine measures it before stage B
            const auto b=ch.stageB(asks,a,drafted,cs,probe.draft);
            for (uint32_t i=0;i<w.n;++i) verified[i]=b.rows[i]-1;
            // passMs below draws a new drafter time; use this one for consistency
            Ms m=passAt(dev,w,t,verified,drafted);
            m.draft=probe.draft;
            m.wall=m.model+m.draft+m.wait;
            uint32_t commits=w.n;
            for (uint32_t i=0;i<w.n;++i) {
                uint32_t acc=0;
                while (acc<verified[i] && w.u[t][i][acc]<w.pt[t][i][acc]) ++acc;
                accepted[i]=acc;
                commits+=acc;
                res.verified+=verified[i]; res.accepted+=acc; res.drafted+=drafted[i];
            }
            res.expA+=a.expected-w.n; res.expB+=b.expected-w.n;
            if (ch.booted() && !a.bootstrap) {
                res.predErr+=std::fabs(b.price.total()-(m.wall+m.gap))/(m.wall+m.gap);
                ++res.predN;
            }
            if (gTrace && t<400) {
                uint32_t sa=0,sb=0; for (uint32_t i=0;i<w.n;++i) {sa+=a.rows[i]; sb+=b.rows[i];}
                std::printf("sumA %u sumB %u cal %.3f Eb %.2f Tb %.2f w %.2f %.2f %.2f ",sa,sb,drafted[0]?ch.acceptance().calibrated(confs[0][0],0):-1.0,b.expected,b.price.total(),
                    ch.price().waitFit().theta[0],ch.price().waitFit().theta[1],ch.price().waitFit().theta[2]);
                std::printf("t %u A %u B %u acc %u probe %d boot %d rateA %.4f rateB %.4f predB %.2f real %.2f q %.3f %.3f %.3f true %.3f %.3f %.3f conf %.3f per %u b %.3f c %.2f %.2f %.2f\n",t,a.rows[0],b.rows[0],accepted[0],
                    int(a.probe),int(a.bootstrap),a.rate,b.rate,b.price.total(),m.wall+m.gap,ch.requestRate(1,0),ch.requestRate(1,1),ch.requestRate(1,2),
                    w.q[t][0][0],w.q[t][0][1],w.q[t][0][2],drafted[0]?confs[0][0]:0.f,ch.period(),ch.price().modelFit({0,1}).theta[2],
                    ch.price().draftFit().theta[0],ch.price().draftFit().theta[1],ch.price().draftFit().theta[2]);
            }
            ch.observe(asks,a,drafted,verified,accepted,cs,m.wall,m.draft,m.wait,m.gap,true);
            res.tokens+=commits; res.ms+=m.wall+m.gap;
            res.passTok.push_back(commits); res.passMs.push_back(m.wall+m.gap);
            uint32_t d=0;
            for (auto x:drafted) d+=x;
            idleRun=d ? 0 : idleRun+1;
            res.longestIdle=std::max(res.longestIdle,t>200 ? idleRun : 0u);
            continue;
        }
        const Ms m=passAt(dev,w,t,verified,drafted);
        uint32_t commits=w.n;
        for (uint32_t i=0;i<w.n;++i) {
            uint32_t acc=0;
            while (acc<verified[i] && w.u[t][i][acc]<w.pt[t][i][acc]) ++acc;
            commits+=acc;
            res.verified+=verified[i]; res.accepted+=acc; res.drafted+=drafted[i];
        }
        res.tokens+=commits; res.ms+=m.wall+m.gap;
        res.passTok.push_back(commits); res.passMs.push_back(m.wall+m.gap);
    }
    res.probes=ch.probes();
    return res;
}
double windowRate(const Result &r,size_t from,size_t to) {
    double t=0,m=0;
    for (size_t i=from;i<to && i<r.passTok.size();++i) {t+=r.passTok[i]; m+=r.passMs[i];}
    return m>0 ? t/m : 0;
}

struct Case {double ratio; uint32_t cold; uint32_t bestK; uint32_t idle; double err; double probeShare;};
Case evaluate(const Device &dev,Workload w,uint64_t seed,bool print,const char *label) {
    w.build();
    const uint32_t widest=std::min(6u,std::max(1u,ad::kRowBound/w.n));
    std::vector<Result> fixed;
    for (uint32_t k=1;k<=widest;++k) fixed.push_back(run(dev,w,k,seed+k));
    const Result adapt=run(dev,w,0,seed);
    const size_t from=w.passes/6;  // steady state: after the first sixth
    uint32_t bestK=1;
    double best=0;
    for (uint32_t k=1;k<=widest;++k) {
        const double r=windowRate(fixed[k-1],from,w.passes);
        if (r>best) {best=r; bestK=k;}
    }
    const double mine=windowRate(adapt,from,w.passes);
    if (std::getenv("ADT_SUMS") && print) {
        const auto &bf=fixed[bestK-1];
        double ta=0,ma=0,tf=0,mf=0; uint32_t big=0;
        for (size_t i=from;i<w.passes;++i) {ta+=adapt.passTok[i]; ma+=adapt.passMs[i]; tf+=bf.passTok[i]; mf+=bf.passMs[i]; big+=adapt.passTok[i]>w.n;}
        std::printf("SUMS adapt tok %.0f ms %.0f fixed tok %.0f ms %.0f drafting passes %u\n",ta,ma,tf,mf,big);
    }
    // Cold start: the first pass p whose next two 32-pass windows are both within 5% of the best fixed shape there.
    // Counted from the end of a disturbed start.
    uint32_t cold=w.passes;
    for (uint32_t p=w.slow;p+64<=w.passes;++p) {
        const auto &bf=fixed[bestK-1];
        if (windowRate(adapt,p,p+32)>=0.95*windowRate(bf,p,p+32) && windowRate(adapt,p+32,p+64)>=0.95*windowRate(bf,p+32,p+64)) {
            cold=p-w.slow;
            break;
        }
    }
    Case c{mine/best,cold,bestK,adapt.longestIdle,adapt.predN ? adapt.predErr/adapt.predN : 0,
           double(adapt.probes)/w.passes};
    if (print)
        std::printf("%s N=%u best_fixed_k=%u fixed %.5f adaptive %.5f ratio %.4f cold %u idle_run %u mape %.3f probes %.3f "
                    "verified %.2f accepted %.2f per pass (expected A %.2f B %.2f)\n",label,w.n,bestK,best,mine,c.ratio,cold,c.idle,c.err,c.probeShare,
                    double(adapt.verified)/w.passes,double(adapt.accepted)/w.passes,adapt.expA/w.passes,adapt.expB/w.passes);
    return c;
}
} // namespace

int main(int argc,char **argv) {
    units();
    const int devices=argc>1 ? std::atoi(argv[1]) : 24;
    std::mt19937_64 g(12345);
    std::uniform_real_distribution<double> uu(0,1);
    double worst=1e9;
    uint32_t worstCold=0;
    std::vector<double> ratios;
    std::vector<uint32_t> colds;
    int stuck=0;
    for (int dv=0;dv<devices;++dv) {
        Device dev=dv==0 ? Device{} : randomDevice(g);
        for (uint32_t n:{1u,2u,4u,8u}) {
            Workload w;
            w.n=n;
            w.base=0.45+0.5*uu(g);
            w.bias=0.6*uu(g);
            w.seed=1000*dv+n;
            char label[64];
            std::snprintf(label,sizeof label,"dev %d",dv);
            if (const char *tr=std::getenv("ADT_TRACE")) gTrace=std::atoi(tr)==dv && (!std::strchr(tr,':') || uint32_t(std::atoi(std::strchr(tr,':')+1))==n);
            const Case c=evaluate(dev,w,7*dv+n,true,label);
            ratios.push_back(c.ratio);
            colds.push_back(c.cold);
            worst=std::min(worst,c.ratio);
            worstCold=std::max(worstCold,c.cold);
            // Stuck: drafting pays (best fixed shape drafts) yet a no-draft run longer than the probe cap + its pass.
            if (c.bestK>1 && c.idle>ad::kProbeCap+1) ++stuck;
        }
    }
    // A cold streak of rejections at the start (after the bootstrap the estimates are low), then a paying workload.
    double worstStreak=1e9;
    for (uint32_t n:{1u,2u,4u,8u}) {
        Workload w;
        w.n=n; w.base=0.85; w.streak=0; w.forcedStreak=60; w.seed=77+n;
        const Case c=evaluate(Device{},w,99+n,true,"streak");
        worstStreak=std::min(worstStreak,c.ratio);
        if (c.bestK>1 && c.idle>ad::kProbeCap+1) ++stuck;
    }
    // A machine disturbed for the first passes (MEASURED 12-24: waits of 200-440 ms a drafting pass, the GPU at half
    // speed), as it always is afterwards: what was learned there must not outlive it.
    double worstSlow=1e9;
    uint32_t slowBack=0;
    for (uint32_t n:{1u,2u,4u,8u}) {
        Workload w;
        w.n=n; w.base=0.8; w.slow=130; w.seed=900+n;
        const Case c=evaluate(Device{},w,700+n,true,"slow start");
        worstSlow=std::min(worstSlow,c.ratio);
        slowBack=std::max(slowBack,c.cold);
        if (c.bestK>1 && c.idle>ad::kProbeCap+1) ++stuck;
    }
    std::printf("SLOW START min %.4f, within 5%% of the best shape %u passes after it at the latest\n",worstSlow,slowBack);
    // a5: a device whose proposals are cheap and rows dear (asking widely and verifying few pays), and its mirror.
    double worstSkew=1e9;
    for (int mirror=0;mirror<2;++mirror)
        for (uint32_t n:{1u,2u,4u,8u}) {
            Device dev;
            if (mirror) {dev.c2*=4; dev.c1*=4; dev.b*=0.5;} else {dev.c2*=0.25; dev.c1*=0.25; dev.b*=2;}
            Workload w;
            w.n=n; w.base=0.7; w.kappa=2; w.seed=500+10*mirror+n;  // kappa 2: token chances spread wide
            const Case c=evaluate(dev,w,300+10*mirror+n,true,mirror ? "dear-proposals" : "cheap-proposals");
            worstSkew=std::min(worstSkew,c.ratio);
            if (c.bestK>1 && c.idle>ad::kProbeCap+1) ++stuck;
        }
    std::printf("SKEW min %.4f\n",worstSkew);
    worst=std::min(worst,worstSkew);
    std::sort(ratios.begin(),ratios.end());
    std::sort(colds.begin(),colds.end());
    std::printf("SUMMARY cases %zu ratio min %.4f median %.4f; streak min %.4f; cold-start passes median %u p90 %u max %u; stuck %d\n",
                ratios.size(),worst,ratios[ratios.size()/2],worstStreak,colds[colds.size()/2],colds[colds.size()*9/10],worstCold,stuck);
    const bool pass=worst>=0.97 && worstStreak>=0.97 && worstSlow>=0.97 && stuck==0;
    std::printf("%s\n",pass ? "adaptive chooser simulator passed" : "adaptive chooser simulator FAILED");
    return pass ? 0 : 1;
}
