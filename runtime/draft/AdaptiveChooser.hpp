#pragma once
// How many proposals a decode pass asks the drafter for and how many of them the target verifies, for one request and
// several. No compiled device number enters it: the price of a pass is a function of three terms, each fitted on the
// running device from the pass's own measurements, and the acceptance chances are learned online from this device's and
// workload's verified drafts.
//
//   pass ms = model(R) + draft(D, P) + wait(N, D)
//     model      = a + e N + b R       R = rows verified in all (N real rows + V verified proposals); e = what a
//                                       request's own row costs beyond a row (its KV, its experts). One line per
//                                       regime: context bucket of the longest request (contextBucket) x row tile
//                                       ceil(R / kTileRows) (the kernels switch at each multiple
//                                       of 8 rows: a step the line of one tile cannot carry).
//                                       Sample: pass wall - drafter wall - GPU idle inside the pass + the host gap
//                                       since the previous decode pass (so the price is the pass-to-pass cycle).
//     draft(D,P) = c0 + c1 D + c2 P     D requests drafting, P proposals drafted; 0 when nobody drafts.
//                                       Sample: the drafter's measured wall.
//     wait(N,D)  = w0 + w1 N + w2 D     Sample: GPU idle inside the pass (command span less GPU busy: the SSD
//                                       stalls and the host gaps between command buffers; measured on every pass,
//                                       without the ledger). D requests drafting: the forced-shape table (c0-f1, no
//                                       selection) has the idle flat in verified rows once drafting is on (8.3 / 7.9 /
//                                       7.9 / 7.5 / 6.5 ms at 2-6 rows) and a step when it starts (5.3 at 1 row); a
//                                       slope per verified row (ad1-ad3) took that step and the chooser's own
//                                       selection, and priced a row at ~9 ms where it costs ~6-7.
//   Fit: recursive least squares with directional forgetting (1/kMemory of the information along each pass's own
//   regressor), so a direction the recent passes do not excite (a slope while every pass has the same rows, c1 while
//   every request drafts) keeps its value instead of drifting. Every sample of a fitted term
//   is clamped into its prediction +- [1 - kLow, kHigh - 1] x the pass prediction (Sushi's 0.7-1.5 rule), so one
//   stall or a disturbed pass cannot pose as the machine's speed.
//   A disturbance only adds time. So a pass that took less than kLow of its price is no outlier: the price is that of
//   a slower machine, a disturbed one that has recovered. Its terms come down to the pass at once, their slopes with
//   them, and keep one sample's weight (Fit::lower). Clamped and down-weighted as outliers, such passes were not
//   believed: after 140 disturbed passes at the start of a server a drafting request was priced at 164 ms of waiting,
//   24 probes in the next 2,000 passes that waited 1-22 ms moved that to 141, and nothing was drafted (M4 Pro, 12-24).
//
//   Acceptance. Stage A (before the drafter): chance that request r's draft at depth k is kept = q_1 ... q_k, with q_d
//   = r's decayed realised conditional rate at depth d shrunk (kShrink labels) toward the engine-wide pooled rate
//   (Laplace (h + 1) / (t + 2) before any label). Stage B (after the drafter): the drafter's conditional confidence
//   at each depth through an online logistic recalibration (two coefficients, prior the identity), multiplied
//   along the chain.
//
//   Decision. Every request gets its real row. Stage A (a5) asks the drafter for OPTIONS: a proposal asked costs
//   the drafter's own terms (c2 a proposal, c1 + w2 a drafting request, c0 the pass); a verified row is paid only
//   where stage B verifies. Stage A takes the depth k asked of every request (0 = no drafting) with the most expected
//   tokens per predicted ms, where a proposal asked at depth j counts hit_j accepted tokens and row_j verified rows:
//       row_j = (verified_j + kShrink row_{j-1}) / (drafted_j + kShrink)
//       hit_j = (accepted_j + kShrink hit_{j-1} q_j) / (drafted_j + kShrink)
//   drafted_j / verified_j / accepted_j are the ENGINE-WIDE counts of proposals drafted at depth j, of those stage B
//   verified and of those accepted, decayed every pass (every request's passes feed them: nothing freezes on a request
//   that stopped drafting, and a depth no longer asked fades back to its prior); the prior of a depth is the depth
//   above (stage B verifies prefixes) times the pooled conditional rate q_j (upper estimate). Stage B (the drafter's
//   time spent) takes the prefix of the proposals ranked by calibrated chain chance with the most expected tokens per
//   predicted ms: it individualises by request and by token, and what it leaves unverified costs no row.
//   While every pass drafts, the no-draft pass is re-measured by a rest pass (one pass without drafts after `rest`
//   drafting passes in a row, the period doubling while the decision stands and restarting at kProbeFirst when it
//   flips; a6: no 64-pass cap, the no-draft price shares its model terms with the drafting passes, which keep them
//   fresh, so the rest pass only has to pin the wait's dependence on drafting; at one request the capped rests cost
//   about 0.5% on the M4 Pro: 15-18 no-draft passes in 860).
//   No stuck state: a request that stage A left without drafts for `period` passes is probed: one pass drafts for every
//   such request (one draft each; one drafter forward shares the fixed cost) and verifies all of it. If the probe's labels do not bring a probed request back to drafting at the
//   next pass, the period doubles (to kProbeCap); if they do, it resets to kProbeFirst (Sushi's gate doubles the same
//   way; its verdict compares realised ms a token, which at one or two probe labels is noise).
//   Stage A's prior uses an upper estimate of the pooled rates (posterior mean + kOptimism standard errors), so a
//   low estimate from few labels cannot persist only because it stopped the labels that would correct it. Labels
//   come from verified rows and, for a proposal stage B cut while the chain reached it, its calibrated chance.
//   Cold start: the first passes of the engine's life run 1 row each, 2 rows each, ... (as far as caps and the store
//   round allow), twice, verifying all, to identify the coefficients; these are normal verified passes.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace splash::hy4::adaptive {

// The algorithm's constants.
inline constexpr double kMemory=32.0;            // passes: memory of every price and acceptance estimate
inline constexpr double kForget=1.0-1.0/kMemory;
inline constexpr double kLow=0.7,kHigh=1.5;      // a sample's band around its prediction (Sushi)
inline constexpr double kHuber=3.0;              // mean absolute residuals: full weight inside, bounded pull outside
inline constexpr double kShrink=4.0;             // labels: a request's rate shrunk to the pooled rate
inline constexpr double kOptimism=1.0;           // standard errors: stage A's rate is mean + 1 s.e. (dimensionless)
inline constexpr uint32_t kProbeFirst=8,kProbeCap=64; // passes (Sushi: 64 tokens, doubling to 8x)
inline constexpr uint32_t kRestCap=1u<<16;        // passes: in effect no cap on the rest period (header comment)
// Structural: DFly2's block (6 rows: the real row and 5 proposals) and the expert store's 32-row round.
inline constexpr unsigned kDepths=5;
inline constexpr uint32_t kRowBound=32;
// Structural: the verification kernels' row tile (Apple's 8 x 8 simdgroup matrices); a forced-shape table
// shows a cost step at every multiple of 8 rows (4 rows 53.9 ms, 8 76.6, 12 108.9, 16 121.8).
inline constexpr uint32_t kTileRows=8;

// Histories with their own prices: below 2,048 tokens, then each power of two.
inline unsigned contextBucket(uint32_t history) {return history<2048 ? 0u : std::bit_floor(history);}

// Recursive least squares in K coefficients with directional forgetting (Kulhavy): each pass forgets 1/kMemory of
// the information along its own regressor only, so what earlier passes taught about a direction this pass does not
// excite (a slope while every pass has the same rows, c1 while every request drafts) is kept, not forgotten and not
// re-fitted to noise. Information form: a = information matrix, theta = coefficients.
template<size_t K> struct Fit {
    using Vec=std::array<double,K>;
    Vec theta{};
    std::array<Vec,K> a{};
    uint64_t count=0;
    double scale=0;  // decayed mean absolute residual (Huber's scale)
    [[nodiscard]] double predict(const Vec &x) const {
        double s=0;
        for (size_t i=0;i<K;++i) s+=theta[i]*x[i];
        return s;
    }
    // The information along x (in samples): 0 = this shape is unidentified.
    [[nodiscard]] double information(const Vec &x) const {
        double s=0;
        for (size_t i=0;i<K;++i) for (size_t j=0;j<K;++j) s+=x[i]*a[i][j]*x[j];
        double n=0;
        for (size_t i=0;i<K;++i) n+=x[i]*x[i];
        return n>0 ? s/n : 0;
    }
    void observe(const Vec &x,double y) {
        // Huber weight: a sample further than kHuber mean absolute residuals from its prediction counts with weight
        // kHuber scale / |residual| (a stall moves a coefficient by a bounded amount, at any band).
        double w=1;
        if (!count) {
            // The first sample: all of it fixed cost; a prior worth 1/1000 of a sample in every coefficient.
            theta={};
            theta[0]=x[0]!=0 ? y/x[0] : 0;
            for (size_t i=0;i<K;++i) a[i][i]=1e-3*std::max(x[i]*x[i],1.0);
            scale=(1.0-kLow)*std::fabs(y);
        } else {
            const double r=std::fabs(y-predict(x));
            if (scale>0 && r>kHuber*scale) w=kHuber*scale/r;
            scale=scale>0 ? kForget*scale+(1.0-kForget)*std::min(r,kHuber*scale) : r;
            Vec v{};
            double s=0;
            for (size_t i=0;i<K;++i) {for (size_t j=0;j<K;++j) v[i]+=a[i][j]*x[j]; s+=x[i]*v[i];}
            if (s>0) for (size_t i=0;i<K;++i) for (size_t j=0;j<K;++j) a[i][j]-=(1.0-kForget)*v[i]*v[j]/s;
        }
        for (size_t i=0;i<K;++i) for (size_t j=0;j<K;++j) a[i][j]+=w*x[i]*x[j];
        ++count;
        // theta += a^-1 x (y - x theta)
        std::array<std::array<double,K+1>,K> m{};
        for (size_t i=0;i<K;++i) {for (size_t j=0;j<K;++j) m[i][j]=a[i][j]; m[i][K]=w*x[i];}
        for (size_t c=0;c<K;++c) {
            size_t p=c;
            for (size_t r=c+1;r<K;++r) if (std::fabs(m[r][c])>std::fabs(m[p][c])) p=r;
            if (!(std::fabs(m[p][c])>0)) return;
            std::swap(m[p],m[c]);
            for (size_t r=0;r<K;++r) {
                if (r==c) continue;
                const double f=m[r][c]/m[c][c];
                for (size_t j=c;j<=K;++j) m[r][j]-=f*m[c][j];
            }
        }
        const double e=y-predict(x);
        for (size_t i=0;i<K;++i) theta[i]+=m[i][K]/m[i][i]*e;
        // A cost does not fall with more work: a negative slope is set to 0 and the fixed cost keeps this pass's
        // prediction.
        if (x[0]!=0)
            for (size_t i=1;i<K;++i) if (theta[i]<0) {theta[0]+=theta[i]*x[i]/x[0]; theta[i]=0;}
    }
    // Brings the line down to a sample below it, with its slopes, and forgets all but one sample's weight.
    void lower(const Vec &x,double y) {
        const double part=y/predict(x);
        *this=seedCopy();
        for (double &t:theta) t*=part;
        scale=(1.0-kLow)*y;
    }
    // A copy with the coefficients and at most one sample of information (a new context bucket starts from it).
    [[nodiscard]] Fit seedCopy() const {
        Fit f=*this;
        const double s=a[0][0]>1 ? 1.0/a[0][0] : 1.0;  // a[0][0]: the samples' weight (the intercept's regressor is 1)
        for (auto &row:f.a) for (auto &v:row) v*=s;
        return f;
    }
};

struct Terms {
    double model=0,draft=0,wait=0;
    [[nodiscard]] double total() const {return model+draft+wait;}
};
// A pass: real rows (one a request), proposals verified, requests drafting, proposals drafted.
struct Shape {uint32_t real=0,verified=0,drafting=0,drafted=0;};
// The model term: one line a + e N + b R per (context bucket, row tile) regime: the kernels switch at each multiple
// of kTileRows rows, so a regime's line is fitted on its own shapes and one regime's samples never move another's
// prediction (one global line, ad1 / simulator, let the no-draft shape's samples move the drafting shapes' price).
using ModelFit=Fit<3>;
inline uint32_t tileOf(const Shape &s) {const uint32_t r=s.real+s.verified; return r ? (r+kTileRows-1)/kTileRows : 1;}
inline ModelFit::Vec modelX(const Shape &s) {return {1.0,double(s.real),double(s.real+s.verified)};}
struct Regime {
    unsigned bucket=0; uint32_t tile=1;
    auto operator<=>(const Regime &) const=default;
};

class Price {
public:
    [[nodiscard]] Terms predict(unsigned bucket,const Shape &s) const {
        Terms t;
        t.model=std::max(0.0,modelFit({bucket,tileOf(s)}).predict(modelX(s)));
        t.draft=s.drafting ? std::max(0.0,draft_.predict({1.0,double(s.drafting),double(s.drafted)})) : 0.0;
        t.wait=std::max(0.0,wait_.predict({1.0,double(s.real),double(s.drafting)}));
        return t;
    }
    [[nodiscard]] bool ready() const {return !model_.empty();}
    void observe(unsigned bucket,const Shape &s,double modelMs,double draftMs,double waitMs,bool waitSample=true) {
        if (!(modelMs>=0) || !(waitMs>=0)) return;
        const Terms p=predict(bucket,s);
        // The clamp's band: the pass prediction, at least the recent measured pass (a decayed mean over kMemory
        // passes), so a prediction that went wrong cannot clamp away the samples that would correct it.
        // (Before this pass; it is updated with this pass's clamped total, so an outlier cannot widen its own band.)
        const double band=std::max(p.total(),recentCount_ ? recent_ : 0.0);
        const auto fitted=[&](double y,double pred,uint64_t,size_t) {
            if (!(band>0)) return y;  // a term's first sample too: the band comes from the pass and the recent passes
            return std::clamp(y,pred-(1.0-kLow)*band,pred+(kHigh-1.0)*band);
        };
        const bool stale=modelMs+draftMs+waitMs<kLow*p.total();
        const auto learn=[&](Fit<3> &f,const Fit<3>::Vec &x,double y,double pred) {
            const bool lower=stale && y<pred;
            if (lower) f.lower(x,y);
            f.observe(x,lower ? y : std::max(0.0,fitted(y,pred,f.count,3)));
        };
        const Regime g{bucket,tileOf(s)};
        auto it=model_.find(g);
        if (it==model_.end()) {
            const ModelFit *near=nearest(g);
            it=model_.emplace(g,near ? near->seedCopy() : ModelFit{}).first;
        }
        learn(it->second,modelX(s),modelMs,p.model);
        if (s.drafting && draftMs>0) learn(draft_,{1.0,double(s.drafting),double(s.drafted)},draftMs,p.draft);
        // The cold-start sweep's GPU idle is a cold store's (ad1: 29-37 ms in the first passes against 3-6 later), rising
        // with the sweep's rows only by coincidence: it identifies model and draft, not wait.
        const double model=std::max(0.0,fitted(modelMs,p.model,1,4)),wait=std::max(0.0,fitted(waitMs,p.wait,1,3));
        const double draft=s.drafting && draftMs>0 ? std::max(0.0,fitted(draftMs,p.draft,1,3)) : 0.0;
        if (waitSample) learn(wait_,{1.0,double(s.real),double(s.drafting)},waitMs,p.wait);
        if (waitSample) {  // not from the cold-start sweep (its passes run on a cold store)
            const bool first=!recentCount_ || stale;
            const double total=first ? modelMs+draftMs+waitMs : model+draft+wait;
            recent_=first ? total : kForget*recent_+(1.0-kForget)*total;
            ++recentCount_;
        }
    }
    [[nodiscard]] const ModelFit &modelFit(Regime g) const {
        static const ModelFit none{};
        if (auto it=model_.find(g);it!=model_.end()) return it->second;
        const ModelFit *near=nearest(g);
        return near ? *near : none;
    }
    [[nodiscard]] const Fit<3> &draftFit() const {return draft_;}
    [[nodiscard]] const Fit<3> &waitFit() const {return wait_;}
private:
    // The populated regime nearest: in octaves of context first (0 counts as the octave below 2,048), then in
    // tiles, the lower tile on a tie. An unvisited tile starts from its neighbour's line without the step: optimistic,
    // so it gets visited, and one visit's samples correct it.
    [[nodiscard]] const ModelFit *nearest(Regime g) const {
        const auto octave=[](unsigned b){return b ? int(std::bit_width(b)) : 11;};
        const ModelFit *best=nullptr;
        long distance=1L<<40;
        for (const auto &[k,f]:model_) {
            const long d=long(std::abs(octave(k.bucket)-octave(g.bucket)))*1024
                        +2*std::abs(int(k.tile)-int(g.tile))+(k.tile>g.tile);
            if (d<distance) {distance=d; best=&f;}
        }
        return best;
    }
    std::map<Regime,ModelFit> model_;
    double recent_=0;
    uint64_t recentCount_=0;
    Fit<3> draft_,wait_;
};

// Decayed hit / trial counts by depth (0 = the first proposal); every depth decays once on each pass that labels any
// of them (estimates decay only on passes that produced labels).
struct Rates {
    std::array<double,kDepths> hits{},trials{};
    uint64_t stamp=0;
    void add(unsigned d,double trial,double hit,uint64_t pass) {
        d=std::min(d,kDepths-1);
        if (stamp!=pass) {
            stamp=pass;
            for (unsigned k=0;k<kDepths;++k) {hits[k]*=kForget; trials[k]*=kForget;}
        }
        trials[d]+=trial;
        hits[d]+=hit;
    }
};

class Acceptance {
public:
    // Pooled (engine-wide) conditional rate at depth d: depth 0 from Laplace's 1/2, a deeper depth shrunk toward the
    // depth above it (conditional acceptance changes little with depth), so a depth without recent labels follows the
    // one above instead of a stale value.
    [[nodiscard]] double pooled(unsigned d) const {
        d=std::min(d,kDepths-1);
        double q=(pool_.hits[0]+1.0)/(pool_.trials[0]+2.0);
        for (unsigned k=1;k<=d;++k) q=(pool_.hits[k]+kShrink*q)/(pool_.trials[k]+kShrink);
        return q;
    }
    // An upper estimate of the pooled conditional rate at depth d: the posterior mean plus kOptimism standard errors.
    [[nodiscard]] double upperPooled(unsigned d) const {
        d=std::min(d,kDepths-1);
        const double weight=d ? kShrink : 2.0, prior=d ? pooled(d-1) : 0.5;
        const double a=pool_.hits[d]+weight*prior, b=std::max(0.0,pool_.trials[d]-pool_.hits[d])+weight*(1.0-prior);
        const double n=a+b;
        return std::min(1.0,a/n+kOptimism*std::sqrt(a*b/(n*n*(n+1.0))));
    }
    // Request r's conditional rate at depth d: its labels shrunk toward the pooled rate at depth 0, and toward its own
    // rate at the depth above times the pooled ratio of the two depths deeper down.
    [[nodiscard]] double rate(const Rates &r,unsigned d) const {
        d=std::min(d,kDepths-1);
        double q=(r.hits[0]+kShrink*pooled(0))/(r.trials[0]+kShrink);
        for (unsigned k=1;k<=d;++k) {
            const double up=pooled(k-1);
            const double prior=std::min(1.0,q*(up>0 ? pooled(k)/up : 1.0));
            q=(r.hits[k]+kShrink*prior)/(r.trials[k]+kShrink);
        }
        return q;
    }
    // An upper estimate of r's conditional rate at depth d: the posterior mean (Beta of the shrunk counts) plus
    // kOptimism standard errors (they shrink as labels arrive). Under-drafting is the costly error (it costs the
    // tokens and the labels that would correct it); over-drafting by a row costs one row's marginal ms.
    [[nodiscard]] double upper(const Rates &r,unsigned d,double above) const {
        d=std::min(d,kDepths-1);
        double prior;
        if (!d) prior=pooled(0);
        else {
            const double up=pooled(d-1);
            prior=std::min(1.0,above*(up>0 ? pooled(d)/up : 1.0));
        }
        const double a=r.hits[d]+kShrink*prior, b=std::max(0.0,r.trials[d]-r.hits[d])+kShrink*(1.0-prior);
        const double n=a+b;
        if (!(n>0)) return prior;
        const double mean=a/n, sd=std::sqrt(a*b/(n*n*(n+1.0)));
        return std::min(1.0,mean+kOptimism*sd);
    }
    // The drafter's conditional confidence p mapped to a conditional acceptance: an online logistic recalibration
    // (Platt) logit q = alpha + beta logit p, one map for every depth, fitted by Newton steps on the verified labels
    // with the same forgetting as every estimate (per labelled pass), its prior the identity (alpha 0, beta 1) with
    // kShrink labels of weight. Two coefficients instead of bins: a bin x depth table at about one label a pass was
    // noisier than the raw confidence (replay of recorded labels: log loss 0.514 bins, 0.505 raw, 0.497 map).
    [[nodiscard]] double calibrated(double p,unsigned) const {
        p=std::isfinite(p) ? std::clamp(p,1e-4,1.0-1e-4) : 1e-4;
        return 1.0/(1.0+std::exp(-(cal_[0]+cal_[1]*std::log(p/(1.0-p)))));
    }
    // One request's pass: proposals drafted, verified (<= drafted) and accepted (<= verified); conf: the drafter's
    // conditional confidences of the drafted proposals (may be empty: no calibration labels).
    void label(Rates &r,uint32_t drafted,uint32_t verified,uint32_t accepted,std::span<const float> conf) {
        verified=std::min(verified,drafted);
        accepted=std::min(accepted,verified);
        if (!drafted) return;
        for (uint32_t j=0;j<verified && j<=accepted;++j) {
            const double hit=j<accepted;
            r.add(j,1,hit,pass_);
            pool_.add(j,1,hit,pass_);
            if (j<conf.size()) calibrate(conf[j],hit);
        }
        // Drafted, not verified, and reached by the verified chain: stage B cut it for its low confidence, so the
        // censoring is informative (labels from verified rows alone overstate the rate: simulator min 0.888 against
        // 0.975 with these, stage A expecting 20.5 accepted where 13.6 came). Its calibrated chance is its label.
        if (accepted==verified) {
            double reach=1;
            for (uint32_t j=verified;j<drafted && j<conf.size();++j) {
                const double q=calibrated(conf[j],j);
                r.add(j,reach,reach*q,pass_);
                pool_.add(j,reach,reach*q,pass_);
                reach*=q;
            }
        }
    }
    void endPass() {++pass_;}
    [[nodiscard]] double alpha() const {return cal_[0];}
    [[nodiscard]] double beta() const {return cal_[1];}
private:
    void calibrate(double p,double hit) {
        p=std::isfinite(p) ? std::clamp(p,1e-4,1.0-1e-4) : 1e-4;
        const double x[2]={1.0,std::log(p/(1.0-p))};
        if (calStamp_!=pass_) {
            calStamp_=pass_;
            for (auto &row:info_) for (double &v:row) v*=kForget;
            info_[0][0]+=kShrink*(1.0-kForget);  // the prior's information is kept, not forgotten
            info_[1][1]+=kShrink*(1.0-kForget);
        }
        const double q=calibrated(p,0), w=std::max(q*(1.0-q),1e-3);
        for (int i=0;i<2;++i) for (int j=0;j<2;++j) info_[i][j]+=w*x[i]*x[j];
        const double g0=(hit-q)*x[0], g1=(hit-q)*x[1];
        const double det=info_[0][0]*info_[1][1]-info_[0][1]*info_[1][0];
        if (!(det>0)) return;
        cal_[0]+=( info_[1][1]*g0-info_[0][1]*g1)/det;
        cal_[1]+=(-info_[1][0]*g0+info_[0][0]*g1)/det;
        cal_[1]=std::max(cal_[1],0.0);  // a higher confidence never means a lower chance
    }
    Rates pool_;
    std::array<double,2> cal_{0.0,1.0};
    std::array<std::array<double,2>,2> info_{{{kShrink,0.0},{0.0,kShrink}}};
    uint64_t calStamp_=0;
    uint64_t pass_=1;
};

// A request of the pass: the most rows it may verify (1: it cannot draft) and its position.
struct Ask {uint64_t id=0; uint32_t cap=1,history=0;};

struct Plan {
    std::vector<uint32_t> rows;  // rows a request (1 = its real row only)
    std::vector<uint8_t> keep;   // stage B verifies all its drafts (bootstrap / probe)
    uint32_t real=0,proposals=0,drafting=0;
    unsigned bucket=0;
    double expected=0;           // expected committed tokens
    Terms price;                 // predicted ms by term
    double rate=0;               // expected / predicted ms
    double baseline=0;           // a probe: the rate stage A expected of its own choice
    bool probe=false,bootstrap=false;
};

namespace detail {
struct Lane {uint32_t cap=1; std::array<double,kDepths+1> chance{};};  // chance[j]: first j drafts all kept
struct Cand {double chance; uint32_t lane,depth;};
inline std::vector<Cand> ranked(std::span<const Lane> lanes,std::span<const uint8_t> skip={}) {
    std::vector<Cand> c;
    for (uint32_t i=0;i<lanes.size();++i) {
        if (i<skip.size() && skip[i]) continue;
        for (uint32_t j=1;j<lanes[i].cap && j<=kDepths;++j) c.push_back({lanes[i].chance[j],i,j});
    }
    std::stable_sort(c.begin(),c.end(),[](const Cand &x,const Cand &y) {
        return x.chance>y.chance || (x.chance==y.chance && x.depth<y.depth);
    });
    return c;
}
}

class Chooser {
public:
    explicit Chooser(bool explore=true):explore_(explore) {}
    // Measurements only (HY4_DRAFT_TOKENS): every request drafts this many rows a pass and verifies them all, so that a run repeats (0: choose).
    uint32_t fixedRows=0;
    // Stage A: rows each request asks the drafter for (and expects to verify).
    Plan stageA(std::span<const Ask> asks) {
        const uint32_t n=uint32_t(asks.size());
        Plan p=base(asks);
        if (!n) return p;
        if (fixedRows) {
            for (uint32_t i=0;i<n;++i) {p.rows[i]=std::clamp(fixedRows,1u,std::max(1u,asks[i].cap)); p.keep[i]=1;}
            finish(p);
            return p;
        }
        if (!booted_) {
            // Cold start: k rows each, k = 1, 2, ... as far as the caps and the store round allow.
            uint32_t widest=1;
            for (const auto &a:asks) widest=std::max(widest,std::min<uint32_t>(a.cap,kDepths+1));
            widest=std::min(widest,std::max(1u,kRowBound/n));
            // Two sweeps (a stall in one sweep is clamped in the other).
            const uint32_t step=bootStep_++;
            const uint32_t k=std::min(step%widest+1,widest);
            if (step+1>=2*widest) booted_=true;
            for (uint32_t i=0;i<n;++i) {p.rows[i]=std::min(k,std::max(1u,asks[i].cap)); p.keep[i]=1;}
            p.bootstrap=true;
            finish(p);
            return p;
        }
        std::vector<detail::Lane> lanes(n);
        p=options(asks,lanes);
        // The mirror of the probe below: while every pass drafts, the no-draft pass the entry test compares with is never
        // measured. After `rest_` drafting passes in a row one pass runs without drafts (a normal pass: it commits its
        // real rows); the period doubles (no cap, a6) while stage A still drafts after it and restarts when it does not.
        if (rested_) {
            rested_=false;
            rest_=p.proposals ? std::min(2*rest_,kRestCap) : kProbeFirst;
        }
        if (!p.proposals) busy_=0;
        else if (++busy_>=rest_) {
            busy_=0;
            rested_=true;
            const Terms none=price_.predict(p.bucket,{n,0,0,0});
            p=base(asks);
            p.real=n;
            p.expected=n;
            p.price=none;
            p.rate=none.total()>0 ? n/none.total() : 0;
            return p;
        }
        // The verdict on the last probe: did its labels bring a probed request back to drafting?
        if (!watch_.empty()) {
            bool back=false;
            for (uint32_t i=0;i<n;++i)
                if (p.rows[i]>1 && std::find(watch_.begin(),watch_.end(),asks[i].id)!=watch_.end()) back=true;
            period_=back ? kProbeFirst : std::min(2*period_,kProbeCap);
            watch_.clear();
        }
        // No stuck state: requests stage A left without drafts for `period_` passes are probed.
        bool due=false;
        for (uint32_t i=0;i<n;++i) {
            auto &q=req_[asks[i].id];
            if (asks[i].cap<2) continue;
            if (p.rows[i]>1) q.idle=0;
            else if (++q.idle>=period_) due=true;
        }
        if (due) {
            const double baseline=p.rate;
            for (uint32_t i=0;i<n;++i) {
                if (asks[i].cap<2 || p.rows[i]>1) continue;
                p.rows[i]=2;  // one draft: its label restarts depth 1, the deeper depths follow it (Acceptance::rate)
                p.keep[i]=1;
                req_[asks[i].id].idle=0;
                watch_.push_back(asks[i].id);
            }
            finish(p,&lanes);
            p.probe=true;
            p.baseline=baseline;
        }
        return p;
    }
    // Stage B: after the drafter ran (drafted[i] proposals of request i, conf[i] their conditional confidences,
    // draftMs the drafter's measured wall), the rows each request verifies (1 + at most drafted[i]).
    Plan stageB(std::span<const Ask> asks,const Plan &a,std::span<const uint32_t> drafted,
                std::span<const std::span<const float>> conf,double draftMs) {
        const uint32_t n=uint32_t(asks.size());
        Plan p=base(asks);
        p.probe=a.probe;
        p.bootstrap=a.bootstrap;
        p.baseline=a.baseline;
        std::vector<detail::Lane> lanes(n);
        std::vector<uint8_t> fixed(n,0);
        double expected=n;
        uint32_t verified=0,drafting=0,proposals=0;
        for (uint32_t i=0;i<n;++i) {
            const uint32_t d=i<drafted.size() ? drafted[i] : 0;
            lanes[i].cap=1+std::min<uint32_t>(d,kDepths);
            double c=1;
            for (uint32_t j=1;j<lanes[i].cap;++j) {
                const double raw=i<conf.size() && j-1<conf[i].size() ? double(conf[i][j-1]) : 0.0;
                c*=acc_.calibrated(raw,j-1);
                lanes[i].chance[j]=c;
            }
            if (d) {++drafting; proposals+=d;}
            if (d && (a.bootstrap || (i<a.keep.size() && a.keep[i]))) {
                fixed[i]=1;
                p.rows[i]=lanes[i].cap;
                verified+=lanes[i].cap-1;
                for (uint32_t j=1;j<lanes[i].cap;++j) expected+=lanes[i].chance[j];
            }
        }
        const auto cost=[&](uint32_t v) {
            Terms t=price_.predict(p.bucket,{n,v,drafting,proposals});  // wait: the requests drafting (sunk, in the rate)
            t.draft=drafting ? draftMs : 0.0;
            return t;
        };
        Terms t=cost(verified);
        if (!a.bootstrap) {
            // Every prefix of the ranked proposals (a chain's chance falls with depth, so a parent ranks before its
            // child), the best expected tokens per predicted ms: the cost is stepped (kTileRows), so one row's
            // marginal can lose where the rows that fill its tile win.
            const auto order=detail::ranked(lanes,fixed);
            double e=expected,bestRate=t.total()>0 ? expected/t.total() : 0;
            size_t best=0;
            uint32_t v=verified;
            std::vector<uint32_t> depth(p.rows);
            for (size_t k=0;k<order.size();++k) {
                const auto &c=order[k];
                if (n+v>=kRowBound) break;
                if (depth[c.lane]!=c.depth) break;  // ties out of chain order: stop at the last consistent prefix
                ++depth[c.lane];
                ++v;
                e+=c.chance;
                const Terms next=cost(v);
                if (next.total()>0 && e/next.total()>bestRate) {bestRate=e/next.total(); best=k+1;}
            }
            for (size_t k=0;k<best;++k) {
                ++p.rows[order[k].lane];
                ++verified;
                expected+=order[k].chance;
            }
            t=cost(verified);
        }
        p.real=n;
        p.proposals=verified;
        p.drafting=drafting;
        p.expected=expected;
        p.price=t;
        p.rate=t.total()>0 ? expected/t.total() : 0;
        return p;
    }
    // A pass's outcome: drafted / verified / accepted proposals a request and the conf of its drafts, the pass wall,
    // the drafter's wall in it, the GPU idle inside it, the host gap before it, and whether it is a price sample
    // (not the first pass after a prompt, not queued behind other work).
    void observe(std::span<const Ask> asks,const Plan &a,std::span<const uint32_t> drafted,
                 std::span<const uint32_t> verified,std::span<const uint32_t> accepted,
                 std::span<const std::span<const float>> conf,double wallMs,double draftMs,double waitMs,
                 double gapMs,bool sample) {
        const uint32_t n=uint32_t(asks.size());
        if (!n) return;
        uint32_t ver=0,dr=0,drafting=0,commits=n;
        // The option counts age with every pass (a memory in passes, drafting or not): what a stopped depth last showed
        // fades to the prior instead of standing for ever.
        for (unsigned j=0;j<kDepths;++j) {use_.drafted[j]*=kForget; use_.verified[j]*=kForget; use_.accepted[j]*=kForget;}
        for (uint32_t i=0;i<n;++i) {
            const uint32_t d=i<drafted.size() ? drafted[i] : 0, v=i<verified.size() ? verified[i] : 0;
            const uint32_t k=i<accepted.size() ? accepted[i] : 0;
            const auto cf=i<conf.size() ? conf[i] : std::span<const float>{};
            // Stage A's option counts by depth. A lane whose drafts were all verified by order (cold start, probe) counts
            // what stage B's own rule would have verified (calibrated chain chance x T >= b); before the first priced
            // stage A (no T yet) such a lane is left out.
            const bool forced=a.bootstrap || (i<a.keep.size() && a.keep[i]);
            if (d && (!forced || (tokenMs_>0 && cf.size()>=d))) {
                double chain=1;
                bool would=true;
                for (uint32_t j=0;j<d && j<kDepths;++j) {
                    bool ver1=j<v;
                    if (forced) {
                        chain*=acc_.calibrated(cf[j],j);
                        would=would && chain*tokenMs_>=rowMs_;
                        ver1=would;
                    }
                    use_.drafted[j]+=1;
                    if (ver1) {use_.verified[j]+=1; if (j<k) use_.accepted[j]+=1;}
                }
            }
            acc_.label(req_[asks[i].id].rates,d,v,k,cf);
            ver+=v;
            dr+=d;
            drafting+=d>0;
            commits+=k;
        }
        acc_.endPass();
        const unsigned bucket=bucketOf(asks);
        gapMs=std::max(0.0,gapMs);
        if (sample)
            price_.observe(bucket,{n,ver,drafting,dr},std::max(0.0,wallMs-draftMs-waitMs)+gapMs,draftMs,waitMs,!a.bootstrap);
        if (a.probe) {
            lastProbeRate_=commits/std::max(1e-9,wallMs+gapMs);
            ++probes_;
        }
        ++passes_;
    }
    void end(uint64_t id) {req_.erase(id);}
    [[nodiscard]] const Price &price() const {return price_;}
    [[nodiscard]] const Acceptance &acceptance() const {return acc_;}
    [[nodiscard]] uint32_t period() const {return period_;}
    [[nodiscard]] bool booted() const {return booted_;}
    [[nodiscard]] uint64_t probes() const {return probes_;}
    [[nodiscard]] uint64_t passes() const {return passes_;}
    [[nodiscard]] double requestRate(uint64_t id,unsigned d) const {
        auto it=req_.find(id);
        return it==req_.end() ? acc_.pooled(d) : acc_.rate(it->second.rates,d);
    }
    static unsigned bucketOf(std::span<const Ask> asks) {
        uint32_t h=0;
        for (const auto &a:asks) h=std::max(h,a.history);
        return contextBucket(h);
    }
private:
    struct Req {Rates rates; uint32_t idle=0;};
    [[nodiscard]] Plan base(std::span<const Ask> asks) const {
        Plan p;
        p.rows.assign(asks.size(),1);
        p.keep.assign(asks.size(),0);
        p.bucket=bucketOf(asks);
        return p;
    }
    // Totals, price and rate of p's rows (lanes: chances for the expectation; none: expected = real rows).
    void finish(Plan &p,const std::vector<detail::Lane> *lanes=nullptr) const {
        const uint32_t n=uint32_t(p.rows.size());
        p.real=n;
        p.proposals=p.drafting=0;
        p.expected=n;
        for (uint32_t i=0;i<n;++i) {
            const uint32_t extra=p.rows[i]-1;
            p.proposals+=extra;
            p.drafting+=extra>0;
            if (lanes) for (uint32_t j=1;j<=extra && j<=kDepths;++j) p.expected+=(*lanes)[i].chance[j];
        }
        p.price=price_.predict(p.bucket,{n,p.proposals,p.drafting,p.proposals});
        p.rate=p.price.total()>0 ? p.expected/p.price.total() : 0;
    }
    // Stage A (a5): the depth every request asks the drafter for (header comment): the depth k (0 = no drafting) with
    // the most expected tokens per predicted ms, the expectation and the rows from the engine-wide counts by depth.
    [[nodiscard]] Plan options(std::span<const Ask> asks,std::vector<detail::Lane> &lanes) {
        const uint32_t n=uint32_t(asks.size());
        Plan p=base(asks);
        // Per proposal asked at depth k: the chance it is accepted (hit) and the chance stage B verifies it (row).
        // Prior (kShrink proposals): verified as often as the depth above (stage B verifies prefixes, so never more),
        // accepted as often as the depth above times the pooled conditional rate (its upper estimate).
        std::array<double,kDepths+1> mean{},hit{},row{};
        mean[0]=hit[0]=row[0]=1;
        for (unsigned k=1;k<=kDepths;++k) {
            mean[k]=mean[k-1]*acc_.pooled(k-1);
            const double q=explore_ ? acc_.upperPooled(k-1) : acc_.pooled(k-1);
            const double weight=use_.drafted[k-1]+kShrink;
            row[k]=std::min(row[k-1],(use_.verified[k-1]+kShrink*row[k-1])/weight);
            hit[k]=std::min(row[k],(use_.accepted[k-1]+kShrink*hit[k-1]*q)/weight);
        }
        for (uint32_t i=0;i<n;++i) {
            lanes[i].cap=std::max(1u,asks[i].cap);
            for (uint32_t j=1;j<lanes[i].cap && j<=kDepths;++j) lanes[i].chance[j]=mean[j];
        }
        const Terms none=price_.predict(p.bucket,{n,0,0,0});
        p.real=n;
        p.expected=n;
        p.price=none;
        p.rate=none.total()>0 ? n/none.total() : 0;
        double bestRows=0;
        uint32_t last=0;
        for (uint32_t k=1;k<=kDepths;++k) {
            double expected=n,rows=0;
            uint32_t asked=0,drafting=0;
            for (uint32_t i=0;i<n;++i) {
                const uint32_t d=std::min(k,lanes[i].cap-1);
                asked+=d;
                drafting+=d>0;
                for (uint32_t j=1;j<=d;++j) {expected+=hit[j]; rows+=row[j];}
            }
            if (asked==last || n+asked>kRowBound) break;  // no request can ask deeper / the store round
            last=asked;
            const Terms t=price_.predict(p.bucket,{n,uint32_t(std::lround(rows)),drafting,asked});
            const double rate=t.total()>0 ? expected/t.total() : 0;
            if (rate>p.rate*(1+1e-9)) {
                for (uint32_t i=0;i<n;++i) p.rows[i]=1+std::min(k,lanes[i].cap-1);
                p.proposals=asked;
                p.drafting=drafting;
                p.expected=expected;
                p.price=t;
                p.rate=rate;
                bestRows=rows;
            }
        }
        // For the lanes verified by order (observe): the price of a token at the chosen rate, and of a verified row.
        const uint32_t v=std::max(1u,std::min(uint32_t(std::lround(bestRows>0 ? bestRows : double(n))),kRowBound>n ? kRowBound-n : 1u));
        tokenMs_=p.rate>0 ? 1.0/p.rate : 0;
        rowMs_=std::max(0.0,(price_.predict(p.bucket,{n,v,0,0}).model-none.model)/v);
        return p;
    }
    struct Use {std::array<double,kDepths> drafted{},verified{},accepted{};};  // decayed, engine-wide, by depth
    Price price_;
    Acceptance acc_;
    Use use_;
    double tokenMs_=0,rowMs_=0;  // the last stage A's price of a token and of a verified row (ms)
    std::map<uint64_t,Req> req_;
    uint32_t bootStep_=0,period_=kProbeFirst,rest_=kProbeFirst,busy_=0;
    bool rested_=false;
    bool booted_=false;
    uint64_t probes_=0,passes_=0;
    bool explore_=true;
    std::vector<uint64_t> watch_;  // requests of the last probe
    double lastProbeRate_=0;
};

} // namespace splash::hy4::adaptive
