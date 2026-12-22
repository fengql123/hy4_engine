// replay of real pass logs (HY4_PASS_STATS=1 HY4_LEDGER=1: "MEASURED pass kind decode ..." and the "MEASURED
// ledger ..." line after it) through the adaptive chooser's price function (runtime/draft/AdaptiveChooser.hpp). Each log
// is one engine life: a fresh Price. Every decode pass is predicted BEFORE its own sample is learned (one step ahead),
// with the shape it ran: real rows = lanes, verified = rows - lanes, drafting = lanes with more than one row, drafted =
// verified (exact for forced shapes, HY4_PASS_FORCE_ROWS; a lower bound where a confidence trim dropped drafts).
// Measured terms: draft = the ledger's proposal ms (drafter launch to proposals taken), wait = the ledger's gap (GPU
// idle inside the pass), model = wall - draft - wait + the host gap from the previous decode pass's end.
// usage: adaptive_replay [--skip K] log...   prints MAPE and mean absolute error by term per log and overall.
#include "draft/AdaptiveChooser.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace ad=splash::hy4::adaptive;

namespace {
double field(const std::string &line,const char *key) {
    const std::string k=std::string(" ")+key+" ";
    const auto p=line.find(k);
    if (p==std::string::npos) return NAN;
    return std::strtod(line.c_str()+p+k.size(),nullptr);
}
struct Err {
    double ape[4]{},ae[4]{},se[4]{},sum[4]{};
    uint64_t n=0;
    void add(const double pred[4],const double real[4]) {
        for (int i=0;i<4;++i) {
            ae[i]+=std::fabs(pred[i]-real[i]);
            se[i]+=pred[i]-real[i];
            sum[i]+=real[i];
            ape[i]+=real[i]>0.5 ? std::fabs(pred[i]-real[i])/real[i] : 0;
        }
        ++n;
    }
    void print(const char *label) const {
        if (!n) {std::printf("%s passes 0\n",label); return;}
        std::printf("%s passes %llu MAPE total %.2f%% model %.2f%% draft %.2f%% wait %.2f%% | MAE ms total %.2f model %.2f draft %.2f wait %.2f\n",
                    label,static_cast<unsigned long long>(n),100*ape[0]/n,100*ape[1]/n,100*ape[2]/n,100*ape[3]/n,
                    ae[0]/n,ae[1]/n,ae[2]/n,ae[3]/n);
        std::printf("%s   bias (mean predicted - measured) ms total %+.2f model %+.2f draft %+.2f wait %+.2f; measured mean total %.2f model %.2f draft %.2f wait %.2f\n",
                    label,se[0]/n,se[1]/n,se[2]/n,se[3]/n,sum[0]/n,sum[1]/n,sum[2]/n,sum[3]/n);
    }
};
}

int main(int argc,char **argv) {
    int skip=20;
    Err all,drafting;
    for (int a=1;a<argc;++a) {
        if (!std::strcmp(argv[a],"--skip") && a+1<argc) {skip=std::atoi(argv[++a]); continue;}
        std::ifstream in(argv[a]);
        if (!in) {std::fprintf(stderr,"cannot open %s\n",argv[a]); return 1;}
        ad::Price price;
        Err mine;
        std::string line,pass;
        std::set<std::string> seen;
        double lastEnd=NAN;
        bool lastDecode=false;
        int count=0;
        while (std::getline(in,line)) {
            if (line.rfind("MEASURED pass kind ",0)==0) {pass=line; continue;}
            if (line.rfind("MEASURED ledger ",0)!=0 || pass.empty()) continue;
            const bool decode=pass.find("kind decode")!=std::string::npos;
            const double begin=field(line,"begin"),end=field(line,"end");
            const double gapBefore=decode && lastDecode && std::isfinite(lastEnd) ? std::max(0.0,begin-lastEnd) : 0.0;
            lastEnd=end;
            lastDecode=decode;
            if (!decode) {pass.clear(); continue;}
            const uint32_t lanes=uint32_t(field(pass,"lanes")),rows=uint32_t(field(pass,"rows"));
            const double wall=field(pass,"wall_ms"),draft=field(line,"proposal"),wait=field(line,"gap");
            // items id:rows:accepted
            uint32_t drafting_=0;
            bool first=false;
            const auto it=pass.find(" items");
            if (it!=std::string::npos) {
                std::istringstream is(pass.substr(it+6));
                std::string item;
                while (is>>item) {
                    const auto c1=item.find(':'),c2=item.rfind(':');
                    const std::string id=item.substr(0,c1);
                    if (std::stoul(item.substr(c1+1,c2-c1-1))>1) ++drafting_;
                    if (seen.insert(id).second) first=true;
                }
            }
            pass.clear();
            if (!(wall>0) || lanes==0 || rows<lanes) continue;
            const ad::Shape s{lanes,rows-lanes,drafting_,rows-lanes};
            const unsigned bucket=ad::contextBucket(uint32_t(field(line,"pos")));
            const double model=std::max(0.0,wall-(drafting_?draft:0)-wait)+gapBefore;
            const double real[4]={model+(drafting_?draft:0)+wait,model,drafting_?draft:0,wait};
            if (price.ready() && count>=skip && !first) {
                const ad::Terms t=price.predict(bucket,s);
                const double pred[4]={t.total(),t.model,t.draft,t.wait};
                mine.add(pred,real);
                all.add(pred,real);
                if (drafting_) drafting.add(pred,real);
            }
            if (!first) price.observe(bucket,s,model,drafting_?draft:0,wait);
            ++count;
        }
        mine.print(argv[a]);
    }
    all.print("ALL");
    drafting.print("ALL drafting passes");
    return 0;
}
