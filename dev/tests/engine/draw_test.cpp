// The draw of a token (metal/kernels/hy4/draw.h) as the host makes it: a sample of the softmax at the temperature, the
// first best logit at temperature 0, the same token for the same seed and place, and the token of the target proposed
// by a drafter of a near distribution far more often than its own best token would be.
#include "hy4/Sampling.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using splash::ModelRequest;
using splash::hy4::Sampling;

namespace {
void require(bool ok,const char *what) {
    if (ok) return;
    std::fprintf(stderr,"draw_test: %s\n",what);
    std::exit(1);
}
Sampling sampler(float temperature,uint64_t seed) {
    ModelRequest r;
    r.sampling.temperature=temperature;
    r.sampling.seed=seed;
    Sampling s;
    s.begin(r);
    return s;
}
std::vector<double> softmax(const std::vector<float> &logits,double temperature) {
    std::vector<double> p;
    double sum=0;
    for (float x:logits) sum+=p.emplace_back(std::exp(x/temperature));
    for (double &x:p) x/=sum;
    return p;
}
}

int main() {
    // 512 tokens, the likely ones spread over panels and lanes.
    std::vector<float> logits(512);
    for (uint32_t i=0;i<logits.size();++i) logits[i]=float(3*std::sin(i*2.399)-0.002*i);
    const double temperature=0.9;
    const auto p=softmax(logits,temperature);
    const uint32_t draws=400000;
    std::vector<uint32_t> seen(logits.size());
    auto s=sampler(float(temperature),12345);
    for (uint32_t at=0;at<draws;++at) ++seen[s.next(logits,at)];
    double chi=0;
    for (size_t i=0;i<p.size();++i) chi+=std::pow(seen[i]-p[i]*draws,2)/(p[i]*draws);
    std::printf("chi-square of %u draws over %zu tokens: %.1f (511 +- 32 expected)\n",draws,p.size(),chi);
    require(chi>511-5*32 && chi<511+5*32,"the draws do not follow the softmax");

    // Neighbouring places are independent: the token after a token has the same distribution.
    const uint32_t top=uint32_t(std::max_element(p.begin(),p.end())-p.begin());
    uint32_t after=0,times=0,last=~0u;
    for (uint32_t at=0;at<draws;++at) {
        const auto t=s.next(logits,at);
        if (last==top) {++times; after+=t==top;}
        last=t;
    }
    const double rate=double(after)/times, error=std::sqrt(p[top]*(1-p[top])/times);
    std::printf("the best token after itself: %.5f, alone %.5f (+- %.5f)\n",rate,p[top],error);
    require(std::fabs(rate-p[top])<5*error,"neighbouring draws depend on each other");

    // Temperature 0: the first of equal best logits, whatever the seed.
    auto greedy=sampler(0,99);
    logits[300]=logits[77]=50;
    require(greedy.next(logits,5)==77,"greedy takes the first best token");
    logits[300]=logits[77]=0;

    // The same place gives the same token; the seeds differ.
    auto again=sampler(float(temperature),12345),other=sampler(float(temperature),54321);
    uint32_t same=0,equal=0;
    for (uint32_t at=0;at<2000;++at) {
        const auto t=s.next(logits,at);
        same+=t==again.next(logits,at);
        equal+=t==other.next(logits,at);
    }
    require(same==2000,"a place and a seed fix the token");
    require(equal<400,"two seeds draw the same tokens");

    // A drafter with the same noise and slightly other logits against one that proposes its best token.
    std::vector<float> near(logits);
    for (uint32_t i=0;i<near.size();++i) near[i]+=float(0.3*std::sin(i*7.77));
    const uint32_t best=uint32_t(std::max_element(near.begin(),near.end())-near.begin());
    uint32_t coupled=0,fixed=0;
    for (uint32_t at=0;at<20000;++at) {
        const auto t=s.next(logits,at);
        coupled+=t==again.next(near,at);
        fixed+=t==best;
    }
    std::printf("proposals taken: shared noise %.3f, best token %.3f\n",coupled/20000.0,fixed/20000.0);
    require(coupled>10*fixed,"the shared noise does not couple the draws");

    // Requests the GPU cannot draw for.
    ModelRequest cut;
    cut.sampling.temperature=1;
    cut.sampling.topP=0.9f;
    Sampling host;
    host.begin(cut);
    require(!host.draw(3),"a cut distribution is drawn on the host");
    require(s.draw(3) && s.draw(3)->at==3 && greedy.draw(3)->scale==0,"plain requests are drawn on the GPU");
    std::printf("draw_test passed\n");
}
