#include "hy4/Sampling.hpp"
#include <numeric>

namespace splash::hy4 {
void Sampling::begin(const ModelRequest &r) {
    if (auto err=r.sampling.validationError()) throw std::invalid_argument(std::string(*err));
    params=r.sampling;
    rng.seed(params.seed);
    budget.reset();
    if (r.thinkingBudget) budget=*r.thinkingBudget;
    counts.clear();
    mask.clear();
    generated=closing=0;
    // Repetition covers the entire prompt, including a reused prefix.
    // Presence and frequency count only subsequent samples.
    if (params.repetitionPenalty!=1) for (auto id:r.prompt) counts.emplace(id,0);
}
uint32_t Sampling::next(std::span<const float> logits) {
    const auto &p=params;
    auto allowed=[&](uint32_t i){ return mask.empty() || ((mask.at(i/32)>>(i&31))&1); };
    std::vector<float> adjusted;
    if (!counts.empty() || !mask.empty()) {
        adjusted.assign(logits.begin(),logits.end());
        for (auto [i,n]:counts) {
            auto &v=adjusted.at(i);
            v=(v<0?v*p.repetitionPenalty:v/p.repetitionPenalty)-(n?p.presencePenalty:0)-p.frequencyPenalty*n;
        }
        if (!mask.empty()) for (uint32_t i=0;i<logits.size();++i)
            if (!allowed(i)) adjusted[i]=-std::numeric_limits<float>::infinity();
        logits=adjusted;
    }
    auto best=std::max_element(logits.begin(),logits.end());
    if (best==logits.end() || !std::isfinite(*best)) throw std::domain_error("no valid logit");
    uint32_t token=best-logits.begin();
    if (budget && generated>=budget->tokens && allowed(budget->end.at(closing))) {
        token=budget->end.at(closing++);
    } else if (p.temperature>0) {
        std::vector<uint32_t> ids(logits.size());
        std::iota(ids.begin(),ids.end(),0);
        auto order=[&](auto a,auto b){
            return logits[a]>logits[b] || (logits[a]==logits[b] && a<b);
        };
        if (p.topK && p.topK<ids.size()) {
            std::nth_element(ids.begin(),ids.begin()+p.topK,ids.end(),order);
            ids.resize(p.topK);
        }
        if (p.topP<1) std::sort(ids.begin(),ids.end(),order);
        std::vector<double> weights;
        weights.reserve(ids.size());
        double sum=0;
        for (auto i:ids) {
            double w=std::exp((double(logits[i])-*best)/p.temperature);
            if (!std::isfinite(w)) throw std::domain_error("non-finite sampling weight");
            sum+=w>=p.minP?w:0;
            weights.push_back(sum);
        }
        if (p.topP<1) sum=*std::lower_bound(weights.begin(),weights.end(),sum*p.topP);
        auto threshold=std::min(std::nextafter(sum,0.0),std::generate_canonical<double,53>(rng)*sum);
        token=ids.at(std::upper_bound(weights.begin(),weights.end(),threshold)-weights.begin());
    }
    if (budget && (token==budget->end.back() || token==budget->alsoEnds)) budget.reset();
    if (p.presencePenalty || p.frequencyPenalty || p.repetitionPenalty!=1) ++counts[token];
    ++generated;
    mask.clear();
    return token;
}
} // namespace splash::hy4
