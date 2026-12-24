#include "hy4/Sampling.hpp"
#include <cmath>
#include <numeric>

namespace splash::hy4 {
namespace {
// The rule of draw.h on the host.
uint32_t drawn(std::span<const float> logits,const Hy4Draw &d) {
    float top=-std::numeric_limits<float>::infinity();
    uint32_t token=0;
    const auto offer=[&](uint32_t id,float score) {if (score>top) {top=score; token=id;}};
    if (d.scale==0) {
        for (uint32_t id=0;id<logits.size();++id) offer(id,logits[id]);
    } else for (uint32_t id=0;id<logits.size();++id) {
        // Tokens 32 apart in a panel of 128 share a block of noise.
        uint32_t v[4]={d.seed[0],d.seed[1],d.at,id/128*32+id%32};
        for (auto &x:v) x=x*1664525u+1013904223u;
        const auto mix=[&] {v[0]+=v[1]*v[3]; v[1]+=v[2]*v[0]; v[2]+=v[0]*v[1]; v[3]+=v[1]*v[2];};
        mix();
        for (auto &x:v) x^=x>>16;
        mix();
        const float u=(float(v[id/32%4])+0.5f)*0x1p-32f;
        const float e=u<0x1p-9f ? u+0.5f*u*u : -std::log(1.0f-u);
        offer(id,logits[id]*d.scale-std::log(e));
    }
    if (!std::isfinite(top)) throw std::domain_error("no valid logit");
    return token;
}
}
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
std::optional<Hy4Draw> Sampling::draw(uint32_t at) const {
    if (!counts.empty() || !mask.empty() || params.presencePenalty || params.frequencyPenalty ||
        params.repetitionPenalty!=1 || (params.temperature>0 && (params.topK || params.topP<1 || params.minP>0)))
        return {};
    return Hy4Draw{{uint32_t(params.seed),uint32_t(params.seed>>32)},at,params.temperature>0?1/params.temperature:0.f};
}
uint32_t Sampling::take(uint32_t drawn) {
    // A spent thinking budget puts its closing tokens in place of any draw.
    return count(budget && generated>=budget->tokens ? budget->end.at(closing++) : drawn);
}
uint32_t Sampling::count(uint32_t token) {
    if (budget && (token==budget->end.back() || token==budget->alsoEnds)) budget.reset();
    if (params.presencePenalty || params.frequencyPenalty || params.repetitionPenalty!=1) ++counts[token];
    ++generated;
    mask.clear();
    return token;
}
uint32_t Sampling::next(std::span<const float> logits,uint32_t at) {
    if (const auto d=draw(at)) return take(drawn(logits,*d));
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
    return count(token);
}
} // namespace splash::hy4
