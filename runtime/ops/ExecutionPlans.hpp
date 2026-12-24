// Derived from Splash (Apache-2.0): runtime/ops/ExecutionPlans.hpp at upstream commit d40c250f. Modified for the Hy4 engine.
#pragma once
#include "format/Manifest.hpp"
#include "metal/MetalBackend.hpp"
#include <set>

namespace splash::ops {

struct ExecutionPlans {
    metal::WeightPolicy policy;
    const format::Manifest &manifest;
    uint32_t capacity=policy.stripRows;
    std::vector<uint32_t> prefillRowClasses() const {
        std::vector<uint32_t> first;
        std::vector<std::string> last;
        std::set<std::array<uint32_t,5>> shapes;
        for (auto &[name,a]:manifest.matrices) if (a.n)
            shapes.insert({a.in,a.out,a.blockOut,a.readout,a.rateCode()});
        for (uint32_t rows=1;rows<=capacity;++rows) {
            std::vector<std::string> keys;
            const auto &d=manifest.descriptor;
            auto router=policy.router(rows,d.hidden,d.experts);
            keys.push_back(router.function+"/"+std::to_string(router.splits));
            for (auto [k,n,block,readout,rate]:shapes) {
                auto t=policy.trunk(k,n,block,rows,readout,rate);
                keys.push_back(t.function+"/"+std::to_string(t.splits));
            }
            for (auto &[layer,e]:manifest.experts) {
                auto t=policy.expert(layer,rows);
                keys.emplace_back(t.narrow&&!t.direct?"narrow":policy.product(t));
            }
            if (keys!=last) first.push_back(rows);
            last=std::move(keys);
        }
        return first;
    }
    std::pair<size_t,size_t> prepare(metal::MetalBackend &gpu) const {
        std::vector<metal::ComputeDispatch> plans;
        std::set<std::pair<std::string,std::vector<uint32_t>>> seen;
        auto warm=[&](std::string name,std::vector<uint32_t> constants={}) {
            if (!seen.emplace(name,constants).second) return;
            metal::ComputeDispatch d;
            d.pipelineName=std::move(name);
            d.constants=std::move(constants);
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            plans.push_back(std::move(d));
        };
        auto classes=prefillRowClasses();
        // Every row count a pass can dispatch (decode 1, verify blocks 2..targetVerifyRows, prefill strips up to the
        // tile), not only the first of each prefill row class: a row count whose function names match its class can
        // still differ in constants, and was then compiled by the first pass of that shape. Duplicates are dropped
        // by `seen`, so this adds only the distinct pipelines.
        std::vector<uint32_t> all;
        for (uint32_t rows=1;rows<=capacity;++rows) all.push_back(rows);
        for (auto &[layer,e]:manifest.experts) {
            auto prefix="experts/"+std::to_string(layer)+"/";
            for (auto rows:all) {
                auto t=policy.expert(layer,rows);
                std::vector<uint32_t> fc(t.constants.begin(),t.constants.end());
                if (!t.direct) warm(prefix+(t.narrow?"e_group":"e_wide"),fc);
                for (auto head:{"e_prep","e_mid","e_prep_at","e_mid_at","e_reduce"}) warm(prefix+head,fc);
                if (layer<18 && rows>=3 && t.shortProduct) fc.push_back(1);
                for (auto head:{"e_gu_","e_down_"}) warm(prefix+head+policy.product(t),fc);
            }
        }
        for (auto &[key,a]:manifest.matrices) {
            if (a.scaleGroup) {
                for (auto rows:all) {
                    auto r=policy.router(rows,a.in,a.out);
                    if (r.splits) {
                        warm(r.function);
                        warm("trunk/r10sum");
                    } else warm(r.function,{0,0,0,0});
                }
                continue;
            }
            // The decode-step kv_b products (Target.cpp directKV): one exact specialisation per verify width.
            if (key.find("kv_b_proj")!=std::string::npos) {
                warm("trunk/t_kvb_unpack",a.constants());
                for (auto rows:all) if (metal::WeightPolicy::packedKV(rows))
                    for (auto head:{"trunk/t_kvb_key_","trunk/t_kvb_value_"})
                        warm(head+std::to_string(rows),a.constants());
            }
            // All matrix heights can occur in a short prompt or verification.
            if (key.find("kv_b_proj")!=std::string::npos)
                for (uint32_t h:{8u,16u,24u,32u}) for (auto side:{"_key_","_value_"})
                    warm(std::string(h<=16 ? "trunk/t_kvb_mmd" : "trunk/t_kvb_mma")+side+std::to_string(h),
                         a.constants());
            // The prompt tiles' kv_b product of tokens into the window ring (Target.cpp windowAttention).
            if (key.find("kv_b_proj")!=std::string::npos)
                for (auto name:{"trunk/t_xout_ring","trunk/tf16_ring_64_16"}) warm(name,a.constants());
            if (!a.n || a.group=="embedding") continue;
            if (a.mixGroup) warm("trunk/t3_premix",{a.mixGroup});
            // The vocabulary as the drafter reads it (hy4/Target.cpp draft).
            if (a.readout) {
                for (uint32_t rows=1;rows<=8;++rows) warm("trunk/draft_sketch_"+std::to_string(rows),a.constants());
                for (auto name:{"trunk/t_stage","trunk/draft_gather"}) warm(name,a.constants());
                warm("trunk/draft_pick");
            }
            for (auto rows:all) {
                // The tile the products dispatch (hy4/Products.cpp linear): the rate selects a measured kernel.
                auto t=policy.trunk(a.in,a.out,a.blockOut,rows,a.readout,a.rateCode());
                const bool staged=t.rows==1 && t.function.starts_with("t_staged_");
                auto fc=a.constants();
                warm("trunk/"+t.function,fc);
                if (staged) warm("trunk/t_stage",fc);
                if (rows<=8 && a.group=="q_a+kv_a" && a.out==1024)
                    warm("trunk/t_qkv_"+std::to_string(policy.vectorRows(rows)),fc);
                if (rows<=8 && a.group=="shared")
                    warm("trunk/t_shared_"+std::to_string(policy.vectorRows(rows)),fc);
                if (t.rows>1) {
                    warm("trunk/t_xprep",fc);
                    if (!t.fused) warm("trunk/t_xout",fc);
                }
            }
        }
        gpu.preparePipelines(plans);
        return {classes.size(),plans.size()};
    }
};
}
