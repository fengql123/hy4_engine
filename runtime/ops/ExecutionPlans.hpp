// Derived from Splash (Apache-2.0): runtime/ops/ExecutionPlans.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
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
        std::set<std::array<uint32_t,3>> shapes;
        for (auto &[name,a]:manifest.matrices) if (a.n)
            shapes.insert({a.in,a.out,a.blockOut});
        for (uint32_t rows=1;rows<=capacity;++rows) {
            std::vector<std::string> keys;
            const auto &d=manifest.descriptor;
            auto router=policy.router(rows,false,d.hidden,d.experts);
            keys.push_back(router.function+"/"+std::to_string(router.splits));
            for (auto [k,n,block]:shapes) {
                auto t=policy.trunk(k,n,block,rows);
                keys.push_back(t.function+"/"+std::to_string(t.splits));
            }
            for (auto &[layer,e]:manifest.experts) {
                auto t=policy.expert(layer,rows);
                keys.emplace_back(t.narrow&&!t.direct?"narrow":policy.product(t,rows));
            }
            if (keys!=last) first.push_back(rows);
            last=std::move(keys);
        }
        return first;
    }
    std::pair<size_t,size_t> prepare(metal::MetalBackend &gpu,bool directInput) const {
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
                if (policy.foldExpert && t.narrow) {
                    warm(prefix+"e_gprep",fc);
                    for (auto op:{"e_gum_rg","e_downr_rg"}) warm(prefix+op+std::to_string(t.group),fc);
                }
                if (!t.direct) warm(prefix+(t.narrow?"e_group":"e_wide"),fc);
                for (auto head:{"e_prep","e_mid","e_reduce"}) warm(prefix+head,fc);
                for (auto head:{"e_gu_","e_down_"})
                    warm(prefix+head+policy.product(t,rows),fc);
            }
            // The exact odd-row specialisation hy4/Products.cpp dispatches for layers below 18 at 3-5 rows (verify
            // blocks): not a prefill row class, so it was compiled by a fresh engine's first verify pass (17 layers x
            // 2 products, 1.1-1.5 s with a cold shader cache; KV8_K.md).
            for (uint32_t rows=3;rows<=5;++rows) {
                auto t=policy.expert(layer,rows);
                if (!(policy.exactOddRows && layer<18 && t.shortProduct)) continue;
                std::vector<uint32_t> fc(t.constants.begin(),t.constants.end());
                if (fc.size()<4) continue;
                std::vector<uint32_t> odd{fc[0],fc[1],fc[2],fc[3],1};
                for (auto head:{"e_gu_","e_down_"}) warm(prefix+head+policy.product(t,rows),odd);
            }
        }
        for (auto &[key,a]:manifest.matrices) {
            if (a.scaleGroup) {
                for (auto rows:all) {
                    auto r=policy.router(rows,false,a.in,a.out);
                    if (r.splits) {
                        warm(r.function);
                        warm("trunk/r10sum");
                    } else warm(r.function,{0,0,0,0});
                    if (directInput) warm(policy.router(rows,true,a.in,a.out).function,{0,0,0,0,1});
                }
                continue;
            }
            // The decode-step kv_b products (Target.cpp directKV): one exact specialisation per verify width.
            if (key.find("kv_b_proj")!=std::string::npos)
                for (auto rows:all) if (metal::WeightPolicy::packedKV(rows))
                    for (auto head:{"trunk/t_kvb_key_","trunk/t_kvb_value_"})
                        warm(head+std::to_string(rows),{a.rateCode(),a.mult,a.mask,a.blockOut});
            // the t_kvb_mma heights of the decode rows at or past HY4_KVB_ROWS.
            if (key.find("kv_b_proj")!=std::string::npos && policy.kvbRows)
                for (uint32_t h:{8u,16u,24u,32u}) for (auto side:{"_key_","_value_"})
                    warm(std::string(policy.kvbFrag && h<=16 ? "trunk/t_kvb_mmd" : "trunk/t_kvb_mma")+side+std::to_string(h),
                         {a.rateCode(),a.mult,a.mask,a.blockOut});
            if (!a.n) continue;
            if (a.mixGroup) warm("trunk/t3_premix",{a.mixGroup});
            for (auto rows:all) {
                auto t=policy.trunk(a.in,a.out,a.blockOut,rows);
                std::vector<uint32_t> fc{a.rateCode(),a.mult,a.mask,a.blockOut};
                warm("trunk/"+t.function,fc);
                if (!a.readout && policy.stagedVector(a.in,a.out,rows)) warm("trunk/t_stage",fc);
                // hy4/Products.cpp's exact 3-row gate product.
                if (rows==3 && policy.exactOddRows && a.in==3072 && a.rateCode()==304 && a.group=="linear_gate" &&
                    a.blockOut==128 && (a.out==8192 || a.out==16384) && t.rows==1)
                    warm("trunk/t_staged_3",fc);
                if (rows<=8 && a.group=="q_a+kv_a" && a.out==1024)
                    warm("trunk/t_qkv_"+std::to_string(policy.vectorRows(rows)),fc);
                if (rows<=8 && a.group=="shared")
                    warm("trunk/t_shared_"+std::to_string(policy.vectorRows(rows)),fc);
                if (t.rows>1) {
                    warm("trunk/t_xprep",fc);
                    if (!t.fused) warm("trunk/t_xout",fc);
                } else if (directInput && !a.mixGroup) {
                    fc.push_back(1);
                    warm("trunk/"+t.function,fc);
                    if (!a.readout && policy.stagedVector(a.in,a.out,rows)) warm("trunk/t_stage",fc);
                }
            }
        }
        gpu.preparePipelines(plans);
        return {classes.size(),plans.size()};
    }
};
}
