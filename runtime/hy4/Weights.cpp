#include "hy4/Weights.hpp"
#include "hy4/Activation.hpp"
#include <bit>

namespace splash::hy4 {
using metal::BufferStorage;
using metal::DispatchSize;

Weights::Weights(MetalBackend &gpu,const format::Manifest &m,Products &products,uint32_t tileRows,uint32_t context) {
    auto &d=m.descriptor;
    auto &l=layout;
    l.layers=d.layers; l.hiddenSize=d.hidden; l.vocabularySize=d.vocabulary;
    l.experts=d.experts; l.expertIntermediateSize=d.routedWidth;
    l.nativeContextTokens=context;
    l.sparseLayers=d.sparseLayers; l.tokenHistoryLayers=d.tokenHistoryLayers;
    l.intermediateSize=m.matrices.at("model.layers.0.mlp.gate_proj.weight").out;
    if (!d.picks || !d.queryRank || !d.sparseHeads || !d.denseHeads)
        throw std::invalid_argument("missing F4s text configuration");
    l.queryRank=d.queryRank; l.sparseQueryHeads=d.sparseHeads; l.attentionQueryHeads=d.denseHeads;
    l.expertsPerToken=d.picks; l.slidingWindow=d.window;
    l.padToken=d.pad; l.bosToken=d.bos;
    l.rotaryTheta=d.sparseTheta; l.slidingTheta=d.windowTheta;
    l.expertRoutedScale=d.expertScale; l.expertClamp=d.clamp;
    l.normEps=d.normEps; l.hyperEps=d.hyperEps; l.hyperPostMagnitude=d.hyperMagnitude;
    for (uint32_t i=0;i<d.layers;++i) {
        auto name="model.layers."+std::to_string(i)+".self_attn.";
        if (m.matrices.at(name+"q_a_proj.weight").out!=l.queryRank ||
            m.matrices.at(name+"linear_gate.weight").out!=l.queryHeads(i)*HY4_VALUE_DIMS)
            throw std::invalid_argument("attention shapes disagree with configuration");
    }
    if (l.hiddenSize!=HY4_HIDDEN || !tileRows || !context) throw std::invalid_argument("Hy4 geometry");

    auto raw=[&](const std::string &name) {
        auto &t=m.tensors.at(name);
        auto buf=gpu.allocateBuffer(t.bytes,BufferStorage::Shared,name);
        t.read(0,{static_cast<uint8_t *>(buf.contents()),size_t(t.bytes)});
        return buf;
    };
    auto fp=[&](std::string name,uint32_t count=1,std::string suffix="") {
        auto key=[&](uint32_t i){return count==1?name:name+std::to_string(i)+suffix;};
        auto &first=m.tensors.at(key(0));
        uint64_t n=first.bytes/(first.dtype=="F32"?4:2);
        auto buf=gpu.allocateBuffer(n*count*4,BufferStorage::Shared,name);
        for (uint32_t i=0;i<count;++i) {
            auto &t=m.tensors.at(key(i));
            auto *dst=static_cast<float *>(buf.contents())+i*n;
            if (t.dtype=="F32" && t.bytes==4*n) {
                t.read(0,{reinterpret_cast<uint8_t *>(dst),size_t(t.bytes)});
            } else if (t.dtype=="BF16" && t.bytes==2*n) {
                std::vector<uint16_t> w(n);
                t.read(0,{reinterpret_cast<uint8_t *>(w.data()),size_t(t.bytes)});
                for (uint64_t j=0;j<n;++j) dst[j]=std::bit_cast<float>(uint32_t(w[j])<<16);
            } else throw std::runtime_error("invalid norm "+key(i));
        }
        return buf;
    };
    auto proj=[&](const std::string &base) {
        auto key=base+".weight";
        Hy4Projection result;
        if (auto it=m.matrices.find(key);it!=m.matrices.end()) {
            auto &a=it->second;
            result.inputs=a.in; result.outputs=a.out;
            result.encoded.emplace(gpu,a);
        } else {
            auto &t=m.tensors.at(key);
            if (t.shape.size()!=2 || t.dtype!="BF16") throw std::runtime_error("expected BF16 "+key);
            result.outputs=uint32_t(t.shape[0]); result.inputs=uint32_t(t.shape[1]);
            result.weights=raw(key);
        }
        if (m.tensors.contains(base+".bias")) result.bias=raw(base+".bias");
        return result;
    };
    // P1 decodeDense: apply the exact packed product to basis vectors,
    // transpose to [out,in] and round once to bfloat for absorbed MLA.
    auto absorb=[&](Hy4Projection &p) {
        auto k=p.inputs,n=p.outputs;
        if (k!=HY4_LATENT) throw std::runtime_error("KV latent width");
        auto eye=gpu.allocateBuffer(4ull*k*k,BufferStorage::Shared,"KV identity");
        auto values=static_cast<float *>(eye.contents());
        std::fill_n(values,k*k,0.f);
        for (uint32_t i=0;i<k;++i) values[i*k+i]=1;
        // Decoding the basis columns once at startup must be independent
        // of the prefill tile selected for user prompts.
        auto policy=metal::WeightPolicy::select(gpu.capabilities(),false);
        auto block=std::min(tileRows,policy.stripRows);
        auto y=gpu.allocateBuffer(4ull*block*n,BufferStorage::Private,"KV columns");
        p.weights=gpu.allocateBuffer(2ull*k*n,BufferStorage::Private,"absorbed KV");
        CommandGraph graph;
        for (uint32_t i=0;i<k;i+=block) {
            auto r=std::min(k-i,block);
            products.linear(graph,*p.encoded,gpu.view(eye,4ull*k*i,4ull*k*r),y,r);
            graph.add("f4s_transpose",{y,p.weights},std::array<uint32_t,4>{n,k,i,0},
                      {(n+255)/256,r,1});
        }
        auto ticket=gpu.submitCommandAsync(graph.command());
        (void)ticket.wait();
        // Keep the original panels for the Apple9 verification products. Prefill still
        // uses the expanded weights, so both allocations enter admission.
        const auto &a=*p.encoded->matrix;
        if (!policy.directKV || !p1Arithmetic() ||
            k!=512 || n%896 || a.n!=96 || a.blockIn!=128 || a.blockOut!=128 ||
            a.stagger || a.mixGroup || a.scaleGroup || a.mask!=0x8f808f80)
            p.encoded.reset();
    };
    auto hyper=[&](const std::string &base) {
        return Hy4HyperWeights{fp(base+"fn"),fp(base+"base"),fp(base+"scale")};
    };
    auto attention=[&](Hy4AttentionWeights &a,const std::string &att,uint32_t i) {
        a.queryA=proj(att+"q_a_proj"); a.queryB=proj(att+"q_b_proj");
        a.queryNorm=fp(att+"q_a_layernorm.weight");
        a.kvA=proj(att+"kv_a_proj_with_mqa"); a.kvB=proj(att+"kv_b_proj");
        if (a.kvB.outputs!=l.queryHeads(i)*HY4_KV_B_ROWS) throw std::runtime_error("KV layout");
        absorb(a.kvB);
        a.kvNorm=fp(att+"kv_a_layernorm.weight");
        a.gate=proj(att+"linear_gate"); a.output=proj(att+"o_proj");
        a.postNorm=fp(att+"post_proj_norm.weight"); a.sinks=fp(att+"learnable_sink_param");
    };
    head=hyper("model.hc_head.hc_head_");
    finalNorm=fp("model.norm.weight");
    lmHead=proj("lm_head");
    embedding=proj("model.embed_tokens");
    for (uint32_t i=0;i<l.layers;++i) {
        auto prefix="model.layers."+std::to_string(i)+".";
        auto &w=layers.emplace_back();
        w.inputNorm=fp(prefix+"input_layernorm.weight");
        w.postAttentionNorm=fp(prefix+"post_attention_layernorm.weight");
        w.attentionHyper=hyper(prefix+"hc_attn_layer.hc_pre.hc_");
        w.ffnHyper=hyper(prefix+"hc_mlp_layer.hc_pre.hc_");
        auto &a=w.attention;
        auto att=prefix+"self_attn.";
        attention(a,att,i);
        if (l.sparse(i)) {
            auto &x=a.indexer.emplace();
            auto b=att+"compressed_indexer.";
            x.tokenKey=proj(b+"token_key_projection"); x.query=proj(b+"query_projection");
            x.tokenKeyNorm=fp(b+"token_key_norm.weight"); x.headWeight=proj(b+"head_weight_projection");
            x.keyValue=fp(b+"key_value_projection.weight"); x.keyGate=fp(b+"key_gate_projection.weight");
            x.positions=fp(b+"intra_group_ape"); x.keyNorm=fp(b+"key_norm.weight");
        }
        auto &f=w.ffn;
        auto mlp=prefix+"mlp.";
        f.dense=!m.experts.contains(i);
        auto b=f.dense?mlp:mlp+"shared_experts.";
        f.gate=proj(b+"gate_proj"); f.up=proj(b+"up_proj"); f.down=proj(b+"down_proj");
        f.postNorm=fp(mlp+(f.dense?"post_fc2_norm.weight":"combine_output_norm.weight"));
        if (!f.dense) {
            f.router=proj(mlp+"gate"); f.routerBias=fp(mlp+"gate.e_score_correction_bias");
            // Match Sushi hy4cd.maskedBias before top-k, including any
            // experts restored by the overlay in the merged directory.
            auto &records=m.experts.at(i).records;
            auto *bias=static_cast<float *>(f.routerBias.contents());
            uint32_t kept=0;
            for (size_t j=0;j<records.size();++j) {
                if (records[j]) ++kept;
                else bias[j]=-10000.f;
            }
            if (kept<l.expertsPerToken) throw std::runtime_error("insufficient live experts");
            f.routedDown=proj(mlp+"routed_expert_down_proj");
            f.routedUp=proj(mlp+"routed_expert_up_proj");
        }
        if (l.tokenHistory(i)) {
            auto &e=w.tokenHistory.emplace();
            auto base=prefix+splash::hy4::historyModule+"_layer.";
            for (uint32_t j=0;j<e.keys.size();++j) e.keys[j]=proj(base+"key_projs."+std::to_string(j));
            e.value=proj(base+"value_proj");
            e.headNorms=fp(base+"lookup_per_head_norms.",HY4_TOKEN_HISTORY_HEADS,".weight");
            e.keyNorms=fp(base+"norm_key.",HY4_STREAMS,".weight");
            e.queryNorms=fp(base+"norm_query.",HY4_STREAMS,".weight");
            e.perHcScales=fp(base+"unified_per_hc_scales.",HY4_STREAMS);
            e.preGamma=fp(base+"unified_pre_gamma");
            auto &t=m.tensors.at(base+"lookup_table");
            if (t.dtype!="I32" || t.bytes%4) throw std::runtime_error("TokenHistory normalization");
            e.lookup.resize(t.bytes/4);
            t.read(0,{reinterpret_cast<uint8_t *>(e.lookup.data()),size_t(t.bytes)});
        }
    }
    const auto beforeDraft=gpu.memoryStats().allocatedBytes;
    if (d.draftBlock) {
        const std::string base="model.dfly_layers.";
        auto mlp=[&](Hy4FfnWeights &f,const std::string &stem){
            f.gate=proj(stem+"gate_proj"); f.up=proj(stem+"up_proj"); f.down=proj(stem+"down_proj");
            if (f.gate.outputs>l.intermediateSize || f.gate.outputs!=f.up.outputs || f.down.inputs!=f.gate.outputs)
                throw std::invalid_argument("DFly2 intermediate geometry");
        };
        draft.block=d.draftBlock;
        draft.mask=d.draftMask;
        for (auto target:d.draftTargets) {
            auto prefix=base+std::to_string(draft.layers.size())+".";
            auto &layer=draft.layers.emplace_back();
            layer.target=target;
            attention(layer.attention,prefix+"self_attn.",target);
            layer.inputNorm=fp(prefix+"input_layernorm.weight");
            layer.postNorm=fp(prefix+"post_attention_layernorm.weight");
            mlp(layer.mlp,prefix+"mlp.");
        }
        draft.fusion=proj(base+"mtp_fusion.eh_proj");
        draft.eNorm=fp(base+"mtp_fusion.enorm.weight");
        draft.hNorm=fp(base+"mtp_fusion.hnorm.weight");
        draft.gate=fp(base+"mtp_fusion.gate");
        draft.embedNorm=fp(base+"hidden_correction.embed_norm.weight");
        draft.hiddenNorm=fp(base+"hidden_correction.hidden_norm.weight");
        mlp(draft.correction,base+"hidden_correction.");
        draft.finalNorm=fp(base+"final_norm.weight");
        draft.confidence=proj(base+"confidence_head.proj");
        if (draft.confidence.inputs!=l.hiddenSize || draft.confidence.outputs!=1 ||
            !draft.confidence.bias || draft.confidence.bias.sizeBytes()!=2)
            throw std::runtime_error("invalid DFly2 confidence head");
    }
    std::fprintf(stderr,"MEASURED allocation draft_weights %llu\n",
                 static_cast<unsigned long long>(gpu.memoryStats().allocatedBytes-beforeDraft));
    for (auto &file:m.files) file->checkUnchanged();
}
} // namespace splash::hy4
