#pragma once

#include "cache/ExpertCache.hpp"
#include "cache/RouteRecorder.hpp"
#include "format/Manifest.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ElasticPool.hpp"
#include "model/WeightMemory.hpp"
#include "model/SsdReaders.hpp"
#include "store/ReadStream.hpp"
#include <cstdlib>
#include <span>
#include <string_view>

namespace splash::prefetch {

struct StorePlan {
    std::vector<uint32_t> sizes;
    std::vector<uint64_t> chunks;
    uint32_t largest{}, places{}, slotBlock=1;
    uint64_t fixedBytes{}, floorBytes{}, capBytes{};
    static StorePlan make(const format::Manifest &,uint64_t cap,uint64_t maxBuffer,uint32_t places);
};
struct LayerBuffers {
    metal::MetalBuffer descriptors, items, addresses;
};
struct StoreCounters {
    uint64_t demand{}, hit{}, read{}, staged{}, misses{}, evictions{}, retries{};
    uint64_t routedMacs{};
    uint64_t speculative{},ready{},direct{},used{};
};

// Single writer at a graph host step. Only state() may overlap a load.
// Growth and release run between commands under the engine's governor.
class ExpertStore final : public model::ElasticPool,public model::WeightMemory {
public:
    ExpertStore(metal::MetalBackend &,model::SsdReaders &,const format::Manifest &,
                StorePlan,Config config=Config::environment(),bool retain=true);
    ~ExpertStore() override;
    static constexpr uint32_t cycleRows=32; // Splash staging policy
    const LayerBuffers &buffers(uint32_t layer) const { return tables.at(layer); }
    // Routing penalty: whether expert e of the routed layer has a record (a masked expert has none and costs nothing).
    bool present(uint32_t layer,uint32_t e) const {
        auto found=file.experts.find(layer);
        return found!=file.experts.end() && e<found->second.records.size() && static_cast<bool>(found->second.records[e]);
    }
    std::vector<metal::MetalBuffer> writes() const {
        auto result=chunks;
        for (auto &table:tables) if (table.addresses) result.push_back(table.addresses);
        return result;
    }
    struct Miss {
        double begin{}, end{}, copyStart{}, copyEnd{}, worker{}, copies{};
        uint32_t layer{};
        double returned{},resumed{};
    };
    bool ledger=std::getenv("HY4_LEDGER")!=nullptr;
    // HY4_AHEAD_ADAPT=1, default off: learned read-ahead depth (AheadAdapt.hpp). The runtime reports each
    // decode pass's store stall (aheadPass); the forecast reads a ranked proposal only while AheadAdapt::read agrees.
    bool adapting() const { return adapt!=nullptr; }
    void aheadPass(double stallMs);
    std::vector<Miss> waits;
    std::vector<metal::HostStepTiming> hostSteps;
    void annotate(uint32_t layer,const metal::HostStepTiming &t) {
        hostSteps.push_back(t);
        for (auto &m:waits) if (m.layer==layer) {
            m.returned=t.returned;
            m.resumed=t.returned+t.resumeSeconds;
            break;
        }
    }
    // A step routes layers [first, end) in order: every routed layer for a
    // whole command, or one layer range of a prefill command that runs in
    // passes (BatchPlan::passes); commit names the end it reached.
    void beginStep(bool decode,bool newPrompt,uint32_t rows,bool warmup=false,uint32_t first=1);
    void prime(const std::filesystem::path &);
    void captureRows() { rowTrace.resize(trace.size()); }
    model::SsdReaders &ssdReaders() const noexcept {return readers;}
    void guess(uint32_t layer,std::span<const uint32_t> ids,uint32_t depth,bool sure=false);
    void predict(uint32_t layer,std::span<const uint32_t> ids,std::span<const float> weights,
                 std::span<const float> logits,std::span<const float> bias,bool sure=false);
    void readBlockAhead(uint32_t layer);
    // The callback sees the pinned resident addresses while the missing
    // slots are being read. It must join its GPU work before returning.
    void route(uint32_t layer,std::span<const uint32_t> ids,
               const std::function<void()> &runAhead={});
    bool canRunAhead() const {return stream.streamed();}
    void commit(uint32_t tokens,::hy4::RouteRecorder *recorder=nullptr,uint32_t end=0);
    bool released() const noexcept override { return live.load()==0; }
    void release() override;
    bool restore(const metal::AllocationAdmission &) override;
    StoreCounters counters() const;
    // Committed on the engine thread. Control-plane reads may run during
    // a subsequent routed command without observing partially filled slots.
    StoreCounters completed() const {return published;}
    StoreCounters decodeBytes() const {return decoded;}
    model::PoolState state() const override;
    uint64_t release(uint64_t bytes) override;
    metal::AllocationResult grow(const metal::AllocationAdmission &) override;
private:
    using Pool=::hy4::ExpertCache;
    metal::MetalBackend &gpu;
    model::SsdReaders &readers;
    const format::Manifest &file;
    const StorePlan plan;
    Pool pool;
    ReadStream stream;
    std::shared_ptr<model::SsdReaders::Batch> batch;
    std::vector<float> scores,margins;
    struct ForecastTotals { uint64_t count{},hit{},bytes{},used{}; };
    std::array<std::array<ForecastTotals,16>,2> calibration{};
    uint32_t forecastLayer{};
    bool collect=std::getenv("HY4_FORECAST_STATS")!=nullptr;
    double marginFloor=-1,historyFloor=INFINITY;
    uint64_t budget=UINT64_MAX,remaining=0;
    void accountForecast(uint32_t layer);
    std::vector<uint8_t> frequent;
    std::vector<uint32_t> names;
    void startAhead();
    void stopAhead();
    // Hy4: a long prompt chunk's next-layer experts read straight
    // into free store slots (ExpertCache::placeAhead) while this layer
    // computes, beyond the staging places. HY4_PREFILL_DIRECT=0 turns it off.
    struct DirectRead { uint32_t expert; Record request; std::span<uint8_t> out; uint64_t bytes; };
    bool directAhead=!std::getenv("HY4_PREFILL_DIRECT") || std::string_view(std::getenv("HY4_PREFILL_DIRECT"))!="0";
    // when no free slot fits, read-ahead takes the recycler's
    // next prompt-entry victims. On by default: TTFT -2.4 s at
    // 8,192 and -7.4 s at 32,768 against at most 1.5% of warm decode.
    // HY4_PREFILL_DIRECT_EVICT=0 turns it off.
    bool directEvict=!std::getenv("HY4_PREFILL_DIRECT_EVICT") ||
                     std::string_view(std::getenv("HY4_PREFILL_DIRECT_EVICT"))!="0";
    // on by default (stall 2.44 against 3.05 s); HY4_PROMPT_NEXT_GUARD=0 turns it off.
    bool promptGuard=!std::getenv("HY4_PROMPT_NEXT_GUARD") ||
                     std::string_view(std::getenv("HY4_PROMPT_NEXT_GUARD"))!="0";
    std::shared_ptr<model::SsdReaders::Batch> direct;
    std::vector<DirectRead> directReads;
    std::vector<uint8_t> directMark;
    uint32_t directLayer{},markLayer{};
    // Waits for (use) or stops the direct reads, publishes the slots that
    // landed and gives back the others.
    void finishDirect(bool use);
    std::vector<metal::MetalBuffer> chunks;
    std::vector<LayerBuffers> tables;
    std::vector<std::vector<uint32_t>> trace,rowTrace;
    std::vector<uint32_t> pending;
    std::vector<uint8_t> seen;
    std::atomic<size_t> live{};
    StoreCounters counts,published,decoded,base;
    uint64_t step{};
    uint32_t rows{}, next{}, first{1};
    // The end of a prompt pass whose forecast or read-ahead of that layer
    // may still be in the stream: the command's next pass keeps it, any
    // other step drops it first.
    uint32_t heldEnd{};
    bool decode{}, newPrompt{}, warmup{}, retain;
    bool speculativeReads{};
    bool countWork=std::getenv("HY4_DISPATCH_PROFILE")!=nullptr;
    // STALL (HY4_STALL_LOG=1, diagnostic only): per decode pass, each miss by
    // what the stream held for it (ReadStream::Found), whether this pass
    // forecast it, whether it was evicted in the last 3 steps; split layers.
    struct StallPass {
        uint64_t miss{}, kind[4]{}, dropped{}, recent{}, layers{}, split{}, widest{};
        double lead{}, age{}, lateAge{};
    };
    const bool stallLog=std::getenv("HY4_STALL_LOG")!=nullptr;
    StallPass stallPass;
    uint64_t stallEvictions{};
    std::vector<uint64_t> predictedAt,evictedAt;
    size_t stallIndex(uint32_t layer,uint32_t e) const { return size_t(layer)*seen.size()+e; }
    Record record(uint32_t layer,uint32_t e) const;
    std::unique_ptr<AheadAdapt> adapt;
    uint64_t *addresses(uint32_t layer) const;
    void evict(uint32_t block,uint32_t e) noexcept;
    void publish();
    void allocate();
};
} // namespace splash::prefetch
