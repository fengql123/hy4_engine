#pragma once

#include "cache/ExpertCache.hpp"
#include "cache/RouteRecorder.hpp"
#include "format/Manifest.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ElasticPool.hpp"
#include "model/WeightMemory.hpp"
#include "model/SsdReaders.hpp"
#include <cstdlib>
#include <span>
#include <string_view>

namespace splash::prefetch {

// Where an expert's record is in its file, and the slot that takes it. Slots begin and end on the drive's blocks and
// keep the record's place in its first one: a read of whole blocks goes straight from the drive to the slot, any other
// through the page cache.
struct Record {
    static constexpr uint64_t block=4096;
    std::shared_ptr<const model::WeightSource> file;
    uint64_t offset{};
    size_t bytes{};
    size_t lead() const {return offset%block;}
    size_t slotBytes() const {return bytes?(bytes+lead()+block-1)/block*block:0;}
};
struct StorePlan {
    std::vector<uint32_t> sizes;
    std::vector<uint64_t> chunks;
    uint32_t largest{};
    uint64_t fixedBytes{}, floorBytes{}, capBytes{};
    static StorePlan make(const format::Manifest &,uint64_t cap,uint64_t maxBuffer);
};
struct LayerBuffers {
    metal::MetalBuffer descriptors, items, addresses;
};
// Bytes, but for the last two lines. A routed expert (demand) was resident before its layer's forecast (hit), was read
// ahead (used; ready: had landed by then) or is read now, a miss. speculative: every read ahead, routed or not.
struct StoreCounters {
    uint64_t demand{}, hit{}, read{}, speculative{}, used{}, ready{};
    uint64_t misses{}, inTime{}, late{}, evictions{}, retries{};
    uint64_t routedMacs{};
};

// Single writer at a graph host step. Only state() may overlap a load.
// Growth and release run between commands under the engine's governor.
class ExpertStore final : public model::ElasticPool,public model::WeightMemory {
public:
    ExpertStore(metal::MetalBackend &,model::SsdReaders &,const format::Manifest &,
                StorePlan,bool retain=true);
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
        double begin{}, end{};
        uint32_t layer{};
        double returned{},resumed{};
    };
    bool ledger=std::getenv("HY4_LEDGER")!=nullptr;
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
    // Between commands, while the engine has nothing to do: reads experts into the places that are still empty (after a
    // start, a restore or growth), some at a time, so that the next prompt finds them. `wake` is called once those have
    // landed, on a reader's thread, for the next call. Nothing is evicted for it, and a step that needs one of them while it
    // is still being read waits for it.
    void fill(const std::function<void()> &wake);
    model::SsdReaders &ssdReaders() const noexcept {return readers;}
    // While layer - 1 computes, or while route() waits for its experts: starts the reads of the experts of `layer` that are
    // not resident, each straight into its slot, those the forecast names (ids, weights: route() of the rows on the
    // streams before `layer`; in a prompt those it names twice) by the weight they carry; without a forecast every one, as
    // a prompt chunk of many rows routes them all.
    void readAhead(uint32_t layer,std::span<const uint32_t> ids={},std::span<const float> weights={});
    // Returns once every expert of ids is in its slot, its address in the layer's table. `beside`, called if some are
    // and some are not, sees the addresses of the first while the others are read (0). It must join its GPU work before
    // it returns. `meanwhile`, called next if some still have not landed, is work that would else follow the route.
    void route(uint32_t layer,std::span<const uint32_t> ids,const std::function<void()> &beside={},
               const std::function<void()> &meanwhile={});
    // A prompt's layer load in two halves. The first gives every routed expert its slot and starts the reads of those
    // missing: buffers(layer).addresses then holds the resident ones, 0 for the rest. The second returns once all are
    // there. The GPU may use the resident ones in between; what runs after the second half finds all of them in
    // loadAddresses(), which nothing uses before it. The layer's own table takes the rest up at the next host step
    // the GPU waits for: a line of it that the GPU reads is not written.
    void routeBegin(uint32_t layer,std::span<const uint32_t> ids);
    void routeEnd(uint32_t layer);
    const metal::MetalBuffer &loadAddresses() const {return loadTable;}
    // The experts that the last load of `layer` routed, each once.
    std::span<const uint32_t> routed(uint32_t layer) const {return trace.at(layer);}
    void commit(uint32_t tokens,::hy4::RouteRecorder *recorder=nullptr,uint32_t end=0);
    bool released() const noexcept override { return live.load()==0; }
    void release() override;
    bool restore(const metal::AllocationAdmission &) override;
    StoreCounters counters() const;
    // Committed on the engine thread. Control-plane reads may run during
    // a subsequent routed command without observing partially filled slots.
    StoreCounters completed() const {return published;}
    StoreCounters decodeBytes() const {return decoded;}
    // At startup the governor has admitted whole layers up to its current
    // limit. Subdivide only the next unit, so growing KV can reclaim the
    // extra space one extent at a time. All new units still need admission.
    bool fitGrowth(uint64_t room,uint64_t extentBytes) {
        const uint64_t available=room&~uint64_t(16383);
        const uint64_t nextBytes=pool.nextGrowth();
        if (available<plan.largest || available>=nextBytes) return false;
        const uint64_t unit=(std::max<uint64_t>(plan.largest,extentBytes)+16383)&~uint64_t(16383);
        std::vector<uint64_t> parts;
        auto left=available;
        while (left>=unit+plan.largest) {
            parts.push_back(unit);
            left-=unit;
        }
        parts.insert(parts.begin(),left);
        parts.push_back(nextBytes-available);
        const auto at=pool.liveChunks();
        chunks.reserve(plan.chunks.size()+parts.size()-1);
        plan.chunks.reserve(plan.chunks.size()+parts.size()-1);
        pool.splitGrowth(parts);
        plan.chunks[at]=parts.front();
        plan.chunks.insert(plan.chunks.begin()+at+1,parts.begin()+1,parts.end());
        return true;
    }
    model::PoolState state() const override;
    uint64_t release(uint64_t bytes) override;
    metal::AllocationResult grow(const metal::AllocationAdmission &) override;
private:
    using Pool=::hy4::ExpertCache;
    metal::MetalBackend &gpu;
    model::SsdReaders &readers;
    const format::Manifest &file;
    StorePlan plan;
    Pool pool;
    std::vector<float> scores;
    // Pins the experts of ids, makes them all resident but for their reads, and leaves those missing in `pending`;
    // `absent`: these and those whose read ahead has yet to land.
    void admit(uint32_t layer,std::span<const uint32_t> ids);
    size_t absent{};
    std::vector<uint32_t> names;
    // Reads into slots, oldest first: those of a layer's missing experts, and those ahead for the next layer
    // (readAhead). The layer reads ahead were started for ends them: what no reader took yet gives its slot back, and
    // what it did not route may still land later (settle), its slot reserved until then.
    struct Loading {
        struct Read { uint32_t expert; Record request; std::span<uint8_t> out; size_t bytes; };
        uint32_t layer{};
        std::vector<Read> reads;
        std::vector<uint8_t> open; // whether the read still holds a slot to publish
        size_t parts{1}; // the tasks that make up a read
        std::shared_ptr<model::SsdReaders::Batch> batch;
        bool ended(size_t read) const;
        bool failed(size_t read) const;
        void await(size_t read) const;
    };
    std::vector<std::shared_ptr<Loading>> loading;
    // The reads of the layer between its two halves (routeBegin), if any.
    std::shared_ptr<Loading> awaited;
    Loading::Read readInto(uint32_t layer,uint32_t e);
    std::shared_ptr<Loading> load(uint32_t layer,std::vector<Loading::Read> reads,unsigned atOnce,size_t parts=1,
                                  const std::function<void()> &landed={});
    // How many of the parts of the layers' experts fill() went through.
    uint32_t filled{};
    // The two halves of a load: slots for all and the reads of those missing begun; all of them there.
    void begin(uint32_t layer,std::span<const uint32_t> ids);
    void end(uint32_t layer);
    // The layer whose own address table the GPU may be reading: what was read for it is not published yet.
    uint32_t running{};
    // The experts of aheadLayer read ahead for it, which are no hits.
    std::vector<uint8_t> aheadMark;
    uint32_t aheadLayer{};
    uint32_t waiting{}; // the layer between begin() and end(), 0 for none
    void haltAhead();
    // Whether every expert `layer` routed has landed; awaitRouted waits for those that have not.
    bool landed(uint32_t layer) const;
    void awaitRouted(uint32_t layer);
    // Publishes the slots of the reads that landed, gives back those that failed; `all`: once every read taken ended.
    void settle(bool all);
    void settle(Loading &,size_t read);
    std::vector<metal::MetalBuffer> chunks;
    std::vector<LayerBuffers> tables;
    metal::MetalBuffer loadTable;
    std::vector<std::vector<uint32_t>> trace;
    std::vector<uint32_t> pending;
    std::vector<uint32_t> seen; // the tokens of this layer load that picked each expert
    std::atomic<size_t> live{};
    StoreCounters counts,published,decoded,base;
    uint64_t step{};
    uint32_t rows{}, next{}, first{1};
    // The end of a prompt pass, whose read-ahead of that layer may still
    // run: the command's next pass keeps it, any other step ends it first.
    uint32_t heldEnd{};
    bool decode{}, newPrompt{}, warmup{}, retain;
    bool countWork=std::getenv("HY4_DISPATCH_PROFILE")!=nullptr;
    Record record(uint32_t layer,uint32_t e) const;
    uint64_t *addresses(uint32_t layer) const;
    uint64_t slotAddress(uint32_t layer,uint32_t e) const;
    void evict(uint32_t block,uint32_t e) noexcept;
    void publish();
    void allocate();
};
} // namespace splash::prefetch
