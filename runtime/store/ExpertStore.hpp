#pragma once

#include "cache/ExpertCache.hpp"
#include "cache/SizePools.hpp"
#include "cache/RouteRecorder.hpp"
#include "format/Manifest.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ElasticPool.hpp"
#include "model/WeightMemory.hpp"
#include "model/SsdReaders.hpp"
#include <cstdlib>
#include <optional>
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
// Which cache holds the experts (HY4_EXPERT_CACHE): ours; `arc`: ours with ARC's order; `splash`: Splash 1.7.3's, a pool
// per record size (cache/SizePools.hpp). The last two are baselines for measurements.
enum class CachePolicy : uint8_t { Cost, Arc, Splash };
CachePolicy cachePolicy();

// One of the two caches behind one interface.
class ExpertPlaces {
public:
    using Id=::hy4::ExpertCache::Id;
    using Bytes=::hy4::ExpertCache::Bytes;
    using Placement=::hy4::ExpertCache::Placement;
    static constexpr Id none=::hy4::ExpertCache::none;
    ExpertPlaces(std::span<const Id> sizes,Id width,std::span<const Bytes> chunks) {
        if (cachePolicy()==CachePolicy::Splash) pools.emplace(sizes,width,chunks);
        else one.emplace(sizes,width,chunks,1,cachePolicy()==CachePolicy::Arc);
    }
    template<class F> decltype(auto) with(F &&f) {return pools?f(*pools):f(*one);}
    template<class F> decltype(auto) with(F &&f) const {return pools?f(*pools):f(*one);}
    Id lookup(Id b,Id e) const {return with([&](auto &p){return p.lookup(b,e);});}
    auto address(Id i) const {return with([&](auto &p){return p.address(i);});}
    Id liveChunks() const {return with([](auto &p){return p.liveChunks();});}
    Bytes nextGrowth() const {return with([](auto &p){return p.nextGrowth();});}
    Bytes nextRelease() const {return with([](auto &p){return p.nextRelease();});}
    auto stats() const {return with([](auto &p){return p.stats();});}
    void reset() {with([](auto &p){p.reset();});}
    bool grow() {return with([](auto &p){return p.grow();});}
    void plan(std::span<const Bytes> growth,Id floor) {with([&](auto &p){p.plan(growth,floor);});}
    template<class E> Bytes shrink(E &&e) {return with([&](auto &p){return p.shrink(e);});}
    void beginStep(bool decode,Id rows,bool resumed) {with([&](auto &p){p.beginStep(decode,rows,resumed);});}
    void beginLayer(Id b,std::span<const Id> experts,std::span<const Id> picks) {with([&](auto &p){p.beginLayer(b,experts,picks);});}
    template<class E> std::span<const Placement> admit(E &&e) {return with([&](auto &p){return p.admit(e);});}
    template<class E> std::span<const Placement> retryCold(E &&e) {return with([&](auto &p){return p.retryCold(e);});}
    template<class E> Id placeAhead(Id b,Id x,E &&e) {return with([&](auto &p){return p.placeAhead(b,x,e);});}
    Id placeFree(Id b,Id e) {return with([&](auto &p){return p.placeFree(b,e);});}
    void landed(Id b,Id e) {with([&](auto &p){p.landed(b,e);});}
    void discard(Id b,Id e) {with([&](auto &p){p.discard(b,e);});}
    void prior(std::span<const double> shares) {if (one) one->prior(shares);}
    // Layers in turn, with our cache alone.
    void turn(Id from,Id end,Id until,Id stop) {if (one) one->turn(from,end,until,stop);}
    void noTurns() {if (one) one->noTurns();}
    double worth(Id b,Id e) {return one ? one->worth(b,e) : 0;}
    template<class E> Id placeBetter(Id b,Id x,E &&e) {return one ? one->placeBetter(b,x,e) : none;}
private:
    std::optional<::hy4::ExpertCache> one;
    std::optional<::hy4::SizePools> pools;
};
// The store's memory. The first chunk holds the largest layer's experts, the least a store can work with (leastBytes), and
// no later chunk is larger. The first floorChunks chunks, floorBytes in all, are given back only with the whole store
// (release()), and capBytes is the most it takes. allBytes would hold every expert.
struct StorePlan {
    std::vector<uint32_t> sizes;
    std::vector<uint64_t> chunks;
    uint32_t largest{};
    size_t floorChunks{1};
    uint64_t fixedBytes{}, allBytes{}, leastBytes{}, floorBytes{}, capBytes{};
    static StorePlan make(const format::Manifest &,uint64_t cap,uint64_t maxBuffer);
    // The plan with another cap and floor. Up to the floor the chunks are as large as the first, above it at most
    // Splash's elastic chunk (model::kExpertElasticChunkBytes): KV that needs memory takes it back a chunk at a time.
    void bound(uint64_t cap,uint64_t floor);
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
    // Experts routed, those completely in memory when their layer needed them (in the cache, or read ahead and landed),
    // and the time the pass then stood still for the others.
    uint64_t experts{}, inMemory{};
    double waitSeconds{};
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
    const format::Manifest &manifest() const { return file; }
    // Routing penalty: whether expert e of the routed layer has a record (a masked expert has none and costs nothing).
    bool present(uint32_t layer,uint32_t e) const {
        auto found=file.experts.find(layer);
        return found!=file.experts.end() && e<found->second.records.size() && static_cast<bool>(found->second.records[e]);
    }
    std::vector<metal::MetalBuffer> writes() const {
        auto result=chunks;
        for (auto &table:tables) if (table.addresses) result.push_back(table.addresses);
        result.push_back(awayTable);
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
    void beginStep(bool decode,bool newPrompt,uint32_t rows,bool warmup=false,uint32_t first=1) {
        beginStep(decode,newPrompt,rows,warmup,first,std::nullopt);
    }
    // Blocks of a prompt's rows that go through the layers up to `end` one after the other. Each block's way through them is a step: the experts of the
    // layers stay until the last block has used them. more: whether the prompt goes on when all its blocks are through the last layer.
    struct Turn {uint32_t end{},block{},blocks{1}; bool more{};};
    void beginStep(bool decode,bool newPrompt,uint32_t rows,bool warmup,uint32_t first,std::optional<Turn>);
    // After each load of such a step: reads what is missing of the layers to come, in the order of their turns. When the prompt will need nothing more,
    // the drive's time is the answer's: the experts that the prompt's tokens picked most take the places of those that the last layers leave.
    void readAhead();
    // The prompt was given up between two steps: nothing is read or kept for it any more.
    void endTurns();
    // Between commands, while the engine has nothing to do: reads experts into the places that are still empty (after a
    // start, a restore or growth), some at a time, so that the next prompt finds them. `wake` is called once those have
    // landed, on a reader's thread, for the next call. Nothing is evicted for it, and a step that needs one of them while it
    // is still being read waits for it.
    // The order: the experts picked most often in the calibration text for their size first, where a file of counts gives
    // them (HY4_EXPERT_USAGE: one line a layer, a count an expert); else by layer and number.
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
    // For the routing penalty: [layer][expert], 1 while an expert that has a record is not in memory. The end of its read
    // changes that at once, on the reader's thread, while the layer's addresses wait for the next host step: a router
    // counts as here what was read ahead for its layer up to that moment.
    const metal::MetalBuffer &away() const {return awayTable;}
    // Between commands: whether every expert is in memory. None leaves before the next command ends, as one leaves only
    // for the read of another or between commands, so that command needs nothing of what serves loading.
    bool holdsAll();
    // Whether the last load missed any of its experts.
    bool missed() const {return absent;}
    // For the processor: the record of an expert that the last load routed, which stays there until the next layer's; before routeEnd only
    // those are complete that have an address in buffers(layer). On the thread of the host steps.
    const uint8_t *bytes(uint32_t layer,uint32_t e) const;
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
    uint64_t decodeTokens() const {return decodedTokens;}
    // Once, before the first command and with the first chunk alone: the cap and the floor of the engine's memory plan
    // (engine::planStreamedMemory), known when everything else is in memory.
    void bound(uint64_t cap,uint64_t floor);
    model::PoolState state() const override;
    uint64_t release(uint64_t bytes) override;
    metal::AllocationResult grow(const metal::AllocationAdmission &) override;
private:
    using Pool=ExpertPlaces;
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
        bool turn{}; // read ahead for a layer's turn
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
    // How many of the experts of fillOrder (layer - 1, expert) fill() went through.
    uint32_t filled{};
    std::vector<std::pair<uint32_t,uint32_t>> fillOrder;
    void orderFill();
    // The two halves of a load: slots for all and the reads of those missing begun; all of them there.
    void begin(uint32_t layer,std::span<const uint32_t> ids);
    void end(uint32_t layer);
    // The layer whose own address table the GPU may be reading: what was read for it is not published yet.
    uint32_t running{};
    // The experts of aheadLayer read ahead for it, which are no hits.
    std::vector<uint8_t> aheadMark;
    uint32_t aheadLayer{};
    void haltAhead();
    // The same of layers in turn, [layer - 1][expert]; the reads of one layer, or of all, are given up.
    std::vector<uint8_t> turnMark;
    void haltTurns(uint32_t layer=0);
    // Gives back the slots of the reads that no reader has taken yet.
    void halt(Loading &);
    std::optional<Turn> turn;
    bool inTurns{};
    // How many layers beyond those of a pass are read ahead: the first ones are small, and the drive needs the time they take for the larger ones.
    static constexpr uint32_t turnsAhead=10;
    // Tells the cache which layers' turn it is, [from, end), and which are read ahead for theirs; past the last layer the next round begins.
    void setTurn(uint32_t from,uint32_t end);
    uint32_t aheadUntil{}; // the end of the layers that are read ahead
    // Decode steps since the last of a prompt: after as many as `patience` the prompt is held up, and the store serves them alone.
    uint32_t others{};
    static constexpr uint32_t patience=32;
    double stoodFrom{}; // s: when route() began what it does meanwhile, during which the pass already stands still
    uint32_t waiting{}; // the layer between begin() and end(), 0 for none
    // Whether every expert `layer` routed has landed; awaitRouted waits for those that have not.
    bool landed(uint32_t layer) const;
    void awaitRouted(uint32_t layer);
    // Publishes the slots of the reads that landed, gives back those that failed; `all`: once every read taken ended.
    void settle(bool all);
    void settle(Loading &,size_t read);
    std::vector<metal::MetalBuffer> chunks;
    std::vector<LayerBuffers> tables;
    metal::MetalBuffer loadTable, awayTable;
    size_t existing{},here{}; // the experts that have a record, and those of them that have an address
    std::vector<std::vector<uint32_t>> trace;
    std::vector<uint32_t> pending;
    std::vector<uint32_t> seen; // the tokens of this layer load that picked each expert
    std::atomic<size_t> live{};
    StoreCounters counts,published,decoded,base;
    uint64_t decodedTokens{};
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
    uint32_t *awayOf(uint32_t layer) const;
    // An expert's address and what the routing penalty knows of it, as it leaves.
    void forget(uint32_t layer,uint32_t e) noexcept;
    void evict(uint32_t block,uint32_t e) noexcept;
    void publish();
    void allocate();
};
} // namespace splash::prefetch
