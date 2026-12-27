#include "store/ExpertStore.hpp"
#include <cstring>
#include "AwakeClock.hpp"
#include <numeric>

namespace splash::prefetch {
using metal::BufferStorage;
using metal::BufferReach;

StorePlan StorePlan::make(const format::Manifest &m,uint64_t cap,uint64_t maxBuffer) {
    auto page=[](uint64_t n){return (n+16383)&~uint64_t(16383);};
    StorePlan p;
    auto slot=[&](const auto &r) {
        auto n=Record{{},r.offset,r.size}.slotBytes();
        if (n>UINT32_MAX) throw std::invalid_argument("expert slot too large");
        return uint32_t(n);
    };
    uint64_t total=0;
    for (auto &[i,l]:m.experts) {
        uint64_t bytes=0;
        for (auto &r:l.records) {
            p.sizes.push_back(slot(r));
            p.largest=std::max(p.largest,r.size);
            bytes+=p.sizes.back();
        }
        p.floorBytes=std::max(p.floorBytes,page(bytes));
        p.fixedBytes+=page(l.desc.size()*sizeof(format::ExpertDescriptor))+
                      page(l.items.size()*sizeof(format::Pair))+page(l.records.size()*8);
        total+=bytes;
    }
    if (!p.largest || maxBuffer<p.floorBytes || cap<p.floorBytes)
        throw std::invalid_argument("one complete layer must fit in the expert floor");
    p.chunks.push_back(p.floorBytes);
    p.capBytes=p.floorBytes;
    auto target=std::min(page(total),cap&~uint64_t(16383));
    // A complete layer is also an upper bound on the growth quantum.
    while (target-p.capBytes>=p.largest) {
        auto n=std::min(target-p.capBytes,p.floorBytes);
        p.chunks.push_back(n);
        p.capBytes+=n;
    }
    return p;
}

ExpertStore::ExpertStore(metal::MetalBackend &backend,model::SsdReaders &workers,
                         const format::Manifest &m,StorePlan layout,bool keep)
    :gpu(backend),readers(workers),file(m),plan(std::move(layout)),
     pool(plan.sizes,m.descriptor.experts,plan.chunks),
     tables(m.descriptor.layers),trace(tables.size()),seen(m.descriptor.experts),retain(keep) {
    pending.reserve(seen.size());
    scores.resize(seen.size());
    names.reserve(seen.size());
    chunks.reserve(plan.chunks.size());
    auto upload=[&](const auto &v,const char *label){
        size_t bytes=v.size()*sizeof(v[0]);
        auto b=gpu.allocateBuffer(bytes,BufferStorage::Shared,label);
        std::memcpy(b.contents(),v.data(),bytes);
        return b;
    };
    for (auto &[i,l]:file.experts) {
        trace[i].reserve(seen.size());
        auto desc=l.desc;
        for (uint32_t e=0;e<desc.size();++e) if (l.records[e])
            desc[e][5]=0u-l.rebase(e,0);
        auto &b=tables[i];
        b.descriptors=upload(desc,"expert descriptors");
        b.items=upload(l.items,"expert pairs");
        b.addresses=upload(std::vector<uint64_t>(desc.size()),"expert addresses");
    }
    loadTable=upload(std::vector<uint64_t>(seen.size()),"expert load addresses");
    allocate();
    publish();
}
void ExpertStore::allocate() {
    filled=0;
    chunks.push_back(gpu.allocateBuffer(plan.chunks.at(chunks.size()),BufferStorage::Shared,
                                        "expert records",BufferReach::Addressed));
}
void ExpertStore::publish() {
    for (auto &[i,l]:file.experts) gpu.setTableReach(tables[i].addresses,chunks);
    gpu.setTableReach(loadTable,chunks);
    live=chunks.size();
}
uint64_t ExpertStore::slotAddress(uint32_t layer,uint32_t e) const {
    const auto where=pool.address(pool.lookup(layer-1,e));
    return chunks[where.chunk].gpuAddress()+where.offset+record(layer,e).lead();
}
uint64_t *ExpertStore::addresses(uint32_t layer) const {
    return static_cast<uint64_t *>(tables[layer].addresses.contents());
}
void ExpertStore::evict(uint32_t block,uint32_t e) noexcept {
    addresses(block+1)[e]=0;
    ++counts.evictions;
}
Record ExpertStore::record(uint32_t layer,uint32_t e) const {
    auto &l=file.experts.at(layer);
    auto &r=l.records.at(e);
    return {l.source,r.offset,r.size};
}
void ExpertStore::fill(const std::function<void()> &wake) {
    if (next || !retain || released()) return;
    // An eighth of a layer's experts at a time, some 15 ms of reads: first that of every layer, then the next.
    const uint32_t width=seen.size(),layers=tables.size()-1,part=(width+7)/8;
    if (filled>=layers*8) return;
    running=0;
    haltAhead();
    settle(true);
    // Every read ahead has landed. The mark of one whose prompt was cancelled must not meet the reads below.
    aheadLayer=0;
    std::vector<Loading::Read> reads;
    uint32_t layer{};
    while (reads.empty() && filled<layers*8) {
        layer=1+filled%layers;
        const auto from=filled/layers*part;
        ++filled;
        for (uint32_t e=from;e<std::min(width,from+part);++e)
            if (pool.placeFree(layer-1,e)!=Pool::none) reads.push_back(readInto(layer,e));
    }
    if (!reads.empty()) load(layer,std::move(reads),readers.readers(),1,wake);
}

void ExpertStore::beginStep(bool isDecode,bool boundary,uint32_t n,bool warming,uint32_t start) {
    if (next || !n || !start || start>=tables.size()) throw std::logic_error("unfinished or empty step");
    if (!heldEnd || isDecode || start!=heldEnd) haltAhead();
    heldEnd=0;
    if (ledger) { waits.clear(); hostSteps.clear(); }
    base=counters();
    ++step;
    next=first=start; decode=isDecode; newPrompt=boundary; rows=n; warmup=warming;
    pool.beginStep(decode,n,start>1);
}
ExpertStore::~ExpertStore() {
    running=0;
    haltAhead();
    settle(true);
}

bool ExpertStore::Loading::ended(size_t read) const {
    for (size_t i=0;i<parts;++i) if (!batch->ended(read*parts+i)) return false;
    return true;
}
bool ExpertStore::Loading::failed(size_t read) const {
    for (size_t i=0;i<parts;++i) if (batch->failed(read*parts+i)) return true;
    return false;
}
void ExpertStore::Loading::await(size_t read) const {
    for (size_t i=0;i<parts;++i) batch->await(read*parts+i);
}
void ExpertStore::haltAhead() {
    if (!aheadLayer || loading.empty() || loading.back()->layer!=aheadLayer) return;
    auto &a=*loading.back();
    readers.halt(*a.batch);
    for (size_t j=a.batch->taken();j<a.reads.size();++j) {
        const auto e=a.reads[j].expert;
        pool.discard(a.layer-1,e);
        counts.read-=a.reads[j].bytes;
        counts.speculative-=a.reads[j].bytes;
        aheadMark[e]=0;
    }
    a.reads.resize(std::min(a.reads.size(),a.batch->taken()));
}
void ExpertStore::settle(Loading &a,size_t j) {
    if (!a.open[j]) return;
    a.open[j]=0;
    const auto e=a.reads[j].expert;
    if (a.failed(j)) {
        pool.discard(a.layer-1,e);
        return;
    }
    pool.landed(a.layer-1,e);
    addresses(a.layer)[e]=slotAddress(a.layer,e);
}
void ExpertStore::settle(bool all) {
    std::erase_if(loading,[&](const auto &a) {
        if (a->layer==running) return false;
        bool done=true;
        for (size_t j=0;j<a->reads.size();++j) {
            if (all) a->await(j);
            // A failed read of the layer that waits stays for awaitRouted(), which reports it if the layer needs the expert.
            if (a->ended(j) && !(a->layer==waiting && a->open[j] && a->failed(j))) settle(*a,j);
            else done=false;
        }
        return done;
    });
}
bool ExpertStore::landed(uint32_t layer) const {
    for (const auto &a:loading) if (a->layer==layer) for (size_t j=0;j<a->reads.size();++j)
        if (a->open[j] && seen[a->reads[j].expert] && !a->ended(j)) return false;
    return true;
}
void ExpertStore::awaitRouted(uint32_t layer) {
    for (const auto &a:loading) if (a->layer==layer) for (size_t j=0;j<a->reads.size();++j)
        if (a->open[j] && seen[a->reads[j].expert]) {
            a->await(j);
            if (!a->failed(j)) continue;
            settle(*a,j);
            std::rethrow_exception(a->batch->failure());
        }
}
ExpertStore::Loading::Read ExpertStore::readInto(uint32_t layer,uint32_t e) {
    const auto where=pool.address(pool.lookup(layer-1,e));
    auto &chunk=chunks.at(where.chunk);
    auto request=record(layer,e);
    const auto size=request.slotBytes();
    if (where.offset+size>chunk.sizeBytes() || where.offset%Record::block) throw std::logic_error("invalid expert slot");
    const auto bytes=std::min<uint64_t>(size,request.file->bytes()-(request.offset-request.lead()));
    counts.read+=bytes;
    return {e,std::move(request),{static_cast<uint8_t *>(chunk.contents())+where.offset,size},bytes};
}
std::shared_ptr<ExpertStore::Loading> ExpertStore::load(uint32_t layer,std::vector<Loading::Read> reads,unsigned atOnce,
                                                        size_t parts,const std::function<void()> &landed) {
    auto a=std::make_shared<Loading>();
    a->layer=layer;
    a->reads=std::move(reads);
    a->open.assign(a->reads.size(),1);
    a->parts=parts;
    // The task owns the list alone: the batch holds the task, and the list must not hold the batch in turn.
    a->batch=readers.start(a->reads.size()*parts,[reads=a->reads,parts](size_t task) {
        const auto &r=reads[task/parts];
        const size_t part=(r.bytes/parts+Record::block-1)/Record::block*Record::block,from=task%parts*part;
        r.request.file->readFile(r.request.offset-r.request.lead()+from,r.out.subspan(from,std::min(part,r.bytes-from)));
        r.request.file->checkUnchanged();
    },atOnce,landed?[landed](const auto &) {landed();}:std::function<void(const model::SsdReaders::Batch &)>{});
    loading.push_back(a);
    return a;
}

void ExpertStore::readAhead(uint32_t layer,std::span<const uint32_t> ids,std::span<const float> weights) {
    if (!retain || layer!=next || layer>=tables.size()) return;
    settle(false);
    const auto &records=file.experts.at(layer).records;
    const auto absentHere=[&](uint32_t e) {return e<records.size() && records[e] && pool.lookup(layer-1,e)==Pool::none;};
    names.clear();
    aheadLayer=layer;
    aheadMark.assign(seen.size(),0);
    if (ids.empty()) {
        for (uint32_t e=0;e<records.size();++e) if (absentHere(e)) names.push_back(e);
    } else {
        // In a prompt the second pick names an expert: of those with one, seven in eight are not routed.
        const uint8_t least=decode?1:2;
        for (size_t j=0;j<ids.size();++j) if (absentHere(ids[j])) {
            const auto e=ids[j];
            auto &picks=aheadMark[e];
            if (!picks) scores[e]=0;
            scores[e]+=weights[j];
            if (picks<least && ++picks==least) names.push_back(e);
        }
        std::ranges::stable_sort(names,std::greater{},[&](uint32_t e) {return scores[e];});
        std::ranges::fill(aheadMark,0);
    }
    std::vector<Loading::Read> reads;
    for (auto e:names) {
        if (pool.placeAhead(layer-1,e,[this](uint32_t b,uint32_t x) noexcept {evict(b,x);})==Pool::none) continue;
        reads.push_back(readInto(layer,e));
        counts.speculative+=reads.back().bytes;
        aheadMark[e]=1;
    }
    // In a reply seven eighths of the readers stay free for what the running layer misses.
    if (!reads.empty()) load(layer,std::move(reads),decode?std::max(1u,readers.readers()/8):readers.readers());
}

void ExpertStore::admit(uint32_t layer,std::span<const uint32_t> ids) {
    if (!next || layer!=next) throw std::logic_error("out of order expert step");
    running=0;
    haltAhead();
    settle(false);
    auto &l=file.experts.at(layer);
    auto &pins=trace.at(layer);
    if (countWork) {
        uint64_t columns=0;
        for (auto e:ids) if (e<l.records.size()) columns+=l.records[e].width;
        counts.routedMacs+=3ull*l.hidden*columns;
    }
    pins.clear();
    std::fill(seen.begin(),seen.end(),0);
    for (uint32_t e:ids) if (e<seen.size() && l.records[e] && !seen[e]++) pins.push_back(e);
    auto invalidate=[this](uint32_t b,uint32_t e) noexcept {evict(b,e);};
    auto missing=[](auto x){return x.slot==Pool::none;};
    pool.beginLayer(layer-1,pins,seen);
    auto placed=pool.admit(invalidate);
    if (std::ranges::any_of(placed,missing)) {
        ++counts.retries;
        settle(true); // the retry gives every slot away
        placed=pool.retryCold(invalidate);
        if (std::ranges::any_of(placed,missing)) throw std::runtime_error("insufficient cold expert floor");
    }
    pending.clear();
    size_t late=0;
    for (auto x:placed) {
        const auto bytes=l.records[x.expert].size;
        counts.demand+=bytes;
        if (!x.hit) {pending.push_back(x.expert); continue;}
        // Its slot may still be read into, by a read ahead or by the idle fill that this step interrupted.
        const bool there=addresses(layer)[x.expert];
        if (!there) ++late;
        if (aheadLayer==layer && aheadMark[x.expert]) {
            counts.used+=bytes;
            if (there) {counts.ready+=bytes; ++counts.inTime;}
        } else if (there) counts.hit+=bytes;
    }
    if (aheadLayer==layer) aheadLayer=0;
    std::sort(pending.begin(),pending.end(),[&](auto a,auto b){
        auto &x=l.records[a], &y=l.records[b];
        return x.offset<y.offset;
    });
    counts.misses+=pending.size();
    counts.late+=late;
    absent=pending.size()+late;
}
void ExpertStore::begin(uint32_t layer,std::span<const uint32_t> ids) {
    if (awaited) throw std::logic_error("a layer load is unfinished");
    admit(layer,ids);
    if (!pending.empty()) {
        std::vector<Loading::Read> reads;
        for (auto e:pending) reads.push_back(readInto(layer,e));
        // One read keeps the drive half busy: a lone record is read as two.
        const size_t parts=absent==1?2:1;
        awaited=load(layer,std::move(reads),readers.readers(),parts);
    }
    ++next;
    waiting=layer;
}
void ExpertStore::end(uint32_t layer) {
    if (layer+1!=next) throw std::logic_error("no layer load to end");
    waiting=0;
    const auto own=std::exchange(awaited,nullptr);
    if (!absent) return;
    const double from=ledger?awakeMilliseconds()/1000:0;
    if (own) readers.finish(*own->batch);
    awaitRouted(layer);
    if (ledger) waits.push_back({from,awakeMilliseconds()/1000,layer});
}
void ExpertStore::routeBegin(uint32_t layer,std::span<const uint32_t> ids) {
    begin(layer,ids);
    running=layer;
}
void ExpertStore::routeEnd(uint32_t layer) {
    end(layer);
    for (auto e:trace[layer]) static_cast<uint64_t *>(loadTable.contents())[e]=slotAddress(layer,e);
}
void ExpertStore::route(uint32_t layer,std::span<const uint32_t> ids,const std::function<void()> &beside,
                        const std::function<void()> &meanwhile) {
    begin(layer,ids);
    try {
        if (beside && absent && absent<trace[layer].size()) beside();
        if (meanwhile && absent && !landed(layer)) meanwhile();
    } catch (...) {
        waiting=0;
        if (const auto own=std::exchange(awaited,nullptr)) readers.finish(*own->batch);
        throw;
    }
    end(layer);
    running=0;
    settle(false);
    // The GPU reads the table from here on.
    running=layer;
}
void ExpertStore::commit(uint32_t tokens,::hy4::RouteRecorder *recorder,uint32_t end) {
    if (!end) end=tables.size();
    if (next!=end || end>tables.size()) throw std::logic_error("incomplete route trace");
    running=0;
    settle(false);
    for (uint32_t i=first;i<next;++i) {
        if (recorder && !recorder->layer(step,i,newPrompt,decode,rows,tokens,warmup,trace[i]))
            throw std::runtime_error("route recorder write");
        if (!retain) for (auto e:trace[i]) {
            pool.discard(i-1,e);
            addresses(i)[e]=0;
        }
    }
    published=counters();
    if (decode && !warmup) {
        decoded.demand+=published.demand-base.demand;
        decoded.hit+=published.hit-base.hit;
        decoded.read+=published.read-base.read;
    }
    if (!decode && end<tables.size()) heldEnd=end;
    next=0;
    first=1;
}
StoreCounters ExpertStore::counters() const {return counts;}
model::PoolState ExpertStore::state() const {
    size_t n=live.load();
    model::PoolState result;
    result.name="experts";
    if (!n) return result;
    result.floorBytes=plan.floorBytes;
    result.capBytes=plan.capBytes;
    result.currentBytes=std::accumulate(plan.chunks.begin(),plan.chunks.begin()+n,uint64_t{});
    result.growUnitBytes=n<plan.chunks.size()?plan.chunks[n]:0;
    result.releaseUnitBytes=n>1?plan.chunks[n-1]:0;
    while (n>1) result.releaseUnits.push_back(plan.chunks[--n]);
    return result;
}
uint64_t ExpertStore::release(uint64_t bytes) {
    if (next) throw std::logic_error("shrink during a step");
    running=0;
    haltAhead();
    settle(true);
    uint64_t freed=0;
    while (freed<bytes && pool.nextRelease()) {
        freed+=pool.shrink([this](auto b,auto e) noexcept {evict(b,e);});
        chunks.pop_back();
    }
    if (freed) publish();
    return freed;
}
metal::AllocationResult ExpertStore::grow(const metal::AllocationAdmission &admit) {
    if (next) throw std::logic_error("growth during a step");
    if (!live || !pool.nextGrowth()) return {};
    return admit(pool.nextGrowth(),[&]{
        allocate();
        pool.grow();
        publish();
    });
}
void ExpertStore::release() {
    if (next) throw std::logic_error("idle release during command");
    running=0;
    haltAhead();
    settle(true);
    heldEnd=0;
    pool.reset();
    for (auto &[i,l]:file.experts) std::fill_n(addresses(i),l.records.size(),0);
    chunks.clear();
    publish();
}
bool ExpertStore::restore(const metal::AllocationAdmission &admit) {
    if (live) return true;
    auto granted=admit(plan.floorBytes,[&]{allocate(); publish();});
    if (!granted) throw metal::MetalAllocationError("expert floor refused",granted.failure);
    return true;
}
} // namespace splash::prefetch
