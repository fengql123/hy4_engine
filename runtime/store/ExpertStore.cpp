#include "store/ExpertStore.hpp"
#include "model/ExpertChunkLayout.hpp"
#include <cstring>
#include <fstream>
#include <map>
#include "AwakeClock.hpp"
#include <numeric>

namespace splash::prefetch {
using metal::BufferStorage;
using metal::BufferReach;

CachePolicy cachePolicy() {
    static const CachePolicy chosen=[] {
        const char *e=std::getenv("HY4_EXPERT_CACHE");
        const std::string_view name=e?e:"";
        if (name.empty() || name=="cost") return CachePolicy::Cost;
        if (name=="arc") return CachePolicy::Arc;
        if (name=="splash") return CachePolicy::Splash;
        throw std::invalid_argument("HY4_EXPERT_CACHE expects cost, arc or splash");
    }();
    return chosen;
}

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
        p.leastBytes=std::max(p.leastBytes,page(bytes));
        p.fixedBytes+=page(l.desc.size()*sizeof(format::ExpertDescriptor))+
                      page(l.items.size()*sizeof(format::Pair))+page(l.records.size()*8);
        total+=bytes;
    }
    if (cachePolicy()==CachePolicy::Splash)
        p.leastBytes=std::max(p.leastBytes,page(::hy4::SizePools::floorBytes(p.sizes,m.descriptor.experts)));
    if (!p.largest || maxBuffer<p.leastBytes || cap<p.leastBytes)
        throw std::invalid_argument("one complete layer must fit in the expert store");
    // Experts leave gaps at the chunks' ends: room for eight more holds every one, whatever order they come in.
    p.allBytes=std::max(page(total+8ull*p.largest),p.leastBytes);
    p.bound(cap,p.leastBytes);
    return p;
}
void StorePlan::bound(uint64_t cap,uint64_t floor) {
    const auto pages=[](uint64_t n){return n&~uint64_t(16383);};
    cap=std::clamp(pages(cap),leastBytes,allBytes);
    floor=std::clamp(pages(floor),leastBytes,cap);
    chunks={leastBytes};
    capBytes=leastBytes;
    // What is left of a part and holds no expert is not taken.
    const auto add=[&](uint64_t bytes) {
        chunks.push_back(bytes);
        capBytes+=bytes;
    };
    while (floor-capBytes>=largest) add(std::min(floor-capBytes,leastBytes));
    floorBytes=capBytes;
    floorChunks=chunks.size();
    const uint64_t most=std::min(leastBytes,model::kExpertElasticChunkBytes);
    while (cap-capBytes>=largest) {
        const uint64_t left=cap-capBytes,parts=(left+most-1)/most;
        add(parts==1?left:pages(left/parts));
    }
}

namespace {
void setAway(uint32_t *mark,bool away) noexcept {__atomic_store_n(mark,uint32_t(away),__ATOMIC_RELEASE);}
}

ExpertStore::ExpertStore(metal::MetalBackend &backend,model::SsdReaders &workers,
                         const format::Manifest &m,StorePlan layout,bool keep)
    :gpu(backend),readers(workers),file(m),plan(std::move(layout)),
     pool(plan.sizes,m.descriptor.experts,plan.chunks),
     tables(m.descriptor.layers),trace(tables.size()),seen(m.descriptor.experts),retain(keep) {
    pending.reserve(seen.size());
    scores.resize(seen.size());
    turnMark.resize(tables.size()*seen.size());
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
    std::vector<uint32_t> marks(tables.size()*seen.size());
    for (auto &[i,l]:file.experts) for (uint32_t e=0;e<l.records.size();++e) existing+=marks[i*seen.size()+e]=bool(l.records[e]);
    awayTable=upload(marks,"experts away");
    orderFill();
    allocate();
    publish();
}
void ExpertStore::bound(uint64_t cap,uint64_t floor) {
    if (next || live!=1) throw std::logic_error("the expert store gets its bounds once, before it grows");
    plan.bound(cap,floor);
    pool.plan(std::span(plan.chunks).subspan(1),plan.floorChunks);
    chunks.reserve(plan.chunks.size());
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
const uint8_t *ExpertStore::bytes(uint32_t layer,uint32_t e) const {
    const auto where=pool.address(pool.lookup(layer-1,e));
    return static_cast<const uint8_t *>(chunks[where.chunk].contents())+where.offset+record(layer,e).lead();
}
uint64_t *ExpertStore::addresses(uint32_t layer) const {
    return static_cast<uint64_t *>(tables[layer].addresses.contents());
}
uint32_t *ExpertStore::awayOf(uint32_t layer) const {
    return static_cast<uint32_t *>(awayTable.contents())+size_t{layer}*seen.size();
}
void ExpertStore::forget(uint32_t layer,uint32_t e) noexcept {
    here-=std::exchange(addresses(layer)[e],uint64_t{0})!=0;
    setAway(awayOf(layer)+e,true);
}
void ExpertStore::evict(uint32_t block,uint32_t e) noexcept {
    forget(block+1,e);
    ++counts.evictions;
}
bool ExpertStore::holdsAll() {
    if (next || !retain) return false;
    settle(false);
    return here==existing;
}
Record ExpertStore::record(uint32_t layer,uint32_t e) const {
    auto &l=file.experts.at(layer);
    auto &r=l.records.at(e);
    return {l.source,r.offset,r.size};
}
void ExpertStore::orderFill() {
    const uint32_t width=seen.size(),layers=tables.size()-1;
    std::vector<double> share(size_t{layers}*width);
    const char *path=std::getenv("HY4_EXPERT_USAGE");
    if (path && *path) {
        std::ifstream in(path);
        for (uint32_t l=0;l<layers;++l) {
            double sum=0;
            for (uint32_t e=0;e<width;++e) {
                auto &n=share[size_t{l}*width+e];
                if (!(in>>n) || !(n>=0)) throw std::invalid_argument("invalid expert usage counts");
                sum+=n;
            }
            if (sum>0) for (uint32_t e=0;e<width;++e) share[size_t{l}*width+e]/=sum;
        }
        std::string rest;
        if (in>>rest) throw std::invalid_argument("excess expert usage counts");
        pool.prior(share);
    }
    // Without counts: an eighth of every layer's experts, then the next eighth.
    const uint32_t part=(width+7)/8;
    for (uint32_t from=0;from<width;from+=part) for (uint32_t l=0;l<layers;++l)
        for (uint32_t e=from;e<std::min(width,from+part);++e) if (plan.sizes[size_t{l}*width+e]) fillOrder.push_back({l,e});
    const auto worth=[&](const auto &x) {return share[size_t{x.first}*width+x.second]/plan.sizes[size_t{x.first}*width+x.second];};
    std::ranges::stable_sort(fillOrder,std::ranges::greater{},worth);
}
void ExpertStore::fill(const std::function<void()> &wake) {
    if (next || !retain || released() || filled>=fillOrder.size()) return;
    running=0;
    endTurns();
    haltAhead();
    settle(true);
    // Every read ahead has landed. The mark of one whose prompt was cancelled must not meet the reads below.
    aheadLayer=0;
    // Some 15 ms of reads at a time: as many experts as an eighth of a layer has.
    const size_t most=(seen.size()+7)/8;
    std::map<uint32_t,std::vector<Loading::Read>> reads;
    size_t count=0;
    while (count<most && filled<fillOrder.size()) {
        const auto [block,e]=fillOrder[filled++];
        if (pool.placeFree(block,e)==Pool::none) continue;
        reads[block+1].push_back(readInto(block+1,e));
        ++count;
    }
    // The last of the layers' reads to land wakes the engine.
    const auto left=std::make_shared<std::atomic<size_t>>(reads.size());
    for (auto &[layer,list]:reads) load(layer,std::move(list),readers.readers(),1,[left,wake] {if (left->fetch_sub(1)==1) wake();});
}

void ExpertStore::beginStep(bool isDecode,bool boundary,uint32_t n,bool warming,uint32_t start,std::optional<Turn> blocks) {
    if (next || !n || !start || start>=tables.size()) throw std::logic_error("unfinished or empty step");
    if (blocks && (isDecode || blocks->end<=start || blocks->end>tables.size() || blocks->block>=blocks->blocks))
        throw std::invalid_argument("invalid turn of a prompt's blocks");
    if (!heldEnd || isDecode || start!=heldEnd) haltAhead();
    // Other requests' decode steps between a prompt's passes leave its reads alone.
    others=isDecode ? others+1 : 0;
    if (isDecode ? others>patience : !blocks) endTurns();
    heldEnd=0;
    turn=blocks;
    inTurns|=turn.has_value();
    if (ledger) { waits.clear(); hostSteps.clear(); }
    base=counters();
    ++step;
    next=first=start; decode=isDecode; newPrompt=boundary; rows=n; warmup=warming;
    pool.beginStep(decode,n,start>1);
}
ExpertStore::~ExpertStore() {
    running=0;
    haltTurns();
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
    if (aheadLayer && !loading.empty() && loading.back()->layer==aheadLayer && !loading.back()->turn) halt(*loading.back());
}
void ExpertStore::haltTurns(uint32_t layer) {
    for (auto &a:loading) if (a->turn && (!layer || a->layer==layer)) halt(*a);
}
void ExpertStore::halt(Loading &a) {
    readers.halt(*a.batch);
    for (size_t j=a.batch->taken();j<a.reads.size();++j) {
        const auto e=a.reads[j].expert;
        pool.discard(a.layer-1,e);
        counts.read-=a.reads[j].bytes;
        counts.speculative-=a.reads[j].bytes;
        (a.turn ? turnMark[(a.layer-1)*seen.size()+e] : aheadMark[e])=0;
    }
    a.reads.resize(std::min(a.reads.size(),a.batch->taken()));
}
void ExpertStore::endTurns() {
    if (!std::exchange(inTurns,false)) return;
    haltTurns();
    pool.noTurns();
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
    setAway(awayOf(a.layer)+e,false);
    ++here;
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
    a->batch=readers.start(a->reads.size()*parts,[reads=a->reads,parts,away=awayOf(layer)](size_t task) {
        const auto &r=reads[task/parts];
        const size_t part=(r.bytes/parts+Record::block-1)/Record::block*Record::block,from=task%parts*part;
        r.request.file->readFile(r.request.offset-r.request.lead()+from,r.out.subspan(from,std::min(part,r.bytes-from)));
        r.request.file->checkUnchanged();
        if (parts==1) setAway(away+r.expert,false);   // of a record read in parts settle() says so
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
        for (size_t j=0;j<ids.size();++j) if (absentHere(ids[j])) {
            const auto e=ids[j];
            if (!std::exchange(aheadMark[e],uint8_t{1})) {
                scores[e]=0;
                names.push_back(e);
            }
            scores[e]+=weights[j];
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
    // Seven eighths of the readers stay free for what the running layer misses.
    // Splash's baseline reads ahead with four readers, as upstream does.
    if (!reads.empty()) load(layer,std::move(reads),cachePolicy()==CachePolicy::Splash?4:std::max(1u,readers.readers()/8));
}

void ExpertStore::setTurn(uint32_t from,uint32_t end) {
    const uint32_t layers=tables.size()-1,stop=turn->more ? from+layers : layers+1;
    aheadUntil=std::min(end+turnsAhead,stop);
    pool.turn(from-1,end-1,aheadUntil-1,stop-1);
}
void ExpertStore::readAhead() {
    if (!turn || !retain || !next) return;
    settle(false);
    // Reads for longer than it takes from one load to the next, and no more: a load waits for those that the drive has begun. Nor may they hold much of the
    // store, as nothing takes the place of an expert that is being read.
    const uint64_t most=std::min(uint64_t{384}<<20,state().currentBytes/16);
    uint64_t open=0;
    for (const auto &a:loading) if (a->turn) for (size_t j=0;j<a->reads.size();++j) if (!a->ended(j)) open+=a->reads[j].bytes;
    // Reads what a layer misses; false once enough is open or nothing may leave for it.
    const auto take=[&](uint32_t layer) {
        const auto &records=file.experts.at(layer).records;
        names.clear();
        for (uint32_t e=0;e<records.size();++e) if (records[e] && pool.lookup(layer-1,e)==Pool::none) {
            scores[e]=pool.worth(layer-1,e);
            names.push_back(e);
        }
        std::ranges::stable_sort(names,std::greater{},[&](uint32_t e) {return scores[e];});
        std::vector<Loading::Read> reads;
        for (auto e:names) {
            if (open>=most || pool.placeAhead(layer-1,e,[this](uint32_t b,uint32_t x) noexcept {evict(b,x);})==Pool::none) break;
            reads.push_back(readInto(layer,e));
            open+=reads.back().bytes;
            counts.speculative+=reads.back().bytes;
            turnMark[(layer-1)*seen.size()+e]=1;
        }
        const bool all=reads.size()==names.size();
        if (!reads.empty()) load(layer,std::move(reads),std::max(1u,readers.readers()/8))->turn=true;
        return all;
    };
    // In the order in which blocks come to the layers: the running one's rest, the next one's first, those of the next pass.
    const uint32_t layers=tables.size()-1;
    for (uint32_t l=next;l<std::min(turn->end,aheadUntil);++l) if (!take(l)) return;
    if (turn->block+1<turn->blocks) for (uint32_t l=first;l<running;++l) if (!take(l)) return;
    for (uint32_t l=turn->end;l<aheadUntil;++l) if (!take((l-1)%layers+1)) return;
    if (turn->more || aheadUntil<=layers) return;
    struct Wanted {double worth; uint32_t layer,expert;};
    std::vector<Wanted> wanted;
    for (uint32_t l=1;l<(turn->block+1<turn->blocks ? first : running);++l) {
        const auto &records=file.experts.at(l).records;
        for (uint32_t e=0;e<records.size();++e) if (records[e] && pool.lookup(l-1,e)==Pool::none) wanted.push_back({pool.worth(l-1,e),l,e});
    }
    std::ranges::sort(wanted,std::greater{},&Wanted::worth);
    std::map<uint32_t,std::vector<Loading::Read>> reads;
    for (const auto &[worth,l,e]:wanted) {
        if (open>=most || pool.placeBetter(l-1,e,[this](uint32_t b,uint32_t x) noexcept {evict(b,x);})==Pool::none) break;
        const auto &read=reads[l].emplace_back(readInto(l,e));
        open+=read.bytes;
        counts.speculative+=read.bytes;
        turnMark[(l-1)*seen.size()+e]=1;
    }
    for (auto &[l,list]:reads) load(l,std::move(list),std::max(1u,readers.readers()/8))->turn=true;
}

void ExpertStore::admit(uint32_t layer,std::span<const uint32_t> ids) {
    if (!next || layer!=next) throw std::logic_error("out of order expert step");
    running=0;
    haltAhead();
    haltTurns(layer);
    settle(false);
    // The last block frees the pass's layers one after the other.
    if (turn) setTurn(turn->block+1<turn->blocks ? first : layer,turn->blocks>1 ? turn->end : layer+1);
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
        ++counts.experts;
        if (!x.hit) {pending.push_back(x.expert); continue;}
        // Its slot may still be read into, by a read ahead or by the idle fill that this step interrupted.
        const bool there=addresses(layer)[x.expert];
        if (there) ++counts.inMemory;
        else ++late;
        if (std::exchange(turnMark[(layer-1)*seen.size()+x.expert],uint8_t{0}) || (aheadLayer==layer && aheadMark[x.expert])) {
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
    const double since=std::exchange(stoodFrom,0.);
    if (!absent) return;
    const double from=since>0?since:awakeMilliseconds()/1000;
    if (own) readers.finish(*own->batch);
    awaitRouted(layer);
    const double until=awakeMilliseconds()/1000;
    counts.waitSeconds+=until-from;
    if (ledger) waits.push_back({from,until,layer});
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
        if (meanwhile && absent && !landed(layer)) {
            stoodFrom=awakeMilliseconds()/1000;
            meanwhile();
        }
    } catch (...) {
        waiting=0;
        stoodFrom=0;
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
            forget(i,e);
        }
    }
    published=counters();
    if (decode && !warmup) {
        decoded.demand+=published.demand-base.demand;
        decoded.hit+=published.hit-base.hit;
        decoded.read+=published.read-base.read;
        decoded.ready+=published.ready-base.ready;
        decoded.speculative+=published.speculative-base.speculative;
        decoded.experts+=published.experts-base.experts;
        decoded.inMemory+=published.inMemory-base.inMemory;
        decoded.waitSeconds+=published.waitSeconds-base.waitSeconds;
        decodedTokens+=tokens;
    }
    if (!decode && end<tables.size()) heldEnd=end;
    if (turn && turn->block+1==turn->blocks) {
        // At the prompt's end the reads for the answer go on until its first step. Before that others may decode while the prompt is not done.
        if (end==tables.size() && !turn->more) others=patience;
        else setTurn(end,end);
    }
    turn.reset();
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
    result.releaseUnitBytes=n>plan.floorChunks?plan.chunks[n-1]:0;
    while (n>plan.floorChunks) result.releaseUnits.push_back(plan.chunks[--n]);
    return result;
}
uint64_t ExpertStore::release(uint64_t bytes) {
    if (next) throw std::logic_error("shrink during a step");
    running=0;
    haltTurns();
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
    endTurns();
    haltAhead();
    settle(true);
    heldEnd=0;
    pool.reset();
    for (auto &[i,l]:file.experts) for (uint32_t e=0;e<l.records.size();++e) if (l.records[e]) forget(i,e);
    chunks.clear();
    publish();
}
bool ExpertStore::restore(const metal::AllocationAdmission &admit) {
    if (live) return true;
    // The floor in one part. What was above it grows back as memory allows.
    auto granted=admit(plan.floorBytes,[&]{
        try {
            while (chunks.size()<plan.floorChunks) allocate();
        } catch (...) {
            chunks.clear();
            throw;
        }
        publish();
    });
    if (!granted) throw metal::MetalAllocationError("expert floor refused",granted.failure);
    return true;
}
} // namespace splash::prefetch
