#include "store/ExpertStore.hpp"
#include <cstdio>
#include <fstream>
#include "AwakeClock.hpp"
#include <numeric>
#include <map>

namespace splash::prefetch {
using metal::BufferStorage;
using metal::BufferReach;

namespace {
::hy4::ExpertCache::Policy cachePolicy() {
    ::hy4::ExpertCache::Policy p;
    // Ranking comparisons use identical growth geometry. The fixed-pool
    // baseline requires an explicitly sized single allocation.
    if (auto mode=std::getenv("HY4_CACHE_POLICY")) {
        std::string_view choice=mode;
        if (choice=="fixed") {
            p.layout=::hy4::ExpertCache::Layout::Fixed;
            p.fork=p.bytes=p.softHoles=false;
        } else if (choice=="plain") p.fork=p.bytes=p.softHoles=false;
        else if (choice=="byte") p.fork=p.softHoles=false;
        else if (choice!="engc") throw std::invalid_argument("invalid HY4_CACHE_POLICY");
    }
    return p;
}
}
StorePlan StorePlan::make(const format::Manifest &m,uint64_t cap,uint64_t maxBuffer,uint32_t places) {
    auto page=[](uint64_t n){return (n+16383)&~uint64_t(16383);};
    StorePlan p;
    p.places=places;
    if (auto flag=std::getenv("HY4_ALIGNED_MISS"); flag && std::string_view(flag)=="1")
        p.slotBlock=Config::environment().block;
    auto slot=[&](const auto &r) {
        auto n=Record{0,{},r.offset,r.size}.slotBytes(p.slotBlock);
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
    if (!p.largest || !places || maxBuffer<p.floorBytes || cap<p.floorBytes)
        throw std::invalid_argument("one complete layer must fit in the expert floor");
    p.fixedBytes+=page(p.largest+32768ull)*places;
    auto policy=cachePolicy();
    if (policy.layout==::hy4::ExpertCache::Layout::Fixed) {
        // Fixed pools must pin the largest simultaneous count for EACH
        // class. A single layer's total is insufficient for this layout.
        std::map<uint64_t,uint32_t> maximum;
        for (const auto &entry:m.experts) {
            std::map<uint64_t,uint32_t> counts;
            for (const auto &r:entry.second.records) if (r) {
                const auto size=(uint64_t(slot(r))+policy.unit-1)/policy.unit*policy.unit;
                maximum[size]=std::max(maximum[size],++counts[size]);
            }
        }
        uint64_t minimum=0;
        for (auto [size,count]:maximum) minimum+=size*count;
        const auto desired=std::min(page(total),cap&~uint64_t(16383));
        if (desired<minimum || desired>maxBuffer)
            throw std::invalid_argument("fixed layout requires the sum of per-size layer peaks in one Metal buffer");
        p.floorBytes=p.capBytes=desired;
        p.chunks.push_back(desired);
        return p;
    }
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
                         const format::Manifest &m,StorePlan layout,Config cfg,bool keep)
    :gpu(backend),readers(workers),file(m),plan(std::move(layout)),
     pool(plan.sizes,m.descriptor.experts,plan.chunks,1,cachePolicy()),stream(plan.places,plan.largest,cfg),
     tables(m.descriptor.layers),trace(tables.size()),seen(m.descriptor.experts),retain(keep) {
    pending.reserve(seen.size());
    adapt=AheadAdapt::fromEnvironment(uint32_t(tables.size()),uint32_t(seen.size())+1);
    stream.setAdapt(adapt.get());
    scores.resize(seen.size());
    margins.resize(seen.size());
    frequent.resize(seen.size());
    if (auto v=std::getenv("HY4_MARGIN")) marginFloor=std::stod(v);
    if (auto v=std::getenv("HY4_AHEAD_BYTES")) budget=std::stoull(v);
    if (auto v=std::getenv("HY4_HISTORY_FLOOR")) historyFloor=std::stod(v);
    if (std::isnan(marginFloor) || !(historyFloor>0)) throw std::invalid_argument("forecast threshold");
    names.reserve(seen.size());
    if (stallLog) {
        predictedAt.assign(tables.size()*seen.size(),0);
        evictedAt.assign(tables.size()*seen.size(),0);
    }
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
    allocate();
    publish();
}
void ExpertStore::allocate() {
    chunks.push_back(gpu.allocateBuffer(plan.chunks.at(chunks.size()),BufferStorage::Shared,
                                        "expert records",BufferReach::Addressed));
}
void ExpertStore::publish() {
    for (auto &[i,l]:file.experts) gpu.setTableReach(tables[i].addresses,chunks);
    live=chunks.size();
}
uint64_t *ExpertStore::addresses(uint32_t layer) const {
    return static_cast<uint64_t *>(tables[layer].addresses.contents());
}
void ExpertStore::evict(uint32_t block,uint32_t e) noexcept {
    addresses(block+1)[e]=0;
    ++counts.evictions;
    if (stallLog) evictedAt[stallIndex(block+1,e)]=step;
}
Record ExpertStore::record(uint32_t layer,uint32_t e) const {
    auto &l=file.experts.at(layer);
    auto &r=l.records.at(e);
    return {uint64_t(layer)*seen.size()+e,l.sources.at(r.file),r.offset,r.size};
}
// Bootstrap the ordinary cache from measured use counts. The recording
// contains no prompt or token data. Leave a full layer of spare space
// and use the same reads, slot admission and eviction hooks as prefill.
void ExpertStore::prime(const std::filesystem::path &path) {
    if (!retain || step) throw std::logic_error("expert priming requires a new cache");
    std::ifstream in(path);
    std::string tag;
    uint32_t version,layers,width;
    if (!(in>>tag>>version>>layers>>width) || tag!="F2COUNTS" || version!=1 ||
        layers!=file.experts.size() || width!=file.descriptor.experts)
        throw std::invalid_argument("incompatible F4s expert counts");
    struct Choice {uint32_t layer,index,count,bytes;};
    std::vector<Choice> order;
    for (auto &[i,l]:file.experts) for (uint32_t j=0;j<width;++j) {
        int64_t n;
        if (!(in>>n) || n<0 || n>UINT32_MAX) throw std::invalid_argument("invalid F4s expert count");
        if (n && l.records.at(j)) order.push_back({i,j,uint32_t(n),plan.sizes.at((i-1)*width+j)});
    }
    if (in>>tag) throw std::invalid_argument("excess F4s expert counts");
    std::stable_sort(order.begin(),order.end(),[](auto &x,auto &y){return x.count>y.count;});
    std::vector<std::vector<uint32_t>> chosen(tables.size());
    const auto capacity=state();
    uint64_t available=capacity.currentBytes-capacity.floorBytes;
    if (!available) return;
    for (auto &c:order) if (c.bytes<=available) {
        chosen[c.layer].push_back(c.index);
        available-=c.bytes;
    }
    beginStep(false,true,1,true);
    for (uint32_t i=1;i<chosen.size();++i) route(i,chosen[i]);
    commit(0);
}

void ExpertStore::beginStep(bool isDecode,bool boundary,uint32_t n,bool warming,uint32_t start) {
    if (next || !n || !start || start>=tables.size()) throw std::logic_error("unfinished or empty step");
    const bool resumes=heldEnd && !isDecode && start==heldEnd;
    if (!resumes) finishDirect(false);
    if (heldEnd && !resumes) {
        stopAhead();
        stream.retire();
        speculativeReads=false;
    }
    heldEnd=0;
    if (ledger) { waits.clear(); hostSteps.clear(); }
    remaining=budget;
    forecastLayer=0;
    base=counters();
    ++step;
    if (stallLog) {
        stallPass={};
        stallEvictions=counts.evictions;
        stream.flyPeak=0;
        stream.guessed=0;
        stream.guessedBytes=0;
    }
    next=first=start; decode=isDecode; newPrompt=boundary; rows=n; warmup=warming;
    if ((!decode || boundary) && !resumes) {
        stream.retire();
        speculativeReads=false;
    }
    pool.beginStep(decode,boundary,n);
}
ExpertStore::~ExpertStore() {
    if (direct) readers.stop(*direct);
    stopAhead();
    stream.setAdapt(nullptr);
    if (adapt && std::getenv("HY4_LEDGER"))
        std::fprintf(stderr,"MEASURED ahead adapt final %s ranks%s\n",adapt->summary().c_str(),adapt->ranks(8).c_str());
    if (collect) for (uint32_t h=0;h<calibration.size();++h) {
        for (uint32_t bin=0;bin<calibration[h].size();++bin) {
            auto t=calibration[h][bin];
            std::fprintf(stderr,"MEASURED forecast history %u bin %u count %llu hit %llu bytes %llu used %llu\n",
                h,bin,(unsigned long long)t.count,(unsigned long long)t.hit,
                (unsigned long long)t.bytes,(unsigned long long)t.used);
        }
    }
}

void ExpertStore::accountForecast(uint32_t layer) {
    for (auto e:names) {
        // Bucket zero is a tie, the rest represent [2^(b-15),2^(b-14)).
        auto m=margins[e];
        unsigned bin=m>0?std::clamp(15+std::ilogb(m),1,15):0;
        auto &t=calibration[frequent[e]][bin];
        ++t.count;
        t.hit+=seen[e];
        auto n=file.experts.at(layer).records[e].size;
        t.bytes+=n;
        if (seen[e]) t.used+=n;
    }
    forecastLayer=0;
}

void ExpertStore::startAhead() {
    if (auto n=stream.reserved()) {
        batch=readers.start(n,[this](size_t i){stream.fill(i);},readers.readers());
        speculativeReads=true;
    }
}
void ExpertStore::stopAhead() {
    if (!batch) return;
    readers.stop(*batch);
    stream.landed();
    batch.reset();
}
void ExpertStore::finishDirect(bool use) {
    if (!direct) return;
    if (use) readers.finish(*direct);
    else readers.stop(*direct);
    auto &l=file.experts.at(directLayer);
    if (directMark.size()!=seen.size()) directMark.assign(seen.size(),0);
    else std::ranges::fill(directMark,0);
    markLayer=directLayer;
    const size_t taken=direct->taken();
    for (size_t j=0;j<directReads.size();++j) {
        auto &d=directReads[j];
        auto slot=pool.lookup(directLayer-1,d.expert);
        if (slot==Pool::none) throw std::logic_error("read-ahead slot lost");
        if (j<taken && direct->ended(j) && !direct->failed(j)) {
            auto where=pool.address(slot);
            addresses(directLayer)[d.expert]=chunks[where.chunk].gpuAddress()+where.offset+
                l.records[d.expert].offset%plan.slotBlock;
            directMark[d.expert]=1;
        } else {
            if (j>=taken) counts.read-=d.bytes;
            pool.discard(directLayer-1,d.expert);
            addresses(directLayer)[d.expert]=0;
        }
    }
    direct.reset();
    directReads.clear();
}

void ExpertStore::readBlockAhead(uint32_t layer) {
    if (decode || layer!=next || layer>=tables.size()) return;
    finishDirect(true);
    const auto &records=file.experts.at(layer).records;
    // Free store space first: each such read lands in its own slot, so no
    // staging place bounds how much of the next layer is read ahead.
    if (directAhead && retain) {
        for (uint32_t e=0;e<records.size();++e) {
            if (!records[e] || pool.lookup(layer-1,e)!=Pool::none) continue;
            auto slot=pool.placeAhead(layer-1,e);
            // a full store gives up the prompt entries the
            // recycler would evict next (ExpertCache::placeAheadEvict).
            if (slot==Pool::none && directEvict)
                slot=pool.placeAheadEvict(layer-1,e,[this](uint32_t b,uint32_t x) noexcept {evict(b,x);});
            if (slot==Pool::none) continue;
            auto where=pool.address(slot);
            auto &chunk=chunks.at(where.chunk);
            auto request=record(layer,e);
            auto size=request.slotBytes(plan.slotBlock);
            if (where.offset+size>chunk.sizeBytes() || where.offset%plan.slotBlock)
                throw std::logic_error("invalid read-ahead slot");
            auto base=request.offset-request.lead(plan.slotBlock);
            auto bytes=std::min<uint64_t>(size,request.file->bytes()-base);
            directReads.push_back({e,request,{static_cast<uint8_t *>(chunk.contents())+where.offset,size},bytes});
            counts.read+=bytes;
        }
        if (!directReads.empty()) {
            directLayer=layer;
            direct=readers.start(directReads.size(),[this](size_t j){
                auto &d=directReads[j];
                d.request.file->readFile(d.request.offset-d.request.lead(plan.slotBlock),d.out.first(d.bytes));
                d.request.file->checkUnchanged();
            },readers.readers());
        }
    }
    for (uint32_t e=0;e<records.size() && stream.reserved()<plan.places;++e)
        if (records[e] && pool.lookup(layer-1,e)==Pool::none)
            stream.reserve(record(layer,e),layer);
    startAhead();
}

void ExpertStore::predict(uint32_t layer,std::span<const uint32_t> ids,std::span<const float> weights,
                          std::span<const float> logits,std::span<const float> bias,bool sure) {
    if (layer!=next+uint32_t(sure) || layer>=tables.size() || ids.size()!=weights.size())
        throw std::logic_error("invalid next-layer forecast");
    const auto &records=file.experts.at(layer).records;
    names.clear();
    std::ranges::fill(scores,-1.f);
    const bool specialize=decode && marginFloor>=0;
    const bool measure=decode && (specialize || collect);
    const auto guessRows=logits.size()/seen.size();
    if (!guessRows || guessRows>rows || (decode && guessRows!=rows))
        throw std::logic_error("invalid forecast window");
    const auto picks=ids.size()/guessRows;
    if (!picks || ids.size()!=picks*guessRows || logits.size()!=seen.size()*guessRows || bias.size()!=seen.size())
        throw std::logic_error("invalid forecast shape");
    auto gate=[&](size_t j) {
        auto e=ids[j];
        if (e>=bias.size()) return -INFINITY;
        return 1.f/(1.f+std::exp(-logits[(j/picks)*seen.size()+e]))+bias[e];
    };
    float cut=0;
    for (size_t j=0;j<ids.size();++j) {
        if (measure && j%picks==0) cut=gate(j+picks-1);
        auto e=ids[j];
        if (e>=seen.size() || !records[e] || pool.lookup(layer-1,e)!=Pool::none) continue;
        if (scores[e]<0) {
            scores[e]=0;
            if (measure) {
                margins[e]=0;
                frequent[e]=pool.affinity(layer-1,e)>=historyFloor;
            }
            names.push_back(e);
        }
        scores[e]+=weights[j];
        if (measure && std::isfinite(cut))
            margins[e]=std::max(margins[e],gate(j)-cut);
    }
    if (decode && collect) forecastLayer=layer;
    if (specialize) for (auto e:names) scores[e]=margins[e];
    // Collapse repeated routes before any reader sees them.
    std::stable_sort(names.begin(),names.end(),[&](auto l,auto r){return scores[l]>scores[r];});
    if (stallLog && decode) for (auto e:names) predictedAt[stallIndex(layer,e)]=step;
    uint32_t rank=0;
    for (auto e:names) {
        if (specialize && !frequent[e] && margins[e]<marginFloor) continue;
        // HY4_AHEAD_ADAPT: the rank-th best non-resident proposal is read only while its learned used
        // share is at or above the measured break-even (or it is unlabelled, or due for exploration).
        const uint32_t ranked=decode && adapt ? ++rank : 0;
        if (ranked && !adapt->read(layer,ranked)) continue;
        if (decode && budget!=UINT64_MAX) {
            // Reserve the worst-case transfer, including block padding.
            const uint64_t size=uint64_t(records[e].size)+32768;
            if (size>remaining) continue;
            remaining-=size;
        }
        pool.guess(layer-1,e);
        if (decode && stream.streamed()) {
            stream.guess(record(layer,e),layer,scores[e],sure,ranked,layer);
            speculativeReads=true;
        } else if (stream.reserved()<plan.places) stream.reserve(record(layer,e),layer);
    }
    startAhead();
}

void ExpertStore::guess(uint32_t layer,std::span<const uint32_t> ids,uint32_t depth,bool sure) {
    if (!next || !decode || layer<next) return;
    auto &l=file.experts.at(layer);
    float score=float(ids.size());
    for (auto e:ids) {
        if (e<seen.size() && l.records[e] && pool.lookup(layer-1,e)==Pool::none) {
            if (stallLog) predictedAt[stallIndex(layer,e)]=step;
            pool.guess(layer-1,e);
            stream.guess(record(layer,e),depth,score,sure);
            speculativeReads=true;
        }
        --score;
    }
}
void ExpertStore::route(uint32_t layer,std::span<const uint32_t> ids,
                        const std::function<void()> &runAhead) {
    if (!next || layer!=next) throw std::logic_error("out of order expert step");
    finishDirect(true);
    auto &l=file.experts.at(layer);
    auto &pins=trace.at(layer);
    if (decode && !rowTrace.empty()) rowTrace.at(layer).assign(ids.begin(),ids.end());
    if (countWork) {
        uint64_t columns=0;
        for (auto e:ids) if (e<l.records.size()) columns+=l.records[e].width;
        counts.routedMacs+=3ull*l.hidden*columns;
    }
    pins.clear();
    std::fill(seen.begin(),seen.end(),0);
    for (uint32_t e:ids) if (e<seen.size() && l.records[e] && !seen[e]) {
        seen[e]=1;
        pins.push_back(e);
    }
    if (forecastLayer==layer) accountForecast(layer);
    auto invalidate=[this](uint32_t b,uint32_t e) noexcept {evict(b,e);};
    auto missing=[](auto x){return x.slot==Pool::none;};
    pool.beginLayer(layer-1,pins);
    auto load=pool.admit(invalidate);
    if (std::ranges::any_of(load,missing)) {
        ++counts.retries;
        load=pool.retryCold(invalidate);
        if (std::ranges::any_of(load,missing)) throw std::runtime_error("insufficient cold expert floor");
    }
    pending.clear();
    for (auto x:load) {
        counts.demand+=l.records[x.expert].size;
        // A slot read ahead for this layer was read, not hit.
        const bool ahead=markLayer==layer && directMark[x.expert];
        if (x.hit && !ahead) counts.hit+=l.records[x.expert].size;
        else if (!x.hit) pending.push_back(x.expert);
    }
    if (markLayer==layer) markLayer=0;
    stopAhead();
    // A resident route needs no reader rendezvous. Still age any outstanding
    // prefetches, including guesses left over from the previous decode step.
    if (pending.empty()) {
        if (speculativeReads) stream.finishLayer(layer);
        ++next;
        return;
    }
    std::sort(pending.begin(),pending.end(),[&](auto a,auto b){
        auto &x=l.records[a], &y=l.records[b];
        return std::tie(x.file,x.offset)<std::tie(y.file,y.offset);
    });
    counts.misses+=pending.size();
    if (speculativeReads || runAhead) stream.pause(true);
    auto now=[] {return awakeMilliseconds()/1000;};
    struct Worker {double begin{},end{},copy{};};
    std::vector<Worker> timers(ledger?pending.size():0);
    const bool tally=stallLog && decode && !warmup;
    std::vector<ReadStream::Found> found(tally?pending.size():0);
    const auto begin=ledger?now():0;
    try {
        auto fill=[&](size_t j){
            uint32_t e=pending[j];
            auto where=pool.address(pool.lookup(layer-1,e));
            auto &chunk=chunks.at(where.chunk);
            auto request=record(layer,e);
            auto size=request.slotBytes(plan.slotBlock);
            if (where.offset+size>chunk.sizeBytes() || where.offset%plan.slotBlock)
                throw std::logic_error("invalid cache slot");
            std::span<uint8_t> out(static_cast<uint8_t *>(chunk.contents())+where.offset,size);
            if (ledger) timers[j].begin=now();
            if (decode || speculativeReads || plan.slotBlock>1)
                stream.take(request,out,ledger?&timers[j].copy:nullptr,!decode,plan.slotBlock,
                            tally?&found[j]:nullptr);
            else {
                request.file->readFile(request.offset,out);
                request.file->checkUnchanged();
            }
            if (ledger) timers[j].end=now();
        };
        if (tally) {
            ++stallPass.layers;
            stallPass.widest=std::max<uint64_t>(stallPass.widest,pending.size());
            if (runAhead && pending.size()<pins.size()) ++stallPass.split;
        }
        if (runAhead && pending.size()<pins.size()) {
            auto demand=readers.start(pending.size(),fill,readers.readers());
            try {runAhead();}
            catch (...) {readers.finish(*demand); throw;}
            readers.finish(*demand);
            if (auto error=demand->failure()) std::rethrow_exception(error);
        } else readers.run(pending.size(),fill);
        if (tally) for (size_t j=0;j<pending.size();++j) {
            const auto &f=found[j];
            ++stallPass.miss;
            ++stallPass.kind[f.kind];
            stallPass.age+=f.age;
            if (f.kind==3) stallPass.lead+=f.lead;
            if (f.kind==2) stallPass.lateAge+=f.age;
            const auto at=stallIndex(layer,pending[j]);
            if (!f.kind && predictedAt[at]==step) ++stallPass.dropped;
            if (evictedAt[at] && step-evictedAt[at]<=3) ++stallPass.recent;
        }
        if (ledger) {
            Miss wait{begin,now()};
            wait.layer=layer;
            for (auto x:timers) {
                wait.worker+=x.end-x.begin;
                wait.copies+=x.copy;
                // Count only the final worker's copy on the critical path.
                if (x.end>wait.copyEnd) {
                    wait.copyStart=x.end-x.copy;
                    wait.copyEnd=x.end;
                }
            }
            waits.push_back(wait);
        }
    } catch (...) {
        if (speculativeReads || runAhead) stream.pause(false);
        for (auto e:pending) {
            pool.discard(layer-1,e);
            addresses(layer)[e]=0;
        }
        throw;
    }
    if ((speculativeReads && stream.early()) || (!speculativeReads && runAhead)) stream.pause(false);
    for (auto e:pending) {
        auto where=pool.address(pool.lookup(layer-1,e));
        addresses(layer)[e]=chunks[where.chunk].gpuAddress()+where.offset+l.records[e].offset%plan.slotBlock;
        if (!decode && !speculativeReads && plan.slotBlock==1) counts.read+=l.records[e].size;
    }
    if (speculativeReads) {
        stream.finishLayer(layer);
        if (!stream.early()) stream.pause(false);
    }
    ++next;
}
void ExpertStore::commit(uint32_t tokens,::hy4::RouteRecorder *recorder,uint32_t end) {
    if (!end) end=tables.size();
    if (next!=end || end>tables.size()) throw std::logic_error("incomplete route trace");
    for (uint32_t i=first;i<next;++i) {
        if (recorder && recorder->byRow && decode &&
            !recorder->recordRows(step,i,rows,rowTrace.at(i)))
            throw std::runtime_error("row route recorder write");
        if (recorder && !recorder->layer(step,i,newPrompt,decode,rows,tokens,warmup,trace[i]))
            throw std::runtime_error("route recorder write");
        if (!retain) for (auto e:trace[i]) {
            pool.discard(i-1,e);
            addresses(i)[e]=0;
        }
    }
    published=counters();
    if (stallLog && decode && !warmup) {
        const auto &t=stallPass;
        const auto mean=[](double sum,uint64_t n){return n?1000*sum/double(n):0.;};
        std::fprintf(stderr,"MEASURED stall pass step %llu rows %u misses %llu intime %llu late %llu queued %llu none %llu "
            "none_forecast %llu recent3 %llu evictions %llu layers_miss %llu layers_split %llu widest %llu "
            "lead_ms %.3f late_age_ms %.3f guesses %llu guess_mb %.3f fly_peak_mb %.3f\n",
            (unsigned long long)step,rows,(unsigned long long)t.miss,(unsigned long long)t.kind[3],
            (unsigned long long)t.kind[2],(unsigned long long)t.kind[1],(unsigned long long)t.kind[0],
            (unsigned long long)t.dropped,(unsigned long long)t.recent,
            (unsigned long long)(counts.evictions-stallEvictions),(unsigned long long)t.layers,
            (unsigned long long)t.split,(unsigned long long)t.widest,mean(t.lead,t.kind[3]),mean(t.lateAge,t.kind[2]),
            (unsigned long long)stream.guessed.load(),stream.guessedBytes.load()/1e6,stream.flyPeak.load()/1e6);
    }
    if (decode && !warmup) {
        decoded.demand+=published.demand-base.demand;
        decoded.hit+=published.hit-base.hit;
        decoded.read+=published.read-base.read;
        decoded.staged+=published.staged-base.staged;
    }
    if (!decode && end<tables.size()) heldEnd=end;
    // HY4_PROMPT_NEXT_GUARD (default on) orders decode misses' victims
    // from the held prompt's last layer backwards (ExpertCache::promptAt).
    if (!decode && promptGuard) pool.promptAt(end<tables.size() && end>=1 ? end-1 : ~uint32_t{0});
    next=0;
    first=1;
}
void ExpertStore::aheadPass(double stallMs) {
    if (!adapt) return;
    const auto c=counters();
    adapt->endPass(stallMs,c.misses,c.speculative,c.demand-c.hit);
    static const bool log=std::getenv("HY4_LEDGER")!=nullptr;
    if (log && adapt->passes()%64==0)
        std::fprintf(stderr,"MEASURED ahead adapt %s ranks%s\n",adapt->summary().c_str(),adapt->ranks(8).c_str());
}
StoreCounters ExpertStore::counters() const {
    auto result=counts;
    result.read+=stream.issued.load();
    result.staged=stream.staged.load();
    result.speculative=stream.speculative.load();
    result.ready=stream.ready.load();
    result.used=stream.used.load();
    result.direct=stream.direct.load();
    return result;
}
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
    finishDirect(false);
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
    finishDirect(false);
    stopAhead();
    heldEnd=0;
    stream.retire();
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
