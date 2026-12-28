// Every routed expert is in its slot, with the bytes of its record, when a load says so: replies with right and wrong
// forecasts, before and during the load, prompts whole and in two halves, passes of a prompt, empty places filled between
// steps, a store far smaller than the experts, which keeps its floor when it gives memory back and has it again after an idle
// release.
#include "format/Manifest.hpp"
#include "store/ExpertStore.hpp"
#include <atomic>
#include <cstring>
#include <iostream>
#include <random>
using namespace splash;
using namespace splash::prefetch;

int main(int argc,char **argv) {
    if (argc<2) throw std::invalid_argument("load-test INSTALLATION [steps]");
    const auto m=format::Manifest::load(argv[1]);
    const uint32_t steps=argc>2?std::stoul(argv[2]):60,layers=m.descriptor.layers,width=m.descriptor.experts;
    metal::MetalBackend gpu;
    model::SsdReaders readers(16);
    const uint64_t buffer=gpu.capabilities().maxBufferLengthBytes;
    ExpertStore store(gpu,readers,m,StorePlan::make(m,buffer,buffer));
    const auto need=[](bool held,const char *what) {if (!held) throw std::runtime_error(what);};
    const auto grow=[&] {while (store.state().growUnitBytes && store.grow(metal::admittedWithin)) {}};
    store.bound(5ull<<30,4ull<<30);
    grow();
    {
        const auto full=store.state();
        need(full.currentBytes==full.capBytes && full.capBytes<=5ull<<30 && full.floorBytes<=4ull<<30 &&
             full.capBytes>5000ull<<20 && full.floorBytes>4000ull<<20,"the store's bounds");
        need(store.release(UINT64_MAX)==full.capBytes-full.floorBytes && store.state().currentBytes==full.floorBytes &&
             !store.release(1) && !store.state().releaseUnitBytes,"the store went below its floor");
        store.release();
        need(store.released() && store.restore(metal::admittedWithin) && store.state().currentBytes==full.floorBytes,
             "a restore did not bring the floor back");
        grow();
        need(store.state().currentBytes==full.capBytes,"the store did not grow back to its cap");
    }
    std::mt19937 rng(7);
    uint64_t checked=0,early=0,calls=0;
    std::atomic<uint32_t> filled{0};
    std::vector<uint8_t> want(4096);
    const auto check=[&](uint32_t layer,uint32_t e,const metal::MetalBuffer &table) {
        const uint64_t address=static_cast<const uint64_t *>(table.contents())[e];
        const auto &l=m.experts.at(layer);
        const auto &r=l.records[e];
        const uint8_t *at=nullptr;
        const auto writes=store.writes(); // the slots' buffers, then a table a layer and the marks of the experts away
        for (const auto &chunk:std::span(writes).first(writes.size()-m.experts.size()-1))
            if (address>=chunk.gpuAddress() && address+r.size<=chunk.gpuAddress()+chunk.sizeBytes())
                at=static_cast<const uint8_t *>(chunk.contents())+(address-chunk.gpuAddress());
        if (!at) throw std::runtime_error("routed expert without a slot");
        const uint64_t tail=r.size-want.size();
        for (uint64_t from:{uint64_t{0},uint64_t{rng()}%tail,tail}) {
            l.source->readFile(r.offset+from,want);
            if (std::memcmp(want.data(),at+from,want.size())) throw std::runtime_error("wrong bytes in an expert's slot");
        }
        ++checked;
    };
    // A step right after the idle fill began: every expert that the layer routes has its slot, but the last one is still being read.
    {
        model::SsdReaders slow(1);
        ExpertStore empty(gpu,slow,m,StorePlan::make(m,5ull<<30,gpu.capabilities().maxBufferLengthBytes));
        std::vector<uint32_t> first;
        for (uint32_t e=0;e<(width+7)/8;++e) if (empty.present(1,e)) first.push_back(e);
        empty.fill([] {});
        empty.beginStep(true,true,1);
        empty.route(1,std::span(first).last(1));
        const auto address=static_cast<const uint64_t *>(empty.buffers(1).addresses.contents())[first.back()];
        if (!address) throw std::runtime_error("a layer went on without an expert that the idle fill was still reading");
        for (uint32_t l=2;l<layers;++l) empty.route(l,{});
        empty.commit(1);
        // The same in the two halves of a prompt's load, whose table has the slot's address whether or not the read ended.
        empty.fill([] {});
        std::vector<uint32_t> second;
        for (uint32_t e=0;e<(width+7)/8;++e) if (empty.present(2,e)) second.push_back(e);
        empty.beginStep(false,true,1);
        empty.routeBegin(1,{});
        empty.routeEnd(1);
        empty.routeBegin(2,std::span(second).last(1));
        empty.routeEnd(2);
        const auto &r=m.experts.at(2).records[second.back()];
        const uint64_t at=static_cast<const uint64_t *>(empty.loadAddresses().contents())[second.back()];
        const auto slots=empty.writes();
        bool same=false;
        for (const auto &chunk:std::span(slots).first(slots.size()-m.experts.size()-1))
            if (at>=chunk.gpuAddress() && at+r.size<=chunk.gpuAddress()+chunk.sizeBytes()) {
                m.experts.at(2).source->readFile(r.offset+r.size-want.size(),want);
                same=!std::memcmp(want.data(),static_cast<const uint8_t *>(chunk.contents())+(at-chunk.gpuAddress())+r.size-want.size(),want.size());
            }
        if (!same) throw std::runtime_error("a prompt's layer went on before the idle fill had read its expert");
        for (uint32_t l=3;l<layers;++l) {empty.routeBegin(l,{}); empty.routeEnd(l);}
        empty.commit(1);
    }
    for (uint32_t step=0;step<steps;++step) {
        if (step%4==0) {
            if (step%8==4) {
                store.release();
                static_cast<void>(store.restore(metal::admittedWithin));
            } else static_cast<void>(store.release(1));
            grow();
            for (int part=0;part<3;++part) store.fill([&] {++filled;});
        }
        const bool decode=step%3!=2,halves=step%6==5;
        const uint32_t rows=decode?1+rng()%24:32+rng()%96,passes=decode?1:1+rng()%2;
        std::vector<std::vector<uint32_t>> routes(layers);
        // Popular experts are the low ones, as in a real layer some are.
        const auto pick=[&]{const double u=double(rng())/rng.max(); return uint32_t(width*u*u*u)%width;};
        for (uint32_t l=1;l<layers;++l) for (uint32_t i=0;i<rows*2;++i) if (const auto e=pick(); store.present(l,e)) routes[l].push_back(e);
        const auto forecast=[&](uint32_t l) {
            if (l>=layers) return;
            std::vector<uint32_t> ids;
            std::vector<float> weights;
            for (auto e:routes[l]) if (rng()%10<6) ids.push_back(e);
            for (uint32_t i=0;i<rows;++i) ids.push_back(pick());
            for (size_t i=0;i<ids.size();++i) weights.push_back(float(rng()%1000)/1000);
            store.readAhead(l,ids,weights);
        };
        uint32_t first=1;
        for (uint32_t pass=0;pass<passes;++pass) {
            const uint32_t end=pass+1==passes?layers:layers/2;
            store.beginStep(decode,!pass,rows,false,first);
            for (uint32_t l=first;l<end;++l) {
                const auto &table=store.buffers(l).addresses;
                bool named=false;
                if (halves) {
                    store.routeBegin(l,routes[l]);
                    forecast(l+1);
                    store.routeEnd(l);
                    for (auto e:store.routed(l)) check(l,e,store.loadAddresses());
                    continue;
                }
                store.route(l,routes[l],decode?[&] {
                    ++calls;
                    for (auto e:store.routed(l)) if (static_cast<const uint64_t *>(table.contents())[e]) {check(l,e,table); ++early;}
                }:std::function<void()>{},decode && rng()%4?[&] {forecast(l+1); named=true;}:std::function<void()>{});
                for (auto e:store.routed(l)) check(l,e,table);
                if (!named) forecast(l+1);
                if (rng()%4==0) std::this_thread::sleep_for(std::chrono::microseconds(rng()%3000));
            }
            store.commit(rows,nullptr,end);
            first=end;
        }
    }
    const auto c=store.counters();
    // Splash's cache fills nothing while idle.
    const bool noFill=!filled && cachePolicy()!=CachePolicy::Splash;
    if (!c.inTime || !c.late || !c.misses || !early || noFill) throw std::runtime_error("a case never happened");
    std::cout<<"PASS "<<steps<<" steps, "<<checked<<" slots checked, "<<early<<" of them during "<<calls<<" loads; read now "
             <<c.misses<<", filled "<<filled<<" times, ahead in time "<<c.inTime<<", late "<<c.late<<", evicted "<<c.evictions<<"\n";
}
