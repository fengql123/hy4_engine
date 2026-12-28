#pragma once

// The expert cache of Splash 1.7.3 (upstream commit d40c250f, runtime/model/ExpertStore.cpp) as a test baseline for
// ExpertCache, with the same interface (HY4_EXPERT_CACHE=splash). Every record size has a pool of slots of its own, each
// recycled by its own ARC (model::SlotRecycler). Every size holds the same share of its experts, but at least the most one
// layer has of it, and a size that only one layer has holds all of them.
// An expert read ahead waits beside the slots in a staging place, as many as a layer has experts (upstream's stagingOf),
// and takes a slot only once its layer routes it. Upstream copies it there. Here the place and the slot change roles.
#include "cache/ExpertCache.hpp"
#include "model/SlotRecycler.hpp"

#include <map>

namespace hy4 {

class SizePools {
public:
    using Id = ExpertCache::Id;
    using Bytes = ExpertCache::Bytes;
    using Address = ExpertCache::Address;
    using Placement = ExpertCache::Placement;
    using Stats = ExpertCache::Stats;
    static constexpr Id none = ExpertCache::none;

    // What the first chunk must hold: the smallest pools and the staging places.
    static Bytes floorBytes(std::span<const Id> sizes, Id width) {
        Bytes n = 0;
        for (const auto &p : poolsOf(sizes,width)) n += Bytes(p.least+p.places)*p.bytes;
        return n;
    }

    SizePools(std::span<const Id> sizes, Id width, std::span<const Bytes> chunks)
        : width_(width), count_(sizes.size()), chunks_(chunks.begin(),chunks.end()), pools_(poolsOf(sizes,width)) {
        keys_.resize(count_);
        std::map<Id,Id> kinds;
        for (Id k=0; k<pools_.size(); ++k) kinds[pools_[k].bytes] = k;
        for (Id i=0; i<count_; ++i) if (sizes[i]) keys_[i].kind = kinds.at(sizes[i]);
        pins_.reserve(width);
        reset();
    }

    void reset() {
        for (auto &p : pools_) {
            p.arc = splash::model::SlotRecycler(0);
            p.at.clear(); p.owner.clear(); p.spare.clear();
            p.dealt = 0;
        }
        for (auto &k : keys_) k = {.kind=k.kind};
        staged_.clear(); pins_.clear();
        live_ = 0; load_ = 0; capacity_ = 0;
        active_ = false;
        while (live_ < floor_) grow();
    }

    [[nodiscard]] Id liveChunks() const { return live_; }
    [[nodiscard]] Bytes nextGrowth() const { return live_ < chunks_.size() ? chunks_[live_] : 0; }
    [[nodiscard]] Bytes nextRelease() const { return live_ > floor_ ? chunks_[live_-1] : 0; }
    void plan(std::span<const Bytes> growth, Id floor) {
        if (active_ || !floor || floor > live_+growth.size()) throw std::logic_error("invalid expert growth");
        chunks_.resize(live_);
        chunks_.insert(chunks_.end(),growth.begin(),growth.end());
        floor_ = floor;
    }
    [[nodiscard]] Id lookup(Id b, Id e) const {
        const Id i = key(b,e);
        return keys_[i].at.chunk == none ? none : i;
    }
    [[nodiscard]] Address address(Id i) const { return keys_.at(i).at; }
    [[nodiscard]] Stats stats() const {
        Stats s;
        s.capacity = capacity_;
        for (const auto &k : keys_) if (k.at.chunk != none) { ++s.resident; s.used += pools_[k.kind].bytes; }
        return s;
    }
    // Slots and staging places of each size, for tests and the start-up report.
    [[nodiscard]] Id slots() const { Id n=0; for (auto &p : pools_) n += p.at.size(); return n; }
    [[nodiscard]] Id places() const { Id n=0; for (auto &p : pools_) n += p.dealt; return n; }

    // The next chunk is dealt out to the sizes furthest below what an equal share of all chunks gives them.
    bool grow() {
        if (active_ || !nextGrowth()) return false;
        const Id c = live_;
        capacity_ += chunks_[live_++];
        const double share = shareOf(capacity_);
        Bytes at = 0;
        const Bytes end = chunks_[c];
        for (auto &p : pools_) while (p.dealt < p.places && at+p.bytes <= end) {
            p.spare.push_back({c,at}); at += p.bytes; ++p.dealt;
        }
        std::vector<Id> old;
        for (auto &p : pools_) old.push_back(p.at.size());
        while (true) {
            Pool *best = nullptr;
            double most = 0;
            for (auto &p : pools_) {
                const Id want = slotsAt(p,share);
                if (p.at.size() >= want || at+p.bytes > end) continue;
                const double lack = double(want-p.at.size())/p.all;
                if (!best || lack > most) { best = &p; most = lack; }
            }
            if (!best) break;
            best->at.push_back({c,at}); best->owner.push_back(none);
            at += best->bytes;
        }
        for (Id k=0; k<pools_.size(); ++k) if (pools_[k].at.size() != old[k]) pools_[k].arc.resize(pools_[k].at.size());
        return true;
    }
    template<class Evict> Bytes shrink(Evict &&evict) {
        if (active_ || !nextRelease()) return 0;
        const Id c = live_-1;
        for (size_t j=staged_.size(); j--;) if (keys_[staged_[j]].at.chunk == c) drop(j,evict);
        for (auto &p : pools_) {
            p.dealt -= std::erase_if(p.spare,[&](const Address &a) { return a.chunk == c; });
            Id gone = 0;
            for (Id s=0; s<p.at.size(); ++s) if (p.at[s].chunk == c) {
                ++gone;
                if (p.owner[s] != none) release(p,s,evict);
            }
            if (!gone) continue;
            const Id left = p.at.size()-gone;
            p.arc.compact(left,[&](uint32_t s) { giveUp(p,s,evict); },[&](uint32_t from,uint32_t to) {
                std::swap(p.at[from],p.at[to]);
                p.owner[to] = std::exchange(p.owner[from],none);
                keys_[p.owner[to]].slot = to;
            });
            // The free slots below keep places of the chunks that stay.
            for (Id s=0, t=left; s<left; ++s) if (p.at[s].chunk == c) {
                while (p.at[t].chunk == c) ++t;
                std::swap(p.at[s],p.at[t]);
            }
            p.at.resize(left); p.owner.resize(left);
        }
        capacity_ -= chunks_[--live_];
        return chunks_[live_];
    }

    void beginStep(bool decode, Id rows, bool = false) {
        if (active_) throw std::logic_error("unfinished layer");
        // Upstream's kLongChunkRoutes: a load of three times as many routes as a layer has experts is a scan.
        scan_ = !decode && Bytes(rows)*picks_ >= 3*Bytes(width_);
    }
    void beginLayer(Id block, std::span<const Id> experts, std::span<const Id>) {
        if (active_) throw std::logic_error("invalid layer load");
        ++load_;
        layer_ = block;
        pins_.clear();
        for (Id e : experts) {
            const Id i = lookup(block,e);
            keys_[key(block,e)].load = load_;
            pins_.push_back({e,i,i != none});
        }
        active_ = true;
    }
    template<class Evict> [[nodiscard]] std::span<const Placement> admit(Evict &&evict) {
        if (!active_) throw std::logic_error("beginLayer first");
        // The read ahead ends with its layer's load: what it does not route gives its place back.
        for (size_t j=staged_.size(); j--;) {
            const auto &k = keys_[staged_[j]];
            if (!k.reading && k.load != load_) drop(j,evict);
        }
        for (auto &x : pins_) if (x.hit && !keys_[x.slot].staged) pools_[keys_[x.slot].kind].arc.touch(keys_[x.slot].slot,load_,scan_);
        // Then the others, in expert order.
        order_.clear();
        for (Id j=0; j<pins_.size(); ++j) if (!pins_[j].hit || keys_[pins_[j].slot].staged) order_.push_back(j);
        std::ranges::sort(order_,{},[&](Id j) { return pins_[j].expert; });
        for (Id j : order_) {
            auto &x = pins_[j];
            const Id i = key(layer_,x.expert);
            auto &k = keys_[i];
            auto &p = pools_[k.kind];
            uint32_t s;
            try { s = p.arc.claim(i,load_,scan_); }
            catch (const std::runtime_error &) { x.slot = none; continue; }
            if (p.owner[s] != none) giveUp(p,s,evict);
            if (k.staged) {
                p.spare.push_back(std::exchange(p.at[s],k.at));
                k.staged = false;
                std::erase(staged_,i);
            } else k.at = p.at[s];
            p.owner[s] = i;
            k.slot = s;
            x.slot = i;
        }
        active_ = false;
        return pins_;
    }
    // The smallest pools hold any layer: a load that found no slot has no second way.
    template<class Evict> [[nodiscard]] std::span<const Placement> retryCold(Evict &&) { return pins_; }

    template<class Evict> [[nodiscard]] Id placeAhead(Id b, Id e, Evict &&) {
        const Id i = key(b,e);
        auto &k = keys_[i];
        if (active_ || k.kind == none || k.at.chunk != none) return none;
        auto &p = pools_[k.kind];
        if (p.spare.empty()) return none;
        k.at = p.spare.back();
        p.spare.pop_back();
        k.staged = k.reading = true;
        k.load = 0;
        staged_.push_back(i);
        return i;
    }
    // Upstream fills nothing while idle.
    [[nodiscard]] Id placeFree(Id, Id) { return none; }
    void landed(Id b, Id e) { keys_[key(b,e)].reading = false; }
    void discard(Id b, Id e) {
        const Id i = key(b,e);
        auto &k = keys_[i];
        auto noop = [](Id,Id){};
        if (k.at.chunk == none) return;
        if (k.staged) drop(std::ranges::find(staged_,i)-staged_.begin(),noop);
        else release(pools_[k.kind],k.slot,noop);
    }

private:
    struct Pool {
        Id bytes = 0, all = 0, least = 0, layers = 0, places = 0, dealt = 0;
        splash::model::SlotRecycler arc{0};
        std::vector<Address> at, spare; // where each slot is; the free staging places
        std::vector<Id> owner;
    };
    struct Key {
        Id kind = none, slot = none;
        Address at{};
        Bytes load = 0;
        bool staged = false, reading = false;
    };
    static constexpr Id picks_ = 16;
    Id width_, count_, live_ = 0, floor_ = 1, layer_ = 0;
    Bytes load_ = 0, capacity_ = 0;
    bool active_ = false, scan_ = false;
    std::vector<Bytes> chunks_;
    std::vector<Pool> pools_;
    std::vector<Key> keys_;
    std::vector<Id> staged_, order_;
    std::vector<Placement> pins_;

    static std::vector<Pool> poolsOf(std::span<const Id> sizes, Id width) {
        std::map<Id,Pool> by;
        for (size_t b=0; b<sizes.size(); b+=width) {
            std::map<Id,Id> here;
            for (Id e=0; e<width; ++e) if (sizes[b+e]) ++here[sizes[b+e]];
            for (auto [n,c] : here) {
                auto &p = by[n];
                p.bytes = n; p.all += c; p.least = std::max(p.least,c); ++p.layers;
            }
        }
        std::vector<Pool> v;
        Bytes total = 0;
        for (auto &[n,p] : by) total += p.all;
        for (auto &[n,p] : by) {
            p.places = std::clamp<Id>((Bytes(p.all)*width+total/2)/total,1,p.least);
            v.push_back(std::move(p));
        }
        return v;
    }
    static Id slotsAt(const Pool &p, double share) {
        return p.layers == 1 ? p.all : std::clamp<Id>(Id(share*p.all),p.least,p.all);
    }
    double shareOf(Bytes capacity) const {
        const auto bytesAt = [&](double share) {
            Bytes n = 0;
            for (auto &p : pools_) n += Bytes(slotsAt(p,share)+p.places)*p.bytes;
            return n;
        };
        double low = 0, high = 1;
        if (bytesAt(1) <= capacity) return 1;
        for (int step=0; step<64; ++step) (bytesAt((low+high)/2) <= capacity ? low : high) = (low+high)/2;
        return low;
    }
    Id key(Id b, Id e) const {
        if (e >= width_ || b*width_+e >= count_) throw std::out_of_range("expert");
        return b*width_+e;
    }
    // The recycler gave the slot's key up already.
    template<class Evict> void giveUp(Pool &p, Id s, Evict &evict) {
        const Id i = std::exchange(p.owner[s],none);
        evict(i/width_,i%width_);
        keys_[i].at = {};
        keys_[i].slot = none;
        keys_[i].reading = false;
    }
    template<class Evict> void release(Pool &p, Id s, Evict &evict) {
        giveUp(p,s,evict);
        p.arc.free(s);
    }
    template<class Evict> void drop(size_t j, Evict &evict) {
        const Id i = staged_[j];
        auto &k = keys_[i];
        evict(i/width_,i%width_);
        pools_[k.kind].spare.push_back(k.at);
        k.at = {};
        k.staged = k.reading = false;
        staged_[j] = staged_.back();
        staged_.pop_back();
    }
};

} // namespace hy4
