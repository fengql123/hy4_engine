#pragma once

// Header-only C++20, single writer under the expert store lock. The caller
// owns all data buffers, reads and fences. Slots are opaque 32-bit handles,
// not byte offsets. No allocations after construction on valid calls.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace hy4 {

class ExpertCache {
public:
    using Id = std::uint32_t;
    using Bytes = std::uint64_t;
    static constexpr Id none = UINT32_MAX;
    struct Address { Id chunk = none; Bytes offset = 0; };
    struct Placement {
        Id expert, slot, staged; // caller-owned staging tag, or none
        bool hit;
    };
    enum class Layout { Group, Single, Fixed };
    struct Policy {
        Layout layout = Layout::Group;
        Id unit = 64;
        bool bytes = true, fork = true;
        // Replay switches. No admission bypass in the store's normal path.
        Id tailScale = 3;
        bool secondTouch = false, softHoles = true, skipPrompt = false;
        bool shortMemory = false, preserve = false, protect = false;
    };
    struct Stats {
        Bytes capacity = 0, used = 0, padding = 0, holes = 0;
        Id resident = 0;
    };

    // sizes[block*width+expert] = complete file record bytes, 0 if masked.
    // chunks lists the floor buffers first, followed by the elastic buffers.
    // Construct at the floor. grow() only after the corresponding allocation.
    ExpertCache(std::span<const Id> sizes, Id width, std::span<const Bytes> chunks, Id floor = 1)
        : ExpertCache(sizes,width,chunks,floor,Policy{}) {}
    ExpertCache(std::span<const Id> sizes, Id width, std::span<const Bytes> chunks, Id floor, Policy policy)
        : p_(policy), width_(width), count_(sizes.size()), floor_(floor), chunks_(chunks.begin(),chunks.end()) {
        if (!width || sizes.empty() || sizes.size()%width || !floor || floor > chunks.size() ||
            !p_.unit || sizes.size()+chunks.size() >= none)
            throw std::invalid_argument("invalid expert cache geometry");
        layers_ = count_/width;
        for (auto n : chunks)
            if (!n) throw std::invalid_argument("empty buffer");
        for (Id n : sizes) if (n) lengths_.push_back(round(n));
        if (lengths_.empty()) throw std::invalid_argument("no experts");
        std::sort(lengths_.begin(), lengths_.end());
        lengths_.erase(std::unique(lengths_.begin(), lengths_.end()), lengths_.end());
        min_ = lengths_.front();
        keys_.resize(count_+chunks.size());
        bins_.resize(lengths_.size());
        masks_.resize((bins_.size()+63)/64);
        layerStart_.reserve(layers_+1);
        pins_.reserve(width);
        order_.reserve(width);
        if (fixed()) fixed_.resize(lengths_.size());
        // One heap per populated (layer, size band), not one per record
        // length. Only candidate selection is coarse. Allocations are exact.
        for (Id l=0; l<layers_; ++l) {
            layerStart_.push_back(heaps_.size());
            std::vector<Id> index(fixed() ? lengths_.size() : bands, none);
            std::vector<Id> n(index.size());
            for (Id i=l*width; i<(l+1)*width; ++i) {
                if (!sizes[i]) continue;
                auto &k = keys_[i];
                k.bytes = sizes[i];
                k.len = round(k.bytes);
                k.kind = std::lower_bound(lengths_.begin(),lengths_.end(),k.len)-lengths_.begin();
                Id b = fixed() ? k.kind : std::min(bands-1, Id(k.len/min_-1));
                if (index[b] == none) {
                    index[b] = heaps_.size();
                    heaps_.push_back({});
                    if (fixed()) fixed_[b].heaps.push_back(index[b]);
                }
                k.heap = index[b];
                ++n[b];
            }
            for (Id b=0; b<n.size(); ++b) if (n[b]) {
                heaps_[index[b]].ids.reserve(n[b]);
                if (fixed()) {
                    fixed_[b].all += n[b];
                    fixed_[b].least = std::max(fixed_[b].least,n[b]);
                }
            }
        }
        layerStart_.push_back(heaps_.size());
        heads_.resize(heaps_.size());
        phase_.resize(2*layers_);
        for (Id d=0; d<layers_; ++d)
            phase_[d] = phase_[d+layers_] = 1./(1.+(p_.fork ? .45 : 0.)*d/std::max(1u,layers_-1));
        for (Id a=0; a<fade_.size(); ++a) {
            fade_[a] = std::exp2(-double(a)/(p_.fork ? 256 : 64));
            fast_[a] = std::exp2(-double(a)/8);
        }
        if (fixed()) planFixed();
        reset();
    }

    // Reset after releasing the store. Restoring starts at the floor.
    void reset() {
        stats_ = {};
        step_ = tick_ = serial_ = 0;
        live_ = 0;
        active_ = false;
        pins_.clear();
        for (auto &k : keys_) {
            k.pos = {};
            k.history = {};
            k.pin = k.guess = 0;
            k.bin = k.stage = k.index = none;
        }
        for (auto &h : heaps_) h.ids.clear();
        std::fill(heads_.begin(),heads_.end(),infinity);
        std::fill(masks_.begin(),masks_.end(),0);
        std::fill(bins_.begin(),bins_.end(),none);
        if (fixed()) {
            live_ = 1;
            stats_.capacity = chunks_[0];
            Bytes cursor = 0;
            for (Id b=0; b<fixed_.size(); ++b) {
                auto &f = fixed_[b];
                f.free.clear();
                for (Id j=0; j<f.slots; ++j, cursor+=lengths_[b]) f.free.push_back(cursor);
            }
            stats_.holes = stats_.capacity-cursor;
        } else {
            while (live_ < floor_) grow();
        }
    }

    [[nodiscard]] Stats stats() const { return stats_; }
    [[nodiscard]] Id liveChunks() const { return live_; }
    [[nodiscard]] Bytes nextGrowth() const { return live_ < chunks_.size() ? chunks_[live_] : 0; }
    [[nodiscard]] Bytes nextRelease() const { return live_ > floor_ ? chunks_[live_-1] : 0; }
    [[nodiscard]] Id lookup(Id block, Id expert) const {
        Id i = key(block,expert);
        return keys_[i].pos.chunk == none ? none : i;
    }
    [[nodiscard]] Address address(Id slot) const { return keys_.at(slot).pos; }
    // Register completed, retained guesses only. Revoke the tag before its
    // staging place is reused. It never confers a resident hit.
    void stage(Id b, Id e, Id tag) { keys_[key(b,e)].stage = tag; }
    void unstage(Id b, Id e) { stage(b,e,none); }
    void clearStaging() { for (auto &k : keys_) k.stage = none; }
    // Call after beginStep, ahead of this layer. A guess is a soft hint,
    // expires next step and never reserves a destination or records a use.
    void guess(Id b, Id e) { keys_[key(b,e)].guess = step_; }
    // Read-only view for the prefetcher. Do not age an expert or make
    // it resident on the strength of a prediction.
    [[nodiscard]] double affinity(Id b,Id e) const {
        const auto &h=keys_[key(b,e)].history;
        auto age=tick_-h.last;
        return h.counted?h.freq*recent(age):0.;
    }

    // Quiescent points only, after finishing/abandoning the preceding load.
    bool grow() {
        if (active_ || !nextGrowth()) return false;
        Id s = count_ + live_;
        auto &root = keys_[s];
        root.pos = {live_,0};
        root.prev = root.next = s;
        stats_.capacity += chunks_[live_++];
        addGap(s);
        return true;
    }
    template<class Evict> Bytes shrink(Evict &&evict) {
        if (active_ || !nextRelease()) return 0;
        Id s = count_+live_-1;
        while (keys_[s].next != s) remove(keys_[s].next,evict);
        dropGap(s);
        Bytes n = chunks_[--live_];
        stats_.capacity -= n;
        return n;
    }

    // A new prompt discounts every frequency once, as the fork's single
    // history does (SlotRecycler).
    void beginStep(bool decode, bool newPrompt, Id rows) {
        if (active_) throw std::logic_error("unfinished layer");
        ++step_;
        decode_ = decode;
        if (decode) ++tick_;
        else clearStaging();
        scan_ = !decode && (rows >= 96 || p_.skipPrompt);
        if (newPrompt && p_.fork) {
            for (auto &k : keys_) {
                auto &h = k.history;
                h.freq *= p_.preserve ? .25 : .03125;
                h.fast = 0;
                h.prompt = h.burst = false;
            }
            for (Id b=0; b<heaps_.size(); ++b) rebuild(b);
        }
    }


    // Pin the entire deduplicated load before making any new reservation.
    // As in ExpertStore::route, filter masked/shared IDs at the caller.
    void beginLayer(Id block, std::span<const Id> experts) {
        if (!step_ || active_ || block >= layers_ || experts.size() > width_)
            throw std::logic_error("invalid layer load");
        ++serial_;
        layer_ = block;
        pins_.clear();
        order_.clear();
        for (Id e : experts) {
            Id i = key(block,e);
            auto &k = keys_[i];
            if (!k.bytes || k.pin == serial_) throw std::invalid_argument("masked or repeated expert");
            k.pin = serial_;
            bool hit = k.pos.chunk != none;
            if (!hit) order_.push_back(pins_.size());
            pins_.push_back({e,hit ? i : none,hit ? none : k.stage,hit});
        }
        active_ = true;
        for (auto &entry : pins_) {
            auto &k = keys_[block*width_+entry.expert];
            auto &h = k.history;
            k.stage = none;
            k.bypass = p_.secondTouch && decode_ && !h.prompt && entry.staged == none;
            if (!scan_) {
                Bytes age = tick_-h.last;
                h.freq = h.freq*decay(age)+1.;
                if (p_.shortMemory) h.fast = h.fast*recent(age)+1.;
                h.burst = h.prompt && age == 1;
                h.prompt = h.counted = true;
                h.last = tick_;
                h.when = serial_;
            } else if (!entry.hit) {
                h.counted = false;
                h.when = serial_;
            }
        }
        for (Id b=layerStart_[block]; b<layerStart_[block+1]; ++b) rebuild(b);
    }

    // Returns in the input order, valid until the next beginLayer/reset.
    // A miss is reserved immediately. Finish writing it before the next
    // layer or discard it on failure. A none slot has no memory: see README.
    template<class Evict> [[nodiscard]] std::span<const Placement> admit(Evict &&evict) {
        if (!active_) throw std::logic_error("beginLayer first");
        const Id base = layer_*width_;
        std::sort(order_.begin(),order_.end(),[&](Id a,Id b) {
            Id i = base+pins_[a].expert, j = base+pins_[b].expert;
            return keys_[i].len != keys_[j].len ? keys_[i].len > keys_[j].len : i < j;
        });
        for (Id ix : order_) {
            auto &entry = pins_[ix];
            Id i = base+entry.expert;
            auto &k = keys_[i];
            if (k.bypass || !place(i,evict)) continue;
            entry.slot = i;
            stats_.used += k.len;
            stats_.padding += k.len-k.bytes;
            ++stats_.resident;
        }
        for (const auto &entry : pins_) if (entry.slot != none) {
            Id i = entry.slot;
            auto &k = keys_[i];
            score(i);
            auto &v = heaps_[k.heap].ids;
            k.index = v.size();
            v.push_back(i);
            up(v,k.index);
            publish(k.heap);
        }
        active_ = false;
        return pins_;
    }

    // Only immediately after a failed group admit, BEFORE publishing any
    // new addresses or issuing reads for this layer. Abort that entire plan
    // (releasing its pins), invalidate the old resident table, then reserve
    // again cold without counting the request twice. Retain live buffers,
    // frequency history and staging tags. Check for none again: the caller
    // must provide a floor that can hold the largest layer from cold.
    template<class Invalidate>
    [[nodiscard]] std::span<const Placement> retryCold(Invalidate &&invalidate) {
        if (active_ || p_.layout!=Layout::Group || p_.secondTouch ||
            std::none_of(pins_.begin(),pins_.end(),[](const Placement &x){ return x.slot==none; }))
            throw std::logic_error("cold retry requires a failed group plan");
        order_.clear();
        for (Id j=0; j<pins_.size(); ++j) {
            auto &x = pins_[j];
            if (!x.hit && x.slot!=none) discard(layer_,x.expert);
            x.hit = false;
            x.slot = none;
            order_.push_back(j);
        }
        for (Id s=count_; s<count_+live_; ++s)
            while (keys_[s].next!=s) remove(keys_[s].next,invalidate);
        active_ = true;
        return admit(invalidate);
    }

    // Hy4: between layer loads, make a prompt's next-layer expert
    // resident in free space only, never evicting anything, so that its read
    // can land straight in its slot while the current layer computes. It
    // ranks as a prompt entry admitted by a scan. The caller finishes the
    // read before the next admit, or discards the slot.
    [[nodiscard]] Id placeAhead(Id b, Id e) {
        if (active_ || fixed() || p_.layout != Layout::Group) return none;
        Id i = key(b,e);
        auto &k = keys_[i];
        if (!k.bytes || k.pos.chunk != none || fit(k.kind) == none) return none;
        auto never = [](Id,Id) { throw std::logic_error("read-ahead placement evicts nothing"); };
        if (!place(i,never)) return none;
        k.stage = none;
        k.history.counted = false;
        k.history.when = serial_;
        stats_.used += k.len;
        stats_.padding += k.len-k.bytes;
        ++stats_.resident;
        score(i);
        auto &v = heaps_[k.heap].ids;
        k.index = v.size();
        v.push_back(i);
        up(v,k.index);
        publish(k.heap);
        return i;
    }

    // placeAhead for a store with no free slot of the size:
    // take the slots the recycler would evict next anyway among prompt
    // entries (zero cost, from the layer just visited backwards, as group()),
    // but never one pinned by the layer now on the GPU, one of the current
    // layer or of block b (the next layer, whose routes are not known yet),
    // or one whose score is non-zero (a counted decode resident). The caller
    // clears the evicted entries' addresses (evict) before the GPU can
    // route to them again.
    template<class Evict> [[nodiscard]] Id placeAheadEvict(Id b, Id e, Evict &&evict) {
        if (active_ || fixed() || p_.layout != Layout::Group) return none;
        Id i = key(b,e);
        auto &k = keys_[i];
        if (!k.bytes || k.pos.chunk != none) return none;
        if (fit(k.kind) == none) {
            auto g = groupAhead(k.len,b);
            if (g.before == none) return none;
            while (keys_[g.before].next != g.after) remove(keys_[g.before].next,evict);
        }
        return placeAhead(b,e);
    }
    // a prompt is held between passes and resumes at block b
    // (none: no prompt held). Only orders decode misses' victims (group).
    void promptAt(Id b) noexcept { promptNext_ = b; }
    // Whether read-ahead eviction may take resident i (placeAheadEvict).
    [[nodiscard]] bool evictableAhead(Id i, Id b) const {
        if (pinned(i)) return false;
        const Id layer = i/width_;
        return layer != layer_ && layer != b && keys_[i].loss == 0;
    }

    // ExpertStore::abandon already clears the external table.
    void discard(Id b, Id e) {
        if (active_) throw std::logic_error("discard after admit");
        Id i = lookup(b,e);
        auto noop = [](Id,Id){};
        if (i != none) remove(i,noop);
    }

private:
    static constexpr Id bands = 8;
    static constexpr double infinity = std::numeric_limits<double>::infinity();
    struct History {
        double freq = 0, fast = 0;
        Bytes last = 0, when = 0;
        bool prompt = false, burst = false, counted = false;
    };
    struct Key {
        History history;
        Address pos;
        Bytes pin = 0, guess = 0;
        double loss = 0;
        Id bytes = 0, len = 0, kind = 0, heap = 0, index = none, stage = none;
        Id prev = none, next = none, gapPrev = none, gapNext = none, bin = none;
        bool bypass = false;
    };
    struct Heap { std::vector<Id> ids; };
    struct Pool {
        Id all = 0, least = 0, slots = 0;
        std::vector<Id> heaps;
        std::vector<Bytes> free;
    };
    Policy p_;
    Id width_, count_, floor_, layers_, live_ = 0, layer_ = 0, min_;
    bool active_ = false, scan_ = false, decode_ = false;
    // the block a prompt held between its passes resumes at
    // (promptAt), none while no prompt is held.
    Id promptNext_ = ~Id{0};
    Bytes tick_ = 0, serial_ = 0, step_ = 0;
    Stats stats_;
    std::vector<Bytes> chunks_, masks_;
    std::vector<Id> lengths_, bins_, layerStart_, order_;
    std::vector<Key> keys_;
    std::vector<Heap> heaps_;
    std::vector<Pool> fixed_;
    std::vector<Placement> pins_;
    std::vector<double> heads_, phase_;
    std::array<double,4096> fade_, fast_;

    bool fixed() const { return p_.layout == Layout::Fixed; }
    Id round(Id n) const {
        Bytes v = ((Bytes(n)+p_.unit-1)/p_.unit)*p_.unit;
        if (v > UINT32_MAX) throw std::invalid_argument("record too large");
        return Id(v);
    }
    Id key(Id b, Id e) const {
        if (b >= layers_ || e >= width_) throw std::out_of_range("expert");
        return b*width_+e;
    }
    double decay(Bytes a) const { return a < fade_.size() ? fade_[a] : 0.; }
    double recent(Bytes a) const { return a < fast_.size() ? fast_[a] : 0.; }
    void score(Id i) {
        auto &k = keys_[i];
        auto &h = k.history;
        Bytes age = tick_-h.last;
        double s = h.counted ? h.freq*decay(age) : 0.;
        if (p_.shortMemory && h.counted) s += 2.*h.fast*recent(age);
        if (!p_.fork && h.counted) s += 1.; // SlotRecycler::freqScore
        s /= 1.+double(age);
        if (p_.fork) {
            if (!h.prompt) s *= .5;
            if (h.burst && age <= 1) s *= 1.5;
        }
        k.loss = p_.bytes ? s*k.bytes : s;
    }
    double cost(Id i) const {
        auto &k = keys_[i];
        double loss = k.loss * phase_[i/width_+layers_-1-layer_];
        return p_.protect && k.guess == step_ ? loss*4 : loss;
    }
    bool less(Id i, Id j) const {
        auto &a = keys_[i], &b = keys_[j];
        if (a.loss != b.loss) return a.loss < b.loss;
        return a.history.when != b.history.when ? a.history.when < b.history.when : i < j;
    }
    void swapAt(std::vector<Id> &v, Id a, Id b) {
        std::swap(v[a],v[b]);
        keys_[v[a]].index = a;
        keys_[v[b]].index = b;
    }
    void up(std::vector<Id> &v, Id x) {
        while (x && less(v[x],v[(x-1)/2])) {
            swapAt(v,x,(x-1)/2);
            x = (x-1)/2;
        }
    }
    void down(std::vector<Id> &v, Id x) {
        while (2*x+1 < v.size()) {
            Id child = 2*x+1;
            if (child+1 < v.size() && less(v[child+1],v[child])) ++child;
            if (!less(v[child],v[x])) break;
            swapAt(v,child,x);
            x = child;
        }
    }
    void publish(Id b) {
        auto &v = heaps_[b].ids;
        heads_[b] = v.empty() ? infinity : keys_[v.front()].loss;
    }
    void rebuild(Id b) {
        auto &v = heaps_[b].ids;
        Id n = 0;
        for (Id i : v) {
            if (active_ && keys_[i].pin == serial_) { keys_[i].index = none; continue; }
            score(i);
            keys_[i].index = n;
            v[n++] = i;
        }
        v.resize(n);
        for (Id x=n/2; x; --x) down(v,x-1);
        publish(b);
    }
    void eraseHeap(Id i) {
        auto &k = keys_[i];
        auto &v = heaps_[k.heap].ids;
        Id x = k.index;
        swapAt(v,x,v.size()-1);
        v.pop_back();
        k.index = none;
        if (x < v.size()) {
            if (x && less(v[x],v[(x-1)/2])) up(v,x);
            else down(v,x);
        }
        publish(k.heap);
    }

    // A buffer is a circular list of residents with a pinned sentinel. Its
    // leading/trailing edges are distinct. The gap after each predecessor is
    // binned by the largest record it fits. Smaller gaps cost no bin nodes.
    Bytes start(Id i) const { return i < count_ ? keys_[i].pos.offset : chunks_[i-count_]; }
    Bytes end(Id i) const { return keys_[i].pos.offset+keys_[i].len; }
    Bytes gap(Id i) const { return start(keys_[i].next)-end(i); }
    void addGap(Id i) {
        auto &k = keys_[i];
        Bytes n = gap(i);
        if (n < min_) { stats_.holes += n; return; }
        Id b = std::upper_bound(lengths_.begin(),lengths_.end(),n)-lengths_.begin()-1;
        k.bin = b;
        k.gapPrev = none;
        k.gapNext = bins_[b];
        if (k.gapNext != none) keys_[k.gapNext].gapPrev = i;
        bins_[b] = i;
        masks_[b/64] |= Bytes(1) << (b%64);
    }
    void dropGap(Id i) {
        auto &k = keys_[i];
        Id b = k.bin;
        if (b == none) { stats_.holes -= gap(i); return; }
        (k.gapPrev == none ? bins_[b] : keys_[k.gapPrev].gapNext) = k.gapNext;
        if (k.gapNext != none) keys_[k.gapNext].gapPrev = k.gapPrev;
        if (bins_[b] == none) masks_[b/64] &= ~(Bytes(1) << (b%64));
        k.bin = none;
    }
    Id fit(Id kind) const {
        Id word = kind/64;
        Bytes bits = masks_[word] & (~Bytes(0) << (kind%64));
        while (!bits && ++word < masks_.size()) bits = masks_[word];
        return bits ? bins_[word*64+std::countr_zero(bits)] : none;
    }
    template<class Evict> void remove(Id i, Evict &evict) {
        auto &k = keys_[i];
        evict(i/width_,i%width_);
        eraseHeap(i);
        if (fixed()) fixed_[k.kind].free.push_back(k.pos.offset);
        else {
            dropGap(k.prev);
            dropGap(i);
            keys_[k.prev].next = k.next;
            keys_[k.next].prev = k.prev;
            addGap(k.prev);
        }
        stats_.used -= k.len;
        stats_.padding -= k.len-k.bytes;
        --stats_.resident;
        k.pos = {};
    }

    struct Group { Id before = none, after = none; double cost = infinity; };
    bool pinned(Id i) const { return i >= count_ || keys_[i].pin == serial_; }
    // For each possible left edge through this anchor take just enough
    // neighbours on the right. Never move a record or cross a pin/buffer.
    void consider(Id i, Id n, Group &best) const {
        double partial = cost(i);
        Id left = keys_[i].prev, right = keys_[i].next;
        while (partial < best.cost) {
            Id stop = right;
            double c = partial;
            while (start(stop)-end(left) < n && !pinned(stop) && c < best.cost) {
                c += cost(stop);
                stop = keys_[stop].next;
            }
            Bytes span = start(stop)-end(left);
            if (span >= n) {
                Bytes tail = span-n;
                if (p_.softHoles) {
                    const Bytes target = Bytes(min_)*p_.tailScale;
                    if (tail < target) c *= 1.+double(tail)/min_;
                } else if (tail && tail < min_) c *= 2.;
                if (c < best.cost) best = {left,stop,c};
            }
            if (start(right)-end(left) >= n || pinned(left)) break;
            partial += cost(left);
            left = keys_[left].prev;
        }
    }
    Group group(Id n) const {
        Group best;
        // Prompt (uncounted) entries all cost 0. A prompt visits the layers in
        // a cycle that is larger than the store, so the entry whose next use
        // is farthest is the one of the layer just visited: take zero-cost
        // anchors from the current layer backwards (most recent first), not
        // from the next layer, which a later chunk reaches first. Counted
        // (decode) residents stay above every prompt entry as in the fork.
        // while a prompt is held between its passes, a decode
        // miss scans from the prompt's last block backwards instead
        // (promptAt): the prompt's next blocks, which it reaches within this
        // chunk, go last, the ones it just left first.
        const Id origin = decode_ && promptNext_ < layers_ ? (promptNext_+layers_-1)%layers_ : layer_;
        for (Id d=layers_; d-- > 0 && best.cost>0;) {
            Id layer = (origin+1+d)%layers_;
            for (Id b=layerStart_[layer]; b<layerStart_[layer+1]; ++b)
                if (heads_[b] == 0 && !heaps_[b].ids.empty()) consider(heaps_[b].ids.front(),n,best);
        }
        for (Id d=0; d<layers_ && best.cost>0; ++d) {
            Id layer = (layer_+1+d)%layers_;
            for (Id b=layerStart_[layer]; b<layerStart_[layer+1]; ++b)
                if (heads_[b]*phase_[d] < best.cost) consider(heaps_[b].ids.front(),n,best);
        }
        // A heap head can be trapped between pins. Exhaustive fallback
        // before declaring failure, only if every shortlisted anchor failed.
        if (best.before == none)
            for (const auto &h : heaps_)
                for (Id i : h.ids) consider(i,n,best);
        return best;
    }
    // consider() with read-ahead's limits: a group holds only
    // entries evictableAhead, so its cost is 0.
    void considerAhead(Id i, Id n, Id b, Group &best) const {
        if (!evictableAhead(i,b)) return;
        Id left = keys_[i].prev, right = keys_[i].next;
        for (;;) {
            Id stop = right;
            while (start(stop)-end(left) < n && stop < count_ && evictableAhead(stop,b))
                stop = keys_[stop].next;
            Bytes span = start(stop)-end(left);
            if (span >= n) {
                double c = 0;
                Bytes tail = span-n;
                if (p_.softHoles) {
                    const Bytes target = Bytes(min_)*p_.tailScale;
                    if (tail < target) c = double(tail)/min_;
                } else if (tail && tail < min_) c = 1.;
                if (best.before == none || c < best.cost) best = {left,stop,c};
                return;
            }
            if (left >= count_ || !evictableAhead(left,b)) return;
            left = keys_[left].prev;
        }
    }
    // Zero-cost anchors from the current layer backwards, as group().
    Group groupAhead(Id n, Id b) const {
        Group best;
        for (Id d=layers_; d-- > 0 && (best.before == none || best.cost > 0);) {
            Id layer = (layer_+1+d)%layers_;
            if (layer == layer_ || layer == b) continue;
            for (Id h=layerStart_[layer]; h<layerStart_[layer+1]; ++h)
                if (heads_[h] == 0 && !heaps_[h].ids.empty()) considerAhead(heaps_[h].ids.front(),n,b,best);
            if (best.before != none) break;
        }
        return best;
    }
    Id cheapest(const Pool *pool) const {
        Id id = none;
        double best = infinity;
        auto check = [&](Id b) {
            if (heaps_[b].ids.empty()) return;
            Id i = heaps_[b].ids.front();
            double c = cost(i);
            if (c < best || (c == best && less(i,id))) { id = i; best = c; }
        };
        if (pool) { for (Id b : pool->heaps) check(b); }
        else {
            double max = best;
            for (Id b=0; b<heads_.size(); ++b) if (heads_[b] < infinity && heads_[b] <= max) {
                check(b);
                max = best/phase_[layers_-1];
            }
        }
        return id;
    }
    template<class Evict> bool place(Id i, Evict &evict) {
        auto &k = keys_[i];
        if (fixed()) {
            auto &f = fixed_[k.kind];
            if (f.free.empty()) {
                Id v = cheapest(&f);
                if (v == none) return false;
                remove(v,evict);
            }
            k.pos = {0,f.free.back()};
            f.free.pop_back();
            return true;
        }
        Id prev = fit(k.kind);
        while (prev == none) {
            if (p_.layout == Layout::Single) {
                Id v = cheapest(nullptr);
                if (v == none) return false;
                remove(v,evict);
                prev = fit(k.kind);
            } else {
                auto g = group(k.len);
                if (g.before == none) return false;
                prev = g.before;
                while (keys_[prev].next != g.after) remove(keys_[prev].next,evict);
            }
        }
        auto &left = keys_[prev];
        dropGap(prev);
        k.prev = prev;
        k.next = left.next;
        k.pos = {left.pos.chunk,end(prev)};
        left.next = keys_[k.next].prev = i;
        addGap(i);
        return true;
    }

    // Fixed-pool comparator only: Splash's common share, subject to the
    // per-size layer minimum where feasible. Smaller budgets use a one-slot
    // minimum and must serve any excess pins outside the cache.
    void planFixed() {
        if (chunks_.size()!=1) throw std::invalid_argument("fixed pools require one buffer");
        auto plan = [&](double share,bool full) {
            Bytes sum = 0;
            for (Id b=0; b<fixed_.size(); ++b) {
                auto &f = fixed_[b];
                f.slots = std::max(full ? f.least : 1u, Id(share*f.all));
                sum += Bytes(f.slots)*lengths_[b];
            }
            return sum;
        };
        bool full = plan(0,true) <= chunks_[0];
        if (plan(0,full) > chunks_[0]) throw std::invalid_argument("too small for fixed pools");
        double lo = 0, hi = 1;
        for (int j=0; j<64; ++j) {
            double mid = (lo+hi)*.5;
            (plan(mid,full) <= chunks_[0] ? lo : hi) = mid;
        }
        plan(lo,full);
        for (auto &f : fixed_) f.free.reserve(f.slots);
    }
};

} // namespace hy4
