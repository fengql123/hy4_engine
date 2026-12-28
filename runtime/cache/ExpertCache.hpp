#pragma once

// Header-only C++20, single writer under the expert store lock. The caller
// owns all data buffers, reads and fences. Slots are opaque 32-bit handles,
// not byte offsets. No allocations on the serving path.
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
        Id expert, slot;
        bool hit;
    };
    struct Stats {
        Bytes capacity = 0, used = 0, padding = 0, holes = 0;
        Id resident = 0;
    };

    // sizes[block*width+expert] = complete file record bytes, 0 if masked.
    // chunks lists the floor buffers first, followed by the elastic buffers.
    // Construct at the floor. grow() only after the corresponding allocation.
    // arc: a test switch (HY4_EXPERT_CACHE=arc). The order experts leave in is then ARC's, in bytes instead of slots, as
    // model::SlotRecycler has it for slots of one size. The expert ARC names leaves with as few bytes of neighbours as
    // the new one needs.
    ExpertCache(std::span<const Id> sizes, Id width, std::span<const Bytes> chunks, Id floor = 1, bool arc = false)
        : width_(width), count_(sizes.size()), floor_(floor), arc_(arc), chunks_(chunks.begin(),chunks.end()) {
        if (!width || sizes.empty() || sizes.size()%width || !floor || floor > chunks.size() ||
            sizes.size()+chunks.size() >= none)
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
        // One heap per populated (layer, size band), not one per record
        // length. Only candidate selection is coarse. Allocations are exact.
        for (Id l=0; l<layers_; ++l) {
            layerStart_.push_back(heaps_.size());
            std::array<Id,bands> index, n{};
            index.fill(none);
            for (Id i=l*width; i<(l+1)*width; ++i) {
                if (!sizes[i]) continue;
                auto &k = keys_[i];
                k.bytes = sizes[i];
                k.len = round(k.bytes);
                k.kind = std::lower_bound(lengths_.begin(),lengths_.end(),k.len)-lengths_.begin();
                Id b = std::min(bands-1, Id(k.len/min_-1));
                if (index[b] == none) {
                    index[b] = heaps_.size();
                    heaps_.push_back({});
                }
                k.heap = index[b];
                ++n[b];
            }
            for (Id b=0; b<bands; ++b) if (n[b]) heaps_[index[b]].ids.reserve(n[b]);
        }
        layerStart_.push_back(heaps_.size());
        heads_.resize(heaps_.size());
        phase_.resize(2*layers_);
        nearness_.resize(layers_);
        for (Id d=0; d<layers_; ++d)
            phase_[d] = phase_[d+layers_] = 1./(1.+.45*d/std::max(1u,layers_-1));
        for (Id a=0; a<fade_.size(); ++a) fade_[a] = std::exp2(-double(a)/256);
        reset();
    }

    // Reset after releasing the store. Restoring starts at the floor.
    void reset() {
        stats_ = {};
        tick_ = serial_ = 0;
        tokens_ = rates_ = {};
        passRows_ = 1;
        live_ = 0;
        active_ = false;
        pins_.clear();
        for (auto &k : keys_) {
            k.pos = {};
            k.history = {};
            k.pin = 0;
            k.reading = false;
            k.bin = k.index = none;
            k.list = k.was = Out;
            k.scanned = false;
        }
        lists_ = {};
        target_ = 0;
        noTurns();
        for (auto &h : heaps_) h.ids.clear();
        std::fill(heads_.begin(),heads_.end(),infinity);
        std::fill(masks_.begin(),masks_.end(),0);
        std::fill(bins_.begin(),bins_.end(),none);
        while (live_ < floor_) grow();
        usePrior();
    }

    // How often each expert was picked in other text, a share of its layer's picks: it counts as one token of the replies,
    // so that it orders the experts nobody picked yet, and fades behind the first real ones. Before the first load.
    void prior(std::span<const double> shares) {
        if (shares.size() != count_ || started_) throw std::logic_error("invalid expert prior");
        prior_.assign(shares.begin(),shares.end());
        usePrior();
    }
    [[nodiscard]] Stats stats() const { return stats_; }
    [[nodiscard]] Id liveChunks() const { return live_; }
    [[nodiscard]] Bytes nextGrowth() const { return live_ < chunks_.size() ? chunks_[live_] : 0; }
    // Startup only, before serving: `growth` takes the place of the chunks not taken yet, and the first `floor` chunks are
    // the floor, which shrink() leaves and reset() takes again. The sentinels of chunks not taken are inactive.
    void plan(std::span<const Bytes> growth, Id floor) {
        if (active_ || !floor || floor > live_+growth.size() || growth.size() >= none-count_-live_)
            throw std::logic_error("invalid expert growth");
        for (auto n : growth) if (!n) throw std::invalid_argument("empty buffer");
        chunks_.resize(live_);
        chunks_.insert(chunks_.end(),growth.begin(),growth.end());
        keys_.resize(count_+chunks_.size());
        floor_ = floor;
    }
    [[nodiscard]] Bytes nextRelease() const { return live_ > floor_ ? chunks_[live_-1] : 0; }
    [[nodiscard]] Id lookup(Id block, Id expert) const {
        Id i = key(block,expert);
        return keys_[i].pos.chunk == none ? none : i;
    }
    [[nodiscard]] Address address(Id slot) const { return keys_.at(slot).pos; }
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

    // rows: the tokens this step routes, whose picks are counted. resumed: a later pass over the same tokens.
    void beginStep(bool decode, Id rows, bool resumed = false) {
        if (active_) throw std::logic_error("unfinished layer");
        started_ = true;
        decode_ = decode;
        scan_ = !decode && rows >= 96;
        if (decode) {
            ++tick_;
            passRows_ += (rows-passRows_)/8;
        }
        auto &tokens = tokens_[decode];
        if (!resumed && (tokens += rows) >= 2*memory) {
            tokens *= .5;
            for (auto &k : keys_) k.history.picks[decode] *= .5;
        }
        for (Id kind=0; kind<2; ++kind) rates_[kind] = tokens_[kind] > 0 ? passRows_/tokens_[kind] : 0.;
    }

    // Layers in turn: a long prompt comes back to a layer only after all the others, and then needs nearly every expert of it. So what an expert is worth
    // counts the more the sooner its layer's turn comes, until noTurns().
    // [from, end): the layers whose turn it is, for blocks of rows that go through them one after the other: their experts stay. [end, until): those that
    // come next, read ahead: theirs leave only if nothing else can. stop: where the turns end. All may run past the last layer into the next round.
    void turn(Id from, Id end, Id until, Id stop) {
        if (end < from || until < end || stop < until || stop > from+layers_) throw std::invalid_argument("invalid turn");
        inTurns_ = true;
        from_ = from; now_ = end-from; soon_ = until-from;
        for (Id b=0; b<layers_; ++b) nearness_[b] = turnsAway(b) < stop-from ? double(layers_)/std::max(1u,turnsAway(b)) : 1.;
    }
    void noTurns() { inTurns_ = false; }
    // The picks to expect of an expert, whether it is here or not.
    [[nodiscard]] double worth(Id b, Id e) {
        const Id i = key(b,e);
        score(i);
        return keys_[i].bytes ? keys_[i].loss/keys_[i].bytes : 0.;
    }

    // Pin the entire deduplicated load before making any new reservation.
    // As in ExpertStore::route, filter masked/shared IDs at the caller.
    // picks: how many tokens routed to each expert of the block.
    void beginLayer(Id block, std::span<const Id> experts, std::span<const Id> picks) {
        if (!started_ || active_ || block >= layers_ || experts.size() > width_ || picks.size() != width_)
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
            pins_.push_back({e,hit ? i : none,hit});
        }
        active_ = true;
        for (auto &entry : pins_) {
            auto &k = keys_[block*width_+entry.expert];
            auto &h = k.history;
            if (arc_ && entry.hit) touch(block*width_+entry.expert);
            h.picks[decode_] += picks[entry.expert];
            if (!scan_) {
                Bytes age = tick_-h.last;
                h.freq = h.freq*decay(age)+1.;
                h.counted = true;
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
            const List was = k.list;
            if (arc_) forget(i,was);
            if (!place(i,evict,was)) continue;
            if (arc_) enter(i,was);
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
    // and the history. Check for none again: the caller
    // must provide a floor that can hold the largest layer from cold.
    template<class Invalidate>
    [[nodiscard]] std::span<const Placement> retryCold(Invalidate &&invalidate) {
        if (active_ ||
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

    // Hy4: between layer loads, makes an expert of block b, the next one a
    // prompt reaches, resident, so that its read can land straight in its
    // slot while the current layer computes. It takes free space or the
    // place a routed expert would (group), never a slot of the layer now on
    // the GPU, whose table must not change, one of block b or one another
    // read has yet to fill. It ranks as a prompt entry admitted by a scan. The caller clears
    // the evicted entries' addresses (evict) before the GPU can route to
    // them again. Nothing evicts the slot until the caller says that its read
    // ended (landed) or gives it back (discard).
    template<class Evict> [[nodiscard]] Id placeAhead(Id b, Id e, Evict &&evict) {
        return placeRead(b,e,[&](Id i) {
            avoid_ = b;
            const bool placed = place(i,evict);
            avoid_ = none;
            return placed;
        });
    }
    // The same in the place of experts that are worth less together.
    template<class Evict> [[nodiscard]] Id placeBetter(Id b, Id e, Evict &&evict) {
        return placeRead(b,e,[&](Id i) {
            score(i);
            avoid_ = b;
            most_ = keys_[i].loss;
            const bool placed = place(i,evict);
            most_ = infinity;
            avoid_ = none;
            return placed;
        });
    }
    // The same in free space alone.
    [[nodiscard]] Id placeFree(Id b, Id e) {
        return placeRead(b,e,[&](Id i) {
            auto noop = [](Id,Id){};
            return fit(keys_[i].kind) != none && place(i,noop);
        });
    }
    // The read into a slot placed ahead ended: it ranks as any prompt entry.
    void landed(Id b, Id e) { keys_[key(b,e)].reading = false; }
    // ExpertStore::abandon already clears the external table.
    void discard(Id b, Id e) {
        if (active_) throw std::logic_error("discard after admit");
        Id i = lookup(b,e);
        auto noop = [](Id,Id){};
        if (i != none) remove(i,noop);
    }

private:
    void usePrior() {
        if (prior_.empty()) return;
        tokens_[1] = 1;
        rates_[1] = passRows_;
        for (Id i=0; i<count_; ++i) keys_[i].history.picks[1] = 16*prior_[i];
    }
    template<class Place> Id placeRead(Id b, Id e, Place &&placed) {
        if (active_) return none;
        const Id i = key(b,e);
        auto &k = keys_[i];
        if (!k.bytes || k.pos.chunk != none) return none;
        const List was = k.list;
        if (arc_) unlink(i);
        if (!placed(i)) {
            if (arc_ && was != Out) append(i,was);
            return none;
        }
        if (arc_) {
            prepend(i,Recent);
            k.scanned = true;
            k.was = was == Out ? Recent : was; // its first use counts as a claim (touch)
        }
        k.reading = true;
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
    // unit: the GPU's cache line. A slot may be filled while the GPU reads the one beside it.
    static constexpr Id bands = 8, unit = 128, tailScale = 3;
    // Tokens after which the counts of picks fade by half.
    static constexpr double memory = 1<<17;
    static constexpr double infinity = std::numeric_limits<double>::infinity();
    struct History {
        double freq = 0; // of the decode passes, fading
        std::array<double,2> picks{}; // of all prompt tokens and of all reply tokens
        Bytes last = 0, when = 0;
        bool counted = false;
    };
    using List = uint8_t;
    static constexpr List Out = 0, Recent = 1, Frequent = 2, GoneRecent = 3, GoneFrequent = 4;
    struct Key {
        History history;
        Address pos;
        Bytes pin = 0;
        double loss = 0;
        Id bytes = 0, len = 0, kind = 0, heap = 0, index = none;
        Id prev = none, next = none, gapPrev = none, gapNext = none, bin = none;
        bool reading = false; // read ahead, its read not known to have ended
        // ARC: the list it is in, whether a scan or a read ahead brought it, and for one read ahead and not used yet,
        // the list it came from (Recent: none).
        uint8_t list = Out, was = Out;
        bool scanned = false;
        Id older = none, newer = none;
    };
    struct Order { Id head = none, tail = none; Bytes bytes = 0; };
    struct Heap { std::vector<Id> ids; };
    Id width_, count_, floor_, layers_, live_ = 0, layer_ = 0, min_;
    bool started_ = false, active_ = false, scan_ = false, decode_ = false;
    bool arc_ = false, ghosts_ = false;
    std::array<Order,5> lists_{};
    Bytes target_ = 0; // ARC: the bytes of experts used once
    // While placeAhead places: the block whose residents stay. While placeBetter does: what those that leave may be worth.
    Id avoid_ = none;
    double most_ = infinity;
    Bytes tick_ = 0, serial_ = 0;
    std::array<double,2> tokens_{}, rates_{}; // whose picks are counted; a pick's share of the next pass
    double passRows_ = 1; // of a decode pass, a running mean
    Stats stats_;
    std::vector<Bytes> chunks_, masks_;
    std::vector<Id> lengths_, bins_, layerStart_, order_;
    std::vector<Key> keys_;
    std::vector<Heap> heaps_;
    std::vector<Placement> pins_;
    std::vector<double> heads_, phase_, prior_, nearness_;
    bool inTurns_ = false;
    Id from_ = 0, now_ = 0, soon_ = 0; // the turn: its first layer, and how many layers from there on stay, or leave last
    std::array<double,4096> fade_;

    Id round(Id n) const {
        Bytes v = ((Bytes(n)+unit-1)/unit)*unit;
        if (v > UINT32_MAX) throw std::invalid_argument("record too large");
        return Id(v);
    }
    Id key(Id b, Id e) const {
        if (b >= layers_ || e >= width_) throw std::out_of_range("expert");
        return b*width_+e;
    }
    double decay(Bytes a) const { return a < fade_.size() ? fade_[a] : 0.; }
    // What losing its place costs: its bytes, times the picks to expect in the next pass: from the latest passes that
    // used it, and from how often a prompt's and a reply's tokens have picked it, over all requests.
    void score(Id i) {
        auto &k = keys_[i];
        auto &h = k.history;
        Bytes age = tick_-h.last;
        double s = h.counted ? h.freq*decay(age)/(1.+double(age)) : 0.;
        s += h.picks[0]*rates_[0]+h.picks[1]*rates_[1];
        k.loss = s*k.bytes;
    }
    double cost(Id i) const { return arc_ ? keys_[i].len : costIn(i/width_,keys_[i].loss); }
    double costIn(Id b, double loss) const { return loss*(inTurns_ ? nearness_[b] : phase_[b+layers_-1-layer_]); }
    // How many layers' turns come before that of block b.
    Id turnsAway(Id b) const { return (b+layers_-from_%layers_)%layers_; }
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
    void unlink(Id i) {
        auto &k = keys_[i];
        if (k.list == Out) return;
        auto &o = lists_[k.list];
        (k.older == none ? o.head : keys_[k.older].newer) = k.newer;
        (k.newer == none ? o.tail : keys_[k.newer].older) = k.older;
        o.bytes -= k.len;
        k.list = Out;
        k.older = k.newer = none;
    }
    void append(Id i, List list) {
        auto &k = keys_[i];
        auto &o = lists_[list];
        k.list = list; k.older = o.tail; k.newer = none;
        (o.tail == none ? o.head : keys_[o.tail].newer) = i;
        o.tail = i;
        o.bytes += k.len;
    }
    void prepend(Id i, List list) {
        auto &k = keys_[i];
        auto &o = lists_[list];
        k.list = list; k.newer = o.head; k.older = none;
        (o.head == none ? o.tail : keys_[o.head].older) = i;
        o.head = i;
        o.bytes += k.len;
    }
    // A claimed expert stops being a ghost before anything leaves for it. One that left lately moves the target.
    void forget(Id i, List was) {
        if (!scan_ && (was == GoneRecent || was == GoneFrequent)) {
            const Bytes n = keys_[i].len, mine = lists_[was].bytes;
            const Bytes other = lists_[was == GoneRecent ? GoneFrequent : GoneRecent].bytes;
            const Bytes step = n*std::max<Bytes>(1,other/mine);
            target_ = was == GoneRecent ? std::min(stats_.capacity,target_+step) : target_ > step ? target_-step : 0;
        }
        unlink(i);
    }
    void enter(Id i, List was) {
        auto &k = keys_[i];
        k.scanned = scan_;
        k.was = Out;
        if (scan_) prepend(i,Recent);
        else append(i,was == GoneRecent || was == GoneFrequent ? Frequent : Recent);
        trim();
    }
    void touch(Id i) {
        auto &k = keys_[i];
        const List was = std::exchange(k.was,Out);
        if (scan_) return;
        if (was != Out) { // read ahead: this is its claim
            unlink(i);
            k.list = Out;
            if (was != Recent) {
                append(i,was);
                forget(i,was);
            }
            enter(i,was);
            return;
        }
        unlink(i);
        k.scanned = false;
        append(i,Frequent);
    }
    // Before an expert that is no ghost replaces another: the oldest ghosts go where T1 with its ghosts, or all lists,
    // reach their bound. True: T1 alone fills the cache, and its oldest goes without a ghost.
    bool room(Id n) {
        auto &gone = lists_[GoneRecent], &old = lists_[GoneFrequent];
        const auto recent = [&] { return lists_[Recent].bytes+gone.bytes; };
        if (recent()+n > stats_.capacity) {
            if (lists_[Recent].bytes+n > stats_.capacity || gone.head == none) return true;
            while (gone.head != none && recent()+n > stats_.capacity) unlink(gone.head);
        } else while (old.head != none && recent()+lists_[Frequent].bytes+old.bytes+n > 2*stats_.capacity) unlink(old.head);
        return false;
    }
    // At most as many bytes of ghosts as of slots, and of T1 with its ghosts.
    void trim() {
        while (lists_[GoneRecent].head != none && lists_[Recent].bytes+lists_[GoneRecent].bytes > stats_.capacity)
            unlink(lists_[GoneRecent].head);
        while (lists_[GoneRecent].bytes+lists_[GoneFrequent].bytes > stats_.capacity)
            unlink(lists_[lists_[GoneFrequent].head != none ? GoneFrequent : GoneRecent].head);
    }
    template<class Evict> void remove(Id i, Evict &evict) {
        auto &k = keys_[i];
        if (arc_) {
            const List ghost = k.list == Recent ? GoneRecent : GoneFrequent;
            const bool keep = ghosts_ && !k.scanned && k.was == Out;
            unlink(i);
            if (keep) append(i,ghost);
            k.scanned = false;
            k.was = Out;
        }
        evict(i/width_,i%width_);
        eraseHeap(i);
        dropGap(k.prev);
        dropGap(i);
        keys_[k.prev].next = k.next;
        keys_[k.next].prev = k.prev;
        addGap(k.prev);
        stats_.used -= k.len;
        stats_.padding -= k.len-k.bytes;
        --stats_.resident;
        k.pos = {};
        k.reading = false;
    }

    struct Group { Id before = none, after = none; double cost = infinity; };
    // turns: of how many layers from the turn's first one on the experts stay.
    bool pinned(Id i, Id turns) const {
        if (i >= count_ || keys_[i].pin == serial_ || keys_[i].reading) return true;
        const Id b = i/width_;
        return (avoid_ != none && (b == avoid_ || b == layer_)) || (inTurns_ && turnsAway(b) < turns);
    }
    bool pinned(Id i) const { return pinned(i,soon_); }
    // For each possible left edge through this anchor take just enough
    // neighbours on the right. Never move a record or cross a pin/buffer.
    void consider(Id i, Id n, Group &best) const { consider(i,n,best,soon_); }
    void consider(Id i, Id n, Group &best, Id turns) const {
        if (pinned(i,turns)) return;
        double partial = cost(i);
        Id left = keys_[i].prev, right = keys_[i].next;
        while (partial < best.cost) {
            Id stop = right;
            double c = partial;
            while (start(stop)-end(left) < n && !pinned(stop,turns) && c < best.cost) {
                c += cost(stop);
                stop = keys_[stop].next;
            }
            Bytes span = start(stop)-end(left);
            if (span >= n) {
                Bytes tail = span-n;
                if (tail < Bytes(min_)*tailScale) c *= 1.+double(tail)/min_;
                if (c < best.cost) best = {left,stop,c};
            }
            if (start(right)-end(left) >= n || pinned(left,turns)) break;
            partial += cost(left);
            left = keys_[left].prev;
        }
    }
    // ARC's REPLACE: the expert used longest ago of the list over its target, and the window around it that frees n bytes
    // for the fewest bytes. An expert between two of the layer's own may have no such window: the next one is asked.
    Group replaced(Id n, bool frequentGhost, bool full) const {
        const Bytes recent = lists_[Recent].bytes;
        const bool first = full || (recent && (recent > target_ || (frequentGhost && recent == target_)));
        Group best;
        for (const List list : {first ? Recent : Frequent, first ? Frequent : Recent})
            for (Id i = lists_[list].head; i != none; i = keys_[i].newer) {
                if (!pinned(i)) consider(i,n,best);
                if (best.before != none) return best;
            }
        return best;
    }
    Group group(Id n) const {
        Group best{.cost = most_};
        for (Id d=0; d<layers_ && best.cost>0; ++d) {
            Id layer = (layer_+1+d)%layers_;
            for (Id b=layerStart_[layer]; b<layerStart_[layer+1]; ++b)
                if (heads_[b] < infinity && costIn(layer,heads_[b]) < best.cost) consider(heaps_[b].ids.front(),n,best);
        }
        if (most_ < infinity) return best;
        // A heap head can be trapped between pins. Exhaustive fallback
        // before declaring failure, only if every shortlisted anchor failed.
        // A load, unlike a read ahead, may then take the place of what comes next, and at last of any other expert.
        for (const Id turns : {soon_,now_,Id{0}})
            if (best.before == none && (avoid_ == none || turns == soon_))
                for (const auto &h : heaps_)
                    for (Id i : h.ids) consider(i,n,best,turns);
        return best;
    }
    // was: ARC, the list the expert came from.
    template<class Evict> bool place(Id i, Evict &evict, List was = Out) {
        auto &k = keys_[i];
        Id prev = fit(k.kind);
        bool full = false;
        if (arc_ && prev == none && (scan_ || avoid_ != none || (was != GoneRecent && was != GoneFrequent))) full = room(k.len);
        while (prev == none) {
            auto g = arc_ ? replaced(k.len,was == GoneFrequent && !scan_,full) : group(k.len);
            if (g.before == none) return false;
            prev = g.before;
            ghosts_ = !full;
            while (keys_[prev].next != g.after) remove(keys_[prev].next,evict);
            ghosts_ = false;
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
};

} // namespace hy4
