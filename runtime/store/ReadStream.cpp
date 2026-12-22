#include "store/ReadStream.hpp"
#ifdef HY4_BACKEND_BENCHMARK
#include "benchmarks/ReadLedger.hpp"
#endif

#include <charconv>
#include <chrono>

namespace {
double steadySeconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}

namespace splash::prefetch {
namespace {
size_t option(const char *name, size_t def) {
    auto s = std::getenv(name);
    if (!s || !*s) return def;
    size_t n;
    auto [end, error] = std::from_chars(s, s + std::strlen(s), n);
    if (error != std::errc{}) throw std::invalid_argument(name);
    unsigned shift = 0;
    if (*end) {
        if (end[1]) throw std::invalid_argument(name);
        switch (*end) {
        case 'k': case 'K': shift=10; break;
        case 'm': case 'M': shift=20; break;
        case 'g': case 'G': shift=30; break;
        default: throw std::invalid_argument(name);
        }
    }
    if (n > (SIZE_MAX >> shift)) throw std::invalid_argument(name);
    return n << shift;
}
}
Config Config::environment() {
    Config c;
    c.readers = option("HY4_CC_AHEAD_STREAM", 1)
        ? std::clamp<size_t>(option("HY4_CC_AHEAD_READERS", c.readers), 1, 64) : 0;
    c.block = option("HY4_CC_READ_WIDEN_4K", 1) ? 4096 : 16384;
    c.cap = std::max(c.block, option("HY4_CC_AHEAD_CAP", c.cap));
    c.piece = std::max(c.block, std::min(c.cap, option("HY4_CC_AHEAD_PIECE", c.piece)) / c.block * c.block);
    c.keep = option("HY4_CC_STORE_KEEP", c.keep);
    c.early = option("HY4_CC_STREAM_EARLY", 1);
    c.waitCap = option("HY4_CC_RUNAHEAD_WAIT_READ", c.waitCap);
    c.directMiss = option("HY4_DIRECT_MISS", 0);
    return c;
}

ReadStream::ReadStream(size_t count, size_t maximum, Config c) : cfg(c), largest(maximum) {
    if (!count || !largest || largest > UINT32_MAX || (c.block != 4096 && c.block != 16384) ||
        !c.piece || c.piece % c.block || c.cap < c.piece)
        throw std::invalid_argument("bad expert staging geometry");
    places.reserve(count);
    for (size_t i=0; i<count; ++i) places.emplace_back(largest + c.block*2);
    try {
        for (size_t i=0; i<c.readers; ++i) threads.emplace_back([this]{loop();});
    } catch (...) { stop(); throw; }
}
ReadStream::~ReadStream() { stop(); }
void ReadStream::stop() {
    { std::lock_guard guard(lock); stopping = true; }
    wake.notify_all();
    for (auto &thread : threads) thread.join();
}
Place *ReadStream::find(const Record &r) {
    for (auto &p : places) if (p.record.file && p.record.key == r.key && !p.retired) {
        if (p.record.offset != r.offset || p.record.file != r.file || p.record.bytes != r.bytes)
            throw std::logic_error("expert key changed");
        return &p;
    }
    return nullptr;
}
Place *ReadStream::available() {
    Place *oldest = nullptr;
    for (auto &p : places) {
        if (!p.record.file) return &p;
        if (p.kept && !p.busy() && (!oldest || p.age < oldest->age)) oldest = &p;
    }
    return oldest;
}
void ReadStream::discard(Place &p) {
    p.retired = true;
    if (!p.busy()) p.record = {};
}
void ReadStream::pause(bool value) {
    std::lock_guard guard(lock);
    paused = value;
#ifdef HY4_BACKEND_BENCHMARK
    if (value) ++benchmark::reads::epoch;
#endif

    wake.notify_all();
}
void ReadStream::guess(const Record &r, size_t depth, float score, bool sure, uint32_t rank, uint32_t layer) {
    if (!cfg.readers) return;
    if (r.bytes > largest) throw std::out_of_range("guess exceeds staging stride");
    std::lock_guard guard(lock);
    if (auto p = find(r)) {
        p->age = ++clock;
        p->score = std::max(p->score, score);
        p->depth = std::min(p->depth, depth);
        p->sure |= sure;
    } else {
        // Leave half the places to the actual load.
        size_t held = 0;
        for (auto &q : places) held += q.record.file && !q.demand && !q.kept;
        if (held >= places.size()/2) return;
        auto q = available();
        if (!q) return;
        q->start(r, cfg.block, cfg.piece);
        q->depth = depth;
        q->score = score;
        q->sure = sure;
        q->rank = rank;
        q->rankLayer = layer;
        if (trace) {
            q->issued = steadySeconds();
            ++guessed;
            guessedBytes += r.bytes;
        }
    }
    wake.notify_all();
}
bool ReadStream::reserve(const Record &r,size_t depth) {
    if (r.bytes>largest) throw std::out_of_range("background record exceeds staging stride");
    std::lock_guard guard(lock);
    if (find(r)) return false;
    auto p=available();
    if (!p) return false;
    p->start(r,cfg.block,largest+2*cfg.block);
    p->depth=depth;
    p->demand=true; // the stream must not issue the same read
    batch.push_back(p);
    return true;
}
void ReadStream::fill(size_t index) {
    auto &p=*batch.at(index);
    auto &piece=p.pieces.at(0);
    issued+=piece.bytes;
    speculative+=piece.bytes;
    p.read(piece);
    // Published to the stream by landed(), after SsdReaders::stop.
    piece.ahead=true;
}
void ReadStream::landed() {
    std::lock_guard guard(lock);
    for (auto p:batch) {
        p->demand=false;
        auto &piece=p->pieces.at(0);
        if (piece.ahead) piece.state=Place::Ready;
        else discard(*p);
    }
    batch.clear();
    wake.notify_all();
}
void ReadStream::loop() {
    std::unique_lock guard(lock);
    while (!stopping) {
        Place *next = nullptr;
        Place::Piece *piece = nullptr;
        for (auto &p : places) {
            if (!p.record.file || p.retired || p.demand || p.kept || (paused && !p.sure)) continue;
            if (next && (next->depth < p.depth || (next->depth == p.depth && next->score >= p.score))) continue;
            for (auto &part : p.pieces) if (part.state == Place::Waiting) {
                next = &p;
                piece = &part;
                break;
            }
        }
        auto limit=paused?std::min(cfg.cap,cfg.waitCap):cfg.cap;
        if (!piece || flying>=limit || piece->bytes > limit - flying) { wake.wait(guard); continue; }
        flying += piece->bytes;
        if (trace && flying > flyPeak.load()) flyPeak = flying;
        piece->state = Place::Reading;
        const auto read = *piece;
#ifdef HY4_BACKEND_BENCHMARK
        benchmark::reads::issue(piece,next->sure);
        benchmark::reads::Transfer prediction;
        prediction.open();
#endif

        guard.unlock();
        bool ok = true;
        try { next->read(read); } catch (...) { ok = false; }

#ifdef HY4_BACKEND_BENCHMARK
        prediction.close();
#endif
        issued += read.bytes;
        speculative += read.bytes;
        guard.lock();
        flying -= read.bytes;
        piece->state = ok ? Place::Ready : Place::Failed;
        piece->ahead = ok;
        if (adapt && ok && next->rank) adapt->creditRead(next->rankLayer, next->rank, read.bytes);
        if (trace && ok && next->complete()) next->landed = steadySeconds();
#ifdef HY4_BACKEND_BENCHMARK
        if (ok) benchmark::reads::landed(piece);
#endif

        if (next->retired) discard(*next);
        wake.notify_all();
    }
}

void ReadStream::take(const Record &r, std::span<uint8_t> out, double *copySeconds, bool prompt,size_t slotBlock,
                      Found *found) {
    if (!r.file || !r.bytes || r.bytes>largest || !slotBlock || r.slotBytes(slotBlock)!=out.size() ||
        r.offset>r.file->bytes() || r.bytes>r.file->bytes()-r.offset)
        throw std::out_of_range("expert destination");
    std::unique_lock guard(lock);
    Place *p = find(r);
    if (found) {
        *found = {};
        if (p) {
            const bool started = std::ranges::any_of(p->pieces, [](auto q){return q.state != Place::Waiting;});
            found->kind = p->complete() ? 3 : started ? 2 : 1;
            const double now = steadySeconds();
            if (p->issued > 0) found->age = now - p->issued;
            if (found->kind == 3 && p->issued > 0 && p->landed >= p->issued) found->lead = p->landed - p->issued;
        }
    }
#ifdef HY4_BACKEND_BENCHMARK
    benchmark::reads::Transfer transfer;
    size_t physical=0;
#endif

    // The slot is pinned until this layer's GPU work finishes. If no
    // prediction has started, read exactly its bytes once, in place.
    if (!p && (prompt || cfg.directMiss || slotBlock>1)) {
        guard.unlock();
        // Only the current slot owns these pad bytes. Read a single
        // block-aligned range, clipped at EOF, without a staging copy.
        auto base=r.offset-r.lead(slotBlock);
        auto bytes=std::min<uint64_t>(out.size(),r.file->bytes()-base);

#ifdef HY4_BACKEND_BENCHMARK
        transfer.open();
#endif
        r.file->readFile(base,out.first(bytes));
#ifdef HY4_BACKEND_BENCHMARK
        transfer.close(bytes);
#endif

        r.file->checkUnchanged();
        issued+=bytes;
        direct+=bytes;
        return;
    }
    if (p && p->complete()) ready+=r.bytes;
    if (!p) {
        while (!(p = available())) wake.wait(guard);
        p->start(r, cfg.block, cfg.piece);
    } else if (p->demand) throw std::logic_error("duplicate expert demand");
    if (p->kept) staged += r.bytes;
    p->demand = true;
    p->kept = false;
    size_t credited = 0;
    try {
        for (;;) {
            auto i = std::find_if(p->pieces.begin(), p->pieces.end(), [](auto part){
                return part.state == Place::Waiting || part.state == Place::Failed;
            });
            if (i == p->pieces.end()) {
                if (!p->busy()) break;
                wake.wait(guard);
                continue;
            }
            i->state = Place::Reading;
            auto part = *i;
            guard.unlock();
            try {
                issued += part.bytes;

#ifdef HY4_BACKEND_BENCHMARK
                transfer.open();
                physical+=part.bytes;
#endif
                p->read(part);
            } catch (...) {
                guard.lock();
                i->state = Place::Failed;
                throw;
            }
            guard.lock();
            i->state = Place::Ready;
        }

#ifdef HY4_BACKEND_BENCHMARK
        // A partly guessed record is not a standalone read.
        transfer.close(std::ranges::any_of(p->pieces,[](auto q){return q.ahead;})?0:physical);
        benchmark::reads::consume(*p);
#endif
        guard.unlock();
        try {
            p->record.file->checkUnchanged();
            // Only the intersection with the demanded record was useful.
            // Block padding and failed reads count solely as issued.
            size_t useful=0;
            for (auto &part:p->pieces) if (part.ahead) {
                uint64_t start=p->base+part.offset;
                useful+=std::min(start+part.bytes,r.offset+r.bytes)-std::max(start,r.offset);
            }
            if (useful) used+=useful;
            credited=useful;
            using Clock=std::chrono::steady_clock;
            auto begin=copySeconds?Clock::now():Clock::time_point{};
            std::memcpy(out.data()+r.lead(slotBlock),p->data.get()+(r.offset-p->base),r.bytes);
            if (copySeconds) *copySeconds=std::chrono::duration<double>(Clock::now()-begin).count();
        } catch (...) { guard.lock(); throw; }
        guard.lock();
        if (credited && adapt && p->rank) adapt->creditUsed(p->rankLayer, p->rank, credited);
    } catch (...) {
        discard(*p);
        wake.notify_all();
        throw;
    }
    discard(*p);
    wake.notify_all();
}
void ReadStream::finishLayer(size_t depth) {
    std::lock_guard guard(lock);
    size_t held = 0;
    for (auto &p : places) {
        if (!p.record.file || p.demand || p.retired) continue;
        if (p.depth <= depth && !p.kept) {
            if (!p.complete() || !cfg.keep || !cfg.readers) { discard(p); continue; }
            p.kept = true;
            p.age = ++clock;
        }
        held += p.kept;
    }
    while (held > cfg.keep) {
        Place *victim = nullptr;
        for (auto &p : places) if (p.record.file && p.kept && (!victim || p.age < victim->age)) victim = &p;
        discard(*victim);
        --held;
    }
    if (cfg.early) paused = false;
    wake.notify_all();
}
void ReadStream::retire() {
    std::unique_lock guard(lock);
    for (auto &p : places) if (p.record.file && !p.demand) discard(p);
    wake.wait(guard, [&]{return flying == 0;});
}
} // namespace splash::prefetch
