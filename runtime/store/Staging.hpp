#pragma once

#include "model/WeightSource.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace splash::prefetch {

// One opaque key per physical layer and expert. Source offsets refer to
// the start of the file, including for overlays.
struct Record {
    uint64_t key;
    std::shared_ptr<const model::WeightSource> file;
    uint64_t offset;
    size_t bytes;
    size_t lead(size_t block) const {return offset%block;}
    size_t slotBytes(size_t block) const {
        return bytes?(bytes+lead(block)+block-1)/block*block:0;
    }
};

struct Place {
    enum State : uint8_t { Waiting, Reading, Ready, Failed };
    struct Piece { size_t offset, bytes; State state = Waiting; bool ahead = false; };
    std::unique_ptr<uint8_t, decltype(&std::free)> data{nullptr, &std::free};
    Record record{};
    size_t base = 0, depth = 0;
    float score = 0;
    bool kept = false, demand = false, retired = false, sure = false;
    uint64_t age = 0;
    uint32_t rank = 0, rankLayer = 0; // HY4_AHEAD_ADAPT: forecast rank and layer of a guess, 0 = none
    double issued = 0, landed = 0; // STALL (HY4_STALL_LOG): guess start, last piece ready (steady seconds)
    std::vector<Piece> pieces;

    explicit Place(size_t stride) {
        void *storage = nullptr;
        if (posix_memalign(&storage, 16384, stride)) throw std::bad_alloc();
        data.reset(static_cast<uint8_t *>(storage));
    }
    void start(const Record &r, size_t block, size_t size) {
        if (!r.file || !r.bytes || r.offset > r.file->bytes() || r.bytes > r.file->bytes() - r.offset)
            throw std::out_of_range("expert file range");
        record = r;
        base = r.offset / block * block;
        size_t n = std::min<uint64_t>(r.file->bytes() - base,
                                      (r.offset - base + r.bytes + block - 1) / block * block);
        pieces.clear();
        for (size_t off = 0; off < n; off += size)
            pieces.push_back({off, std::min(size, n - off)});
        kept = demand = retired = sure = false;
        rank = rankLayer = 0;
        issued = landed = 0;
    }
    bool busy() const {
        return std::ranges::any_of(pieces, [](auto p){return p.state == Reading;});
    }
    bool complete() const {
        return std::ranges::all_of(pieces, [](auto p){return p.state == Ready;});
    }
    void read(Piece p) const {
        record.file->readFile(base + p.offset, {data.get() + p.offset, p.bytes});
    }
};
} // namespace splash::prefetch
