#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <span>
#include <vector>

namespace splash::hy4 {

// A prompt hit normally replays the final projection strip to select the
// first token. Retain that strip only while the exact preceding checkpoint
// is alive. A different cache salt, a new checkpoint or an SSD restore
// cannot match this key. No sampled token or RNG state is retained.
class PromptTail {
public:
    using Bytes=std::span<std::byte>;
    using Key=std::shared_ptr<const void>;
    explicit PromptTail(size_t capacity):limit(capacity) {}
    size_t bytes() const noexcept {return used;}
    bool restore(const Key &key,std::span<const uint32_t> tokens,std::span<const Bytes> pieces) {
        if (!key) return false;
        for (auto i=entries.begin();i!=entries.end();++i) {
            if (i->anchor.lock()!=key || !std::ranges::equal(i->suffix,tokens)) continue;
            if (pieces.size()!=i->lengths.size()) return false;
            for (size_t j=0;j<pieces.size();++j)
                if (pieces[j].size()!=i->lengths[j]) return false;
            const auto *src=i->data.data();
            for (auto block:pieces) {
                std::memcpy(block.data(),src,block.size());
                src+=block.size();
            }
            entries.splice(entries.begin(),entries,i);
            return true;
        }
        return false;
    }
    void save(const Key &key,std::span<const uint32_t> tokens,std::span<const Bytes> pieces) {
        if (!key || tokens.empty() || pieces.empty()) return;
        size_t size=sizeof(Entry)+tokens.size_bytes()+pieces.size()*sizeof(size_t);
        if (size>limit) return;
        size_t payload=0;
        for (auto block:pieces) {
            if (block.empty() || block.size()>limit-size) return;
            size+=block.size();
            payload+=block.size();
        }
        for (auto i=entries.begin();i!=entries.end();) {
            if (i->anchor.expired() || (i->anchor.lock()==key && std::ranges::equal(i->suffix,tokens))) {
                used-=i->size;
                i=entries.erase(i);
            } else ++i;
        }
        while (used>limit-size) {
            used-=entries.back().size;
            entries.pop_back();
        }
        Entry e;
        e.size=size;
        e.anchor=key;
        e.suffix.assign(tokens.begin(),tokens.end());
        e.lengths.reserve(pieces.size());
        e.data.reserve(payload);
        for (auto block:pieces) {
            e.lengths.push_back(block.size());
            e.data.insert(e.data.end(),block.begin(),block.end());
        }
        entries.push_front(std::move(e));
        used+=size;
    }
private:
    struct Entry {
        size_t size{};
        std::weak_ptr<const void> anchor;
        std::vector<uint32_t> suffix;
        std::vector<size_t> lengths;
        std::vector<std::byte> data;
    };
    std::list<Entry> entries;
    size_t limit,used{};
};
}
