// The two baseline orders of the expert cache (HY4_EXPERT_CACHE=arc, splash) against Splash's own slot recycler, and
// their places: never two experts in one place, never one that the load routes evicted. And ours while a prompt's layers
// come in turn.
#include "TestChecks.hpp"
#include "cache/SizePools.hpp"

#include <iostream>
#include <random>
#include <set>

using namespace hy4;
using splash::test::require;
using Id = ExpertCache::Id;

namespace {

struct Load { uint32_t block, rows; bool decode; std::vector<Id> experts; };

// Skewed picks whose favourites drift; now and then a prompt that routes most of a layer.
std::vector<Load> loadsOf(uint32_t seed, Id layers, Id width, const std::vector<Id> &sizes, int steps) {
  std::mt19937 random(seed);
  std::vector<Load> loads;
  uint32_t shift = 0;
  for (int s = 0; s < steps; ++s) {
    const bool decode = random() % 12 != 0;
    const uint32_t rows = decode ? 1 + random() % 4 : random() % 2 ? 128 : 8; // a scan for both caches' rules, or for neither
    if (random() % 40 == 0) shift = random() % width;
    for (Id b = 0; b < layers; ++b) {
      std::set<Id> picked;
      const size_t want = decode ? 3 + random() % 6 : width * 2 / 3;
      for (size_t tries = 0; picked.size() < want && tries < 40 * want; ++tries) {
        const double u = double(random() % 100000) / 100000;
        const Id e = (Id(width * u * u * u) + shift + 7 * b) % width;
        if (sizes[b * width + e]) picked.insert(e);
      }
      loads.push_back({b, rows, decode, {picked.begin(), picked.end()}});
      std::shuffle(loads.back().experts.begin(), loads.back().experts.end(), random);
    }
  }
  return loads;
}

template <class Cache>
void checkPlaces(const Cache &cache, const std::vector<Id> &sizes, Id width, const std::vector<uint64_t> &chunks) {
  std::map<std::pair<Id, uint64_t>, Id> at;
  for (Id i = 0; i < sizes.size(); ++i)
    if (const Id slot = cache.lookup(i / width, i % width); slot != ExpertCache::none) {
      const auto a = cache.address(slot);
      require(a.chunk < cache.liveChunks() && a.offset + sizes[i] <= chunks[a.chunk], "a place outside its chunk");
      require(at.emplace(std::pair(a.chunk, a.offset), sizes[i]).second, "two experts at one place");
    }
  for (auto x = at.begin(); x != at.end(); ++x)
    if (const auto y = std::next(x); y != at.end() && y->first.first == x->first.first)
      require(x->first.second + x->second <= y->first.second, "two experts overlap");
}

// One size: every load hits and misses as Splash's recycler does with as many slots.
template <class Cache> void followsRecycler(Cache &cache, uint32_t slots, const std::vector<Load> &loads, Id width, const char *name) {
  splash::model::SlotRecycler reference(slots);
  uint64_t serial = 0, hits = 0, all = 0;
  for (const Load &l : loads) {
    ++serial;
    const bool chunk = !l.decode && l.rows * 16 >= 3 * width;
    std::vector<uint8_t> expected;
    std::vector<Id> missing;
    for (Id e : l.experts) {
      const auto slot = reference.find(uint64_t{l.block} * width + e);
      expected.push_back(slot.has_value());
      if (slot) reference.touch(*slot, serial, chunk);
      else missing.push_back(e);
    }
    std::ranges::sort(missing);
    for (Id e : missing) static_cast<void>(reference.claim(uint64_t{l.block} * width + e, serial, chunk));
    if (l.block == 0) cache.beginStep(l.decode, l.rows);
    std::vector<Id> picks(width, 0);
    for (Id e : l.experts) picks[e] = 1;
    cache.beginLayer(l.block, l.experts, picks);
    const auto placed = cache.admit([](Id, Id) {});
    for (size_t j = 0; j < placed.size(); ++j) {
      require(placed[j].slot != ExpertCache::none, std::string(name) + ": an expert without a place");
      require(placed[j].hit == bool(expected[j]), std::string(name) + ": a hit or miss Splash's recycler does not have");
      hits += placed[j].hit;
      ++all;
    }
  }
  require(hits > all / 10 && hits < all, "the loads test nothing");
  std::cout << name << " hits " << hits << " of " << all << "\n";
}

// Many sizes, reads ahead, growth and release.
template <class Cache> void keepsItsPlaces(Cache &cache, uint32_t seed, Id layers, Id width, const std::vector<Id> &sizes,
                                           const std::vector<uint64_t> &chunks, const char *name) {
  std::mt19937 random(seed);
  uint64_t ahead = 0, used = 0, refused = 0;
  std::vector<Id> reading;
  for (const Load &l : loadsOf(seed, layers, width, sizes, 250)) {
    if (l.block == 0) {
      if (random() % 9 == 0) static_cast<void>(cache.shrink([](Id, Id) {}));
      else if (random() % 4 == 0) cache.grow();
      cache.beginStep(l.decode, l.rows);
    }
    std::set<Id> routed(l.experts.begin(), l.experts.end());
    const auto evict = [&](Id b, Id e) { require(b != l.block || !routed.contains(e), "a routed expert was evicted"); };
    for (Id e : reading) cache.landed(l.block, e);
    std::vector<Id> picks(width, 0);
    for (Id e : l.experts) picks[e] = 1;
    cache.beginLayer(l.block, l.experts, picks);
    auto placed = cache.admit(evict);
    if (std::ranges::any_of(placed, [](const auto &x) { return x.slot == ExpertCache::none; })) {
      ++refused;
      placed = cache.retryCold([](Id, Id) {});
    }
    for (const auto &x : placed) {
      require(x.slot != ExpertCache::none && cache.lookup(l.block, x.expert) == x.slot, std::string(name) + ": an expert without a place");
      used += x.hit && std::ranges::count(reading, x.expert);
    }
    checkPlaces(cache, sizes, width, chunks);
    reading.clear();
    if (l.block + 1 < layers && l.decode)
      for (int k = 0; k < 6; ++k) {
        const Id e = random() % width;
        if (!sizes[(l.block + 1) * width + e] || cache.lookup(l.block + 1, e) != ExpertCache::none) continue;
        if (cache.placeAhead(l.block + 1, e, [&](Id b, Id) { require(b != l.block && b != l.block + 1, "a read ahead evicted a live layer's expert"); }) == ExpertCache::none) continue;
        ++ahead;
        if (random() % 5 == 0) cache.discard(l.block + 1, e);
        else reading.push_back(e);
      }
    checkPlaces(cache, sizes, width, chunks);
  }
  require(ahead > 100 && used > 10, "no reads ahead");
  std::cout << name << " places kept; read ahead " << ahead << " used " << used << " second plans " << refused << "\n";
}

// Blocks of a prompt's rows go through two layers one after the other while the next layers' experts are read. Each expert
// is loaded once for all blocks: nothing takes the place of one of the layers in turn, and no read ahead that of another.
// At the prompt's end the experts picked most come back in the place of others that are worth less.
void keepsTheTurns(ExpertCache &cache, uint32_t seed, Id layers, Id width, const std::vector<Id> &sizes,
                   const std::vector<uint64_t> &chunks) {
  std::mt19937 random(seed);
  constexpr Id pass = 2, blocks = 3, ahead = 2;
  constexpr int rounds = 8;
  uint64_t loads = 0, early = 0, hits = 0, back = 0;
  for (int round = 0; round < rounds; ++round)
    for (Id from = 0; from < layers; from += pass) {
      const bool more = round + 1 < rounds;
      const Id end = from + pass, until = more ? end + ahead : std::min(end + ahead, layers);
      std::set<std::pair<Id, Id>> used; // by a block of this pass
      for (Id block = 0; block < blocks; ++block)
        for (Id b = from; b < end; ++b) {
          const Id first = block + 1 == blocks ? b : from; // the last block frees the layers one by one
          if (b == from) cache.beginStep(false, 128, from || block);
          cache.turn(first, end, until, more ? first + layers : layers);
          const auto away = [&](Id x) { return (x + layers - first) % layers; };
          std::vector<Id> experts, picks(width, 0);
          for (Id e = 0; e < width; ++e)
            if (sizes[b * width + e] && random() % 4) {
              experts.push_back(e);
              picks[e] = 1 + random() % 9;
            }
          cache.beginLayer(b, experts, picks);
          for (const auto &x : cache.admit([&](Id left, Id) { require(away(left) >= end - first, "an expert of the layers in turn left"); })) {
            require(x.slot != ExpertCache::none, "an expert without a place");
            require(used.insert({b, x.expert}).second || x.hit, "an expert was loaded twice for one pass");
            ++(x.hit ? hits : loads);
          }
          bool room = true;
          for (Id next = end; next < until && room; ++next)
            for (Id e = 0; e < width && room; ++e) {
              const Id l = next % layers;
              if (!sizes[l * width + e] || cache.lookup(l, e) != ExpertCache::none) continue;
              room = cache.placeAhead(l, e, [&](Id left, Id) { require(away(left) >= until - first, "a read ahead took the place of one that comes next"); }) !=
                     ExpertCache::none;
              if (room) cache.landed(l, e);
              early += room;
            }
          if (!more && until == layers && room)
            for (Id l = 0; l < first; ++l)
              for (Id e = 0; e < width; ++e) {
                if (!sizes[l * width + e] || cache.lookup(l, e) != ExpertCache::none) continue;
                std::vector<std::pair<Id, Id>> left;
                if (cache.placeBetter(l, e, [&](Id x, Id y) { left.push_back({x, y}); }) == ExpertCache::none) continue;
                cache.landed(l, e);
                double worth = cache.worth(l, e) * sizes[l * width + e] * (1 + 1e-9);
                for (const auto &[x, y] : left) {
                  require(x < first, "an expert left that the prompt still needs");
                  worth -= cache.worth(x, y) * sizes[x * width + y];
                }
                require(worth >= 0, "experts left that are worth more than the one in their place");
                ++back;
              }
          checkPlaces(cache, sizes, width, chunks);
        }
    }
  require(early > 500 && loads > 50 && back > 5, "no turns");
  cache.noTurns();
  std::cout << "turns kept; loaded " << loads << " read ahead " << early << " hits " << hits << " back at the end " << back << "\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    const uint32_t first = argc > 1 ? std::stoul(argv[1]) : 1, last = argc > 1 ? first : 4;
    constexpr Id width = 64, layers = 6, one = 4096;
    const std::vector<Id> same(layers * width, one);
    for (uint32_t seed = first; seed <= last; ++seed) {
      const auto loads = loadsOf(seed, layers, width, same, 400);
      const uint32_t slots = 150;
      const std::vector<uint64_t> chunk{uint64_t{slots} * one};
      ExpertCache arc(same, width, chunk, 1, true);
      followsRecycler(arc, slots, loads, width, "arc");
      const std::vector<uint64_t> wider{uint64_t{slots + width} * one}; // the staging places beside them
      SizePools pools(same, width, wider);
      require(pools.slots() == slots && pools.places() == width, "the pool's share");
      followsRecycler(pools, slots, loads, width, "splash");
    }
    for (uint32_t seed = first; seed <= last; ++seed) {
      std::mt19937 random(seed);
      std::vector<Id> sizes(layers * width);
      for (Id i = 0; i < sizes.size(); ++i) sizes[i] = random() % 17 == 0 ? 0 : i == 5 ? 9 * one : (1 + random() % 5) * one;
      uint64_t layer = 0;
      for (Id b = 0; b < layers; ++b) {
        uint64_t n = 0;
        for (Id e = 0; e < width; ++e) n += sizes[b * width + e];
        layer = std::max(layer, n);
      }
      const uint64_t least = std::max(layer, SizePools::floorBytes(sizes, width));
      const std::vector<uint64_t> chunks{least, layer / 3, layer / 3, layer / 4};
      SizePools pools(sizes, width, chunks);
      keepsItsPlaces(pools, seed, layers, width, sizes, chunks, "splash");
      ExpertCache arc(sizes, width, chunks, 1, true);
      keepsItsPlaces(arc, seed, layers, width, sizes, chunks, "arc");
      ExpertCache ours(sizes, width, chunks);
      keepsItsPlaces(ours, seed, layers, width, sizes, chunks, "cost");
      const std::vector<uint64_t> half{layer, layer, layer, layer / 3};
      ExpertCache prompt(sizes, width, half);
      while (prompt.grow()) {}
      keepsTheTurns(prompt, seed, layers, width, sizes, half);
      keepsItsPlaces(prompt, seed, layers, width, sizes, half, "cost after turns");
    }
    std::cout << "PASS expert policies\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
  }
}
