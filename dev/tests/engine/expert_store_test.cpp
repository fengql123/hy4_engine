// The expert store under a long prompt, whose blocks of rows go through a few layers one after the other (ExpertStore::Turn): when a load ends, every
// expert it routes is in its slot with its record's bytes; what one block has used is still there for the next; other requests' decode steps between the
// passes, memory given back and a prompt that is given up change nothing about that. And what it says of the experts in memory: an expert is away until
// the end of its read, and the store holds all once none is. Files of random bytes, and memory without a GPU.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "format/Manifest.hpp"
#include "store/ExpertStore.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <thread>

// The part of the backend that the store uses.
namespace splash::metal {
struct MetalBuffer::Impl {
  explicit Impl(uint64_t n) : bytes(n), at(std::aligned_alloc(16384, (n + 16383) / 16384 * 16384)) {
    if (!at) throw std::bad_alloc();
  }
  ~Impl() { std::free(at); }
  uint64_t bytes;
  void *at;
};
MetalBuffer::MetalBuffer() = default;
MetalBuffer::MetalBuffer(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalBuffer::~MetalBuffer() = default;
MetalBuffer::MetalBuffer(const MetalBuffer &) = default;
MetalBuffer &MetalBuffer::operator=(const MetalBuffer &) = default;
MetalBuffer::MetalBuffer(MetalBuffer &&) noexcept = default;
MetalBuffer &MetalBuffer::operator=(MetalBuffer &&) noexcept = default;
MetalBuffer::operator bool() const noexcept { return bool(impl_); }
uint64_t MetalBuffer::sizeBytes() const noexcept { return impl_ ? impl_->bytes : 0; }
void *MetalBuffer::contents() const noexcept { return impl_->at; }
uint64_t MetalBuffer::gpuAddress() const { return reinterpret_cast<uint64_t>(impl_->at); }
struct MetalBackend::Impl {};
MetalBackend::MetalBackend(double, double) {}
MetalBackend::~MetalBackend() = default;
MetalBuffer MetalBackend::allocateBuffer(uint64_t bytes, BufferStorage, std::string_view, BufferReach) {
  return MetalBuffer(std::make_shared<MetalBuffer::Impl>(bytes));
}
void MetalBackend::setTableReach(const MetalBuffer &, std::span<const MetalBuffer>) {}
} // namespace splash::metal

using namespace splash;
using prefetch::ExpertStore;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kLayers = 9, kExperts = 40, kPass = 3, kBlocks = 4; // layer 0 routes nothing

struct Experts {
  test::TemporaryDirectory directory{"splash-expert-store"};
  std::vector<uint8_t> bytes;
  format::Manifest manifest;
  explicit Experts(std::mt19937 &random) {
    manifest.descriptor.layers = kLayers;
    manifest.descriptor.experts = kExperts;
    std::vector<std::vector<format::Record>> records(kLayers);
    uint64_t at = 0;
    for (uint32_t l = 1; l < kLayers; ++l)
      for (uint32_t e = 0; e < kExperts; ++e) {
        const uint32_t size = random() % 13 ? 4 * (2000 + random() % 15000) : 0; // some are masked
        records[l].push_back({size, size, at});
        at += size;
      }
    bytes.resize(at);
    for (size_t i = 0; i + 4 <= at; i += 4) {
      const uint32_t word = random();
      std::memcpy(bytes.data() + i, &word, 4);
    }
    test::writeFile(directory.path() / "experts", bytes);
    const auto source = std::make_shared<model::WeightSource>(directory.path() / "experts");
    for (uint32_t l = 1; l < kLayers; ++l) {
      auto &layer = manifest.experts[l];
      layer.index = l;
      layer.source = source;
      layer.desc.resize(kExperts);
      layer.items.resize(1);
      layer.records = records[l];
    }
  }
};

struct Prompt {
  Experts &experts;
  ExpertStore &store;
  std::mt19937 &random;
  bool strict = true; // whether the store holds a pass's experts and those of a load beside them
  uint64_t checked = 0, kept = 0;

  std::vector<uint32_t> picks(uint32_t layer, uint32_t share) {
    std::vector<uint32_t> result;
    for (uint32_t e = 0; e < kExperts; ++e)
      if (store.present(layer, e) && random() % 100 < share) result.insert(result.end(), 1 + random() % 3, e);
    std::shuffle(result.begin(), result.end(), random);
    return result;
  }
  void check(uint32_t layer, const metal::MetalBuffer &table) {
    for (const uint32_t e : store.routed(layer)) {
      const uint64_t address = static_cast<const uint64_t *>(table.contents())[e];
      const auto &record = experts.manifest.experts.at(layer).records[e];
      require(address && !std::memcmp(reinterpret_cast<const void *>(address), experts.bytes.data() + record.offset, record.size),
              "a load ended without the bytes of an expert it routes");
      ++checked;
    }
  }
  // The blocks through layers [first, end).
  void pass(uint32_t first, uint32_t end, uint32_t blocks, bool starts, bool more) {
    const uint32_t routed = std::max(first, 1u);
    if (routed == end) return;
    std::vector<std::set<uint32_t>> used(kLayers);
    for (uint32_t b = 0; b < blocks; ++b) {
      if (b) store.commit(0, nullptr, end);
      store.beginStep(false, starts && !first && !b, 2048, false, routed, ExpertStore::Turn{end, b, blocks, more});
      for (uint32_t l = routed; l < end; ++l) {
        const auto had = store.counters();
        store.routeBegin(l, picks(l, 85));
        const auto anew = std::ranges::count_if(store.routed(l), [&](uint32_t e) { return !used[l].contains(e); });
        require(store.counters().misses - had.misses <= uint64_t(anew) || !strict, "an expert left between two blocks of a pass that use it");
        kept += store.routed(l).size() - anew;
        store.readAhead();
        store.routeEnd(l);
        check(l, store.loadAddresses());
        used[l].insert(store.routed(l).begin(), store.routed(l).end());
      }
    }
    store.commit(0, nullptr, end);
  }
  void decode() {
    store.beginStep(true, false, 1 + random() % 4);
    for (uint32_t l = 1; l < kLayers; ++l) {
      store.route(l, picks(l, 20));
      check(l, store.buffers(l).addresses);
      if (l + 1 < kLayers) {
        const auto ids = picks(l + 1, 20);
        store.readAhead(l + 1, ids, std::vector<float>(ids.size(), 1));
      }
    }
    store.commit(1);
  }
  // `between`: after each pass.
  void run(uint32_t groups, uint32_t blocks, uint32_t layers, const std::function<void()> &between = {}) {
    for (uint32_t g = 0; g < groups; ++g)
      for (uint32_t first = 0; first < kLayers; first += layers) {
        pass(first, std::min(first + layers, kLayers), blocks, !g, g + 1 < groups);
        if (between) between();
      }
  }
};

// What the routing penalty goes by (ExpertStore::away), and a command that needs no loading (holdsAll).
void knowsWhatIsHere(uint32_t seed) {
  std::mt19937 random(seed);
  Experts experts(random);
  metal::MetalBackend gpu;
  model::SsdReaders readers(4);
  const auto all = prefetch::StorePlan::make(experts.manifest, uint64_t{1} << 40, uint64_t{1} << 40).allBytes;
  const auto store = std::make_unique<ExpertStore>(gpu, readers, experts.manifest, prefetch::StorePlan::make(experts.manifest, all, uint64_t{1} << 40));
  store->bound(all, all / 3);
  while (store->state().growUnitBytes && store->grow(metal::admittedWithin)) {}
  Prompt prompt{experts, *store, random};
  const auto away = [&](uint32_t l, uint32_t e) { return static_cast<const volatile uint32_t *>(store->away().contents())[l * kExperts + e] != 0; };
  const auto address = [&](uint32_t l, uint32_t e) { return static_cast<const uint64_t *>(store->buffers(l).addresses.contents())[e]; };
  // With no read under way an expert is away or has an address; one without a record is never away.
  const auto count = [&] {
    uint32_t here = 0, there = 0;
    for (uint32_t l = 1; l < kLayers; ++l)
      for (uint32_t e = 0; e < kExperts; ++e) {
        const bool exists = store->present(l, e);
        require(away(l, e) == (exists && !address(l, e)), "an expert is away and here, or neither");
        there += exists;
        here += exists && !away(l, e);
      }
    require(store->holdsAll() == (here == there), "the store does not know whether it holds all");
    return there - here;
  };
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  const auto rest = [&](const char *what) {
    require(std::chrono::steady_clock::now() < until, what);
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  };
  require(count() > 0, "a new store holds experts");
  store->beginStep(true, false, 2);
  store->route(1, prompt.picks(1, 20));
  const auto ids = prompt.picks(2, 30);
  store->readAhead(2, ids, std::vector<float>(ids.size(), 1));
  for (const uint32_t e : ids) {
    while (away(2, e)) rest("the end of a read did not show");
    require(!address(2, e), "an address was given out while the GPU may read the table");
  }
  const auto before = store->counters();
  store->route(2, ids);
  require(store->counters().misses == before.misses && store->counters().late == before.late, "an expert that had landed was waited for");
  prompt.check(2, store->buffers(2).addresses);
  for (uint32_t l = 3; l < kLayers; ++l) store->route(l, prompt.picks(l, 20));
  require(!store->holdsAll(), "a store in a step holds all");
  store->commit(1);
  while (!store->holdsAll()) {
    store->fill([] {});
    rest("a store with room for all was not filled");
  }
  require(!count(), "experts are away from a full store");
  for (int n = 0; n < 4; ++n) {
    const auto had = store->counters();
    prompt.decode();
    require(store->counters().misses == had.misses && store->counters().evictions == had.evictions && store->holdsAll(), "a step changed a full store");
  }
  require(store->release(1) && count() > 0, "memory given back took no expert");
  store->release();
  uint32_t gone = count();
  for (uint32_t l = 1; l < kLayers; ++l) for (uint32_t e = 0; e < kExperts; ++e) gone -= store->present(l, e);
  require(!gone, "an expert outlived the store's memory");
}

void servesPrompts(uint32_t seed) {
  std::mt19937 random(seed);
  Experts experts(random);
  metal::MetalBackend gpu;
  model::SsdReaders readers(8);
  const auto all = prefetch::StorePlan::make(experts.manifest, uint64_t{1} << 40, uint64_t{1} << 40).allBytes;
  const auto open = [&](double share) {
    auto store = std::make_unique<ExpertStore>(gpu, readers, experts.manifest, prefetch::StorePlan::make(experts.manifest, uint64_t(share * all), uint64_t{1} << 40));
    store->bound(uint64_t(share * all), uint64_t(share * all / 2));
    while (store->state().growUnitBytes && store->grow(metal::admittedWithin)) {}
    return store;
  };
  {
    // Room for all: beside the first layer's load the experts of all others are read.
    const auto store = open(1);
    Prompt prompt{experts, *store, random};
    store->beginStep(false, true, 2048, false, 1, ExpertStore::Turn{kPass, 0, kBlocks, true});
    store->routeBegin(1, prompt.picks(1, 85));
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (uint32_t l = 2; l < kLayers; ++l) {
      const auto *address = static_cast<const uint64_t *>(store->buffers(l).addresses.contents());
      for (uint32_t e = 0; e < kExperts; ++e)
        while (store->present(l, e) && !address[e]) {
          require(std::chrono::steady_clock::now() < until, "the experts of the layers to come were not read");
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          store->readAhead();
        }
    }
    store->routeEnd(1);
    for (uint32_t l = 2; l < kPass; ++l) store->route(l, prompt.picks(l, 85));
    require(store->counters().misses == store->routed(1).size(), "an expert that was read ahead was loaded again");
    store->commit(0, nullptr, kPass);
  }
  {
    const auto store = open(.6);
    Prompt prompt{experts, *store, random};
    prompt.run(3, kBlocks, kPass);
    prompt.run(3, 1, kPass); // a block alone
    prompt.run(2, 2, 1);
    // Others decode between the passes: a few steps, then so many that the prompt counts as held up.
    prompt.run(3, kBlocks, kPass, [&] { for (uint32_t n = random() % 4; n; --n) prompt.decode(); });
    prompt.run(1, kBlocks, kPass, [&] { for (uint32_t n = 0; n < 40; ++n) prompt.decode(); });
    // Memory given back between the passes, all of it at times.
    prompt.run(3, kBlocks, kPass, [&] {
      if (random() % 3) static_cast<void>(store->release(1));
      else {
        store->release();
        require(bool(store->restore(metal::admittedWithin)), "the store did not come back");
      }
      while (store->state().growUnitBytes && store->grow(metal::admittedWithin)) {}
    });
    // A prompt that is given up between two passes, or that another one follows without a word.
    for (int n = 0; n < 6; ++n) {
      prompt.pass(0, kPass, kBlocks, true, true);
      if (n % 2) prompt.pass(kPass, 2 * kPass, kBlocks, true, true);
      if (n % 3) store->endTurns();
      if (n % 3 == 2) prompt.decode();
    }
    store->fill([] {});
    prompt.run(1, kBlocks, kPass);
    // A step of a prompt without turns ends those of another.
    store->beginStep(false, true, 2048);
    for (uint32_t l = 1; l < kLayers; ++l) {
      store->routeBegin(l, prompt.picks(l, 85));
      if (l + 1 < kLayers) store->readAhead(l + 1);
      store->routeEnd(l);
      prompt.check(l, store->loadAddresses());
    }
    store->commit(0);
    rejects([&] { store->beginStep(false, true, 2048, false, 1, ExpertStore::Turn{1, 0, 4, false}); }, "invalid turn", "a turn without layers was accepted");
    rejects([&] { store->beginStep(false, true, 2048, false, 1, ExpertStore::Turn{3, 4, 4, false}); }, "invalid turn", "a block past the last was accepted");
    std::cout << "seed " << seed << " slots checked " << prompt.checked << ", kept for a later block " << prompt.kept << "\n";
  }
  {
    // Barely room for a pass's largest layers: reads ahead stop where nothing may leave for them.
    const auto store = open(.36);
    Prompt prompt{experts, *store, random, false};
    prompt.run(3, kBlocks, kPass, [&] { if (random() % 2) prompt.decode(); });
    prompt.run(3, kBlocks, 1, [&] { if (random() % 2) prompt.decode(); });
    std::cout << "a tight store: slots checked " << prompt.checked << ", loads that began cold " << store->counters().retries << "\n";
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const uint32_t first = argc > 1 ? std::stoul(argv[1]) : 1, last = argc > 1 ? first : 3;
    for (uint32_t seed = first; seed <= last; ++seed) {
      knowsWhatIsHere(seed);
      servesPrompts(seed);
    }
    std::cout << "PASS expert store\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
  }
}
