#include "hy4/Descriptor.hpp"
#import <Foundation/Foundation.h>
#include "hy4/Weights.hpp"
#include "model/SparseRowStore.hpp"
#include "model/Model.hpp"
#include <atomic>
#include <cstdlib>
#include <functional>
#include <string_view>
#include <deque>
#include <thread>

namespace splash::hy4 {
using WeightStoreError=std::runtime_error;
using model::WeightSource;
namespace {
NSDictionary *readJson(const std::filesystem::path &path) {
  NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
  if (!data) throw WeightStoreError("cannot read " + path.string());
  NSError *error = nil;
  id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
  if (![root isKindOfClass:[NSDictionary class]]) throw WeightStoreError("invalid JSON in " + path.string());
  return root;
}
}

// ------------------------------------------------------------------------------------------- TokenHistory tables

struct Hy4TokenHistoryTables::Impl final {
  struct Table final {
    std::filesystem::path path;
    std::shared_ptr<WeightSource> file;
    std::unique_ptr<model::SparseRowStore> cache;
    uint64_t offset = 0, rows = 0;
    std::array<uint64_t, HY4_TOKEN_HISTORY_HEADS> primes{}, offsets{};
    std::array<int64_t, 3> multipliers{};
  };
  std::shared_ptr<model::SsdReaders> readers;
  std::map<uint32_t, Table> tables;
  // the read-ahead half given back (release) and the governor's host-held change.
  std::atomic<bool> released{false};
  uint64_t floorBytes = 0; // the caches' charged bytes without the read-ahead, set while it is held
  std::function<void(int64_t)> heldChange;
  uint32_t pad{};
  // HOST: threads that run jobs of other layers beside the caller's (rowsAll) and jobs started ahead
  // (rowsAsync); each stage reads on the shared SSD readers. Started at the first job.
  struct Workers final {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::function<void()>> queue;
    std::vector<std::thread> threads;
    bool stopping = false;
    void post(std::function<void()> work) {
      {
        const std::lock_guard lock(mutex);
        if (threads.empty())
          for (int i = 0; i < 4; ++i) threads.emplace_back([this] { loop(); });
        queue.push_back(std::move(work));
      }
      changed.notify_one();
    }
    void loop() {
      for (;;) {
        std::function<void()> work;
        {
          std::unique_lock lock(mutex);
          changed.wait(lock, [&] { return stopping || !queue.empty(); });
          if (queue.empty()) return;
          work = std::move(queue.front());
          queue.pop_front();
        }
        work();
      }
    }
    ~Workers() {
      {
        const std::lock_guard lock(mutex);
        stopping = true;
      }
      changed.notify_all();
      for (auto &thread : threads) thread.join();
    }
  };
  mutable Workers workers;
  void stage(const Hy4TokenHistoryTables::Job &job);
  Reader reader;
  std::map<std::pair<uint32_t,uint32_t>,std::array<uint16_t,HY4_TOKEN_HISTORY_DIM>> fixture;

  // The row of head j for the n-gram `history` (x_t, x_{t-1}, x_{t-2}).
  static uint64_t rowOf(const Table &t, const std::array<uint32_t, 3> &history, std::span<const int32_t> lookup,
                        uint32_t pad, uint32_t j) {
    const auto compressed = [&](uint32_t id) -> int64_t { return lookup[id < lookup.size() ? id : pad]; };
    // int64 products wrap, as numpy's do.
    const auto product = [&](int k) {
      return static_cast<int64_t>(static_cast<uint64_t>(compressed(history[k])) *
                                  static_cast<uint64_t>(t.multipliers[k]));
    };
    const int64_t m0 = product(0), m1 = product(1), m2 = product(2);
    const int64_t h = j < HY4_TOKEN_HISTORY_HEADS / 2 ? (m0 ^ m1) : (m0 ^ m1 ^ m2), p = static_cast<int64_t>(t.primes[j]);
    return t.offsets[j] + static_cast<uint64_t>(((h % p) + p) % p);
  }

  Table &open(uint32_t layer) {
    Table &t = tables.at(layer);
    if (t.cache || !fixture.empty()) return t;
    if (!std::filesystem::exists(t.path)) throw WeightStoreError("TokenHistory table not present: " + t.path.string());
    t.file = std::make_shared<WeightSource>(t.path);
    uint8_t head[8];
    t.file->readFile(0, head);
    uint64_t n = 0;
    std::memcpy(&n, head, 8);
    if (!n || n>t.file->bytes()-8 || n>(16<<20)) throw WeightStoreError("bad TokenHistory header");
    std::vector<uint8_t> header(n);
    t.file->readFile(8, header);
    @autoreleasepool {
      NSData *data = [NSData dataWithBytesNoCopy:header.data() length:header.size() freeWhenDone:NO];
      NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
      NSString *name = [NSString
          stringWithFormat:@"model.layers.%u.%s_layer.multi_head_embedding.embedding.weight", layer, historyModule];
      NSDictionary *record = root[name];
      if (![record isKindOfClass:[NSDictionary class]] || ![record[@"dtype"] isEqual:@"BF16"])
        throw WeightStoreError("TokenHistory table missing in " + t.path.string());
      t.offset = 8 + n + [record[@"data_offsets"][0] unsignedLongLongValue];
      t.rows = [record[@"shape"][0] unsignedLongLongValue];
      if ([record[@"shape"][1] unsignedIntValue]!=HY4_TOKEN_HISTORY_DIM ||
          t.rows!=t.offsets.back()+t.primes.back() || t.offset+t.rows*HY4_TOKEN_HISTORY_DIM*2!=t.file->bytes())
        throw WeightStoreError("TokenHistory row layout mismatch");
    }
    constexpr uint32_t rowBytes=HY4_TOKEN_HISTORY_DIM*2;
    model::SparseRowTable table{t.path.filename().string(),t.rows,rowBytes,t.offset};
    constexpr uint32_t stageRows=model::ExecutionLimits::prefillTokenBudget*HY4_TOKEN_HISTORY_HEADS;
    // with prefetching the cache holds a second chunk, the
    // next one's rows read while this one runs (prefetch).
    const uint32_t ahead=Hy4TokenHistoryTables::prefetching()?stageRows:0;
    auto reservation=model::SparseRowStore::workingBytes(rowBytes,ahead,stageRows)+
                     model::SparseRowStore::cacheBytesFor(uint64_t(stageRows)+ahead,rowBytes);
    if (!readers) readers=std::make_shared<model::SsdReaders>(16);
    t.cache=std::make_unique<model::SparseRowStore>(table,model::openRowReader(t.file),
        model::SparseRowStoreOptions{reservation,readers,ahead,stageRows,4});
    t.cache->commit();
    return t;
  }
};

Hy4TokenHistoryTables::Hy4TokenHistoryTables(const std::filesystem::path &checkpoint, bool probe,
                                 model::SsdReaders *shared) : impl_(std::make_unique<Impl>()) {
  // Scoped to Target. Its expert store and reader pool outlive the target.
  if (shared) impl_->readers=std::shared_ptr<model::SsdReaders>(shared,[](auto *){});
  if (probe) {
    WeightSource subset(checkpoint/"rows.bin");
    constexpr size_t stride=8+HY4_TOKEN_HISTORY_DIM*2;
    if (!subset.bytes() || subset.bytes()%stride) throw WeightStoreError("invalid row probe");
    std::vector<uint8_t> packed(subset.bytes());
    subset.readFile(0,packed);
    for (size_t i=0;i<subset.bytes();i+=stride) {
      auto bytes=std::span(packed).subspan(i,stride);
      uint32_t layer,row;
      std::memcpy(&layer,bytes.data(),4);
      std::memcpy(&row,bytes.data()+4,4);
      std::memcpy(impl_->fixture[{layer,row}].data(),bytes.data()+8,stride-8);
    }
  }
  // The hash multipliers of each TokenHistory layer id (numpy default_rng(10007 * id)).
  const std::map<uint32_t, std::array<int64_t, 3>> multipliers{
      {2, {81853575799317, 39690085502883, 24229915018165}},
      {12, {19457948045719, 44729556510419, 84779352922315}},
      {22, {72974230057307, 21530602121221, 55998057243097}},
      {32, {29128509562787, 16745155128523, 22474588302733}}};
  @autoreleasepool {
    NSDictionary *text = readJson(checkpoint / "tokenizer" / "config.json")[@"text_config"];
    impl_->pad=[text[[NSString stringWithFormat:@"%s_pad_id", splash::hy4::historyModule]] unsignedIntValue];
    NSDictionary *sizes = text[[NSString stringWithFormat:@"%s_layer_head_vocab_sizes", historyModule]];
    for (const auto &[id, mult] : multipliers) {
      Impl::Table t;
      char file[64];
      std::snprintf(file, sizeof file, "model-%05u-of-00148.safetensors", 4-(id-2)/10);
      t.path = checkpoint / historyModule / file;
      t.multipliers = mult;
      NSArray *orders = sizes[[NSString stringWithFormat:@"%u", id]];
      uint32_t j = 0;
      uint64_t offset = 0;
      for (NSArray *order in orders)
        for (NSNumber *prime in order) {
          if (j >= HY4_TOKEN_HISTORY_HEADS) throw WeightStoreError("TokenHistory layer with more than 16 heads");
          t.primes[j] = [prime unsignedLongLongValue];
          t.offsets[j++] = offset;
          offset += t.primes[j - 1];
        }
      if (j != HY4_TOKEN_HISTORY_HEADS) throw WeightStoreError("TokenHistory layer without 16 heads");
      impl_->tables.emplace(id - 1, std::move(t));
    }
  }
}

uint64_t Hy4TokenHistoryTables::committedBytes() const {
  if (!impl_->fixture.empty()) return 0;
  uint64_t bytes=0;
  for (auto &[layer,t]:impl_->tables) bytes+=impl_->open(layer).cache->committedBytes();
  return bytes;
}

bool Hy4TokenHistoryTables::prefetching() {
  static const bool on=[]{const char *e=std::getenv("HY4_HISTORY_PREFETCH"); return !e || std::string_view(e)!="0";}();
  return on;
}

uint64_t Hy4TokenHistoryTables::aheadBytes() const {
  if (!prefetching() || !impl_->fixture.empty()) return 0;
  constexpr uint32_t rowBytes=HY4_TOKEN_HISTORY_DIM*2;
  constexpr uint32_t stageRows=model::ExecutionLimits::prefillTokenBudget*HY4_TOKEN_HISTORY_HEADS;
  const uint64_t alone=model::SparseRowStore::workingBytes(rowBytes,0,stageRows)+
                       model::SparseRowStore::cacheBytesFor(stageRows,rowBytes);
  uint64_t bytes=0;
  for (auto &[layer,t]:impl_->tables) {
    auto &cache=*impl_->open(layer).cache;
    const uint64_t full=model::SparseRowStore::workingBytes(rowBytes,stageRows,stageRows)+
                        model::SparseRowStore::cacheBytesFor(cache.allocatedRows(),rowBytes);
    bytes+=full>alone?full-alone:0;
  }
  return bytes;
}

model::PoolState Hy4TokenHistoryTables::state() const {
  // In the units the start charged (committedBytes with the read-ahead): the floor is the caches without it.
  const uint64_t ahead=aheadBytes();
  const bool released=impl_->released.load(std::memory_order_relaxed);
  const uint64_t full=released?0:committedBytes();
  const uint64_t floor=released?impl_->floorBytes:full-std::min(full,ahead);
  if (!released) impl_->floorBytes=floor;
  model::PoolState s{.name="token history read-ahead",.floorBytes=floor,.currentBytes=released?floor:full,
                     .capBytes=floor+ahead};
  s.releaseUnitBytes=released?0:ahead;
  s.growUnitBytes=released?ahead:0;
  s.rebuildOnly=true;
  return s;
}

uint64_t Hy4TokenHistoryTables::release(uint64_t bytes) {
  const uint64_t ahead=aheadBytes();
  if (!bytes || !ahead || impl_->released.load(std::memory_order_relaxed)) return 0;
  constexpr uint32_t stageRows=model::ExecutionLimits::prefillTokenBudget*HY4_TOKEN_HISTORY_HEADS;
  impl_->floorBytes=committedBytes()-std::min(committedBytes(),ahead);
  // Prefetches stop first; one in flight ends into the smaller cache.
  impl_->released.store(true,std::memory_order_relaxed);
  for (auto &[layer,t]:impl_->tables) impl_->open(layer).cache->setCapacity(stageRows);
  if (impl_->heldChange) impl_->heldChange(-int64_t(ahead));
  std::fprintf(stderr,"MEASURED token history read-ahead released %llu\n",static_cast<unsigned long long>(ahead));
  return ahead;
}

metal::AllocationResult Hy4TokenHistoryTables::grow(const metal::AllocationAdmission &admit) {
  const uint64_t ahead=aheadBytes();
  if (!ahead || !impl_->released.load(std::memory_order_relaxed)) return {};
  return admit(ahead,[&]{
    for (auto &[layer,t]:impl_->tables) {
      auto &cache=*impl_->open(layer).cache;
      cache.setCapacity(cache.allocatedRows());
    }
    if (impl_->heldChange) impl_->heldChange(int64_t(ahead));
    impl_->released.store(false,std::memory_order_relaxed);
    std::fprintf(stderr,"MEASURED token history read-ahead regrown %llu\n",static_cast<unsigned long long>(ahead));
  });
}

void Hy4TokenHistoryTables::onHeldChange(std::function<void(int64_t)> changed) {impl_->heldChange=std::move(changed);}

void Hy4TokenHistoryTables::prefetch(uint32_t layer, std::span<const int32_t> lookup, std::span<const uint32_t> tokens,
                                     uint64_t first, uint32_t count) const {
  if (!prefetching() || !count || !impl_->fixture.empty() || impl_->released.load(std::memory_order_relaxed)) return;
  const uint32_t pad = impl_->pad;
  if (lookup.size()<=pad || first+count>tokens.size()) return;
  Impl::Table &t = impl_->open(layer);
  std::vector<uint32_t> ids;
  ids.reserve(size_t{count}*HY4_TOKEN_HISTORY_HEADS);
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t position = first + i;
    std::array<uint32_t, 3> history{};
    for (uint64_t back = 0; back < 3; ++back) history[back] = back > position ? pad : tokens[position - back];
    for (uint32_t j = 0; j < HY4_TOKEN_HISTORY_HEADS; ++j) {
      const uint64_t row = Impl::rowOf(t, history, lookup, pad, j);
      if (row < t.rows) ids.push_back(static_cast<uint32_t>(row));
    }
  }
  t.cache->prefetch(ids);
}

Hy4TokenHistoryTables::~Hy4TokenHistoryTables() = default;
void Hy4TokenHistoryTables::readMissing(Reader reader) {
    if (impl_->fixture.empty()) throw std::logic_error("only an TokenHistory probe may take a row reader");
    impl_->reader=std::move(reader);
}


void Hy4TokenHistoryTables::rows(uint32_t layer, std::span<const int32_t> lookup, std::span<const uint32_t> tokens,
                           uint64_t first, uint32_t count, uint16_t *rows, uint32_t *mask) const {
  const uint32_t pad = impl_->pad;
  std::vector<std::array<uint32_t, 3>> histories(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t position = first + i;
    if (position >= tokens.size()) throw std::out_of_range("TokenHistory row past its sequence's tokens");
    for (uint64_t back = 0; back < 3; ++back) histories[i][back] = back > position ? pad : tokens[position - back];
  }
  this->rows(layer, lookup, histories, rows, mask);
}

void Hy4TokenHistoryTables::rows(uint32_t layer, std::span<const int32_t> lookup,
                           std::span<const std::array<uint32_t, 3>> histories, uint16_t *rows, uint32_t *mask) const {
  impl_->stage({layer, lookup, {histories.begin(), histories.end()}, rows, mask});
}

std::vector<std::array<uint32_t, 3>> Hy4TokenHistoryTables::histories(std::span<const uint32_t> tokens, uint64_t first,
                                                                      uint32_t count) const {
  const uint32_t pad = impl_->pad;
  std::vector<std::array<uint32_t, 3>> histories(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t position = first + i;
    if (position >= tokens.size()) throw std::out_of_range("TokenHistory row past its sequence's tokens");
    for (uint64_t back = 0; back < 3; ++back) histories[i][back] = back > position ? pad : tokens[position - back];
  }
  return histories;
}

// One stage of one layer's rows; its scratch is its own, so stages of different layers run at once.
void Hy4TokenHistoryTables::Impl::stage(const Hy4TokenHistoryTables::Job &job) {
  const uint32_t layer = job.layer;
  const auto lookup = job.lookup;
  const auto &histories = job.histories;
  uint16_t *rows = job.rows;
  uint32_t *mask = job.mask;
  Impl::Table &t = open(layer);
  auto *impl_ = this;
  if (lookup.size()<=pad) throw WeightStoreError("short normalization map");
  constexpr uint64_t rowBytes = HY4_TOKEN_HISTORY_DIM * 2;
  std::vector<uint32_t> ids;
  ids.reserve(histories.size()*HY4_TOKEN_HISTORY_HEADS);
  struct Read final {
    uint64_t from;
    uint16_t *to;
  };
  std::vector<Read> reads;
  std::vector<uint32_t> missing;
  for (uint32_t i = 0; i < histories.size(); ++i) {
    mask[i] = histories[i][0] != pad;
    for (uint32_t j = 0; j < HY4_TOKEN_HISTORY_HEADS; ++j) {
      const uint64_t row = Impl::rowOf(t, histories[i], lookup, pad, j);
      uint16_t *to = rows + (uint64_t{i} * HY4_TOKEN_HISTORY_HEADS + j) * HY4_TOKEN_HISTORY_DIM;
      if (!impl_->fixture.empty()) {
        if (!impl_->fixture.contains({layer,uint32_t(row)}) && impl_->reader) {
            missing.push_back(uint32_t(row));
            reads.push_back({0,to});
            continue;
        }
        const auto &v=impl_->fixture.at({layer,uint32_t(row)});
        std::copy(v.begin(),v.end(),to);
        continue;
      }
      if (row >= t.rows) throw std::out_of_range("TokenHistory row past its table");
      ids.push_back(static_cast<uint32_t>(row));
    }
  }
  if (reads.empty() && ids.empty()) return;
  if (!missing.empty()) {
    std::vector<uint16_t> input(missing.size()*HY4_TOKEN_HISTORY_DIM);
    impl_->reader(layer,missing,input);
    for (size_t i=0;i<missing.size();++i) {
      auto &v=impl_->fixture[{layer,missing[i]}];
      std::copy_n(input.data()+i*HY4_TOKEN_HISTORY_DIM,HY4_TOKEN_HISTORY_DIM,v.data());
      std::copy(v.begin(),v.end(),reads[i].to);
    }
    return;
  }
  std::vector<uint8_t> data(ids.size()*rowBytes);
  std::vector<uint32_t> slots(ids.size());
  t.cache->stage(ids,data,slots,histories.size()>8?model::SparseRowUse::Prefill:model::SparseRowUse::Decode,job.adopt);
  for (size_t j=0;j<ids.size();++j)
    std::memcpy(rows+j*HY4_TOKEN_HISTORY_DIM,data.data()+slots[j]*rowBytes,rowBytes);
}

void Hy4TokenHistoryTables::Pending::finish(std::exception_ptr failure) {
  {
    const std::lock_guard lock(mutex_);
    done_ = true;
    failure_ = std::move(failure);
  }
  changed_.notify_all();
}

void Hy4TokenHistoryTables::Pending::wait() {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [&] { return done_; });
  if (failure_) std::rethrow_exception(failure_);
}

bool Hy4TokenHistoryTables::Pending::done() const {
  const std::lock_guard lock(mutex_);
  return done_;
}

void Hy4TokenHistoryTables::rowsAll(std::vector<Job> jobs) const {
  if (jobs.empty()) return;
  // A probe's fixture is filled as rows are read: one job at a time there.
  if (!impl_->fixture.empty() || jobs.size() == 1) {
    for (const Job &job : jobs) impl_->stage(job);
    return;
  }
  // Tables open here, on one thread, before any job runs.
  for (const Job &job : jobs) static_cast<void>(impl_->open(job.layer));
  std::vector<std::shared_ptr<Pending>> others;
  for (size_t i = 1; i < jobs.size(); ++i) others.push_back(rowsAsync(std::move(jobs[i])));
  std::exception_ptr failure;
  try {
    impl_->stage(jobs.front());
  } catch (...) {
    failure = std::current_exception();
  }
  // Every job ends before the rows they write may go.
  for (auto &other : others) {
    try {
      other->wait();
    } catch (...) {
      if (!failure) failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
}

std::shared_ptr<Hy4TokenHistoryTables::Pending> Hy4TokenHistoryTables::rowsAsync(Job job) const {
  auto pending = std::make_shared<Pending>();
  if (!impl_->fixture.empty()) {
    try {
      impl_->stage(job);
      pending->finish({});
    } catch (...) {
      pending->finish(std::current_exception());
    }
    return pending;
  }
  static_cast<void>(impl_->open(job.layer));
  impl_->workers.post([impl = impl_.get(), job = std::move(job), pending] {
    try {
      impl->stage(job);
      pending->finish({});
    } catch (...) {
      pending->finish(std::current_exception());
    }
  });
  return pending;
}

} // namespace splash::hy4
