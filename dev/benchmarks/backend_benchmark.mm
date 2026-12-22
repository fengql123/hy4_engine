// Derived from Splash (Apache-2.0): dev/benchmarks/backend_benchmark.mm at upstream commit d40c250f. Modified for the Hy4 F4s engine.
// Splash backend benchmark, sharing the production Hy4 bootstrap.
// Only hashes, lengths and timing counters leave a request.
#import <Foundation/Foundation.h>
#include "engine/MemoryGovernor.hpp"
#include "engine/Engine.hpp"
#include "engine/Json.hpp"
#include "hy4/Runtime.hpp"
#include "hy4/Activation.hpp"
#include "PrefillWork.hpp"
#include "SavedPrefix.hpp"
#include "ReadLedger.hpp"
#include "RowSweep.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <iterator>
#include <array>
#include <charconv>
#include <chrono>
#include <thread>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace splash;
using namespace splash::engine;
namespace splash::benchmark {
namespace profile {
void reset(metal::MetalBackend &);
void finish(metal::MetalBackend &);
}
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point value) {
  return std::chrono::duration<double, std::milli>(value.time_since_epoch())
      .count();
}

struct Observation final {
  std::string cacheStatus;
  uint32_t matchedTokens = 0;
  std::vector<uint32_t> outputTokens;
  std::optional<Clock::time_point> firstToken;
  bool completed = false;
  std::string failure;
  // A score-only request's logits at its score tokens.
  std::vector<float> optionLogits;
  SpeculativeCounts speculation;
};

struct BatchObservation final {
  WorkKind kind = WorkKind::Decode;
  uint32_t width = 0;
  uint32_t inputTokens = 0;
  uint32_t outputTokens = 0;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
};

class Events final : public EngineEventSink {
public:
  void batchCompleted(WorkKind kind, uint32_t width, uint32_t inputTokens,
                      uint32_t outputTokens,
                      uint32_t draftedTokens, uint32_t acceptedDraftTokens,
                      double, double) override {
    lastBatch_ = {kind, width, inputTokens, outputTokens, draftedTokens,
                  acceptedDraftTokens};
    ++batchSequence_;
  }

  void started(uint64_t requestId, const engine::StartFound &found,
               uint32_t) override {
    const uint32_t matchedTokens = found.matchedPromptTokens;
    Observation &value = observations_[requestId];
    value.cacheStatus = matchedTokens ? "prefix_hit" : "miss";
    value.matchedTokens = matchedTokens;
  }

  void tokens(uint64_t requestId, std::span<const uint32_t> values) override {
    Observation &value = observations_[requestId];
    if (!value.firstToken)
      value.firstToken = Clock::now();
    value.outputTokens.insert(value.outputTokens.end(), values.begin(),
                              values.end());
  }

  void maskRequested(const ModelMaskRequest &) override {
    throw std::logic_error("unconstrained benchmark requested a token mask");
  }

  void completed(uint64_t requestId, EngineFinishReason, bool, uint32_t,
                 uint32_t, uint32_t, std::span<const float> optionLogits,
                 const SpeculativeCounts &counts) override {
    Observation &value = observations_[requestId];
    value.completed = true;
    value.speculation = counts;
    value.optionLogits.assign(optionLogits.begin(), optionLogits.end());
  }

  void failed(uint64_t requestId, LaneOutcome outcome, std::string message,
              uint32_t) override {
    observations_[requestId].failure =
        std::string(laneOutcomeWire(outcome).code) + ":" + message;
  }

  [[nodiscard]] const Observation &get(uint64_t requestId) const {
    auto found = observations_.find(requestId);
    if (found == observations_.end())
      throw std::logic_error("request produced no events");
    return found->second;
  }

  // A completed score-only request's logits, which no longer stay here.
  [[nodiscard]] std::vector<float> takeOptionLogits(uint64_t requestId) {
    auto found = observations_.find(requestId);
    if (found == observations_.end() || !found->second.completed ||
        !found->second.failure.empty())
      throw std::runtime_error("score request " + std::to_string(requestId) +
                               " did not complete");
    return std::move(found->second.optionLogits);
  }

  [[nodiscard]] uint64_t batchSequence() const noexcept {
    return batchSequence_;
  }

  [[nodiscard]] const BatchObservation &lastBatch() const noexcept {
    return lastBatch_;
  }

private:
  std::unordered_map<uint64_t, Observation> observations_;
  BatchObservation lastBatch_;
  uint64_t batchSequence_ = 0;
};

uint64_t tokenSequenceHash(std::span<const uint32_t> tokens) noexcept {
  uint64_t hash = 1469598103934665603ULL;
  for (uint32_t token : tokens) {
    for (uint32_t shift = 0; shift != 32; shift += 8) {
      hash ^= static_cast<uint8_t>(token >> shift);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}
class Driver final {
public:
  Driver(engine::Engine &engine, Events &events)
      : engine_(engine), events_(events) {
    // A failing scenario destroys Driver before Engine drains its outstanding
    // command. The completion callback must keep its own wake state alive.
    engine_.setCompletionNotifier([wake = wake_] {
      {
        std::lock_guard lock(wake->mutex);
        wake->notified = true;
      }
      wake->condition.notify_one();
    });
  }

  void untilIdle(
      const std::function<void(const BatchObservation &)> &observer =
          {}) {
    const auto deadline = Clock::now() + std::chrono::hours(2);
    uint64_t observedBatchSequence = events_.batchSequence();
    while (!drained()) {
      if (engine_.tick(milliseconds(Clock::now()))) {
        const uint64_t sequence = events_.batchSequence();
        if (sequence != observedBatchSequence) {
          if (sequence != observedBatchSequence + 1)
            throw std::logic_error("benchmark skipped a completed batch");
          observedBatchSequence = sequence;
          if (observer)
            observer(events_.lastBatch());
        }
        continue;
      }
      if (Clock::now() >= deadline)
        throw std::runtime_error("backend benchmark timed out");
      auto wakeup = deadline;
      if (auto next = engine_.nextWakeupMilliseconds()) {
        wakeup = std::min(wakeup, Clock::time_point{
            std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(*next))});
      }
      std::unique_lock lock(wake_->mutex);
      wake_->condition.wait_until(lock, wakeup, [this] {
        if (!wake_->notified)
          return false;
        wake_->notified = false;
        return true;
      });
    }
  }

private:
  struct WakeState final {
    std::mutex mutex;
    std::condition_variable condition;
    bool notified = false;
  };

  // Every submitted request has ended and no command is in flight.
  [[nodiscard]] bool drained() const {
    const engine::EngineSnapshot counts = engine_.snapshot();
    return counts.submitted ==
               counts.completed + counts.cancelled + counts.failed &&
           !engine_.commandInFlight();
  }

  engine::Engine &engine_;
  Events &events_;
  std::shared_ptr<WakeState> wake_ = std::make_shared<WakeState>();
};

std::vector<uint32_t> prompt(uint32_t length, uint64_t salt, uint32_t vocabulary) {
  std::vector<uint32_t> result(length);
  uint64_t state = salt ^ 0x9e3779b97f4a7c15ULL;
  for (uint32_t &token : result) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    token = 100 + static_cast<uint32_t>((state >> 17) % (vocabulary-100));
  }
  return result;
}
// In-service work's claim of the cache (MemoryLedger::free) for `need`:
// whether it took something.
bool claimCache(engine::Cache &resources, const engine::Need &need) {
  engine::MemoryLedger ledger;
  ledger.addSource(resources);
  const engine::ClaimId claim =
      ledger.open({.cls = engine::ClaimClass::InService, .reach = engine::ReclaimClass::InUse});
  const engine::FreeResult freed = ledger.free(claim, need, 0, engine::MemoryPressure::Normal);
  ledger.close(claim);
  return freed.gave();
}

// Claims of an extent's bytes until none takes anything: every unpinned
// entry goes and the extents leave.
void evictAllCache(engine::Cache &resources) {
  while (claimCache(resources, {.bytes = 1})) {
  }
  static_cast<void>(resources.releaseEmptyExtents(false));
  const engine::CacheSnapshot snapshot = resources.snapshot();
  if (snapshot.stateCache.entries || snapshot.pool.pagesPrefix)
    throw std::logic_error("native benchmark cache did not drain");
}
// --context-lengths: the context and exact scenarios' lengths, ascending
// token counts separated by commas.
std::vector<uint32_t> parseContextLengths(std::string_view value) {
  std::vector<uint32_t> lengths;
  for (;;) {
    const size_t comma = value.find(',');
    const std::string_view length = value.substr(0, comma);
    uint32_t parsed = 0;
    const auto [end, error] = std::from_chars(length.data(), length.data() + length.size(), parsed);
    if (error != std::errc{} || end != length.data() + length.size() || !parsed ||
        (!lengths.empty() && parsed <= lengths.back()))
      throw std::invalid_argument("--context-lengths takes ascending token counts");
    lengths.push_back(parsed);
    if (comma == std::string_view::npos) return lengths;
    value.remove_prefix(comma + 1);
  }
}

// --short-idle: the seconds the short scenario leaves the engine idle before
// each prompt, at most an hour.
double parseShortIdle(std::string_view value) {
  double seconds = 0.0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), seconds);
  if (error != std::errc{} || end != value.data() + value.size() || !(seconds >= 0.0 && seconds <= 3600.0))
    throw std::invalid_argument("--short-idle takes seconds from 0 to 3600");
  return seconds;
}

std::string option(const char *key,const char *fallback="") {
  const auto value=std::getenv(key);
  return value?value:fallback;
}

std::string digest(std::span<const uint32_t> tokens) {
  uint8_t hash[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(tokens.data(),tokens.size_bytes(),hash);
  char text[2*CC_SHA256_DIGEST_LENGTH+1];
  for(size_t j=0;j<sizeof(hash);++j) std::snprintf(text+2*j,3,"%02x",hash[j]);
  return text;
}

// Public text fixtures share complete pages across lengths. Validate the
// request and its history against an independently loaded longest prefix.
struct PublicText {
  std::vector<uint32_t> tokens;
  std::filesystem::path directory;
  void load(int index,uint32_t history,uint32_t vocabulary) {
    if (index<0 || index>1 || (history!=2048 && history!=8192 && history!=32768 && history!=131072))
      throw std::invalid_argument("unknown public prompt");
    auto read=[&](uint32_t h) {
      auto file="build/public_A/prompt-"+std::to_string(index)+"-"+std::to_string(h)+".json";
      NSData *bytes=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:file.c_str()]];
      NSDictionary *record=bytes?[NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil]:nil;
      if (!record || [record[@"index"] intValue]!=index || [record[@"history"] unsignedIntValue]!=h)
        throw std::runtime_error("missing public input");
      std::vector<uint32_t> ids;
      for (NSNumber *value in record[@"ids"]) {
        if (value.unsignedIntValue>=vocabulary) throw std::runtime_error("invalid public input");
        ids.push_back(value.unsignedIntValue);
      }
      if (ids.size()<=h || ids.size()>h+200 || digest(ids)!=[record[@"request"] UTF8String] ||
          digest(std::span(ids).first(h))!=[record[@"prefix"] UTF8String])
        throw std::runtime_error("public request digest mismatch");
      return ids;
    };
    auto longest=read(131072);
    const auto key=digest(std::span(longest).first(131072));
    tokens=read(history);
    if (!std::equal(tokens.begin(),tokens.begin()+history,longest.begin()))
      throw std::runtime_error("public prefix mismatch");
    directory=std::filesystem::current_path()/"build"/("public-f4s-r6-"+key+(splash::hy4::kvInt8()?"-int8":""));
    std::printf("MEASURED public index %d history %u SHA256 %s\n",index,history,digest(tokens).c_str());
  }
};

// One fresh, greedy request per lane. Use the first actual emitted token
// and the final event to recover the wall clock visible to a client.
struct Session {
  Engine &engine;
  Events &events;
  Driver &driver;
  prefetch::ExpertStore &store;
  metal::MetalBackend &gpu;
  uint64_t requestId=1;
  bool serial=false;
  uint32_t layers=0;
  std::string kvProfileMode;  // kvcheck: overrides HY4_BENCH_KVPROFILE for one request when set
  std::string profileMode() const { return kvProfileMode.empty() ? option("HY4_BENCH_KVPROFILE","0") : kvProfileMode; }

  const Observation &request(std::string_view label,std::span<const uint32_t> tokens,
                             uint32_t output,uint32_t width=1,uint64_t salt=0,
                             uint32_t history=0,bool profileDecode=false,bool allowEnd=false) {
    if (!width || width>model::ExecutionLimits::maximumBatchWidth || !output)
      throw std::invalid_argument("invalid benchmark shape");
    const auto firstId=requestId;
    if (history) {
      if (text.directory.empty()) prefix.begin(option("HY4_BENCH_STATE"),firstId,history);
      else prefix.begin(text.directory,firstId,history,tokens.first(history));
    }
    const auto schedulerBefore=engine.snapshot().scheduler;
    uint64_t decodeBatches=0,decodeOutputTokens=0,draftedTokens=0,acceptedDraftTokens=0;
    auto before=store.counters();
    bool profiling=false;
    if (profileDecode && profileMode()=="prefill") {
      // kvcheck: attribute the whole request (run with one output token: its prefill tiles).
      profile::reset(gpu);
      profiling=true;
    }
    auto began=Clock::now();
    for (uint32_t lane=0;lane<width;++lane) {
      EngineRequest request;
      request.id=requestId++;
      request.prompt.assign(tokens.begin(),tokens.end());
      request.maxNewTokens=output;
      if (!allowEnd) request.flags=RequestIgnoreEndOfSequence;
      if (serial) request.flags|=RequestSerial;
      request.cacheSalt.lo=salt;
      request.sampling.temperature=0.0F;
      request.sampling.topP=1.0F;
      request.deadlineMilliseconds=milliseconds(began+std::chrono::hours(2));
      engine.submit(std::move(request));
    }
    driver.untilIdle([&](const BatchObservation &batch) {
      if (batch.kind!=WorkKind::Decode) {
        if (profileDecode && !profiling && batch.outputTokens) {
          profile::reset(gpu);
          profiling=true;
        }
        return;
      }
      if (profileDecode && !profiling && profileMode()=="1") {
        // kvcheck: attribute decode passes only, from the second one.
        profile::reset(gpu);
        profiling=true;
      }
      if (batch.width!=width)
        throw std::runtime_error("decode throughput batch used the wrong physical width");
      ++decodeBatches;
      decodeOutputTokens+=batch.outputTokens;
      draftedTokens+=batch.draftedTokens;
      acceptedDraftTokens+=batch.acceptedDraftTokens;
    });
    auto ended=Clock::now();
    auto after=store.counters();
    if (history) prefix.finish();
    if (profiling) profile::finish(gpu);
    if (profileDecode && !profiling) throw std::runtime_error("profile requires decode");
    const auto schedulerAfter=engine.snapshot().scheduler;
    for (uint32_t i=1;i<=model::ExecutionLimits::maximumBatchWidth;++i) {
      auto delta=schedulerAfter.decodeBatchesByWidth[i-1]-schedulerBefore.decodeBatchesByWidth[i-1];
      if (delta!=(i==width?decodeBatches:0))
        throw std::runtime_error("scheduler did not use the requested width");
    }
    const Observation &reference=events.get(firstId);
    for (auto id=firstId;id<requestId;++id) {
      const auto &observed=events.get(id);
      if (!observed.completed || !observed.failure.empty() || !observed.firstToken ||
          observed.outputTokens.empty() || observed.outputTokens.size()>output ||
          (!allowEnd && observed.outputTokens.size()!=output))
        throw std::runtime_error("short benchmark output "+observed.failure);
      if (reference.outputTokens!=observed.outputTokens)
        throw std::runtime_error("decode throughput lanes diverged");
    }
    const auto wall=milliseconds(ended)-milliseconds(began);
    const auto first=milliseconds(*reference.firstToken)-milliseconds(began);
    std::cout<<std::fixed<<std::setprecision(6)
             <<"MEASURED request "<<label<<" id "<<firstId<<" serial "<<serial
             <<" history "<<history<<" prompt "<<tokens.size()<<" lanes "<<width
             <<" out "<<reference.outputTokens.size()<<" emitted "<<decodeOutputTokens<<" steps "<<decodeBatches
             <<" proposed "<<draftedTokens<<" accepted "<<acceptedDraftTokens
             <<" matched "<<reference.matchedTokens<<" wall "<<wall<<" first "<<first
             <<" decode "<<wall-first<<" store "<<store.state().currentBytes
             <<" layers "<<layers<<" lanes_total "<<(width*(reference.outputTokens.size()-1)*1000./(wall-first))<<" read "<<after.read-before.read<<" hit "<<after.hit-before.hit
             <<" demand "<<after.demand-before.demand<<" input_hash "<<tokenSequenceHash(tokens)
             <<" SHA256 "<<digest(reference.outputTokens)<<std::endl;
    return reference;
  }
  PublicText text{};
};

int run(EngineConfig config,Cache &cache,splash::hy4::Runtime &model,
        prefetch::ExpertStore &store,metal::MetalBackend &gpu,MemoryGovernor &governor,
        const format::Manifest &m,const std::function<void()> &reportPlan) {
  if (m.name!="f4s") throw std::invalid_argument("expected F4s");
  Events events;
  Engine engine(config,cache,model,events);
  Driver driver(engine,events);
  governor.growToTargets(milliseconds(Clock::now()),querySystemMemoryPressure().value_or(MemoryPressure::Normal));
  reportPlan();
  std::cout<<"MEASURED parent "<<m.name<<" allocated "<<gpu.memoryStats().allocatedBytes
           <<" experts "<<store.state().currentBytes<<std::endl;
  const auto which=option("HY4_BENCH_SCENARIO","sustained");
  const auto mode=option("HY4_BENCH_MODE","serial");
  if (mode!="serial" && mode!="draft") throw std::invalid_argument("expected serial or draft");
  Session session{engine,events,driver,store,gpu,1,mode=="serial",m.descriptor.layers,{}};
  const auto history=uint32_t(std::stoul(option("HY4_BENCH_HISTORY","0")));
  const auto output=uint32_t(std::stoul(option("HY4_BENCH_OUTPUT","1024")));
  const auto vocabulary=m.descriptor.vocabulary;
  const bool publicInput=option("HY4_BENCH_PUBLIC","0")=="1";
  if (publicInput) {
    if (which!="chooser2" && which!="context")
      throw std::invalid_argument("invalid public input scenario");
    if (option("HY4_BENCH_FIRST")!=option("HY4_BENCH_LAST") ||
        (which=="context" && (history || option("HY4_BENCH_SEGMENT").empty())))
      throw std::invalid_argument("invalid public input range");
    session.text.load(std::stoi(option("HY4_BENCH_FIRST")),which=="context"?131072:history,vocabulary);
  }
  auto path=option("HY4_BENCH_INPUT");
  NSData *input=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
  NSDictionary *ids=input?[NSJSONSerialization JSONObjectWithData:input options:0 error:nil]:nil;
  std::vector<uint32_t> question;
  for (NSNumber *token in ids[@"p04c"]) {
    if (token.unsignedIntValue>=vocabulary) throw std::runtime_error("invalid request ID");
    question.push_back(token.unsignedIntValue);
  }
  if (question.empty()) throw std::runtime_error("missing P1 request IDs");
  // Same full prompt warmup for both engines. A distinct salt prevents
  // its KV and state from satisfying any measured request.
  session.request("warm",prompt(model::ExecutionLimits::prefillTokenBudget,0x5741524d,vocabulary),1,1,1);
  if (which=="encode") {
    if (!session.serial) throw std::invalid_argument("expected serial decode");
    std::vector<uint32_t> tokens(history);
    for (uint32_t i=0;i<history;++i) tokens[i]=1+i%16;
    tokens.insert(tokens.end(),question.begin(),question.end());
    std::vector<uint32_t> reference;
    const bool reverse=option("HY4_BENCH_REVERSE","0")=="1";
    for (int arm=0;arm<4;++arm) {
      model.setEncodeAhead((arm==1 || arm==2)!=reverse);
      const auto label="enc"+std::to_string(arm);
      const auto &result=session.request(label,tokens,output,1,session.requestId,history);
      if (result.matchedTokens) throw std::runtime_error("unexpected cache reuse");
      if (!arm) reference=result.outputTokens;
      else if (reference!=result.outputTokens) throw std::runtime_error("overlap changed output");
    }
    reads::report();
  } else if (which=="chooser" || which=="chooser2" || which=="window") {
    if (session.serial) throw std::invalid_argument("incorrect chooser mode");
    const auto first=std::stoi(option("HY4_BENCH_FIRST","-1"));
    const auto last=std::stoi(option("HY4_BENCH_LAST","-1"));
    if (first< -1 || last<first || last>=6) throw std::invalid_argument("invalid prompt range");
    const bool windows=which=="window";
    if (windows && (first<0 || (history!=32768 && history!=131072)))
      throw std::invalid_argument("window comparison requires a long history and a transcript");
    NSArray *natural=nil;
    if (last>=0 && !publicInput) {
      NSData *data=[NSData dataWithContentsOfFile:@"build/natural_A.json"];
      natural=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]:nil;
      if (natural.count!=6) throw std::invalid_argument("missing transcript fixtures");
    }
    for (int id=first;id<=last;++id) {
      std::vector<uint32_t> tokens(history);
      for (uint32_t i=0;i<history;++i) tokens[i]=1+i%16;
      if (publicInput) tokens=session.text.tokens;
      else if (id<0) tokens.insert(tokens.end(),question.begin(),question.end());
      else for (NSNumber *token in natural[id]) {
        if (token.unsignedIntValue>=vocabulary) throw std::invalid_argument("invalid fixture");
        tokens.push_back(token.unsignedIntValue);
      }
      if (tokens.size()==history) throw std::invalid_argument("empty question");
      if (which=="chooser2") {
        chooserHistory=history;
        if (unsetenv("HY4_DRAFT_WINDOW")) throw std::runtime_error("cannot clear forced window");
        auto comparison=option("HY4_BENCH_ATTENTION");
        if (!comparison.empty()) {
          // Upper case verifies all five. Lower case selects v2, except
          // j which measures the online price update with shared indices.
          // o and c are shared-index v2 with the original or corrected
          // drafter prices (HY4_INDEX_PRICES); an arm may repeat.
          const std::string names="DdWwIijoc";
          if ((option("HY4_BENCH_REVERSE","0")=="1") != (id>=0 && id%2))
            std::reverse(comparison.begin(),comparison.end());
          // An optional first request per prompt fills the expert store
          // for that prompt. It is never reversed and never compared.
          // Request tags stay unique: warm 900+label, repeat r label+100*r.
          const auto warm=option("HY4_BENCH_WARM");
          comparison.insert(0,warm);
          std::array<unsigned,9> seen{};
          for (size_t slot=0;slot<comparison.size();++slot) {
            const char code=comparison[slot];
            const auto arm=names.find(code);
            if (arm==std::string::npos) throw std::invalid_argument("unknown draft attention arm");
            const unsigned label=10+unsigned(arm);
            const unsigned tag=slot<warm.size() ? 900+label : label+100*seen[arm]++;
            verifyFive=code=='D' || code=='W' || code=='I';
            shareIndex=arm>=4;
            const char *setting=code=='j' ? "3" : verifyFive ? "0" : "2";
            if (*shareIndex && option("HY4_DRAFT_INDEX_SHARE")!="1")
              throw std::invalid_argument("index arm requires HY4_DRAFT_INDEX_SHARE=1");
            draftSpan=arm/2==1 ? 512u : 0u;
            if (*draftSpan && history==0 && tokens.size()+output>*draftSpan)
              throw std::invalid_argument("unpriced long prompt");
            const char *table=code=='o' ? "original" : code=='c' ? "corrected" : "refreshed";
            if (setenv("HY4_ROW_CHOOSER",setting,1) ||
                setenv("HY4_DRAFT_WINDOW",std::to_string(*draftSpan).c_str(),1) ||
                setenv("HY4_INDEX_PRICES",table,1))
              throw std::runtime_error("cannot set draft comparison");
            std::printf("MEASURED index_prices prompt %d arm %u table %s\n",id,label,table);
            std::printf("MEASURED selector prompt %d arm %u setting %s serial 0\n",id,label,setting);
            std::printf("MEASURED attention_arm prompt %d arm %u width %u five %u shared %u\n",
                        id,label,*draftSpan,unsigned(verifyFive),unsigned(*shareIndex));
            const auto &answer=session.request(std::to_string(id)+"_"+std::to_string(tag),
                                               tokens,output,1,session.requestId,history);
            if (answer.matchedTokens) throw std::runtime_error("unexpected comparison cache reuse");
          }
          draftSpan.reset();
          shareIndex.reset();
          verifyFive=false;
          chooserHistory.reset();
          continue;
        }
        // Pair v2 with P4 on natural prompts. Also measure the old
        // production policy and plain serial on the fixed question.
        // Label 3 remains serial for compatibility with earlier traces.
        // Label 4 is the online-price chooser (runtime setting 3).
        // Label 5 measures the untrimmed block with lookup disabled.
        // Label 6 uses v2 with the 288-panel shortlist.
        auto labels=option("HY4_BENCH_ARMS",id<0 ? "0312":"12");
        const bool panels=labels.find('6')!=std::string::npos;
        if ((option("HY4_BENCH_REVERSE","0")=="1") !=
            (option("HY4_BENCH_ALTERNATE","0")=="1" && id>=0 && id%2))
          std::reverse(labels.begin(),labels.end());
        for (const char c:labels) {
          if (c<'0' || c>'6') throw std::invalid_argument("invalid confirmation arm");
          session.serial=c=='3';
          verifyFive=c=='5';
          const char setting=(session.serial || verifyFive)?'0':c=='4'?'3':c=='6'?'2':c;
          if (panels) {
            const char *keep=c=='6'?"288":"0";
            if (setenv("HY4_DRAFT_SHORTLIST",keep,1) || setenv("HY4_DRAFT_SHORTLIST_UNIT","128",1))
              throw std::runtime_error("cannot switch shortlist");
            std::printf("MEASURED panels prompt %d arm %c keep %s unit 128\n",id,c,keep);
          }
          if (setenv("HY4_ROW_CHOOSER",std::string(1,setting).c_str(),1))
            throw std::runtime_error("cannot switch chooser");
          std::printf("MEASURED selector prompt %d arm %c setting %c serial %d\n",id,c,setting,session.serial);
          const auto label=std::to_string(id)+"_"+c;
          const auto &result=session.request(label,tokens,output,1,session.requestId,history);
          verifyFive=false;
          if (result.matchedTokens) throw std::runtime_error("unexpected chooser cache reuse");
        }
        session.serial=false;
        chooserHistory.reset();
        continue;
      }
      if (windows) {
        // Rotate a balanced order across prompts. Each setting occupies
        // every ordinal once. Each fresh request has its own cache salt.
        constexpr std::array<unsigned,6> widths{0,8192,4096,2048,1024,512};
        constexpr std::array<unsigned,6> order{0,1,5,2,4,3};
        if (setenv("HY4_ROW_CHOOSER","1",1)) throw std::runtime_error("window chooser");
        for (unsigned index:order) {
          const auto window=widths[(index+id)%widths.size()];
          const auto value=std::to_string(window);
          if (setenv("HY4_DRAFT_WINDOW",value.c_str(),1)) throw std::runtime_error("draft window");
          const auto price=splash::model::StepCosts::native(history);
          std::printf("MEASURED window prompt %d width %u d1 %.9f d2 %.9f d3 %.9f d4 %.9f d5 %.9f\n",
                      id,window,price.d[1],price.d[2],price.d[3],price.d[4],price.d[5]);
          const auto label=std::to_string(id)+"_"+value;
          auto &result=session.request(label,tokens,output,1,session.requestId,history,false,true);
          if (result.matchedTokens) throw std::runtime_error("unexpected window cache reuse");
        }
        continue;
      }
      std::array<std::vector<uint32_t>,4> outputs;
      for (int arm=0;arm<4;++arm) {
        const bool enabled=arm==1 || arm==2;
        if (setenv("HY4_ROW_CHOOSER",enabled ? "1":"0",1))
          throw std::runtime_error("cannot switch chooser");
        const auto name=std::to_string(id)+"_"+std::to_string(arm);
        auto &result=session.request(name,tokens,output,1,session.requestId,history,false,id>=0);
        if (result.matchedTokens) throw std::runtime_error("unexpected cache reuse");
        outputs[arm]=result.outputTokens;
        if (arm) {
          auto [a,b]=std::mismatch(outputs[0].begin(),outputs[0].end(),
                                   outputs[arm].begin(),outputs[arm].end());
          const auto same=a==outputs[0].end() && b==outputs[arm].end();
          std::printf("MEASURED comparison prompt %d arm %d equal %d prefix %zu\n",
              id,arm,int(same),size_t(a-outputs[0].begin()));
        }
      }
    }
  } else if (which=="prices") {
    if (output<64 || session.serial)
        throw std::invalid_argument("expected the price fixture");
    std::vector<uint32_t> tokens(history);
    for (uint32_t i=0;i<history;++i) tokens[i]=1+i%16;
    tokens.insert(tokens.end(),question.begin(),question.end());
    session.serial=true;
    const auto &teacher=session.request("serial",tokens,output,1,2,history);
    session.serial=false;
    sweep.continuation=teacher.outputTokens;
    const auto &answer=session.request("prices",tokens,output,1,3,history);
    sweep={};
    if (answer.matchedTokens || teacher.matchedTokens)
        throw std::runtime_error("unexpected reused prompt in price sweep");
  } else if (which=="sustained" || which=="profile") {
    std::vector<uint32_t> tokens(history);
    for (uint32_t i=0;i<history;++i) tokens[i]=1+i%16;
    tokens.insert(tokens.end(),question.begin(),question.end());
    auto &answer=session.request(which,tokens,output,1,2,history,which=="profile");
    if (answer.matchedTokens) throw std::runtime_error("unexpected reused prompt");
    reads::report();
    if (which=="profile" && !history && output==2 && session.serial) {
      auto &paired=session.request("paired",tokens,256,1,3);
      if (paired.matchedTokens ||
          !std::equal(answer.outputTokens.begin(),answer.outputTokens.end(),paired.outputTokens.begin()))
        throw std::runtime_error("isolated decode differs from paired request");
    }
  } else if (which=="decode") {
    session.request("seed",question,1);
    session.request("width",question,output,uint32_t(std::stoul(option("HY4_BENCH_WIDTH","1"))));
  } else if (which=="partial") {
    // The fork's seed and suffix with the RNG range limited to this vocabulary.
    auto base=prompt(12048,0x5041525449414cULL,vocabulary);
    auto partial=base;
    auto suffix=prompt(2048,0x535546464958ULL,vocabulary);
    partial.insert(partial.end(),suffix.begin(),suffix.end());
    const auto cold=session.request("partial_2k_cold",partial,1,1,3).outputTokens;
    const auto &seed=session.request("partial_2k_seed",base,1,1,4);
    const auto &hit=session.request("partial_2k_hit",partial,1,1,4);
    if (seed.matchedTokens || !hit.matchedTokens || hit.matchedTokens>base.size() || hit.outputTokens!=cold)
      throw std::runtime_error("partial prompt did not reuse the expected state");
  } else if (which=="kvcheck") {
    // KV format checks: real-text prompts from a JSON file, each cold and serial, then (optionally) the
    // same prompt again drafted, a prefix-cache hit. Per generated position a salted 32-bit hash of (position,
    // token) so that two processes (HY4_KV_FORMAT=bf16 / int8) can be compared without printing any token.
    NSData *data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:option("HY4_BENCH_KVFILE").c_str()]];
    NSDictionary *root=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]:nil;
    id entry=root;
    for (NSString *part in [[NSString stringWithUTF8String:option("HY4_BENCH_KVKEY").c_str()] componentsSeparatedByString:@"."])
      entry=[entry isKindOfClass:[NSDictionary class]] ? ((NSDictionary *)entry)[part] : nil;
    if (!entry || ![entry isKindOfClass:[NSArray class]]) throw std::invalid_argument("missing kvcheck prompts");
    NSArray *list=entry;
    if (list.count && ![list[0] isKindOfClass:[NSArray class]]) list=@[entry];
    const auto skip=std::stoul(option("HY4_BENCH_KVSKIP","0"));
    const auto count=std::min<size_t>(list.count-std::min<size_t>(skip,list.count),std::stoul(option("HY4_BENCH_KVCOUNT","8")));
    const auto trunc=std::stoul(option("HY4_BENCH_KVTRUNC","0"));
    const bool kvProfile=option("HY4_BENCH_KVPROFILE","0")!="0";
    const bool draft=option("HY4_BENCH_KVDRAFT","0")=="1", coldOnly=option("HY4_BENCH_KVSERIAL","1")=="1";
    if (draft) {
      // Compile the drafted path's pipelines before anything is timed (an unrelated prompt, its own salt).
      session.serial=false;
      session.request("kv_warm_draft",prompt(512,0x6b7677,vocabulary),32,1,0x6b767700);
    }
    for (size_t i=skip;i<skip+count;++i) {
      std::vector<uint32_t> tokens;
      for (NSNumber *token in (NSArray *)list[i]) {
        if (token.unsignedIntValue>=vocabulary) throw std::invalid_argument("invalid kvcheck token");
        tokens.push_back(token.unsignedIntValue);
        if (trunc && tokens.size()==trunc) break;
      }
      const uint64_t salt=0x6b763800000000ull+std::stoull(option("HY4_BENCH_KVSALT","0"))*256+i;
      auto report=[&](const char *arm,const Observation &o) {
        std::printf("MEASURED kvcheck prompt %zu arm %s len %zu matched %u phash ",i,arm,tokens.size(),
                    unsigned(o.matchedTokens));
        for (size_t k=0;k<o.outputTokens.size();++k) {
          uint64_t h=1469598103934665603ULL^(0x6b7638ull+k);
          for (uint32_t shift=0;shift!=32;shift+=8) { h^=uint8_t(o.outputTokens[k]>>shift); h*=1099511628211ULL; }
          std::printf("%s%08x",k?",":"",unsigned(h^(h>>32)));
        }
        std::printf("\n");
      };
      session.serial=coldOnly;
      splash::hy4::kvRangeReport("before");
      report(coldOnly?"serial":"draft",session.request("kv_"+std::to_string(i)+(coldOnly?"_s":"_d"),tokens,output,1,salt,0,kvProfile));
      splash::hy4::kvRangeReport(("prompt"+std::to_string(i)).c_str());
      if (draft) {
        session.serial=false;
        report("draft_hit",session.request("kv_"+std::to_string(i)+"_dh",tokens,output,1,salt,0,kvProfile));
      }
      if (option("HY4_BENCH_KVTILE","0")=="1") {
        // One 512-token prefill tile at the prompt's history: a prefix hit recomputes the last tile; profiled whole
        // (one output token).
        session.serial=true;
        session.kvProfileMode="prefill";
        report("tile",session.request("kv_"+std::to_string(i)+"_t",tokens,1,1,salt,0,true));
        session.kvProfileMode.clear();
      }
      session.serial=false;
    }
  } else if (which=="context" || which=="short") {
    auto idle=parseShortIdle(option("HY4_BENCH_IDLE","0"));
    auto lengths=parseContextLengths(option("HY4_BENCH_CONTEXTS","2048"));
    for (auto length:lengths) {
      if (length<question.size() || length>=config.maxContext)
        throw std::invalid_argument("invalid cold prompt length");
      auto cold=prompt(length-question.size(),uint64_t{length}<<32,vocabulary);
      cold.insert(cold.end(),question.begin(),question.end());
      auto segment=option("HY4_BENCH_SEGMENT");
      if (!segment.empty()) {
        auto split=segment.find(':');
        if (split==std::string::npos || lengths.size()!=1 || which!="context")
          throw std::invalid_argument("expected one context and a start:end range");
        auto first=std::stoul(segment.substr(0,split)),last=std::stoul(segment.substr(split+1));
        if (last>length) throw std::invalid_argument("segment past end of prompt");
        if (publicInput) {
          if (length!=131072) throw std::invalid_argument("public history length");
          cold=session.text.tokens;
        }
        cold.resize(last);
        prefix.segment(session.requestId,first,last,length,cold,session.text.directory);
      }
      if (idle) std::this_thread::sleep_for(std::chrono::duration<double>(idle));
      const auto &answer=session.request(which,cold,1,1,5+length);
      if (!segment.empty()) prefix.finish();
      if (answer.matchedTokens) throw std::runtime_error("unexpected prefix match");
    }
  } else throw std::invalid_argument("unknown scenario");
  std::cout<<"MEASURED benchmark complete "<<which<<std::endl;
  return 0;
}
} // namespace splash::benchmark

// Compile the same option parsing, model, store, disk quota and governor as
// the production executable. Only the final event sink is replaced.
#include "main.mm"
