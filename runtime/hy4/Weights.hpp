#pragma once
#include <bit>
#include <array>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>
#include "hy4/Products.hpp"
#include "model/ElasticPool.hpp"
#include "metal/kernels/hy4/hy4_abi.h"

namespace splash::hy4 {

struct Hy4FlashLayout {
    uint32_t layers{}, hiddenSize{}, vocabularySize{}, experts{}, expertIntermediateSize{};
    uint32_t attentionQueryHeads{}, intermediateSize{}, nativeContextTokens{};
    uint32_t expertsPerToken{}, slidingWindow{};
    float rotaryTheta{}, expertRoutedScale{};
  uint64_t sparseLayers = 0;
  uint32_t sparseQueryHeads{};
  float slidingTheta{};
  // Its latent attention: q_lora_rank, kv_lora_rank and the per-head dims.
  uint32_t queryRank{};
  uint32_t latentRank = HY4_LATENT;
  uint32_t nopeDimension = HY4_NOPE_DIMS;
  uint32_t ropeDimension = HY4_ROPE_DIMS;
  uint32_t valueDimension = HY4_VALUE_DIMS;
  // Its compressed indexer on the DSA layers: indexHeads x indexDimension, the top indexTopBlocks blocks of
  // indexBlockTokens tokens (plus the row's own), dense below indexDenseTokens keys.
  uint32_t indexHeads = HY4_INDEX_HEADS;
  uint32_t indexDimension = HY4_INDEX_DIM;
  uint32_t indexTopBlocks = HY4_INDEX_TOP;
  uint32_t indexBlockTokens = HY4_INDEX_GROUP;
  uint32_t indexDenseTokens = HY4_INDEX_GROUP * HY4_INDEX_LIST;
  // Its hyper-connections: hc_eps, the post weights' magnitude, the mixes' norm eps.
  float hyperEps{};
  float hyperPostMagnitude{};
  float normEps{};
  // The routed experts' clamp (swiglu_limit).
  float expertClamp{};
  // TokenHistory: the layers that add n-gram rows ({1, 11, 21, 31}), a bit each; n-grams up to tokenHistoryLength, heads
  // per n-gram, the rows' width; its pad id; its norms' eps (fp32 machine epsilon, as vLLM's).
  uint64_t tokenHistoryLayers = 0;
  uint32_t tokenHistoryLength = 3;
  uint32_t tokenHistoryHeadsPerOrder = HY4_TOKEN_HISTORY_HEADS/2;
  uint32_t tokenHistoryDimension = HY4_TOKEN_HISTORY_DIM;
  uint32_t padToken{};
  float tokenHistoryEps = 1.1920928955078125e-07F;
  uint32_t bosToken{};

  [[nodiscard]] constexpr bool sparse(uint32_t layer) const noexcept { return sparseLayers >> layer & 1; }
  [[nodiscard]] constexpr bool tokenHistory(uint32_t layer) const noexcept { return tokenHistoryLayers >> layer & 1; }
  [[nodiscard]] constexpr uint32_t queryHeads(uint32_t layer) const noexcept {
    return sparse(layer) ? sparseQueryHeads : attentionQueryHeads;
  }
  [[nodiscard]] constexpr float theta(uint32_t layer) const noexcept {
    return sparse(layer) ? rotaryTheta : slidingTheta;
  }
  [[nodiscard]] constexpr uint32_t tokenHistoryHeads() const noexcept { return (tokenHistoryLength - 1) * tokenHistoryHeadsPerOrder; }

  [[nodiscard]] constexpr uint64_t indexPendingBytes() const noexcept {
    return uint64_t{static_cast<uint32_t>(std::popcount(sparseLayers))} * indexBlockTokens * indexDimension * 2;
  }
  // A DSA layer's place among them (its index slot and pending keys).
  [[nodiscard]] constexpr uint32_t sparseIndex(uint32_t layer) const noexcept {
    return static_cast<uint32_t>(std::popcount(sparseLayers & ((uint64_t{1} << layer) - 1)));
  }
};

struct Hy4Projection final {
  metal::MetalBuffer weights;
  metal::MetalBuffer bias;
  std::optional<Projection> encoded;
  uint32_t outputs = 0;
  uint32_t inputs = 0;
  uint32_t scaleOffset = 0;
};

// A sublayer's hyper-connection (fn [mixes][12288], base [mixes], scale [2 or 1], fp32).
struct Hy4HyperWeights final {
  metal::MetalBuffer fn;
  metal::MetalBuffer halves;   // fn for a prompt pass (kernels/hy4/streams.metal)
  metal::MetalBuffer base;
  metal::MetalBuffer scale;
};

struct Hy4IndexerWeights final {
  Hy4Projection tokenKey;    // [128, 3072] bf16
  Hy4Projection query;       // [2048, 1024]
  Hy4Projection headWeight;  // [16, 3072] bf16
  metal::MetalBuffer tokenKeyNorm, keyValue, keyGate, positions, keyNorm; // fp32
};

struct Hy4AttentionWeights final {
  Hy4Projection queryA, queryB, kvA, kvB, gate, output;
  metal::MetalBuffer queryNorm, kvNorm, postNorm, sinks; // fp32
  std::optional<Hy4IndexerWeights> indexer;
};

// Layer 0's dense MLP (gate, up, down, post_fc2_norm), or a MoE block's router, its latent projections around
// the routed experts, its shared expert (gate, up, down) and its combine norm.
struct Hy4FfnWeights final {
  bool dense = false;
  Hy4Projection gate, up, down;
  metal::MetalBuffer postNorm;
  Hy4Projection router;           // [512, 3072] bf16
  metal::MetalBuffer routerBias;  // fp32 [512]
  Hy4Projection routedDown, routedUp;
};

struct Hy4TokenHistoryWeights final {
  std::array<Hy4Projection, HY4_STREAMS> keys;
  Hy4Projection value;
  metal::MetalBuffer headNorms;    // fp32 [16][96]
  metal::MetalBuffer keyNorms;     // fp32 [4][3072]
  metal::MetalBuffer queryNorms;   // fp32 [4][3072]
  metal::MetalBuffer perHcScales;  // fp32 [4][3072]
  metal::MetalBuffer preGamma;     // fp32 [3072]
  std::vector<int32_t> lookup;     // the token normalization map, host-side
};

struct Hy4LayerWeights final {
  Hy4HyperWeights attentionHyper, ffnHyper;
  metal::MetalBuffer inputNorm, postAttentionNorm; // fp32
  Hy4AttentionWeights attention;
  Hy4FfnWeights ffn;
  std::optional<Hy4TokenHistoryWeights> tokenHistory;
};

struct DFlyLayer {
    uint32_t target{};
    Hy4AttentionWeights attention;
    MetalBuffer inputNorm,postNorm;
    Hy4FfnWeights mlp;
};
struct DFly {
    std::vector<DFlyLayer> layers;
    uint32_t block{},mask{};
    MetalBuffer eNorm,hNorm,gate,finalNorm,hiddenNorm,embedNorm;
    Hy4Projection fusion,confidence;
    Hy4FfnWeights correction;
};

struct Weights {
    DFly draft;
    Hy4FlashLayout layout;
    std::vector<Hy4LayerWeights> layers;
    Hy4HyperWeights head;
    MetalBuffer finalNorm;
    Hy4Projection embedding, lmHead;
    Weights(MetalBackend &,const format::Manifest &,Products &,uint32_t tileRows,uint32_t context);
};
// the tables are also an elastic pool of one rebuild-only unit, the
// read-ahead half of every layer's row cache (prefetching): the memory ledger
// gives it to a start or a lane's growth before any expert store chunk, and
// grows it back when room returns. Released, the caches hold one chunk's rows
// and prefetches stop; staging reads what is missing as without prefetching.
class Hy4TokenHistoryTables final : public model::ElasticPool {
public:
  explicit Hy4TokenHistoryTables(const std::filesystem::path &checkpoint, bool probe=false,
                           model::SsdReaders *shared=nullptr);
  uint64_t committedBytes() const;
  ~Hy4TokenHistoryTables();
  using Reader=std::function<void(uint32_t,std::span<const uint32_t>,std::span<uint16_t>)>;
  void readMissing(Reader);
  // Start reading the rows of a later stage on the SSD readers, below any stage in progress.
  // This hint for [first, first + count) returns at once. The cache holds a second chunk.
  void prefetch(uint32_t layer, std::span<const int32_t> lookup, std::span<const uint32_t> tokens, uint64_t first,
                uint32_t count) const;
  // The n-grams of positions [first, first + count) of the sequence.
  [[nodiscard]] std::vector<std::array<uint32_t, 3>> histories(std::span<const uint32_t> tokens, uint64_t first,
                                                               uint32_t count) const;
  // HOST: one layer's rows of explicit n-grams into `rows` / `mask`. A job waits for its own rows only,
  // never for a read-ahead, which may be another request's (SparseRowStore::stage).
  struct Job final {
    uint32_t layer = 0;
    std::span<const int32_t> lookup;
    std::vector<std::array<uint32_t, 3>> histories;
    uint16_t *rows = nullptr;
    uint32_t *mask = nullptr;
    // Told, on the reading thread and before wait() returns, whether the rows are in place (rowsAsync). Must not throw.
    std::function<void(bool)> then{};
  };
  // HOST: opens a layer's table, for jobs started later from another thread.
  void open(uint32_t layer) const;
  // A job running on the tables' own threads; wait() returns once its rows are in place and rethrows its failure.
  class Pending final {
  public:
    void wait();
    [[nodiscard]] bool done() const;

  private:
    friend class Hy4TokenHistoryTables;
    void finish(std::exception_ptr failure);
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool done_ = false;
    std::exception_ptr failure_;
  };
  // HOST: every job now, one stage per job and the jobs of different layers at once (the first on this thread,
  // the others on the tables' threads, each reading on the shared SSD readers); returns once all are in place.
  void rowsAll(std::vector<Job> jobs) const;
  // HOST: one job started on the tables' threads; the caller waits on the result before the rows are read.
  [[nodiscard]] std::shared_ptr<Pending> rowsAsync(Job job) const;
  // The pool (ElasticPool). Engine thread, no command in flight, for release() and grow().
  [[nodiscard]] model::PoolState state() const override;
  [[nodiscard]] uint64_t release(uint64_t bytes) override;
  [[nodiscard]] metal::AllocationResult grow(const metal::AllocationAdmission &admit) override;
  // Told the change of the host memory the caches hold at each release() and grow() (the governor's host-held
  // bytes, which charged them in full at the start).
  void onHeldChange(std::function<void(int64_t)> changed);

private:
  [[nodiscard]] uint64_t aheadBytes() const;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};


} // namespace splash::hy4
