#pragma once
#include "store/Staging.hpp"
#include "store/AheadAdapt.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace splash::prefetch {

// Adapted from Splash ExpertStore::streamLoop, streamTake and streamKeep.
// Each place owns one variable length record. Demand takes over any pieces
// not yet issued. A reader keeps its place until its final write lands.
struct Config {
    size_t readers = 8, piece = 1 << 20, cap = 4 << 20, keep = 190, block = 4096;
    bool early = true, directMiss = false;
    size_t waitCap=2<<20;
    static Config environment();
};

class ReadStream final {
public:
    ReadStream(size_t count, size_t largest, Config config = Config::environment());
    ~ReadStream();
    void guess(const Record &, size_t depth, float score, bool sure = false, uint32_t rank = 0, uint32_t layer = 0);
    // HY4_AHEAD_ADAPT: credited, under the stream's lock, with each ranked guess's read and used bytes.
    void setAdapt(AheadAdapt *a) { std::lock_guard guard(lock); adapt = a; }
    // Short background batch on the shared readers. All places are
    // reserved before the batch starts. Finish after stopping the readers.
    bool streamed() const { return cfg.readers!=0; }
    bool early() const { return cfg.early; }
    bool reserve(const Record &,size_t depth);
    size_t reserved() const { return batch.size(); }
    void fill(size_t index);
    void landed();
    // The store pauses ordinary guesses during critical reads. Run-ahead
    // names are eligible while the load waits for its last pieces.
    void pause(bool value);
    // STALL (HY4_STALL_LOG): what a demanded record found in the stream.
    // kind 0 no place, 1 place with no piece started, 2 started but not
    // complete, 3 complete; lead = guess start to last piece (kind 3),
    // age = guess start to the demand (kinds 1-3), seconds.
    struct Found { uint8_t kind = 0; double lead = 0, age = 0; };
    void take(const Record &, std::span<uint8_t> destination, double *copySeconds = nullptr,
              bool prompt=false, size_t slotBlock=1, Found *found=nullptr);
    std::atomic<uint64_t> flyPeak{}, guessed{}, guessedBytes{};
    const bool trace=std::getenv("HY4_STALL_LOG")!=nullptr;
    void finishLayer(size_t depth);
    void retire(); // prefill or release
    std::atomic<uint64_t> issued{}, staged{}, speculative{}, used{}, ready{}, direct{};

private:
    const Config cfg;
    const size_t largest;
    std::vector<Place> places;
    std::vector<Place *> batch;
    AheadAdapt *adapt = nullptr;
    std::mutex lock;
    std::condition_variable wake;
    std::vector<std::thread> threads;
    uint64_t clock = 0, flying = 0;
    bool stopping = false, paused = false;
    void loop();
    void stop();
    Place *find(const Record &);
    Place *available();
    void discard(Place &);
};
} // namespace splash::prefetch
