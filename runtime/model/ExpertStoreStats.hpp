// Derived from Splash (Apache-2.0): runtime/model/ExpertStoreStats.hpp at upstream commit d40c250f. Modified for the Hy4 F4s engine.
#pragma once

// What a store of streamed routed experts reports (ExpertStore::stats,
// /status), apart from the store, whose header brings Metal and the MoE
// operators with it.

#include "model/LatencyHistogram.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::model {

struct ExpertStoreStats final {
  // The store at its cap, at its floor and as it is, as ExpertStoreOptions
  // counts them (its staging and tables too), its chunks at the cap and
  // those live. The store as it is, the live chunks, their bytes and their
  // slots are zero while the store is released.
  uint64_t capBytes = 0;
  uint64_t floorBytes = 0;
  uint64_t liveBytes = 0;
  uint64_t capChunks = 0;
  uint64_t chunks = 0;
  uint64_t arenaBytes = 0; // the live chunks of every size
  uint64_t stagingBytes = 0;
  uint64_t slots = 0;    // the live chunks'
  uint64_t experts = 0;  // every block's routed experts
  uint64_t resident = 0; // slots holding an expert
  // The chunks given back while memory was short, and taken back after.
  uint64_t shrinks = 0;
  uint64_t regrows = 0;
  // The bytes releaseAboveFloor() would give back next and growTowardCap()
  // would take: zero at the floor and at the cap, while released and after
  // a failed load.
  uint64_t releaseUnitBytes = 0;
  uint64_t growUnitBytes = 0;
  // The bytes of every chunk above the floors, in the order
  // releaseAboveFloor() gives them back (the first is releaseUnitBytes).
  std::vector<uint64_t> releaseUnits;
  // Per use (uses[0] a prompt's loads, uses[1] a decode step's, whose steps
  // route their lanes' verify rows, ops::MoeBuffers::lanes): the
  // blocks loaded, the distinct experts they routed, those not resident and
  // of them those read ahead, the experts read ahead whole (routed or not),
  // the bytes read from the sources (ahead or not, routed or not), and the
  // round trips of the loads' host steps, one per round (metal::
  // HostStepTiming: the GPU's work before a step to the runner taking it up,
  // its work, its end to the GPU's work after it).
  struct Use final {
    uint64_t loads = 0;
    uint64_t routed = 0;
    uint64_t read = 0;
    uint64_t prefetched = 0;
    uint64_t readAhead = 0;
    uint64_t readBytes = 0;
    LatencyStats pickup, work, resume;
  };
  Use uses[2];
  // The read-ahead stream (HY4_CC_AHEAD_STREAM), zero while it is off: the decode loads it served and the passes
  // (decode steps) they made, the bytes its readers read, the most staging places its guesses held at once, the time
  // loads spent waiting for its pieces in flight and in its bookkeeping, the guesses it gave up to make room for a
  // load's own reads, and the times a load of another kind retired it. Per source (sources[0] all, [1] n: the next
  // block's router, [2] r: running ahead's names) the guesses named, those issued (given a place and read), of those
  // issued the ones whose block came with all of their pieces read or only some, those its block routed (used, used
  // whole), those it did not (dropped), and guesses its block routed that were never issued. Per block: the routed
  // experts not resident, and of them those a guess brought whole, in part, or named without reading.
  struct AheadStream final {
    struct Source final {
      uint64_t named = 0, issued = 0, landedWhole = 0, landedPart = 0, used = 0, usedWhole = 0, dropped = 0,
               routedUnissued = 0;
    };
    bool on = false;
    uint64_t loads = 0, passes = 0, bytes = 0, placesPeak = 0, waitNs = 0, hostNs = 0, evicted = 0, retired = 0;
    Source sources[3];
    std::vector<uint64_t> missByBlock, wholeByBlock, partByBlock, unissuedByBlock;
  };
  AheadStream stream;
  // The store rules (ExpertStore.cpp StoreRules): `on` when the staging area or the victim rule is on; the per-block
  // counts are kept whether or not a rule is on (they change nothing).
  struct StoreRules final {
    bool on = false;
    // HY4_CC_STORE_KEEP (guesses read whole that their load did not route, kept in their staging places): entries
    // kept, taken by a later load that routed them (without a read), given back unused by the path that needed the
    // place (a guess of the stream, a load's own reads, a load of another kind or a release, the most places, a guess
    // of the same expert taken instead), the most places kept at once and now, and names the stream skipped because
    // a kept entry holds them. keptAge: taken entries by decode steps since kept (1, 2, 3-4, 5-8, 9-16, 17-32, 33-64,
    // more).
    uint64_t kept = 0, taken = 0;
    uint64_t backPick = 0, backRoom = 0, backRetire = 0, backLimit = 0, backDuplicate = 0;
    uint64_t placesPeak = 0, placesNow = 0, skipped = 0;
    std::vector<uint64_t> keptAge;
    // Per block: decode loads' routed experts not resident, and the experts decode loads' claims pushed out of it.
    std::vector<uint64_t> missByBlock, victimByBlock;
    // HY4_CC_STORE_FREQ: its victims, heap entries pushed, popped stale and set aside as pinned, heap rebuilds.
    // Always: the decode loads' time in route() (touches and claims: the rules' bookkeeping) and their count.
    uint64_t freqVictims = 0, freqPushes = 0, freqStale = 0, freqPinned = 0, freqRebuilds = 0;
    uint64_t routeNs = 0, routeLoads = 0;
  };
  StoreRules rules;
  // Why a load failed, which fails every later load too; empty while none
  // has.
  std::string failure;
};

} // namespace splash::model
