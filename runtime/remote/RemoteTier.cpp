#include "remote/RemoteTier.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace splash::model {

namespace {

using Clock = std::chrono::steady_clock;

enum class Res : uint8_t { Free, Local, Uploading, Synced, Remote, Fetching, Lost };

struct SlotState {
  Res res = Res::Free;
  uint64_t gen = 0;
  uint64_t bytes = 0;
  uint64_t used = 0;     // LRU tick of the last write or read
  uint64_t order = 0;    // write order, for upload FIFO
  uint64_t seg = 0;      // segment holding its remote copy (or being uploaded)
  uint32_t pins = 0;
  bool captured = false; // its bytes are in the segment being uploaded
  bool deferred = false; // a state held back from upload (not an anchor)
  bool dead = false;     // an ancestor block is lost: useless, not uploaded
  Clock::time_point writtenAt{};
  Clock::time_point usedAt{};
  Clock::time_point landedAt{};  // a fetch wrote it back (read soon by a restore)
  // From the slot's label: its KV block and parent, or a state's block and
  // boundary in tokens.
  uint64_t block = 0;
  uint64_t parent = 0;
  uint32_t tokens = 0;
  bool labeled = false;
};

struct Block {
  uint32_t index = UINT32_MAX; // KV slot
  uint64_t gen = 0;
  uint64_t parent = 0;
  uint32_t depth = 0; // tokens through this block
  std::vector<uint64_t> children;
  uint32_t stateIndex = UINT32_MAX; // state slot at this block, if any
  uint64_t stateGen = 0;
  uint64_t root = 0; // the chain's root block: its session
  uint64_t pageKey = 0; // FNV-1a over its own 32 tokens: how a Claude Code hint names it
  bool ccDead = false;  // Claude Code: nothing reads this branch again
  bool ccEnded = false; // Claude Code: its session was closed (uploaded after open ones, evicted first)
};

struct Member {
  uint32_t index;
  uint64_t gen;
  uint64_t bytes;
};

enum class SegState : uint8_t { Reading, Uploading, Remote, Fetching, Dead };

struct Segment {
  uint32_t file = 0;
  std::vector<Member> members;
  SegState state = SegState::Reading;
  bool demand = false;
  Clock::time_point fetchStart{};
};

struct File {
  std::string name;
  int fd = -1;
  uint64_t slotBytes = 0;
  uint32_t perSegment = 1;
  std::vector<SlotState> slots;
  // Local slots not yet in a segment, by write order.
  std::set<std::pair<uint64_t, uint32_t>> pending;
  // Evictable (Synced, unpinned or not) by LRU tick.
  std::set<std::pair<uint64_t, uint32_t>> synced;
  // Not yet remote (Local/Uploading), by LRU tick: lossy victims.
  std::set<std::pair<uint64_t, uint32_t>> unsynced;
  // States held back from upload (not anchors), by write order.
  std::set<std::pair<uint64_t, uint32_t>> deferred;
  bool isState = false;
};

uint64_t envU64(const char *name, uint64_t fallback) {
  const char *v = std::getenv(name);
  if (!v || !*v) return fallback;
  return std::strtoull(v, nullptr, 10);
}

void *alignedAlloc(size_t bytes) {
  void *p = nullptr;
  if (posix_memalign(&p, 16384, std::max<size_t>(bytes, 16384)) != 0) return nullptr;
  return p;
}

bool preadAll(int fd, void *buf, size_t n, off_t at) {
  auto *p = static_cast<char *>(buf);
  while (n) {
    const ssize_t r = ::pread(fd, p, n, at);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r; n -= static_cast<size_t>(r); at += r;
  }
  return true;
}

bool pwriteAll(int fd, const void *buf, size_t n, off_t at) {
  const auto *p = static_cast<const char *>(buf);
  while (n) {
    const ssize_t r = ::pwrite(fd, p, n, at);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r; n -= static_cast<size_t>(r); at += r;
  }
  return true;
}

bool punch(int fd, uint64_t offset, uint64_t bytes) {
  fpunchhole_t hole{};
  hole.fp_offset = static_cast<off_t>(offset);
  hole.fp_length = static_cast<off_t>(bytes);
  return ::fcntl(fd, F_PUNCHHOLE, &hole) == 0;
}

struct ObjectHeader {
  char magic[4];
  uint32_t count;
  uint32_t file;
  uint32_t reserved;
};
struct ObjectEntry {
  uint32_t index;
  uint32_t pad;
  uint64_t gen;
  uint64_t bytes;
};

} // namespace

struct RemoteTier::Impl {
  std::mutex mutex;
  std::condition_variable changed; // slot states moved (fetch landed)
  std::condition_variable work;    // manager wake-up
  std::vector<File> files;
  std::map<uint64_t, Segment> segments;
  uint64_t nextSeg = 1;
  uint64_t tick = 0;
  uint64_t writeOrder = 0;

  // Configuration.
  uint64_t budget = 0;
  uint64_t lowWater = 0;
  std::string staging;
  uint64_t uploadDelayMs = 2000;
  uint64_t inflightLimit = 96ull << 20;
  uint64_t prefetch = 4;
  uint32_t kvSegmentSlots = 64;
  uint32_t anchorTokens = 8192;
  uint64_t idleMs = 30000;
  bool chainAware = true;
  // The KV block graph from labels (kv file), and labels that came before
  // their write landed.
  std::unordered_map<uint64_t, Block> blocks;
  std::map<std::pair<uint32_t, uint32_t>, std::pair<uint64_t, std::vector<std::byte>>> earlyLabels;
  uint32_t kvFile = UINT32_MAX, stateFile = UINT32_MAX;
  // Fetch-or-recompute: the link as measured (EWMA over chain fetches) and
  // the engine's cold prefill time by prompt length (HY4_REMOTE_PREFILL_CURVE
  // "tokens:seconds,..."), whose differences give the time to recompute from
  // one boundary to another.
  double downMBs = 40.0;
  double latencyS = 0.3;
  bool decide = true;
  std::vector<std::pair<double, double>> curve = {
      {0, 0}, {2048, 1.17}, {4096, 1.56}, {8192, 3.12}, {16384, 7.19},
      {32768, 17.07}, {65536, 45.44}, {131072, 138.69}};
  struct Burst {
    Clock::time_point start{};
    uint64_t bytes = 0;
    uint32_t outstanding = 0;
  } burst;
  std::set<uint64_t> burstSegs;
  // A restore's chain comes down through a window: at most chainWindow of
  // its segments in flight, the next asked for as one lands. The restore
  // reads root first at local speed, so the link stays as busy as with the
  // whole chain asked for at once, while what is landed and not yet read
  // stays within the window instead of the chain's size (whose landings
  // pushed one another out on a budget full of upload backlog, and were
  // fetched again).
  uint32_t chainWindow = 16;
  std::deque<uint64_t> chainQueue;
  std::set<uint64_t> chainQueued, chainInflight;
  bool inChainRun(uint64_t seq) const { return burstSegs.count(seq) || chainQueued.count(seq); }

  // Mutex held: asks for the next queued chain segments, up to the window.
  void topUpChain() {
    while (!chainQueue.empty() && (chainWindow == 0 || chainInflight.size() < chainWindow)) {
      const uint64_t seq = chainQueue.front();
      chainQueue.pop_front();
      chainQueued.erase(seq);
      auto it = segments.find(seq);
      if (it == segments.end()) continue;
      if (it->second.state == SegState::Remote) {
        if (!burstSegs.count(seq)) {
          uint64_t bytes = 0;
          for (const Member &m : it->second.members) bytes += m.bytes;
          burstSegs.insert(seq);
          ++burst.outstanding;
          if (burst.bytes == 0) burst.start = Clock::now();
          burst.bytes += bytes;
        }
        requestFetch(seq, true);
        if (segments[seq].state == SegState::Fetching) chainInflight.insert(seq);
      } else if (it->second.state == SegState::Fetching) {
        requestFetch(seq, true);  // a prefetch on its way: now on demand
        chainInflight.insert(seq);
      }
    }
  }
  uint64_t declined = 0, accepted = 0;
  // Read-ahead: after a state is read, the chain below it (what the
  // conversation's next request extends into) is fetched while the link is
  // idle, up to readaheadBytes and never more than a quarter of the budget.
  uint64_t readaheadBytes = 256ull << 20;
  uint64_t readaheadRequests = 0, readaheadSegs = 0;
  uint64_t downCap = 1ull << 30;
  // The state the restore in progress reads: the chain-down fetch stops at
  // its block instead of walking to the conversation's end.
  uint64_t restoreTarget = 0;
  Clock::time_point restoreTargetAt{};
  // The last state read that failed (declined, or lost), and the last that
  // succeeded: after a failed one, the engine's KV reads on that state's
  // chain (beyond any state it did get) restore nothing it will use, as the
  // request recomputes from a shallower point. They fail at once instead of
  // fetching, which also drops those blocks from the engine's graph, so its
  // recompute writes a chain of its own instead of relinking the old one.
  uint64_t stateFailBlock = 0, stateOkBlock = 0;
  Clock::time_point stateFailAt{}, stateOkAt{};
  uint64_t failedStateReads = 0;
  bool failAfterState = true;
  // The deepest state above the failed one on its chain that is still there
  // (local or remote): the engine falls back to it, so its chain is needed.
  uint64_t stateFailFallback = 0;
  uint64_t fallbackBelow(uint64_t failed) {
    if (stateFile == UINT32_MAX) return 0;
    const File &sf = files[stateFile];
    auto self = blocks.find(failed);
    uint64_t at = self == blocks.end() ? 0 : self->second.parent;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) return 0;
      if (b->second.stateIndex != UINT32_MAX && b->second.stateIndex < sf.slots.size()) {
        const SlotState &ss = sf.slots[b->second.stateIndex];
        // Usable only with its whole chain: a fallback whose chain lost a
        // block fails the engine's retry as well.
        if (ss.gen == b->second.stateGen && ss.res != Res::Lost && ss.res != Res::Free && !chainBroken(at)) return at;
      }
      at = b->second.parent;
    }
    return 0;
  }
  void stateFailed(uint64_t block) {
    stateFailBlock = block;
    stateFailAt = Clock::now();
    stateFailFallback = fallbackBelow(block);
  }
  bool afterFailedState(uint64_t block) {
    const auto now = Clock::now();
    if (!failAfterState || !stateFailBlock || now - stateFailAt > std::chrono::seconds(5)) return false;
    if (!onPath(block, stateFailBlock)) return false;
    // Above a state the engine can still fall back to: needed.
    if (stateFailFallback && onPath(block, stateFailFallback)) return false;
    // A state read since then that this page leads to: the restore needs it.
    if (stateOkBlock && stateOkAt > stateFailAt && onPath(block, stateOkBlock)) return false;
    return true;
  }
  uint64_t boundedWalks = 0;
  double readaheadMinMBs = 80.0;
  double fetchMargin = 1.3;
  uint64_t downFetches = 0;
  // Session prediction: a session is a chain's root block. Switches between
  // sessions (seen through state reads and new state labels) build a
  // transition count; on a switch into B, the session that most often
  // followed B gets its newest restore point prefetched while the link is
  // idle, up to predictFraction of the budget.
  struct Session {
    uint64_t newestBlock = 0;
    uint64_t newestOrder = 0;
    Clock::time_point last{};
    // Claude Code: its agent is in a turn (a request arrived since its last Stop), so its next
    // request follows a tool, usually within seconds; after Stop it waits for the person.
    bool ccTurn = false;
    Clock::time_point ccTurnAt{};
  };
  // A visit starts when a session idle for visitGapMs is restored: switches
  // among a workload's own chains (subagents) happen without such a gap.
  uint64_t visitGapMs = 20000;
  uint64_t lastVisit = 0;
  // Visits start after a quiet period: the first session active after
  // quietMs without any activity is the one the user went to, whether its
  // prefix was restored or recomputed (then its writes show it).
  uint64_t quietMs = 10000;
  Clock::time_point globalLast{};
  bool visitPending = false;
  bool predict = true;
  double predictFraction = 0.4;
  std::unordered_map<uint64_t, Session> sessions;
  std::map<std::pair<uint64_t, uint64_t>, uint32_t> transitions;
  uint64_t currentSession = 0;
  uint64_t predictedNext = 0;
  uint32_t minSessionTokens = 8192;
  uint64_t predictions = 0, predictedSegs = 0, protectedSkips = 0;
  // Lossy eviction sacrifices one session at a time: the one whose loss
  // costs the least recompute per byte freed, consumed deepest block first.
  uint64_t sacrificed = 0;
  Clock::time_point sacrificedAt{};
  bool marginalSacrifice = true;
  uint64_t unitSession = 0;
  uint32_t unitFloor = 0;
  uint64_t sacrifices = 0;
  uint64_t promotedStates = 0;
  uint64_t lossyFragments = 0, lossyLast = 0, lossySacrificed = 0, lossyDeferred = 0;
  bool valueUploads = true;
  bool sessionLossy = true;
  // Uploaded copies leave the volume in order of when their session is next
  // expected, not LRU: a user cycling through sessions returns to the one
  // left longest ago, which LRU evicts first. The order follows the visit
  // sequence predicted from the current session (each session's latest
  // successor): sessions not expected go first, then the session in use (its
  // working set is in RAM for the visit), then the expected ones, the
  // furthest first and the next one last.
  bool rankEvict = true;
  bool recentSuccessor = true;
  bool newSessionVisits = true;
  // The working set: pages the engine read or wrote within hotMs, and fetched
  // copies not yet read. The engine re-reads a long context's pages from the
  // slot file on every request, so a working-set page that leaves comes back
  // at once: a sure fetch, again on each request. Data of sessions out of use
  // (with no working-set page) that is not uploaded yet goes before it.
  // It holds only while the engine is seen re-reading: a segment fetched on
  // demand is asked for on demand again within refetchMs (a working-set page
  // left and came back). With enough room nothing is re-fetched, and keeping
  // the working set would cost data not yet uploaded for nothing.
  // Replay: a session restored at increasing boundaries within a visit (the
  // user re-runs its requests, each from its own state). Until one is seen,
  // a state that is neither a session's newest nor an anchor is worth less
  // than an uploaded copy the next restore will read (a fetched landing, the
  // working set, the predicted session): returns resume at the newest state.
  bool replaySeen = false;
  bool cheapDeferred = true;
  uint64_t replayReads = 0, cheapDeferredDrops = 0;
  std::unordered_map<uint64_t, std::pair<uint32_t, Clock::time_point>> lastStateRead;  // session -> depth, when
  void noteStateRead(uint64_t root, uint32_t tokens) {
    if (!root) return;
    const auto now = Clock::now();
    auto it = lastStateRead.find(root);
    if (it != lastStateRead.end() && tokens > it->second.first &&
        now - it->second.second < std::chrono::seconds(120)) {
      if (++replayReads >= 3 && !replaySeen) {
        replaySeen = true;
        event("{\"ev\":\"replay_seen\"}");
      }
    }
    lastStateRead[root] = {tokens, now};
  }
  bool hotProtect = true;
  uint64_t hotMs = 45000;
  uint64_t refetchMs = 120000, hotHoldMs = 300000;
  std::unordered_map<uint64_t, Clock::time_point> demandFetchedAt;
  Clock::time_point thrashUntil{};
  uint64_t coldLossy = 0, hotEvictions = 0, refetchEvents = 0;
  bool thrashing(Clock::time_point now) const { return hotProtect && now < thrashUntil; }
  std::unordered_map<uint64_t, uint64_t> lastSuccessor;
  uint64_t rankEvictions = 0;
  // Visit prefetch: while the user works in one session, the predicted next
  // session's newest restore point comes down root first, into room the
  // budget has without loss (not the upload backlog, not the next session's
  // own copies, and a margin for the visit's writes), whenever no restore is
  // waiting on the link. A segment is asked for once per visit, so a copy the
  // visit's writes push out is not fetched again and again.
  bool visitPrefetchOn = true;
  std::set<uint64_t> visitPrefetched;
  uint64_t visitPrefetchFor = 0, visitPrefetchTarget = 0;
  Clock::time_point visitPrefetchTargetAt{};
  Clock::time_point lastDemandAt{};
  uint32_t visitPrefetchStreams = 4;
  uint64_t visitPrefetchSegs = 0, visitPrefetchBytes = 0, visitPrefetchRuns = 0;
  uint64_t visitPrefetchMargin = 0;  // set from the budget at start

  // Accounting (bytes).
  uint64_t local = 0;      // Local + Uploading + Synced payloads on the volume
  uint64_t stagingBytes = 0;
  uint64_t inflight = 0;   // staged for upload, not yet acknowledged
  uint64_t remoteOnly = 0;
  uint64_t lost = 0;

  // Counters.
  uint64_t uploadedBytes = 0, uploadedObjects = 0, fetchedBytes = 0, fetchedObjects = 0;
  uint64_t demandFetches = 0, prefetches = 0, fetchWaitUs = 0, lostReads = 0, lossyBytes = 0;
  uint64_t lossyRecovered = 0, punchedBytes = 0, uploadDropped = 0, untrackedReads = 0, failFast = 0;
  uint64_t fetchFailures = 0, uploadFailures = 0;
  uint64_t deferredStates = 0, deadBytes = 0, waitedForUpload = 0, chainFetches = 0, stagingRecoveries = 0;

  // Sidecar connection.
  int sock = -1;
  std::mutex sendMutex;
  FILE *log = nullptr;
  std::thread manager, reader, stats;

  // Fetched segments land as files in staging before they are scattered.
  uint64_t downStaging = 0;
  // Only so many downloads run at once (the sidecar's streams), each landing
  // as one file the reader scatters at once: what staging can hold on disk.
  uint64_t downReserveCap = 8ull * 23 * (1ull << 20);
  uint64_t localTotal() const { return local + stagingBytes + std::min(downStaging, downReserveCap); }

  void send(const std::string &line) {
    std::lock_guard lock(sendMutex);
    std::string l = line + "\n";
    const char *p = l.data();
    size_t n = l.size();
    while (n) {
      const ssize_t r = ::write(sock, p, n);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) {
        std::fprintf(stderr, "remote tier: sidecar connection lost\n");
        std::abort();
      }
      p += r; n -= static_cast<size_t>(r);
    }
  }

  void event(const std::string &json) {
    if (!log) return;
    std::fprintf(log, "%s\n", json.c_str());
    std::fflush(log);
  }

  // --- state transitions (mutex held) ---

  void leave(File &f, uint32_t index) {
    SlotState &s = f.slots[index];
    switch (s.res) {
    case Res::Local:
      local -= s.bytes;
      f.pending.erase({s.order, index});
      f.deferred.erase({s.order, index});
      f.unsynced.erase({s.used, index});
      break;
    case Res::Uploading:
      local -= s.bytes;
      f.unsynced.erase({s.used, index});
      break;
    case Res::Synced:
      local -= s.bytes;
      f.synced.erase({s.used, index});
      break;
    case Res::Remote:
    case Res::Fetching:
      remoteOnly -= s.bytes;
      break;
    case Res::Lost:
      lost -= s.bytes;
      break;
    case Res::Free:
      break;
    }
  }

  void enter(File &f, uint32_t index, Res res) {
    SlotState &s = f.slots[index];
    s.res = res;
    switch (res) {
    case Res::Local:
      local += s.bytes;
      if (s.deferred)
        f.deferred.insert({s.order, index});
      else if (!s.dead)
        f.pending.insert({s.order, index});
      f.unsynced.insert({s.used, index});
      break;
    case Res::Uploading:
      local += s.bytes;
      f.unsynced.insert({s.used, index});
      break;
    case Res::Synced:
      local += s.bytes;
      f.synced.insert({s.used, index});
      break;
    case Res::Remote:
    case Res::Fetching:
      remoteOnly += s.bytes;
      break;
    case Res::Lost:
      lost += s.bytes;
      break;
    case Res::Free:
      break;
    }
  }

  void move(File &f, uint32_t index, Res res) {
    leave(f, index);
    enter(f, index, res);
  }

  void touch(File &f, uint32_t index) {
    SlotState &s = f.slots[index];
    const uint64_t now = ++tick;
    if (s.res == Res::Synced) {
      f.synced.erase({s.used, index});
      f.synced.insert({now, index});
    } else if (s.res == Res::Local || s.res == Res::Uploading) {
      f.unsynced.erase({s.used, index});
      f.unsynced.insert({now, index});
    }
    s.used = now;
    s.usedAt = Clock::now();
  }

  // --- manager ---

  void runManager() {
    std::unique_lock lock(mutex);
    for (;;) {
      work.wait_for(lock, std::chrono::milliseconds(50));
      updateMode();
      settlePending();
      if (ccOn) ccWakeDue();
      idlePrefetch();
      visitPrefetch();
      promoteResumePoints();
      formUploads(lock);
      evict();
    }
  }

  // A state worth uploading now: the first on its chain, or at least
  // anchorTokens past the nearest state above it that is remote or on its
  // way. Others wait until the uplink has nothing better to do.
  bool anchor(const SlotState &st) {
    if (!chainAware || !st.labeled || stateFile == UINT32_MAX) return true;
    if (promote && newestOfSession(st) && (!constrained || chainUploaded(st.block))) {
      auto b = blocks.find(st.block);
      const uint64_t root = b != blocks.end() && b->second.root ? b->second.root : rootOf(st.block);
      auto ses = sessions.find(root);
      if (ses != sessions.end() && Clock::now() - ses->second.last >= std::chrono::milliseconds(idleMs)) return true;
    }
    auto self = blocks.find(st.block);
    uint64_t at = self == blocks.end() ? 0 : self->second.parent;
    const File &sf = files[stateFile];
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (b->second.stateIndex != UINT32_MAX && b->second.stateIndex < sf.slots.size()) {
        const SlotState &as = sf.slots[b->second.stateIndex];
        if (as.gen == b->second.stateGen &&
            (as.res == Res::Uploading || as.res == Res::Synced || as.res == Res::Remote || as.res == Res::Fetching))
          return st.tokens >= as.tokens + anchorTokens;
      }
      at = b->second.parent;
    }
    return true;
  }

  // Value-ordered uploads: the session whose restore points save the most
  // recompute per byte still to upload goes first, its chain root first and
  // its states after (anchors only; others deferred). With an uplink slower
  // than KV is made, this completes the most valuable restore points instead
  // of leaving many chains half uploaded. Returns the session, 0 for none.
  uint64_t uploadSession() {
    if (!valueUploads || kvFile == UINT32_MAX || stateFile == UINT32_MAX) return 0;
    const auto now = Clock::now();
    File &kf = files[kvFile];
    File &sf = files[stateFile];
    std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> pend; // root -> (bytes, deepest depth)
    std::unordered_set<uint64_t> endedRoots;
    for (const auto &[order, index] : kf.pending) {
      const SlotState &s = kf.slots[index];
      if (now - s.writtenAt < std::chrono::milliseconds(uploadDelayMs)) continue;
      auto b = blocks.find(s.block);
      if (!s.labeled || b == blocks.end() || !b->second.root || !b->second.depth) continue;
      if (ccOn && b->second.ccDead) continue;
      auto &p = pend[b->second.root];
      p.first += s.bytes;
      p.second = std::max(p.second, b->second.depth);
      if (ccOn && b->second.ccEnded) endedRoots.insert(b->second.root);
    }
    for (const auto &[order, index] : sf.pending) {
      const SlotState &s = sf.slots[index];
      auto b = blocks.find(s.block);
      if (!s.labeled || b == blocks.end() || !b->second.root) continue;
      if (ccOn && b->second.ccDead) continue;
      auto &p = pend[b->second.root];
      p.first += s.bytes;
      p.second = std::max<uint32_t>(p.second, s.tokens);
    }
    uint64_t best = 0;
    double bestValue = -1;
    for (const auto &[r, p] : pend) {
      double value = prefillAt(p.second) / static_cast<double>(std::max<uint64_t>(p.first, 1));
      if (ccUploadLeaversFirst) {
        // What leaves the SSD first must be uploaded first: closed sessions, then sessions
        // waiting for the person, then those whose agent is working.
        if (endedRoots.count(r)) value *= 1e6;
        else if (ccOn && !ccWorking(r, now)) value *= 1e3;
      } else if (endedRoots.count(r)) {
        value *= 0.01;  // (before: closed sessions after every open one)
      }
      if (value > bestValue) { bestValue = value; best = r; }
    }
    return best;
  }

  bool inSession(const File &f, const SlotState &s, uint64_t root) {
    if (!s.labeled) return false;
    auto b = blocks.find(s.block);
    static_cast<void>(f);
    return b != blocks.end() && b->second.root == root;
  }

  // Oldest-written local slots go to the sidecar first: the chain's root
  // before what depends on it. States that are not anchors are deferred.
  void formUploads(std::unique_lock<std::mutex> &lock) {
    const auto now = Clock::now();
    const auto ripe = [&](const SlotState &s) {
      return now - s.writtenAt >= std::chrono::milliseconds(uploadDelayMs);
    };
    // Ripe states that are not anchors wait in the deferred set, so every
    // pending state below is one worth sending now.
    if (stateFile != UINT32_MAX) {
      File &sf = files[stateFile];
      std::vector<uint32_t> defer;
      for (const auto &[order, index] : sf.pending)
        if (ripe(sf.slots[index]) && !anchor(sf.slots[index])) defer.push_back(index);
      for (uint32_t index : defer) {
        leave(sf, index);
        sf.slots[index].deferred = true;
        enter(sf, index, Res::Local);
        ++deferredStates;
      }
    }
    while (inflight < inflightLimit) {
      File *best = nullptr;
      uint32_t bestFile = 0;
      uint64_t bestOrder = UINT64_MAX;
      const uint64_t session = uploadSession();
      for (uint32_t fi = 0; fi < files.size(); ++fi) {
        File &f = files[fi];
        if (f.pending.empty()) continue;
        // The chosen session's oldest pending slot (its KV root first: a
        // state is written before its chain, so KV goes first in a tie).
        for (const auto &[order, index] : f.pending) {
          const SlotState &cand = f.slots[index];
          if (!ripe(cand)) continue;
          if (ccDeadSlot(cand)) continue;
          if (session && !inSession(f, cand, session)) continue;
          if (f.isState && session && best && !best->isState) break;
          if (order < bestOrder) { bestOrder = order; best = &f; bestFile = fi; }
          break;
        }
      }
      if (session && best && best->isState) {
        // States of the session only once its KV is all up or on its way.
        File &kf = files[kvFile];
        for (const auto &[order, index] : kf.pending)
          if (inSession(kf, kf.slots[index], session) && ripe(kf.slots[index]) && !ccDeadSlot(kf.slots[index])) {
            best = &kf;
            bestFile = kvFile;
            break;
          }
      }
      bool fromDeferred = false;
      if (best && best->isState) {
        const uint32_t index = best->pending.begin()->second;
        SlotState &s = best->slots[index];
        if (!anchor(s)) {
          leave(*best, index);
          s.deferred = true;
          enter(*best, index, Res::Local);
          ++deferredStates;
          continue;
        }
      }
      if (!best) {
        // Nothing ripe: the deferred states, oldest first (not a dead branch's).
        for (uint32_t fi = 0; fi < files.size() && !best; ++fi)
          for (const auto &[order, index] : files[fi].deferred)
            if (!ccDeadSlot(files[fi].slots[index])) { best = &files[fi]; bestFile = fi; fromDeferred = true; break; }
        if (!best) return;
      }
      File &f = *best;
      const uint64_t seq = nextSeg++;
      Segment seg;
      seg.file = bestFile;
      uint64_t bytes = 0;
      auto &source = fromDeferred ? f.deferred : f.pending;
      std::vector<uint32_t> picks;
      for (const auto &[order, index] : source) {
        if (picks.size() >= f.perSegment) break;
        const SlotState &cand = f.slots[index];
        if (!fromDeferred && !ripe(cand)) break;
        if (ccDeadSlot(cand)) continue;
        if (!fromDeferred && session && !inSession(f, cand, session)) continue;
        picks.push_back(index);
      }
      for (uint32_t index : picks) {
        SlotState &s = f.slots[index];
        seg.members.push_back({index, s.gen, s.bytes});
        bytes += s.bytes;
        s.seg = seq;
        s.captured = false;
        s.deferred = false;
        move(f, index, Res::Uploading);
      }
      if (seg.members.empty()) {
        ++emptyPicks;  // (a pick that names nothing must not happen: counted to catch it)
        return;
      }
      seg.state = SegState::Reading;
      segments.emplace(seq, seg);
      inflight += bytes;
      stagingBytes += bytes;
      // Read and stage outside the lock; the slots stay Uploading, which
      // eviction skips while their segment is Reading.
      const int fd = f.fd;
      const uint64_t slotBytes = f.slotBytes;
      const std::vector<Member> members = segments[seq].members;
      lock.unlock();
      const std::string path = staging + "/up-" + std::to_string(seq) + ".seg";
      const bool staged = stage(path, bestFile, fd, slotBytes, members);
      lock.lock();
      Segment &sg = segments[seq];
      File &ff = files[sg.file];
      for (const Member &m : sg.members) {
        SlotState &s = ff.slots[m.index];
        if (s.gen == m.gen && s.seg == seq) s.captured = staged;
      }
      if (!staged) {
        ++uploadFailures;
        failUpload(seq);
        continue;
      }
      sg.state = SegState::Uploading;
      send("UP " + std::to_string(seq) + " " + path);
    }
  }

  bool stage(const std::string &path, uint32_t file, int fd, uint64_t slotBytes,
             const std::vector<Member> &members) {
    const int out = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out < 0) return false;
    ObjectHeader head{{'S', 'P', 'L', 'T'}, static_cast<uint32_t>(members.size()), file, 0};
    std::vector<ObjectEntry> entries;
    for (const Member &m : members) entries.push_back({m.index, 0, m.gen, m.bytes});
    bool ok = pwriteAll(out, &head, sizeof head, 0) &&
              pwriteAll(out, entries.data(), entries.size() * sizeof(ObjectEntry), sizeof head);
    off_t at = static_cast<off_t>(sizeof head + entries.size() * sizeof(ObjectEntry));
    void *buf = alignedAlloc(slotBytes);
    for (const Member &m : members) {
      if (!ok || !buf) { ok = false; break; }
      ok = preadAll(fd, buf, m.bytes, static_cast<off_t>(m.index * slotBytes)) && pwriteAll(out, buf, m.bytes, at);
      at += static_cast<off_t>(m.bytes);
    }
    std::free(buf);
    ::close(out);
    if (!ok) ::unlink(path.c_str());
    return ok;
  }

  void failUpload(uint64_t seq) {
    auto it = segments.find(seq);
    if (it == segments.end()) return;
    Segment &sg = it->second;
    File &f = files[sg.file];
    uint64_t bytes = 0;
    for (const Member &m : sg.members) {
      bytes += m.bytes;
      SlotState &s = f.slots[m.index];
      if (s.gen != m.gen || s.seg != seq) continue;
      s.seg = 0;
      s.captured = false;
      if (s.res == Res::Uploading) move(f, m.index, Res::Local);
    }
    inflight -= std::min(inflight, bytes);
    stagingBytes -= std::min(stagingBytes, bytes);
    segments.erase(it);
  }

  void uploaded(uint64_t seq) {
    auto it = segments.find(seq);
    if (it == segments.end()) return;
    Segment &sg = it->second;
    File &f = files[sg.file];
    uint64_t bytes = 0, live = 0;
    for (const Member &m : sg.members) {
      bytes += m.bytes;
      SlotState &s = f.slots[m.index];
      if (s.gen != m.gen || s.seg != seq) { ++uploadDropped; continue; }
      if (s.res == Res::Uploading) { move(f, m.index, Res::Synced); ++live; }
      else if (s.res == Res::Lost && s.captured) { move(f, m.index, Res::Remote); ++lossyRecovered; ++live; }
    }
    inflight -= std::min(inflight, bytes);
    stagingBytes -= std::min(stagingBytes, bytes);
    uploadedBytes += bytes;
    ++uploadedObjects;
    {
      // Where the uplink went, by session (for analysis).
      uint64_t root = 0;
      uint32_t depth = 0;
      for (const Member &m : sg.members) {
        const SlotState &s = f.slots[m.index];
        if (!s.labeled) continue;
        root = sessionOf(f, s);
        if (auto b = blocks.find(s.block); b != blocks.end()) depth = std::max(depth, f.isState ? s.tokens : b->second.depth);
        if (root) break;
      }
      const auto t = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch()).count();
      event("{\"ev\":\"up\",\"t\":" + std::to_string(t) + ",\"seq\":" + std::to_string(seq) +
            ",\"state\":" + (f.isState ? "true" : "false") + ",\"session\":" + std::to_string(root) +
            ",\"depth\":" + std::to_string(depth) + ",\"bytes\":" + std::to_string(bytes) +
            ",\"live\":" + std::to_string(live) + "}");
    }
    sg.state = live ? SegState::Remote : SegState::Dead;
    ::unlink((staging + "/up-" + std::to_string(seq) + ".seg").c_str());
    if (!live) segments.erase(it);
    changed.notify_all();
  }

  // Punches slot `index` of `f` and records where it went.
  bool drop(File &f, uint32_t index, Res to) {
    SlotState &s = f.slots[index];
    if (!punch(f.fd, uint64_t{index} * f.slotBytes, s.bytes)) {
      event("{\"ev\":\"punch_failed\",\"errno\":" + std::to_string(errno) + "}");
      return false;
    }
    punchedBytes += s.bytes;
    move(f, index, to);
    return true;
  }

  bool stagingNow(const SlotState &s) {
    if (s.res != Res::Uploading) return false;
    auto it = segments.find(s.seg);
    return it != segments.end() && it->second.state == SegState::Reading;
  }

  // A lost KV block makes every block below it on its chain, and every state
  // there, useless: those go too (their local copies freed, none uploaded).
  void cascade(uint64_t block) {
    if (kvFile == UINT32_MAX) return;
    std::vector<uint64_t> stack;
    if (auto it = blocks.find(block); it != blocks.end()) stack = it->second.children;
    File &kf = files[kvFile];
    while (!stack.empty()) {
      const uint64_t id = stack.back();
      stack.pop_back();
      auto it = blocks.find(id);
      if (it == blocks.end()) continue;
      Block &b = it->second;
      stack.insert(stack.end(), b.children.begin(), b.children.end());
      const auto kill = [&](File &f, uint32_t index, uint64_t gen) {
        if (index >= f.slots.size()) return;
        SlotState &s = f.slots[index];
        if (s.gen != gen || s.dead) return;
        s.dead = true;
        if (s.pins || stagingNow(s)) return;
        if (s.res == Res::Local || s.res == Res::Uploading || s.res == Res::Synced) {
          deadBytes += s.bytes;
          drop(f, index, Res::Lost);
        } else if (s.res == Res::Remote) {
          move(f, index, Res::Lost);
        }
      };
      if (b.index != UINT32_MAX) kill(kf, b.index, b.gen);
      if (b.stateIndex != UINT32_MAX && stateFile != UINT32_MAX) kill(files[stateFile], b.stateIndex, b.stateGen);
    }
  }

  // The next KV slot to lose: the deepest droppable unsynced block of the
  // sacrificed session, choosing a new one when it has none left. A
  // session's cost is the recompute its restore points would need without
  // the blocks it has not uploaded: from the deepest state it keeps remote
  // below its first unsynced block (or from zero) to its deepest state.
  uint32_t sacrificeVictim(Clock::time_point now, const std::unordered_set<uint64_t> *skip = nullptr) {
    File &kf = files[kvFile];
    struct Cand {
      uint64_t bytes = 0; uint32_t minDepth = UINT32_MAX; uint32_t deepest = UINT32_MAX; uint32_t deepestDepth = 0;
      std::vector<std::pair<uint32_t, uint64_t>> kv;  // unsynced blocks: depth, bytes
    };
    // Blocks not yet connected to a root (their parents are still in RAM)
    // are not candidates: their chain's worth is unknown.
    std::unordered_map<uint64_t, Cand> cands;
    for (const auto &[used, index] : kf.unsynced) {
      const SlotState &s = kf.slots[index];
      if (s.pins || stagingNow(s) || !s.labeled) continue;
      auto b = blocks.find(s.block);
      if (b == blocks.end()) continue;
      const uint64_t r = b->second.root;
      if (!r || !b->second.depth) continue;
      if (skip && skip->count(r)) continue;
      Cand &c = cands[r];
      c.bytes += s.bytes;
      const uint32_t d = b->second.depth;
      c.minDepth = std::min(c.minDepth, d);
      if (c.deepest == UINT32_MAX || d >= c.deepestDepth) { c.deepest = index; c.deepestDepth = d; }
      if (marginalSacrifice) c.kv.push_back({d, s.bytes});
    }
    if (cands.empty()) return UINT32_MAX;
    if (marginalSacrifice) {
      // A loss is priced one restore point at a time, from a session's end:
      // dropping the blocks between its two deepest usable states costs the
      // recompute between them, and frees what of that span is not uploaded.
      // Blocks beyond its deepest usable state restore nothing and cost
      // nothing. A span once begun is finished (its top state is gone with
      // its first block), so one loss does not spread over many sessions.
      if (unitSession) {
        auto it = cands.find(unitSession);
        if (it != cands.end() && it->second.deepestDepth > unitFloor) return it->second.deepest;
        unitSession = 0;
      }
      File &sf = files[stateFile];
      std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> states;   // depth, block
      std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> pendingSt; // depth, bytes not uploaded
      for (uint32_t i = 0; i < sf.slots.size(); ++i) {
        const SlotState &ss = sf.slots[i];
        if (ss.res == Res::Free || ss.res == Res::Lost || !ss.labeled) continue;
        auto b = blocks.find(ss.block);
        if (b == blocks.end() || !b->second.root || !cands.count(b->second.root)) continue;
        states[b->second.root].push_back({ss.tokens, ss.block});
        if (ss.res == Res::Local || ss.res == Res::Uploading) pendingSt[b->second.root].push_back({ss.tokens, ss.bytes});
      }
      uint64_t best = 0;
      uint32_t bestFloor = 0;
      double bestDensity = 1e300;
      for (int pass = 0; pass < 2 && !best; ++pass)
        for (auto &[r, c] : cands) {
          if (pass == 0 && spareCurrent && r == currentSession) continue;
          // The cheapest suffix to lose: for each usable floor (a state
          // whose chain is whole, or nothing), the recompute from it to the
          // session's end per byte not uploaded beyond it. Recompute per
          // token grows with depth, so a long suffix is usually cheaper per
          // byte than its end alone, but never one that cuts just short of a
          // restore point that is nearly uploaded.
          auto &v = states[r];
          std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
          uint32_t deepestState = 0;
          std::vector<uint32_t> floors{0};
          for (const auto &[d, blk] : v) {
            if (chainBroken(blk)) continue;
            if (!deepestState) deepestState = d;
            floors.push_back(d);
          }
          const uint32_t end = std::max(deepestState, c.deepestDepth);
          std::sort(c.kv.begin(), c.kv.end());
          auto &ps = pendingSt[r];
          double density = 1e300;
          uint32_t floor = 0;
          for (uint32_t x : floors) {
            if (x >= c.deepestDepth) continue;  // frees no KV block
            uint64_t bytes = 0;
            for (auto it = std::upper_bound(c.kv.begin(), c.kv.end(), std::pair<uint32_t, uint64_t>{x, UINT64_MAX});
                 it != c.kv.end(); ++it)
              bytes += it->second;
            for (const auto &[d, n] : ps) if (d > x) bytes += n;
            if (!bytes) continue;
            const double dd = (prefillAt(end) - prefillAt(x)) / static_cast<double>(bytes);
            if (dd < density) { density = dd; floor = x; }
          }
          if (density >= 1e299) continue;
          if (density < bestDensity) { bestDensity = density; best = r; bestFloor = floor; }
        }
      if (!best) return UINT32_MAX;
      unitSession = best;
      unitFloor = bestFloor;
      sacrificed = best;
      sacrificedAt = now;
      ++sacrifices;
      event("{\"ev\":\"sacrifice\",\"t\":" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count()) +
            ",\"session\":" + std::to_string(best) + ",\"floor\":" + std::to_string(bestFloor) +
            ",\"deepest\":" + std::to_string(cands[best].deepestDepth) + ",\"density\":" +
            std::to_string(bestDensity * 1e9) + "}");
      return cands[best].deepest;
    }
    // A sacrifice holds for sacrificeHoldMs, so one loss does not spread over
    // many sessions, then is chosen afresh (sessions grow). Hysteresis
    // instead (sacrificeHysteresis > 0) keeps it until another session is
    // clearly cheaper per byte.
    if (sacrificeHysteresis <= 0) {
      if (sacrificed && now - sacrificedAt > std::chrono::milliseconds(sacrificeHoldMs)) sacrificed = 0;
      if (sacrificed) {
        auto it = cands.find(sacrificed);
        if (it != cands.end()) return it->second.deepest;
        sacrificed = 0;
      }
    }
    // Session states by depth, to price a loss.
    File &sf = files[stateFile];
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> span; // root -> (deepest state, deepest remote state below loss)
    for (uint32_t i = 0; i < sf.slots.size(); ++i) {
      const SlotState &ss = sf.slots[i];
      if (ss.res == Res::Free || ss.res == Res::Lost || !ss.labeled) continue;
      auto b = blocks.find(ss.block);
      if (b == blocks.end() || !b->second.root) continue;
      auto c = cands.find(b->second.root);
      if (c == cands.end()) continue;
      auto &sp = span[b->second.root];
      sp.first = std::max(sp.first, ss.tokens);
      const bool remote = ss.res == Res::Synced || ss.res == Res::Remote || ss.res == Res::Fetching;
      // A remote state counts as a fallback only if its chain is whole: an
      // older chain of the session that lost a block restores nothing.
      if (remote && ss.tokens <= c->second.minDepth && ss.tokens > sp.second && !chainBroken(ss.block))
        sp.second = ss.tokens;
    }
    uint64_t best = 0;
    double bestDensity = 1e300;
    double heldDensity = -1;
    for (int pass = 0; pass < 2 && !best; ++pass)
      for (const auto &[r, c] : cands) {
        // First pass spares the session in use. (Not the one predicted next:
        // when the uplink is short, sparing it costs a session worth more.)
        if (pass == 0 && spareCurrent && r == currentSession) continue;
        const auto sp = span[r];
        // No state known for the session yet: price it as recomputing its
        // whole chain, as a restore of it would need.
        const double top = std::max<double>(sp.first, c.deepestDepth);
        const double cost = prefillAt(top) - prefillAt(sp.second);
        const double density = cost / static_cast<double>(std::max<uint64_t>(c.bytes, 1));
        if (r == sacrificed) heldDensity = density;
        if (density < bestDensity) { bestDensity = density; best = r; }
      }
    if (!best) return UINT32_MAX;
    if (sacrificeHysteresis > 0 && sacrificed && heldDensity >= 0 && heldDensity <= bestDensity * sacrificeHysteresis)
      return cands[sacrificed].deepest;
    sacrificed = best;
    sacrificedAt = now;
    ++sacrifices;
    event("{\"ev\":\"sacrifice\",\"t\":" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch()).count()) + ",\"session\":" + std::to_string(best) + ",\"bytes\":" +
          std::to_string(cands[best].bytes) + ",\"density\":" + std::to_string(bestDensity * 1e9) + "}");
    return cands[best].deepest;
  }

  // Keeps the volume's share within the budget. Uploaded slots go first, in
  // LRU order. When none is left, data with no remote copy has to go: first
  // states that were held back (an anchor above each is kept), then the
  // newest end of a conversation idle for idleMs (its root stays for the
  // uploader, which works root first), and only then the LRU slot.
  struct RankCand {
    uint32_t keep;
    uint64_t used;
    uint32_t file;
    uint32_t index;
    uint64_t gen;
  };

  // The session most likely to follow `root`: its latest successor (a user
  // cycling through sessions repeats the last order), or the most frequent.
  uint64_t nextOf(uint64_t root) {
    if (!root) return 0;
    if (recentSuccessor) {
      auto it = lastSuccessor.find(root);
      return it == lastSuccessor.end() || it->second == root ? 0 : it->second;
    }
    uint64_t next = 0;
    uint32_t most = 0;
    for (auto it = transitions.lower_bound({root, 0}); it != transitions.end() && it->first.first == root; ++it)
      if (it->first.second != root && it->second > most) { most = it->second; next = it->first.second; }
    return next;
  }

  // In the working set: read or written within hotMs, or fetched and not
  // yet read. Without hot protection, only the fresh landings.
  // The working set is the session in use: a session left moments ago is
  // read no more, and its recent writes are backlog like any other's.
  bool hot(const SlotState &s, Clock::time_point now) {
    if (s.landedAt != Clock::time_point{} && now - s.landedAt < std::chrono::milliseconds(freshMs)) return true;
    if (!thrashing(now) || s.usedAt == Clock::time_point{} || now - s.usedAt >= std::chrono::milliseconds(hotMs))
      return false;
    if (!s.labeled || !currentSession) return false;
    auto b = blocks.find(s.block);  // a state's block is a KV block of its chain
    return b != blocks.end() && b->second.root == currentSession;
  }

  // Sessions with a page in the working set: none of their data not yet
  // uploaded is lost while data of sessions out of use can go instead (a
  // lost block takes every block below it, working set included).
  std::unordered_set<uint64_t> hotSessions(Clock::time_point now) {
    std::unordered_set<uint64_t> out;
    for (File &f : files) {
      for (const auto *set : {&f.unsynced, &f.synced})
        for (const auto &[used, index] : *set) {
          const SlotState &s = f.slots[index];
          if (!s.labeled || !hot(s, now)) continue;
          if (const uint64_t r = sessionOf(f, s)) out.insert(r);
        }
    }
    return out;
  }

  // Uploaded, unpinned copies in the order they should leave, split into
  // those out of the working set (lowest keep first, LRU within a class) and
  // those in it (LRU, fresh landings last).
  void rankedSynced(Clock::time_point now, std::vector<RankCand> &cold, std::vector<RankCand> &hotList) {
    std::unordered_map<uint64_t, uint32_t> ahead;  // predicted visits: how many visits away
    uint64_t at = currentSession;
    for (uint32_t k = 1; k <= 8 && at; ++k) {
      at = nextOf(at);
      if (!at || at == currentSession || ahead.count(at)) break;
      ahead[at] = k;
    }
    // While a restore of the session in use reads its chain, that chain is
    // needed now, more than any other session's.
    const bool restoring = restoreTargetAt != Clock::time_point{} && now - restoreTargetAt < std::chrono::seconds(10);
    const std::unordered_set<uint64_t> queued = ccOn ? ccQueuedBlocks() : std::unordered_set<uint64_t>{};
    const std::unordered_set<uint64_t> away = ccOn ? ccWakeAway() : std::unordered_set<uint64_t>{};
    for (uint32_t fi = 0; fi < files.size(); ++fi) {
      File &f = files[fi];
      for (const auto &[used, index] : f.synced) {
        const SlotState &s = f.slots[index];
        if (s.pins) continue;
        const bool fresh = s.landedAt != Clock::time_point{} && now - s.landedAt < std::chrono::milliseconds(freshMs);
        if (hot(s, now)) {
          hotList.push_back({fresh ? 1u : 0u, used, fi, index, s.gen});
          continue;
        }
        const uint64_t root = s.labeled ? sessionOf(f, s) : 0;
        uint32_t keep = 1;  // not expected
        // (The Claude Code classes go by chain and come first: sessions that share a system prompt
        //  share a root, and with it the session in use and the predicted ones.)
        if (ccDeadSlot(s) || ccEndedSlot(s)) keep = 0;  // Claude Code: nothing reads it again / closed
        else if (restoring && root && root == currentSession) keep = 200;
        else if (s.labeled && queued.count(s.block)) keep = 99;  // a request of its chain waits now
        else if (ccBusySlot(s)) keep = 95;  // Claude Code: its thread's agent is mid-turn
        else if (s.labeled && away.count(s.block)) keep = 0;  // asleep until a stated time: back before it
        else if (root && root == currentSession) keep = 10;
        else if (auto it = ahead.find(root); root && it != ahead.end())
          keep = ccOn && ccHints ? std::min<uint32_t>(90, 100 - it->second) : 100 - it->second;
        cold.push_back({keep, used, fi, index, s.gen});
      }
    }
    const auto order = [](const RankCand &a, const RankCand &b) {
      return a.keep != b.keep ? a.keep < b.keep : a.used < b.used;
    };
    std::sort(cold.begin(), cold.end(), order);
    std::sort(hotList.begin(), hotList.end(), order);
  }

  // The next ranked copy still uploaded and unpinned, from `at` on.
  bool nextRanked(const std::vector<RankCand> &list, size_t &at, File *&victimFile, uint32_t &victim,
                  uint32_t maxKeep = UINT32_MAX) {
    while (at < list.size()) {
      if (list[at].keep > maxKeep) return false;  // (the list is in keep order)
      const RankCand &c = list[at++];
      File &f = files[c.file];
      const SlotState &s = f.slots[c.index];
      if (s.res != Res::Synced || s.gen != c.gen || s.pins) continue;
      victimFile = &f;
      victim = c.index;
      return true;
    }
    return false;
  }

  // The LRU uploaded copy (those that landed after the ranking was built,
  // or no ranking): out of the working set only, or any.
  bool lruSynced(Clock::time_point now, bool coldOnly, File *&victimFile, uint32_t &victim) {
    uint64_t oldest = UINT64_MAX;
    victimFile = nullptr;
    for (int pass = 0; pass < 2 && !victimFile; ++pass) {
      if (coldOnly && pass == 1) break;
      for (File &f : files) {
        size_t scanned = 0;
        for (const auto &[used, index] : f.synced) {
          const SlotState &s = f.slots[index];
          if (s.pins) continue;
          if (pass == 0 && hot(s, now)) {
            if (++scanned > 4096) break;
            continue;
          }
          if (pass == 0 && protectNext && !constrained && predictedNext && s.labeled &&
              sessionOf(f, s) == predictedNext) {
            ++protectedSkips;
            if (++scanned > 4096) break;
            continue;
          }
          if (used < oldest) { oldest = used; victimFile = &f; victim = index; }
          break;
        }
      }
    }
    return victimFile != nullptr;
  }

  // The next slot whose loss costs least: a held-back state, the sacrificed
  // session's deepest block, a fragment, else the newest unsynced slot. With
  // `skip`, nothing in the working set nor of a session in `skip`.
  bool pickLossy(Clock::time_point now, const std::unordered_set<uint64_t> *skip, File *&victimFile, uint32_t &victim) {
    victimFile = nullptr;
    const auto skipped = [&](File &f, const SlotState &s) {
      if (!skip) return false;
      if (hot(s, now)) return true;
      const uint64_t r = s.labeled ? sessionOf(f, s) : 0;
      return r && skip->count(r);
    };
    if (chainAware) {
      for (int pass = 0; pass < 2 && !victimFile; ++pass)
        for (File &f : files)
          for (const auto &[order, index] : f.deferred) {
            const SlotState &s = f.slots[index];
            if (s.pins) continue;
            // (A held-back state takes nothing with it: only its own heat counts.)
            if (skip && hot(s, now)) continue;
            // A session's newest state is where its return resumes: 20 MB
            // that saves up to an anchor's span of recompute, worth more per
            // byte than anything else here. Kept while its chain is whole.
            if (pass == 0 && newestOfSession(s) && (!constrained || !chainBroken(s.block))) continue;
            victimFile = &f; victim = index;
            break;
          }
      if (victimFile) { ++lossyDeferred; return true; }
      if (kvFile != UINT32_MAX && sessionLossy) {
        victim = sacrificeVictim(now, skip);
        if (victim != UINT32_MAX) { victimFile = &files[kvFile]; ++lossySacrificed; return true; }
      }
      if (kvFile != UINT32_MAX && !sessionLossy) {
        File &kf = files[kvFile];
        uint64_t newest = 0;
        for (const auto &[used, index] : kf.unsynced) {
          const SlotState &s = kf.slots[index];
          if (s.pins || stagingNow(s) || skipped(kf, s)) continue;
          if (now - s.usedAt < std::chrono::milliseconds(idleMs)) continue;
          if (s.order > newest) { newest = s.order; victimFile = &kf; victim = index; }
        }
        if (victimFile) return true;
      }
    }
    if (kvFile != UINT32_MAX) {
      // Fragments not yet connected to a root (leaves a reclaim wrote
      // before their parents): their chain's worth is unknown and they
      // restore nothing until it connects. The newest go first.
      File &kf = files[kvFile];
      uint64_t newest = 0;
      for (const auto &[used, index] : kf.unsynced) {
        const SlotState &s = kf.slots[index];
        if (s.pins || stagingNow(s)) continue;
        if (skip && hot(s, now)) continue;
        auto b = blocks.find(s.block);
        const bool unconnected = !s.labeled || b == blocks.end() || !b->second.root || !b->second.depth;
        if (unconnected && s.order > newest) { newest = s.order; victimFile = &kf; victim = index; }
      }
      if (victimFile) { ++lossyFragments; return true; }
    }
    // Last resort: the newest unsynced slot (a chain's end), never the
    // oldest (a chain's start, which every restore point above needs).
    uint64_t newest = 0;
    for (File &f : files)
      for (const auto &[used, index] : f.unsynced) {
        const SlotState &s = f.slots[index];
        if (s.pins || stagingNow(s) || skipped(f, s)) continue;
        if (s.order > newest) { newest = s.order; victimFile = &f; victim = index; }
      }
    if (victimFile) { ++lossyLast; return true; }
    return false;
  }

  // Keeps the volume's share within the budget, cheapest loss first:
  //  1. uploaded copies out of the working set, by when their session is next
  //     expected (rankEvict) or LRU;
  //  2. data not yet uploaded of sessions out of use (hotProtect): the
  //     cost-ordered loss below, restricted to them;
  //  3. uploaded copies in the working set, LRU, fresh landings last;
  //  4. the cost-ordered loss over everything.
  void evict() {
    if (localTotal() <= budget) return;
    if (ccOn) {
      // Claude Code said nothing reads these again: they go before anything else.
      std::vector<std::pair<File *, uint32_t>> dead;
      for (File &f : files) {
        for (const auto &[used, index] : f.synced)
          if (!f.slots[index].pins && ccDeadSlot(f.slots[index])) dead.push_back({&f, index});
        for (const auto &[used, index] : f.unsynced) {
          const SlotState &s = f.slots[index];
          if (s.res == Res::Local && !s.pins && ccDeadSlot(s)) dead.push_back({&f, index});
        }
      }
      for (auto &[fp, index] : dead) {
        if (localTotal() <= lowWater) break;
        SlotState &s = fp->slots[index];
        if (s.pins || (s.res != Res::Synced && s.res != Res::Local)) continue;
        const bool synced = s.res == Res::Synced;
        ccDeadDropBytes += s.bytes;
        ++ccDeadDrops;
        if (!drop(*fp, index, synced ? Res::Remote : Res::Lost)) return;
      }
      if (localTotal() <= lowWater) return;
    }
    const auto now = Clock::now();
    std::vector<RankCand> cold, hotList;
    size_t coldAt = 0, hotAt = 0;
    bool built = false;
    std::unordered_set<uint64_t> hotRoots;
    bool hotRootsBuilt = false;
    while (localTotal() > lowWater) {
      File *victimFile = nullptr;
      uint32_t victim = 0;
      if (rankEvict && chainAware) {
        if (!built) { rankedSynced(now, cold, hotList); built = true; }
        // Copies of sessions not expected next (and of the one in use) first;
        // those of the predicted sessions only after the cheap losses below.
        // Claude Code names each request's thread, and a thread goes on from its newest restore point:
        // the states held back from upload are spare, so they go before any live session's KV leaves.
        const uint32_t lowKeep = cheapDeferred && !replaySeen ? (ccStatesFirst() ? 0 : 89) : UINT32_MAX;
        if (nextRanked(cold, coldAt, victimFile, victim, lowKeep)) {
          if (!drop(*victimFile, victim, Res::Remote)) return;
          ++rankEvictions;
          continue;
        }
      }
      // (Copies synced after the ranking was built: LRU, once it is used up.)
      if ((!rankEvict || !chainAware || coldAt >= cold.size()) && lruSynced(now, true, victimFile, victim)) {
        if (!drop(*victimFile, victim, Res::Remote)) return;
        continue;
      }
      bool lossy = false;
      if (cheapDeferred && !replaySeen && chainAware && stateFile != UINT32_MAX) {
        File &sf = files[stateFile];
        for (const auto &[order, index] : sf.deferred) {
          const SlotState &ds = sf.slots[index];
          if (ds.pins || newestOfSession(ds)) continue;
          victimFile = &sf;
          victim = index;
          lossy = true;
          break;
        }
        if (lossy) { ++cheapDeferredDrops; ++lossyDeferred; }
      }
      if (!lossy && rankEvict && chainAware && nextRanked(cold, coldAt, victimFile, victim)) {
        if (!drop(*victimFile, victim, Res::Remote)) return;
        ++rankEvictions;
        continue;
      }
      if (!lossy && rankEvict && chainAware && lruSynced(now, true, victimFile, victim)) {
        if (!drop(*victimFile, victim, Res::Remote)) return;
        continue;
      }
      // Only when the uplink cannot keep up anyway (constrained): then a loss
      // changes which bytes are lost, not how many get uploaded. Otherwise the
      // backlog would have gone up, and a re-fetch of the working set costs
      // less than losing it.
      if (!lossy && thrashing(now) && constrained && chainAware) {
        if (!hotRootsBuilt) { hotRoots = hotSessions(now); hotRootsBuilt = true; }
        lossy = pickLossy(now, &hotRoots, victimFile, victim);
        if (lossy) ++coldLossy;
      }
      if (!lossy) {
        if (rankEvict && chainAware && nextRanked(hotList, hotAt, victimFile, victim)) {
          if (!drop(*victimFile, victim, Res::Remote)) return;
          if (hotProtect) ++hotEvictions;
          continue;
        }
        if (lruSynced(now, false, victimFile, victim)) {
          if (!drop(*victimFile, victim, Res::Remote)) return;
          if (hotProtect) ++hotEvictions;
          continue;
        }
        lossy = pickLossy(now, nullptr, victimFile, victim);
      }
      if (!victimFile) return;
      File &f = *victimFile;
      SlotState &s = f.slots[victim];
      lossyBytes += s.bytes;
      const uint64_t block = s.labeled && !f.isState ? s.block : 0;
      if (!drop(f, victim, Res::Lost)) return;
      if (block) cascade(block);
    }
  }

  // --- fetch ---

  // Mutex held: asks for segment seq unless it is already on its way.
  void requestFetch(uint64_t seq, bool demand) {
    auto it = segments.find(seq);
    if (it == segments.end()) return;
    Segment &sg = it->second;
    if (demand) {
      const auto now = Clock::now();
      lastDemandAt = now;
      if (auto f = demandFetchedAt.find(seq); f != demandFetchedAt.end() && sg.state == SegState::Remote &&
          now - f->second < std::chrono::milliseconds(refetchMs)) {
        if (!thrashing(now))
          event("{\"ev\":\"refetch\",\"seq\":" + std::to_string(seq) + "}");
        thrashUntil = now + std::chrono::milliseconds(hotHoldMs);
        ++refetchEvents;
      }
    }
    if (sg.state == SegState::Fetching) {
      if (demand && !sg.demand) { sg.demand = true; send("GET " + std::to_string(seq) + " demand"); }
      return;
    }
    if (sg.state != SegState::Remote) return;
    File &f = files[sg.file];
    bool any = false;
    for (const Member &m : sg.members) {
      SlotState &s = f.slots[m.index];
      if (s.gen == m.gen && s.seg == seq && s.res == Res::Remote) {
        move(f, m.index, Res::Fetching);
        any = true;
      }
    }
    if (!any) return;
    sg.state = SegState::Fetching;
    sg.demand = demand;
    sg.fetchStart = Clock::now();
    for (const Member &m : sg.members) downStaging += m.bytes;
    demand ? ++demandFetches : ++prefetches;
    send("GET " + std::to_string(seq) + (demand ? " demand" : " pre"));
  }

  double prefillAt(double tokens) const {
    if (tokens <= 0) return 0;
    for (size_t i = 1; i < curve.size(); ++i)
      if (tokens <= curve[i].first) {
        const auto [t0, s0] = curve[i - 1];
        const auto [t1, s1] = curve[i];
        return s0 + (s1 - s0) * (tokens - t0) / (t1 - t0);
      }
    const auto [t0, s0] = curve[curve.size() - 2];
    const auto [t1, s1] = curve.back();
    return s1 + (s1 - s0) * (tokens - t1) / (t1 - t0);
  }

  // Before fetching the state at `block` (boundary `tokens`) and its chain:
  // is a shallower state on the chain, fetched or local, plus recomputing
  // the rest, faster? Each candidate costs its chain's remote bytes at the
  // measured link plus prefill from its boundary to `tokens`; no state at
  // all is prefill from zero. True to fetch this one.
  bool worthFetching(uint64_t block, uint32_t tokens, uint64_t stateBytes) {
    if (!decide || kvFile == UINT32_MAX || stateFile == UINT32_MAX) return true;
    File &kf = files[kvFile];
    File &sf = files[stateFile];
    // Walk to the root: remote KV bytes per block and the states on the way.
    struct Step { uint64_t remote; int64_t state; };
    std::vector<Step> path;
    uint32_t lostDepth = 0;  // the deepest lost block (path is leaf first)
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      Step st{0, -1};
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && (ks.res == Res::Remote || ks.res == Res::Fetching)) st.remote = ks.bytes;
        // Lost but captured: its upload is in flight, and a read copies it
        // back from the staging file (or it is remote by then). Priced as a
        // remote page, not as a broken chain.
        if (ks.gen == b->second.gen && ks.res == Res::Lost) {
          st.remote = ks.captured ? ks.bytes : UINT64_MAX / 4;  // else unusable
          if (!ks.captured && !lostDepth) lostDepth = b->second.depth;
        }
      }
      if (b->second.stateIndex != UINT32_MAX && b->second.stateIndex < sf.slots.size() &&
          sf.slots[b->second.stateIndex].gen == b->second.stateGen)
        st.state = b->second.stateIndex;
      path.push_back(st);
      at = b->second.parent;
    }
    // Remote bytes from the root down to each step (path is leaf first).
    std::vector<uint64_t> above(path.size() + 1, 0);
    for (size_t i = path.size(); i-- > 0;)
      above[i] = std::min<uint64_t>(UINT64_MAX / 4, above[i + 1] + path[i].remote);
    const double bw = std::max(0.5, downMBs) * 1e6;
    double best = prefillAt(tokens);  // no state: recompute everything
    double mine = -1;
    for (size_t i = 0; i < path.size(); ++i) {
      if (path[i].state < 0) continue;
      const SlotState &ss = sf.slots[static_cast<size_t>(path[i].state)];
      if (ss.res == Res::Lost) continue;
      if (above[i] >= UINT64_MAX / 8) continue;
      const bool stateRemote = ss.res == Res::Remote || ss.res == Res::Fetching;
      const uint64_t bytes = above[i] + (stateRemote ? ss.bytes : 0);
      const double cost = (bytes ? latencyS + static_cast<double>(bytes) / bw : 0.0) +
                          (prefillAt(tokens) - prefillAt(ss.tokens));
      if (i == 0) mine = cost;
      best = std::min(best, cost);
    }
    if (mine < 0) {  // the state itself was not on the walked chain
      const double cost = latencyS + static_cast<double>(above[0] + stateBytes) / bw;
      mine = cost;
      best = std::min(best, cost);
    }
    bool go = mine <= best * 1.05;
    // A fetch must fit: what the budget can give without loss (the upload
    // backlog stays). Fetching more than that evicts its own landings before
    // the restore reads them, and fetches them again.
    {
      uint64_t unsynced = 0;
      for (File &uf : files)
        for (const auto &[used, idx] : uf.unsynced) unsynced += uf.slots[idx].bytes;
      static_cast<void>(unsynced);
      const uint64_t room = fetchRoom();
      const uint64_t need = (above.empty() ? 0 : above[0]) + stateBytes;
      if (go && need > room) {
        go = false;
        ++declinedRoom;
      }
    }
    event("{\"ev\":\"decide\",\"tokens\":" + std::to_string(tokens) + ",\"remote_bytes\":" +
          std::to_string(above.empty() ? 0 : above[0]) + ",\"fetch_s\":" + std::to_string(mine) +
          ",\"best_s\":" + std::to_string(best) + ",\"down_mbs\":" + std::to_string(downMBs) +
          ",\"lost_depth\":" + std::to_string(lostDepth) + ",\"fetch\":" + (go ? "true" : "false") + "}");
    go ? ++accepted : ++declined;
    return go;
  }

  // Mutex held: asks for every remote KV segment on the chain from `block`
  // up to its root, at demand priority: a restore reads that whole chain
  // (those of its pages no longer in RAM) beside its state.
  uint64_t fetchChain(uint64_t block) {
    if (kvFile == UINT32_MAX) return 0;
    File &kf = files[kvFile];
    std::vector<uint64_t> segs;
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &s = kf.slots[b->second.index];
        if (s.gen == b->second.gen && s.res == Res::Remote &&
            (segs.empty() || segs.back() != s.seg))
          segs.push_back(s.seg);
      }
      at = b->second.parent;
    }
    // Root first: the restore reads in block order.
    std::sort(segs.begin(), segs.end());
    segs.erase(std::unique(segs.begin(), segs.end()), segs.end());
    uint64_t bytes = 0;
    for (uint64_t seq : segs) {
      auto it = segments.find(seq);
      if (it != segments.end() && it->second.state == SegState::Remote && !burstSegs.count(seq)) {
        for (const Member &m : it->second.members) bytes += m.bytes;
        burstSegs.insert(seq);
        ++burst.outstanding;
      }
      requestFetch(seq, true);
    }
    if (bytes) {
      if (burst.bytes == 0) burst.start = Clock::now();
      burst.bytes += bytes;
    }
    chainFetches += segs.size();
    return segs.size();
  }

  // Mutex held: prefetches the remote KV segments and states on the chain
  // below `block`, in write order (a conversation's continuation was written
  // after its prefix), within the read-ahead budget.
  void readahead(uint64_t block) {
    if (!readaheadBytes || kvFile == UINT32_MAX || stateFile == UINT32_MAX) return;
    File &kf = files[kvFile];
    File &sf = files[stateFile];
    const uint64_t cap = std::min<uint64_t>(readaheadBytes, budget / 4);
    uint64_t taken = 0;
    std::vector<uint64_t> segs;
    // Depth first along the earliest-written child: the path the
    // conversation took next.
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 8192 && taken < cap; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end() || b->second.children.empty()) break;
      uint64_t next = 0, nextOrder = UINT64_MAX;
      for (uint64_t c : b->second.children) {
        auto cb = blocks.find(c);
        if (cb == blocks.end() || cb->second.index == UINT32_MAX || cb->second.index >= kf.slots.size()) continue;
        const SlotState &cs = kf.slots[cb->second.index];
        if (cs.gen != cb->second.gen) continue;
        if (cs.order < nextOrder) { nextOrder = cs.order; next = c; }
      }
      if (!next) break;
      const Block &nb = blocks[next];
      const SlotState &ks = kf.slots[nb.index];
      if (ks.res == Res::Lost) break;
      if (ks.res == Res::Remote && (segs.empty() || segs.back() != ks.seg) &&
          std::find(segs.begin(), segs.end(), ks.seg) == segs.end()) {
        segs.push_back(ks.seg);
        taken += 22ull << 20;
      }
      if (nb.stateIndex != UINT32_MAX && nb.stateIndex < sf.slots.size()) {
        const SlotState &ss = sf.slots[nb.stateIndex];
        if (ss.gen == nb.stateGen && ss.res == Res::Remote) {
          requestFetch(ss.seg, false);
          taken += ss.bytes;
        }
      }
      at = next;
    }
    for (uint64_t seq : segs) requestFetch(seq, false);
    if (!segs.empty()) { ++readaheadRequests; readaheadSegs += segs.size(); }
  }

  // Mutex held: copies a lost slot's bytes back from the staging file of the
  // upload that captured them; true when the slot is local again.
  bool restoreFromStaging(File &f, uint32_t index, uint64_t seq) {
    auto it = segments.find(seq);
    if (it == segments.end()) return false;
    const Segment &sg = it->second;
    SlotState &s = f.slots[index];
    off_t at = static_cast<off_t>(sizeof(ObjectHeader) + sg.members.size() * sizeof(ObjectEntry));
    const Member *found = nullptr;
    for (const Member &m : sg.members) {
      if (m.index == index && m.gen == s.gen) { found = &m; break; }
      at += static_cast<off_t>(m.bytes);
    }
    if (!found) return false;
    const std::string path = staging + "/up-" + std::to_string(seq) + ".seg";
    const int in = ::open(path.c_str(), O_RDONLY);
    if (in < 0) return false;
    void *buf = alignedAlloc(f.slotBytes);
    bool ok = buf && preadAll(in, buf, found->bytes, at) &&
              pwriteAll(f.fd, buf, found->bytes, static_cast<off_t>(uint64_t{index} * f.slotBytes));
    std::free(buf);
    ::close(in);
    if (!ok) return false;
    // Local again, its upload still on the way.
    s.used = ++tick;
    move(f, index, Res::Uploading);
    return true;
  }

  // Mutex held: a block on the chain from `block` to its root is lost, so a
  // restore through it fails anyway: better to fail before any fetch.
  bool chainBroken(uint64_t block) {
    if (kvFile == UINT32_MAX) return false;
    File &kf = files[kvFile];
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) return false;  // not on disk as far as we know
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Lost && !ks.captured) return true;
      }
      at = b->second.parent;
    }
    return false;
  }

  // A lost block between `block` and the restore's target (if known).
  bool pathBroken(uint64_t block) {
    const uint64_t target = targetBelow(block);
    if (!target || kvFile == UINT32_MAX) return false;
    File &kf = files[kvFile];
    uint64_t at = target;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) return false;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Lost && !ks.captured) return true;
      }
      if (at == block) return false;
      at = b->second.parent;
    }
    return false;
  }

  bool newestOfSession(const SlotState &st) {
    if (!st.labeled) return false;
    auto b = blocks.find(st.block);
    uint64_t root = b != blocks.end() && b->second.root ? b->second.root : rootOf(st.block);
    auto it = sessions.find(root);
    return it != sessions.end() && it->second.newestBlock == st.block;
  }

  // A session's newest state is where a return resumes: once the session
  // has gone idle, a deferred one is uploaded ahead of the queue.
  // Every KV block from the root to `block` has a remote copy or one on its way.
  bool chainUploaded(uint64_t block) {
    if (kvFile == UINT32_MAX) return false;
    const File &kf = files[kvFile];
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) return false;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen &&
            !(ks.res == Res::Uploading || ks.res == Res::Synced || ks.res == Res::Remote || ks.res == Res::Fetching))
          return false;
      }
      at = b->second.parent;
    }
    return true;
  }

  // While constrained, a resume point goes up only once its chain has: a
  // state without its chain restores nothing.
  void promoteResumePoints() {
    if (!promote || stateFile == UINT32_MAX) return;
    File &sf = files[stateFile];
    const auto now = Clock::now();
    std::vector<uint32_t> promote;
    for (const auto &[order, index] : sf.deferred) {
      const SlotState &st = sf.slots[index];
      if (!newestOfSession(st)) continue;
      auto b = blocks.find(st.block);
      const uint64_t root = b != blocks.end() && b->second.root ? b->second.root : rootOf(st.block);
      auto ses = sessions.find(root);
      if (ses == sessions.end() || now - ses->second.last < std::chrono::milliseconds(idleMs)) continue;
      if (constrained && !chainUploaded(st.block)) continue;
      promote.push_back(index);
    }
    for (uint32_t index : promote) {
      leave(sf, index);
      sf.slots[index].deferred = false;
      enter(sf, index, Res::Local);
      ++promotedStates;
    }
  }

  uint64_t sessionOf(const File &f, const SlotState &s) {
    auto b = blocks.find(s.block);
    if (b == blocks.end()) return 0;
    if (f.isState) {
      // A state's block is a KV block of its chain.
      return b->second.root ? b->second.root : 0;
    }
    return b->second.root;
  }

  // The session (root key) holding `block`: its own once its chain is
  // connected, else its topmost known ancestor's, else that ancestor's id.
  uint64_t rootOf(uint64_t block) {
    if (auto b = blocks.find(block); b != blocks.end() && b->second.root) return b->second.root;
    uint64_t at = block, last = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      last = at;
      at = b->second.parent;
    }
    auto top = blocks.find(last);
    // Not connected to its root yet: no session, rather than a stand-in id
    // that would never match the session's key later.
    return top != blocks.end() && top->second.root ? top->second.root : 0;
  }

  // Mutex held: the session holding `block` is active now.
  void active(uint64_t block, bool newState, uint64_t order, uint32_t tokens) {
    // Tracking itself holds nothing, so it runs in every mode: the eviction
    // order and the visit prefetch (which uses only room the backlog leaves)
    // rest on it. What holds bytes for a guess stays off while constrained.
    if (!predict || !block) return;
    {
      const auto now = Clock::now();
      if (globalLast != Clock::time_point{} && now - globalLast >= std::chrono::milliseconds(quietMs))
        visitPending = true;
      globalLast = now;
    }
    if (tokens < minSessionTokens) return;
    const uint64_t root = rootOf(block);
    if (!root) {
      // A state labelled before its chain: settle it once the chain is
      // connected (the manager retries), so its visit still counts.
      if (pendingActive.size() < 256) pendingActive.push_back({block, newState, order, tokens, Clock::now()});
      return;
    }
    activeRoot(root, block, newState, order);
  }

  struct PendingActive {
    uint64_t block;
    bool newState;
    uint64_t order;
    uint32_t tokens;
    Clock::time_point at;
  };
  std::vector<PendingActive> pendingActive;
  // Idle prefetch: once the engine has been quiet for idleTriggerMs (longer
  // than a user's think time inside a visit), the predicted next session's
  // newest restore point comes down, into what the budget can free without
  // losing data. Prefetching at the start of a visit instead loses the copy
  // to the visit's own writes before the user switches.
  Clock::time_point lastIo{};
  uint64_t idleTriggerMs = 8000;
  bool idlePrefetched = false;
  // Prediction acts (prefetch, eviction protection) only when the budget can
  // hold most of the predicted restore point without losing data: on a slow
  // uplink the budget is all upload backlog, and holding a guess there costs
  // sessions that are worth more.
  bool protectNext = false;
  // Sparing the session in use from a sacrifice: off by default. A session
  // spans all of a workload's chains, and on a short uplink the one in use
  // makes most of the backlog: sparing it gives up sessions worth more,
  // while its working set sits in RAM for the visit anyway.
  bool spareCurrent = false;
  bool promote = true;
  uint64_t freshMs = 30000;  // protection of a fetched copy until it is read
  double fetchFraction = 0.75;
  bool constrained = false;
  Clock::time_point lowSince{};
  uint64_t modeSwitches = 0;
  uint64_t declinedRoom = 0, declinedSlow = 0;
  double sacrificeHysteresis = 0;  // 0: hold for sacrificeHoldMs instead
  uint64_t sacrificeHoldMs = 120000;
  uint64_t unaffordable = 0;
  bool prefetchAtVisit = false;
  uint64_t idlePrefetches = 0;

  // Manager: activity whose chain has connected since it was seen.
  void idlePrefetch() {
    if (!predict || constrained || idlePrefetched || !predictedNext || lastIo == Clock::time_point{}) return;
    if (Clock::now() - lastIo < std::chrono::milliseconds(idleTriggerMs)) return;
    if (ccOn && ccQueueTarget()) return;  // Claude Code named the next session: its data, not a guess's
    idlePrefetched = true;
    const uint64_t target = newestStateOf(predictedNext);
    if (!target) return;
    // Room the budget can give without loss: what is not waiting to upload.
    uint64_t unsynced = 0;
    for (File &f : files)
      for (const auto &[used, index] : f.unsynced)
        if (!ccDeadSlot(f.slots[index])) unsynced += f.slots[index].bytes;  // dead: dropped without loss
    const uint64_t room = budget > unsynced + (128ull << 20) ? budget - unsynced - (128ull << 20) : 0;
    const uint64_t need = remotePointBytes(target);
    if (need && room < need / 2) {
      protectNext = false;
      ++unaffordable;
      event("{\"ev\":\"idle_prefetch_skipped\",\"need\":" + std::to_string(need) + ",\"room\":" + std::to_string(room) + "}");
      return;
    }
    protectNext = true;
    const double saved = predictFraction;
    predictFraction = static_cast<double>(room) / static_cast<double>(budget);
    prefetchPoint(target);
    predictFraction = saved;
    ++idlePrefetches;
    event("{\"ev\":\"idle_prefetch\",\"target\":" + std::to_string(target) + ",\"room\":" + std::to_string(room) + "}");
  }

  Clock::time_point visitPrefetchLast{};

  // Manager: the predicted next session's newest restore point, root first,
  // into the room the budget has without loss, while no restore waits.
  // A waiting request's restore point (Claude Code's CCQ): the first in
  // arrival order that still has something remote, entries over 5 min dropped.
  uint64_t ccQueueTarget() {
    const auto now = Clock::now();
    while (!ccQueue.empty() && now - ccQueue.front().at > std::chrono::minutes(5)) ccQueue.pop_front();
    for (size_t i = 0; i < ccQueue.size();) {
      const uint64_t id = blockAt(ccQueue[i].name);
      if (!id) { ++i; continue; }
      const uint64_t target = stateAbove(id);
      if (target && remotePointBytes(target)) return target;
      // Whole on the SSD: the request it stood for can run. The entry is used up, so that data
      // pushed out again later is not pulled back on its account.
      if (target && ccQueueConsume) ccQueue.erase(ccQueue.begin() + static_cast<long>(i));
      else ++i;
    }
    return 0;
  }

  // The thread of these blocks ended its turn, or its session was closed: no request of it waits any
  // more. An entry goes when its page lies at or above one of the blocks (the thread's own earlier
  // restore points) or in a closed branch.
  void ccQueueDrop(const std::vector<uint64_t> &ids) {
    if (!ccQueueConsume || ccQueue.empty()) return;
    std::unordered_set<uint64_t> path;
    for (uint64_t id : ids) {
      uint64_t at = id;
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        if (!path.insert(at).second) break;
        auto b = blocks.find(at);
        if (b == blocks.end()) break;
        at = b->second.parent;
      }
    }
    for (size_t i = 0; i < ccQueue.size();) {
      const uint64_t id = blockAt(ccQueue[i].name);
      auto b = id ? blocks.find(id) : blocks.end();
      if (b != blocks.end() && (path.count(id) || b->second.ccEnded)) ccQueue.erase(ccQueue.begin() + static_cast<long>(i));
      else ++i;
    }
  }

  // The mid-turn session with the least still remote on its newest restore point, 0 for none.
  uint64_t ccBusyTarget() {
    const auto now = Clock::now();
    uint64_t best = 0, bestBytes = UINT64_MAX;
    ccBusyBuild(now);
    for (const auto &[tip, at] : ccTips) {
      const uint64_t target = stateAbove(tip);
      if (!target) continue;
      const uint64_t bytes = remotePointBytes(target);
      if (bytes && bytes < bestBytes) { bestBytes = bytes; best = target; }
    }
    return best;
  }

  void visitPrefetch() {
    if (!visitPrefetchOn || !chainAware || kvFile == UINT32_MAX || stateFile == UINT32_MAX) return;
    const uint64_t ccTarget = ccOn ? ccQueueTarget() : 0;
    // No request waits: then a session whose agent is mid-turn and whose restore point is partly
    // remote (it was pushed out while another session's new data could not leave yet).
    const uint64_t ccBack = (!ccTarget && ccOn && ccTurnRank && ccBringBack) ? ccBusyTarget() : 0;
    const uint64_t want = ccTarget ? ccTarget : ccBack;
    if (!want && !predict) return;
    const uint64_t next = want ? rootOf(want) : predictedNext;
    if (!next || (!want && next == currentSession)) return;
    const auto now = Clock::now();
    if (now - visitPrefetchLast < std::chrono::milliseconds(250)) return;
    visitPrefetchLast = now;
    // A guess waits for demand reads to finish; a waiting request's own point does not.
    if (!ccTarget && lastDemandAt != Clock::time_point{} && now - lastDemandAt < std::chrono::seconds(3)) return;
    if (!ccTarget && restoreTargetAt != Clock::time_point{} && now - restoreTargetAt < std::chrono::seconds(3)) return;
    uint32_t pre = 0;
    for (const auto &[seq, sg] : segments) {
      if (sg.state != SegState::Fetching) continue;
      if (sg.demand) return;
      ++pre;
    }
    if (pre >= visitPrefetchStreams) return;
    if (want) {
      visitPrefetchFor = next;
      visitPrefetchTarget = want;
      visitPrefetchTargetAt = now;
    } else if (visitPrefetchFor != next || now - visitPrefetchTargetAt > std::chrono::seconds(10)) {
      visitPrefetchFor = next;
      visitPrefetchTarget = newestStateOf(next);
      visitPrefetchTargetAt = now;
    }
    const uint64_t target = visitPrefetchTarget;
    if (!target) return;
    // What eviction must not touch: the backlog, the next session's own
    // copies, the working set, staging, and a margin for the visit's writes.
    // (The margin is for a guess. A request that waits, or a resume Claude Code announced, is certain.)
    uint64_t keep = stagingBytes + std::min(downStaging, downReserveCap) + (want ? 0 : visitPrefetchMargin);
    // The target's own copies. For a Claude Code target that is its chain, not its root: sessions that
    // share a system prompt share a root, and by root every session would count as the one coming back.
    std::unordered_set<uint64_t> wantPath;
    if (want) {
      uint64_t at = target;
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        wantPath.insert(at);
        auto b = blocks.find(at);
        if (b == blocks.end()) break;
        at = b->second.parent;
      }
    }
    for (File &f : files) {
      for (const auto &[used, index] : f.unsynced) {
        const SlotState &us = f.slots[index];
        if (want && f.isState && us.deferred && !us.pins && ccStatesFirst() && cheapDeferred && !replaySeen &&
            !newestOfSession(us))
          continue;  // a spare state: dropped without loss when the room is needed
        keep += us.bytes;
      }
      for (const auto &[used, index] : f.synced) {
        const SlotState &s = f.slots[index];
        // (Claude Code: nor the copies of a session whose agent is mid-turn; it is back within seconds.)
        const bool own = want ? (s.labeled && wantPath.count(s.block) != 0) : (s.labeled && sessionOf(f, s) == next);
        if (hot(s, now) || s.pins || own || ccBusySlot(s)) keep += s.bytes;
      }
    }
    if (keep >= budget) return;
    uint64_t room = budget - keep;
    File &kf = files[kvFile];
    File &sf = files[stateFile];
    std::vector<uint64_t> segs;
    if (auto b = blocks.find(target); b != blocks.end() && b->second.stateIndex != UINT32_MAX &&
        b->second.stateIndex < sf.slots.size()) {
      const SlotState &ss = sf.slots[b->second.stateIndex];
      if (ss.gen == b->second.stateGen && ss.res == Res::Lost) return;
      if (ss.gen == b->second.stateGen && ss.res == Res::Remote) segs.push_back(ss.seg);
    }
    uint64_t at = target;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Lost) return;  // the point is gone
        if (ks.gen == b->second.gen && ks.res == Res::Remote) segs.push_back(ks.seg);
      }
      at = b->second.parent;
    }
    // Root first (uploads went root first): a restore reads its chain from
    // the root, so a prefix that came down is read without waiting.
    std::sort(segs.begin(), segs.end());
    segs.erase(std::unique(segs.begin(), segs.end()), segs.end());
    for (uint64_t seq : segs) {
      if (pre >= visitPrefetchStreams) break;
      if (visitPrefetched.count(seq)) continue;
      auto it = segments.find(seq);
      if (it == segments.end() || it->second.state != SegState::Remote) continue;
      uint64_t bytes = 0;
      for (const Member &m : it->second.members) bytes += m.bytes;
      if (bytes > room) break;
      requestFetch(seq, false);
      visitPrefetched.insert(seq);
      room -= bytes;
      ++pre;
      ++visitPrefetchSegs;
      visitPrefetchBytes += bytes;
      if (ccTarget) { ++ccQueueSegs; ccQueueBytes += bytes; }
      else if (ccBack) { ++ccBackSegs; ccBackBytes += bytes; }
    }
  }

  // Bytes still remote on the restore point at `block`: its state and chain.
  uint64_t remotePointBytes(uint64_t block) {
    if (kvFile == UINT32_MAX || stateFile == UINT32_MAX) return 0;
    File &kf = files[kvFile];
    File &sf = files[stateFile];
    uint64_t bytes = 0;
    if (auto b = blocks.find(block); b != blocks.end() && b->second.stateIndex != UINT32_MAX &&
        b->second.stateIndex < sf.slots.size()) {
      const SlotState &ss = sf.slots[b->second.stateIndex];
      if (ss.gen == b->second.stateGen && ss.res == Res::Remote) bytes += ss.bytes;
    }
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Remote) bytes += ks.bytes;
      }
      at = b->second.parent;
    }
    return bytes;
  }

  // Constrained when the uplink cannot keep up: the upload backlog holds most
  // of the budget. Session tracking (prediction, resume-point promotion and
  // the protections that rest on them) then costs more than it saves: every
  // byte it keeps for a guess is one the backlog needs. It comes back once
  // the backlog has stayed low for a minute.
  void updateMode() {
    uint64_t unsynced = 0;
    for (File &f : files)
      for (const auto &[used, index] : f.unsynced)
        if (!ccDeadSlot(f.slots[index])) unsynced += f.slots[index].bytes;  // dead: dropped without loss
    const auto now = Clock::now();
    if (!constrained && unsynced > static_cast<uint64_t>(0.6 * static_cast<double>(budget))) {
      constrained = true;
      protectNext = false;
      ++modeSwitches;
      event("{\"ev\":\"mode\",\"constrained\":true,\"backlog\":" + std::to_string(unsynced) + "}");
    } else if (constrained) {
      if (unsynced < static_cast<uint64_t>(0.3 * static_cast<double>(budget))) {
        if (lowSince == Clock::time_point{}) lowSince = now;
        if (now - lowSince > std::chrono::seconds(60)) {
          constrained = false;
          lowSince = {};
          ++modeSwitches;
          event("{\"ev\":\"mode\",\"constrained\":false,\"backlog\":" + std::to_string(unsynced) + "}");
        }
      } else {
        lowSince = {};
      }
    }
  }

  void settlePending() {
    if (pendingActive.empty()) return;
    const auto now = Clock::now();
    std::vector<PendingActive> keep;
    for (const PendingActive &p : pendingActive) {
      if (now - p.at > std::chrono::seconds(120)) continue;
      const uint64_t root = rootOf(p.block);
      if (!root) { keep.push_back(p); continue; }
      activeRoot(root, p.block, p.newState, p.order);
    }
    pendingActive.swap(keep);
  }

  void activeRoot(uint64_t root, uint64_t block, bool newState, uint64_t order) {
    Session &ses = sessions[root];
    const auto now = Clock::now();
    const bool firstSeen = ses.last == Clock::time_point{};
    const bool idle = firstSeen || now - ses.last >= std::chrono::milliseconds(visitGapMs);
    ses.last = now;
    if (ccOn && firstSeen && block) { ccTips[ccTipDown(block)] = now; ccBusyDirty = true; }
    currentSession = root;
    if (newState && order >= ses.newestOrder) { ses.newestOrder = order; ses.newestBlock = block; }
    // A visit starts with the first session active after a quiet period,
    // with a restore of a session that sat idle, or with a session never seen
    // before (a new workload: a user who finishes one and opens the next
    // leaves no quiet period, and that order is what a second pass repeats).
    const bool starts = visitPending || (!newState && idle) || (newState && firstSeen && newSessionVisits);
    if (!starts) return;
    visitPending = false;
    if (root == lastVisit) return;
    if (lastVisit) {
      ++transitions[{lastVisit, root}];
      lastSuccessor[lastVisit] = root;
    }
    lastVisit = root;
    const uint64_t next = nextOf(root);
    predictedNext = next;
    visitPrefetched.clear();
    visitPrefetchFor = 0;
    visitPrefetchTarget = 0;
    ++visitPrefetchRuns;
    if (!next) return;
    // The predicted session's newest state, found now that its chain is
    // connected (labels may have come before their parents' blocks).
    const uint64_t target = newestStateOf(next);
    event("{\"ev\":\"visit\",\"root\":" + std::to_string(root) + ",\"next\":" + std::to_string(next) +
          ",\"target\":" + std::to_string(target) + "}");
    if (target && prefetchAtVisit) prefetchPoint(target);
    idlePrefetched = false;
    protectNext = false;
  }

  uint64_t newestStateOf(uint64_t root) {
    if (stateFile == UINT32_MAX) return 0;
    File &sf = files[stateFile];
    uint64_t best = 0, bestOrder = 0;
    for (const SlotState &st : sf.slots) {
      if (st.res == Res::Free || st.res == Res::Lost || !st.labeled) continue;
      if (st.order <= bestOrder) continue;
      if (rootOf(st.block) != root) continue;
      best = st.block;
      bestOrder = st.order;
    }
    return best;
  }

  // Mutex held: prefetches the restore point at `block` (its state and its
  // chain), root first, up to predictFraction of the budget.
  void prefetchPoint(uint64_t block) {
    if (kvFile == UINT32_MAX || stateFile == UINT32_MAX) return;
    File &kf = files[kvFile];
    File &sf = files[stateFile];
    std::vector<uint64_t> segs;
    uint64_t at = block;
    if (auto b = blocks.find(block); b != blocks.end() && b->second.stateIndex != UINT32_MAX &&
        b->second.stateIndex < sf.slots.size()) {
      const SlotState &ss = sf.slots[b->second.stateIndex];
      if (ss.gen == b->second.stateGen && ss.res == Res::Remote) segs.push_back(ss.seg);
    }
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Lost) return;  // the point is gone
        if (ks.gen == b->second.gen && ks.res == Res::Remote) segs.push_back(ks.seg);
      }
      at = b->second.parent;
    }
    std::sort(segs.begin(), segs.end());
    segs.erase(std::unique(segs.begin(), segs.end()), segs.end());
    const uint64_t cap = static_cast<uint64_t>(predictFraction * static_cast<double>(budget));
    uint64_t taken = 0;
    uint64_t asked = 0;
    for (uint64_t seq : segs) {
      auto it = segments.find(seq);
      if (it == segments.end()) continue;
      uint64_t bytes = 0;
      for (const Member &m : it->second.members) bytes += m.bytes;
      if (taken + bytes > cap) break;
      taken += bytes;
      requestFetch(seq, false);
      ++asked;
    }
    if (asked) { ++predictions; predictedSegs += asked; }
    event("{\"ev\":\"predict\",\"block\":" + std::to_string(block) + ",\"segs\":" + std::to_string(asked) +
          ",\"of\":" + std::to_string(segs.size()) + ",\"bytes\":" + std::to_string(taken) + "}");
  }

  // Mutex held: a restore reads its chain root first, so the first remote
  // page it meets has the rest of the chain below it: asks, at demand
  // priority and all at once, for every remote KV segment and state down the
  // path the conversation took (earliest-written child), up to downCap bytes.
  // The restore's target block, if a state read named one moments ago and it
  // lies below `block` (its ancestors include `block`).
  uint64_t targetBelow(uint64_t block) {
    if (!restoreTarget || Clock::now() - restoreTargetAt > std::chrono::seconds(5)) return 0;
    uint64_t at = restoreTarget;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      if (at == block) return restoreTarget;
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      at = b->second.parent;
    }
    return 0;
  }

  void fetchChainDown(uint64_t block) {
    if (kvFile == UINT32_MAX) return;
    File &kf = files[kvFile];
    const uint64_t cap = std::min<uint64_t>(downCap, budget / 2);
    const uint64_t stop = targetBelow(block);
    if (stop) ++boundedWalks;
    std::vector<uint64_t> segs, ahead;
    uint64_t taken = 0;
    uint64_t at = block;
    bool past = false;  // beyond the restore's target: read-ahead for the next requests
    for (size_t steps = 0; at && steps < 8192 && taken < cap; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Lost) break;
        auto &list = past ? ahead : segs;
        if (ks.gen == b->second.gen && ks.res == Res::Remote &&
            std::find(segs.begin(), segs.end(), ks.seg) == segs.end() &&
            std::find(ahead.begin(), ahead.end(), ks.seg) == ahead.end()) {
          list.push_back(ks.seg);
          taken += ks.bytes * f_kvSegmentSlots();
        }
      }
      if (stop && at == stop) past = true;
      // Toward the target when there is one (its path), else the earliest
      // written child (the path the conversation took next).
      uint64_t next = 0, nextOrder = UINT64_MAX;
      for (uint64_t c : b->second.children) {
        auto cb = blocks.find(c);
        if (cb == blocks.end() || cb->second.index == UINT32_MAX || cb->second.index >= kf.slots.size()) continue;
        const SlotState &cs = kf.slots[cb->second.index];
        if (cs.gen != cb->second.gen) continue;
        if (stop && onPath(c, stop)) { next = c; break; }
        if (cs.order < nextOrder) { nextOrder = cs.order; next = c; }
      }
      at = next;
    }
    // In read order (root first), through the window.
    for (uint64_t q : chainQueue) chainQueued.erase(q);
    chainQueue.clear();
    for (uint64_t seq : segs) {
      if (chainInflight.count(seq)) continue;
      chainQueue.push_back(seq);
      chainQueued.insert(seq);
    }
    topUpChain();
    // Read-ahead past the target only on a fast link: on a slow one it takes
    // bandwidth and room from what the return itself waits for.
    if (downMBs >= readaheadMinMBs)
      for (uint64_t seq : ahead) requestFetch(seq, false);
    downFetches += segs.size();
  }
  uint64_t f_kvSegmentSlots() const { return kvSegmentSlots; }

  // `block` is an ancestor of (or is) `target`.
  bool onPath(uint64_t block, uint64_t target) {
    uint64_t at = target;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      if (at == block) return true;
      auto b = blocks.find(at);
      if (b == blocks.end()) return false;
      at = b->second.parent;
    }
    return false;
  }

  // What a fetch may take of the budget: what eviction can make room for
  // (other sessions' copies, uploaded or not, which the sacrifice prices),
  // short of the whole budget. Fresh landings are kept until read, so a
  // chain within it lands and is read without being fetched twice.
  uint64_t fetchRoom() {
    return static_cast<uint64_t>(fetchFraction * static_cast<double>(budget));
  }

  // Remote KV bytes down the path a restore from `block` reads (as
  // fetchChainDown walks it).
  uint64_t remoteDown(uint64_t block, uint32_t *endDepth = nullptr) {
    if (kvFile == UINT32_MAX) return 0;
    File &kf = files[kvFile];
    const uint64_t stop = targetBelow(block);
    uint64_t bytes = 0;
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 8192; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      if (endDepth && b->second.depth) *endDepth = b->second.depth;
      if (b->second.index != UINT32_MAX && b->second.index < kf.slots.size()) {
        const SlotState &ks = kf.slots[b->second.index];
        if (ks.gen == b->second.gen && ks.res == Res::Remote) bytes += ks.bytes;
      }
      if (stop && at == stop) break;
      uint64_t next = 0, nextOrder = UINT64_MAX;
      for (uint64_t c : b->second.children) {
        auto cb = blocks.find(c);
        if (cb == blocks.end() || cb->second.index == UINT32_MAX || cb->second.index >= kf.slots.size()) continue;
        const SlotState &cs = kf.slots[cb->second.index];
        if (cs.gen != cb->second.gen) continue;
        if (stop && onPath(c, stop)) { next = c; break; }
        if (cs.order < nextOrder) { nextOrder = cs.order; next = c; }
      }
      at = next;
    }
    return bytes;
  }

  // Reader thread: a fetched segment's file, scattered into the slots that
  // still hold the same writes.
  void fetched(uint64_t seq, const std::string &path, bool ok) {
    std::vector<char> data;
    if (ok) {
      const int in = ::open(path.c_str(), O_RDONLY);
      ok = in >= 0;
      if (ok) {
        const off_t size = ::lseek(in, 0, SEEK_END);
        data.resize(static_cast<size_t>(std::max<off_t>(size, 0)));
        ok = size > 0 && preadAll(in, data.data(), data.size(), 0);
        ::close(in);
      }
      ::unlink(path.c_str());
    }
    std::unique_lock lock(mutex);
    auto it = segments.find(seq);
    if (it == segments.end()) return;
    Segment &sg = it->second;
    File &f = files[sg.file];
    for (const Member &m : sg.members) downStaging -= std::min(downStaging, m.bytes);
    const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - sg.fetchStart).count();
    ObjectHeader head{};
    if (ok && data.size() >= sizeof head) std::memcpy(&head, data.data(), sizeof head);
    ok = ok && std::memcmp(head.magic, "SPLT", 4) == 0 && head.count == sg.members.size();
    size_t at = sizeof head + sg.members.size() * sizeof(ObjectEntry);
    void *buf = alignedAlloc(f.slotBytes);
    uint64_t landed = 0;
    for (const Member &m : sg.members) {
      SlotState &s = f.slots[m.index];
      const bool want = s.gen == m.gen && s.seg == seq && s.res == Res::Fetching;
      if (want) {
        if (ok && buf && at + m.bytes <= data.size()) {
          std::memcpy(buf, data.data() + at, m.bytes);
          if (pwriteAll(f.fd, buf, m.bytes, static_cast<off_t>(uint64_t{m.index} * f.slotBytes))) {
            s.used = ++tick;
            s.landedAt = Clock::now();
            move(f, m.index, Res::Synced);
            landed += m.bytes;
          } else {
            move(f, m.index, Res::Remote);
          }
        } else {
          move(f, m.index, ok ? Res::Remote : Res::Lost);
        }
      }
      at += m.bytes;
    }
    std::free(buf);
    if (!ok) ++fetchFailures;
    fetchedBytes += data.size();
    ++fetchedObjects;
    sg.state = ok ? SegState::Remote : SegState::Dead;
    if (ok && sg.demand) demandFetchedAt[seq] = Clock::now();
    if (chainInflight.erase(seq)) topUpChain();
    event("{\"ev\":\"fetched\",\"seq\":" + std::to_string(seq) + ",\"demand\":" + (sg.demand ? "true" : "false") +
          ",\"bytes\":" + std::to_string(data.size()) + ",\"landed\":" + std::to_string(landed) +
          ",\"ms\":" + std::to_string(waited / 1000.0) + ",\"ok\":" + (ok ? "true" : "false") + "}");
    sg.demand = false;
    if (burstSegs.erase(seq) && burst.outstanding && --burst.outstanding == 0 && burst.bytes) {
      const double secs = std::chrono::duration<double>(Clock::now() - burst.start).count();
      if (secs > 0.05 && burst.bytes > (32ull << 20)) {
        const double rate = static_cast<double>(burst.bytes) / secs / 1e6;
        downMBs = 0.7 * downMBs + 0.3 * rate;
        event("{\"ev\":\"burst\",\"bytes\":" + std::to_string(burst.bytes) + ",\"s\":" +
              std::to_string(secs) + ",\"mbs\":" + std::to_string(rate) + ",\"ewma\":" +
              std::to_string(downMBs) + "}");
      }
      burst = Burst{};
    }
    changed.notify_all();
    work.notify_one();
  }

  // --- sidecar replies ---

  void runReader() {
    std::string buffer;
    char chunk[4096];
    for (;;) {
      const ssize_t r = ::read(sock, chunk, sizeof chunk);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) {
        std::fprintf(stderr, "remote tier: sidecar closed\n");
        std::abort();
      }
      buffer.append(chunk, static_cast<size_t>(r));
      for (size_t nl; (nl = buffer.find('\n')) != std::string::npos;) {
        const std::string line = buffer.substr(0, nl);
        buffer.erase(0, nl + 1);
        handle(line);
      }
    }
  }

  // --- Claude Code hints (relayed by the sidecar from the Splash server) ---
  // A block is named by (its page key, its depth). CCDEAD marks that block and
  // everything below it: a finished subagent's or a one-shot call's branch past
  // what other threads share, or a closed session's chain. Dead data is never
  // uploaded and is evicted before anything else. CCQ names a page on the path
  // of a request that is waiting: its restore point comes down while it waits.
  bool ccOn = envU64("HY4_CC_TIER", 1) != 0;
  // CCBUSY / CCIDLE name a page of a session whose agent got a request / ended its turn (Stop).
  bool ccTurnRank = envU64("HY4_CC_TURN_RANK", 1) != 0;
  bool ccUploadLeaversFirst = envU64("HY4_CC_UPLOAD_LEAVERS_FIRST", 1) != 0;
  uint64_t ccWorkingMs = envU64("HY4_CC_WORKING_S", 900) * 1000;
  uint64_t ccBusyMarks = 0, ccIdleMarks = 0, ccBackSegs = 0, ccBackBytes = 0;
  bool ccSpareStatesFirst = envU64("HY4_CC_STATES_FIRST", 1) != 0;
  // Off by default: on the engine it doubled the bytes downloaded for no better returns, and in the
  // simulator it changes nothing at real scale (tool waits are seconds, too short to bring data back).
  bool ccBringBack = envU64("HY4_CC_BRING_BACK", 0) != 0;
  bool ccQueueConsume = envU64("HY4_CC_QUEUE_CONSUME", 1) != 0;
  bool ccStatesFirst() const { return ccOn && ccSpareStatesFirst && ccHints > 0; }

  // Mid-turn threads, by chain. A tip is the newest block known of a thread whose agent is in a turn:
  // named by CCBUSY, then moved down as the thread's new pages are labelled. A block is busy when it
  // lies on the path from a tip to its root, so a thread's own pages are busy and so is the prefix it
  // shares with others. Sessions that share a system prompt share a root: a mark per root would turn
  // every session mid-turn as soon as one is.
  std::unordered_map<uint64_t, Clock::time_point> ccTips;
  // Threads that start from a block they share with others (CCNEW: a session's first request on a shared
  // system prompt, a subagent, a jump) and have not written a page of their own yet: how many, and since
  // when. A request's pages are labelled about 10 s after it ends, so several can wait on one block. The
  // next NEW child labelled there is such a thread's first page and becomes its tip.
  std::unordered_map<uint64_t, std::pair<uint32_t, Clock::time_point>> ccWait;
  std::unordered_set<uint64_t> ccBusySet;
  std::unordered_set<uint64_t> ccBusyRoots;
  bool ccBusyDirty = true;
  Clock::time_point ccBusyBuiltAt{};

  // The newest block of the chain through `id`: down while it has one child. A fork is where several
  // threads share a prefix; there the tip waits for its own thread's next page (applyLabel moves it).
  uint64_t ccTipDown(uint64_t id) {
    for (size_t steps = 0; steps < 65536; ++steps) {
      auto b = blocks.find(id);
      if (b == blocks.end() || b->second.children.size() != 1) break;
      id = b->second.children.front();
    }
    return id;
  }

  void ccBusyBuild(Clock::time_point now) {
    if (!ccBusyDirty && now - ccBusyBuiltAt < std::chrono::seconds(1)) return;
    ccBusySet.clear();
    ccBusyRoots.clear();
    {
      // Pages labelled before their tip was set (a state's label can come after its chain's later
      // pages) leave a tip above its thread's newest block: bring every tip down first.
      std::vector<std::pair<uint64_t, uint64_t>> moves;
      for (const auto &[tip, at] : ccTips)
        if (const uint64_t down = ccTipDown(tip); down != tip) moves.push_back({tip, down});
      for (const auto &[from, to] : moves) {
        const auto at = ccTips[from];
        ccTips.erase(from);
        auto [it, fresh] = ccTips.insert({to, at});
        if (!fresh && it->second < at) it->second = at;
      }
    }
    for (auto it = ccTips.begin(); it != ccTips.end();) {
      if (now - it->second >= std::chrono::milliseconds(ccWorkingMs)) { it = ccTips.erase(it); continue; }
      uint64_t at = it->first;
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        if (!ccBusySet.insert(at).second) break;
        auto b = blocks.find(at);
        if (b == blocks.end()) break;
        if (b->second.root) ccBusyRoots.insert(b->second.root);
        at = b->second.parent;
      }
      ++it;
    }
    for (auto it = ccWait.begin(); it != ccWait.end();) {
      if (now - it->second.second >= std::chrono::milliseconds(ccWorkingMs)) { it = ccWait.erase(it); continue; }
      uint64_t at = it->first;
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        if (!ccBusySet.insert(at).second) break;
        auto b = blocks.find(at);
        if (b == blocks.end()) break;
        if (b->second.root) ccBusyRoots.insert(b->second.root);
        at = b->second.parent;
      }
      ++it;
    }
    ccBusyDirty = false;
    ccBusyBuiltAt = now;
  }

  bool ccBusySlot(const SlotState &s) {
    if (!ccOn || !ccTurnRank || !s.labeled || (ccTips.empty() && ccWait.empty())) return false;
    ccBusyBuild(Clock::now());
    return ccBusySet.count(s.block) != 0;
  }

  // Any mid-turn thread under this root.
  bool ccWorking(uint64_t root, Clock::time_point now) {
    if (!ccOn || !ccTurnRank || (ccTips.empty() && ccWait.empty())) return false;
    ccBusyBuild(now);
    return ccBusyRoots.count(root) != 0;
  }

  // The tips of the thread `id` lies on: the nearest tip at or above it, and any within a few pages
  // below it (a tip moves down with the thread's new pages).
  void ccTipsNear(uint64_t id, std::vector<uint64_t> &out) {
    uint64_t at = id;
    for (size_t steps = 0; at && steps < 65536; ++steps) {
      if (ccTips.count(at)) { out.push_back(at); break; }
      auto b = blocks.find(at);
      if (b == blocks.end()) break;
      // Above a fork the pages are shared with other threads: a tip there is not this thread's.
      if (at != id && b->second.children.size() > 1) break;
      at = b->second.parent;
    }
    std::vector<std::pair<uint64_t, int>> stack{{id, 0}};
    size_t seen = 0;
    while (!stack.empty() && seen < 16) {
      const auto [cur, depth] = stack.back();
      stack.pop_back();
      ++seen;
      auto b = blocks.find(cur);
      if (b == blocks.end()) continue;
      for (uint64_t c : b->second.children) {
        if (ccTips.count(c)) out.push_back(c);
        if (depth < 3) stack.push_back({c, depth + 1});
      }
    }
  }

  void ccApplyTurn(const std::vector<uint64_t> &ids, bool working) {
    ccTurn(ids, working);
    if (!working) ccQueueDrop(ids);
    else ccWakeDrop(ids);
  }

  void ccTurn(const std::vector<uint64_t> &ids, bool working) {
    const auto now = Clock::now();
    for (uint64_t id : ids) {
      std::vector<uint64_t> near;
      ccTipsNear(id, near);
      for (uint64_t t : near) ccTips.erase(t);
      if (working) ccTips[ccTipDown(id)] = now;
    }
    ccBusyDirty = true;
  }

  std::unordered_map<uint64_t, std::vector<uint64_t>> byPage;
  struct CcName { uint64_t key; uint32_t depth; uint64_t parentKey; bool ended = false; };
  std::vector<CcName> ccPendingDead;
  struct CcQueued { CcName name; Clock::time_point at; };
  std::deque<CcQueued> ccQueue;
  // Turn hints whose page is not labelled yet (see ccHint).
  struct CcPendingTurn { CcName name; bool working; Clock::time_point at; };
  std::vector<CcPendingTurn> ccPendingTurns;
  uint64_t ccTurnPended = 0, ccTurnLate = 0, ccUseClears = 0;
  uint64_t ccHints = 0, ccDeadMarks = 0, ccDeadBlocks = 0, ccDeadDrops = 0, ccDeadDropBytes = 0;
  uint64_t ccQueueHints = 0, ccQueueSegs = 0, ccQueueBytes = 0, ccEndMarks = 0, ccLiveMarks = 0, emptyPicks = 0;

  bool named(const Block &b, const CcName &n) {
    if (b.pageKey != n.key || b.depth != n.depth) return false;
    if (!n.parentKey) return b.parent == 0;
    auto p = blocks.find(b.parent);
    return p != blocks.end() && p->second.pageKey == n.parentKey;
  }

  // Every block the name fits (more than one only if two chains repeat the
  // same two pages at the same depth).
  std::vector<uint64_t> blocksAt(const CcName &n) {
    std::vector<uint64_t> out;
    auto it = byPage.find(n.key);
    if (it == byPage.end()) return out;
    for (uint64_t id : it->second)
      if (auto b = blocks.find(id); b != blocks.end() && named(b->second, n)) out.push_back(id);
    return out;
  }

  uint64_t blockAt(const CcName &n) {
    const auto v = blocksAt(n);
    return v.empty() ? 0 : v.front();
  }

  void markLive(uint64_t id) {
    std::vector<uint64_t> stack{id};
    while (!stack.empty()) {
      const uint64_t at = stack.back();
      stack.pop_back();
      auto b = blocks.find(at);
      if (b == blocks.end() || !b->second.ccEnded) continue;
      b->second.ccEnded = false;
      for (uint64_t c : b->second.children) stack.push_back(c);
    }
  }

  void markEnded(uint64_t id) {
    std::vector<uint64_t> stack{id};
    while (!stack.empty()) {
      const uint64_t at = stack.back();
      stack.pop_back();
      auto b = blocks.find(at);
      if (b == blocks.end() || b->second.ccEnded) continue;
      b->second.ccEnded = true;
      if (ccTips.erase(at)) ccBusyDirty = true;
      for (uint64_t c : b->second.children) stack.push_back(c);
    }
  }

  bool ccEndedSlot(const SlotState &s) {
    if (!ccOn || !s.labeled) return false;
    auto b = blocks.find(s.block);
    return b != blocks.end() && b->second.ccEnded;
  }

  void markDead(uint64_t id) {
    std::vector<uint64_t> stack{id};
    while (!stack.empty()) {
      const uint64_t at = stack.back();
      stack.pop_back();
      auto b = blocks.find(at);
      if (b == blocks.end() || b->second.ccDead) continue;
      b->second.ccDead = true;
      if (ccTips.erase(at)) ccBusyDirty = true;
      ++ccDeadBlocks;
      for (uint64_t c : b->second.children) stack.push_back(c);
    }
  }

  bool ccDeadSlot(const SlotState &s) {
    if (!ccOn || !s.labeled) return false;
    auto b = blocks.find(s.block);
    return b != blocks.end() && b->second.ccDead;
  }

  // A newly labelled or connected block takes its parent's dead mark, and a
  // CCDEAD that came before the block it names is applied once it appears.
  void ccInherit(uint64_t id) {
    auto b = blocks.find(id);
    if (b == blocks.end()) return;
    if (auto p = blocks.find(b->second.parent); p != blocks.end()) {
      if (p->second.ccDead) b->second.ccDead = true;
      if (p->second.ccEnded) b->second.ccEnded = true;
    }
    if (!ccPendingTurns.empty() && b->second.depth) {
      const auto now = Clock::now();
      for (size_t i = 0; i < ccPendingTurns.size();) {
        if (now - ccPendingTurns[i].at > std::chrono::seconds(120)) {
          ccPendingTurns.erase(ccPendingTurns.begin() + static_cast<long>(i));
          continue;
        }
        if (named(b->second, ccPendingTurns[i].name)) {
          const bool working = ccPendingTurns[i].working;
          ccPendingTurns.erase(ccPendingTurns.begin() + static_cast<long>(i));
          ++ccTurnLate;
          ccApplyTurn({id}, working);
          break;
        }
        ++i;
      }
    }
    if (!ccPendingDead.empty() && b->second.depth) {
      for (size_t i = 0; i < ccPendingDead.size(); ++i) {
        if (named(b->second, ccPendingDead[i])) {
          const bool ended = ccPendingDead[i].ended;
          ccPendingDead.erase(ccPendingDead.begin() + static_cast<long>(i));
          if (ended) markEnded(id); else markDead(id);
          break;
        }
      }
    }
  }

  // "<op> <page key> <depth> <parent page key>": CCDEAD (a dead branch), CCEND
  // (a closed session's branch: the same, undone by CCLIVE when it is resumed),
  // CCQ (a waiting request's restore point is on this page).
  void ccHint(const std::string &op, uint64_t key, const std::string &rest) {
    if (!ccOn) return;
    char *end = nullptr;
    CcName n{key, static_cast<uint32_t>(std::strtoul(rest.c_str(), &end, 10)), 0};
    char *end2 = nullptr;
    if (end && *end) n.parentKey = std::strtoull(end, &end2, 10);
    const uint64_t extra = end2 && *end2 ? std::strtoull(end2, nullptr, 10) : 0;  // CCWAKE: seconds
    ++ccHints;
    if (op == "CCDEAD" || op == "CCEND") {
      // CCEND: a closed session may be resumed, so it is not dead: it is uploaded after the open
      // sessions' data and, once uploaded, leaves the SSD first.
      const bool ended = op == "CCEND";
      ++(ended ? ccEndMarks : ccDeadMarks);
      n.ended = ended;
      const auto ids = blocksAt(n);
      for (uint64_t id : ids) {
        if (ended) markEnded(id); else markDead(id);
      }
      if (ended) { ccTurn(ids, false); ccQueueDrop(ids); ccWakeDrop(ids); }
      if (ids.empty() && ccPendingDead.size() < 4096) ccPendingDead.push_back(n);
    } else if (op == "CCLIVE") {
      ++ccLiveMarks;
      for (uint64_t id : blocksAt(n)) markLive(id);
      for (size_t i = 0; i < ccPendingDead.size(); ++i)
        if (ccPendingDead[i].key == n.key && ccPendingDead[i].depth == n.depth) {
          ccPendingDead.erase(ccPendingDead.begin() + static_cast<long>(i));
          break;
        }
    } else if (op == "CCBUSY" || op == "CCIDLE") {
      const bool working = op == "CCBUSY";
      ++(working ? ccBusyMarks : ccIdleMarks);
      const auto ids = blocksAt(n);
      if (ids.empty()) {
        // The page is not on the SSD yet (a request's last pages are written behind it, and Stop
        // comes right after the reply): applied when it is labelled.
        if (ccPendingTurns.size() < 1024) ccPendingTurns.push_back({n, working, Clock::now()});
        ++ccTurnPended;
      } else {
        ccApplyTurn(ids, working);
      }
    } else if (op == "CCNEW") {
      // A thread's request that starts from this page without extending a prompt of its own.
      ++ccBusyMarks;
      const auto now = Clock::now();
      for (uint64_t id : blocksAt(n)) {
        auto &w = ccWait[id];
        ++w.first;
        w.second = now;
      }
      ccBusyDirty = true;
    } else if (op == "CCWAKE") {
      if (ccWakeOn && extra) {
        ++ccWakeMarks;
        ccWakes.push_back({n, Clock::now() + std::chrono::seconds(extra)});
        while (ccWakes.size() > 256) ccWakes.erase(ccWakes.begin());
      }
    } else if (op == "CCQ") {
      for (uint64_t id : blocksAt(n)) {
        uint64_t at = id;
        for (size_t steps = 0; at && steps < 65536; ++steps) {
          auto b = blocks.find(at);
          if (b == blocks.end()) break;
          if (b->second.ccEnded) { b->second.ccEnded = false; ++ccUseClears; }
          at = b->second.parent;
        }
      }
      ++ccQueueHints;
      ccQueue.push_back({n, Clock::now()});
      while (ccQueue.size() > 64) ccQueue.pop_front();
    }
  }

  // The deepest usable restore point at or above `block`.
  uint64_t stateAbove(uint64_t block) {
    if (stateFile == UINT32_MAX) return 0;
    File &sf = files[stateFile];
    uint64_t at = block;
    for (size_t steps = 0; at && steps < 16384; ++steps) {
      auto b = blocks.find(at);
      if (b == blocks.end()) return 0;
      if (b->second.stateIndex != UINT32_MAX && b->second.stateIndex < sf.slots.size()) {
        const SlotState &ss = sf.slots[b->second.stateIndex];
        if (ss.gen == b->second.stateGen && ss.res != Res::Free && ss.res != Res::Lost) return at;
      }
      at = b->second.parent;
    }
    return 0;
  }

  // Scheduled wake-ups (CCWAKE <page> <seconds>): the thread on that page ended its turn and will send
  // its next request when the delay it stated has passed, unless something wakes it sooner. Until
  // shortly before then its own pages may leave the SSD first; in time for the wake-up they are asked
  // back like a waiting request's.
  struct CcWake { CcName name; Clock::time_point due; bool asked = false; };
  std::vector<CcWake> ccWakes;
  uint64_t ccWakeMarks = 0, ccWakeAsked = 0;
  bool ccWakeOn = envU64("HY4_CC_WAKE", 1) != 0;

  // The thread's newest block, and how long its restore point needs to come back.
  uint64_t ccWakeTip(const CcWake &w) {
    const uint64_t id = blockAt(w.name);
    return id ? ccTipDown(id) : 0;
  }

  // Manager: ask a wake-up's restore point back when the time left is what the download needs.
  void ccWakeDue() {
    if (!ccWakeOn || ccWakes.empty()) return;
    const auto now = Clock::now();
    for (size_t i = 0; i < ccWakes.size();) {
      CcWake &w = ccWakes[i];
      if (now > w.due + std::chrono::seconds(120)) { ccWakes.erase(ccWakes.begin() + static_cast<long>(i)); continue; }
      ++i;
      if (w.asked) continue;
      const uint64_t tip = ccWakeTip(w);
      if (!tip) continue;
      const uint64_t target = stateAbove(tip);
      const uint64_t need = target ? remotePointBytes(target) : 0;
      const double lead = 5.0 + 1.5 * static_cast<double>(need) / (std::max(downMBs, 1.0) * 1e6);
      if (now + std::chrono::milliseconds(static_cast<long long>(lead * 1000)) < w.due) continue;
      w.asked = true;
      ++ccWakeAsked;
      auto b = blocks.find(tip);
      if (b == blocks.end()) continue;
      CcName n{b->second.pageKey, b->second.depth, 0};
      if (auto p = blocks.find(b->second.parent); p != blocks.end()) n.parentKey = p->second.pageKey;
      ccQueue.push_back({n, now});
    }
  }

  // The thread's own blocks (below the last fork: above it they are shared) of every wake-up still
  // more than a download away.
  std::unordered_set<uint64_t> ccWakeAway() {
    std::unordered_set<uint64_t> out;
    if (!ccWakeOn) return out;
    for (const CcWake &w : ccWakes) {
      if (w.asked) continue;
      uint64_t at = ccWakeTip(w);
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        auto b = blocks.find(at);
        if (b == blocks.end() || b->second.children.size() > 1) break;
        out.insert(at);
        at = b->second.parent;
      }
    }
    return out;
  }

  // A request of these blocks' thread arrived, or its session closed: its wake-up is over.
  void ccWakeDrop(const std::vector<uint64_t> &ids) {
    if (ccWakes.empty()) return;
    std::unordered_set<uint64_t> path;
    for (uint64_t id : ids) {
      uint64_t at = id;
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        if (!path.insert(at).second) break;
        auto b = blocks.find(at);
        if (b == blocks.end() || b->second.children.size() > 1) break;
        at = b->second.parent;
      }
    }
    for (size_t i = 0; i < ccWakes.size();) {
      const uint64_t tip = ccWakeTip(ccWakes[i]);
      const uint64_t id = blockAt(ccWakes[i].name);
      if (path.count(tip) || path.count(id)) ccWakes.erase(ccWakes.begin() + static_cast<long>(i));
      else ++i;
    }
  }

  // Blocks on the chains of the requests waiting (named by CCQ, at most 5 minutes old).
  std::unordered_set<uint64_t> ccQueuedBlocks() {
    std::unordered_set<uint64_t> out;
    const auto now = Clock::now();
    for (const CcQueued &q : ccQueue) {
      if (now - q.at > std::chrono::minutes(5)) continue;
      uint64_t at = blockAt(q.name);
      for (size_t steps = 0; at && steps < 65536; ++steps) {
        if (!out.insert(at).second) break;
        auto b = blocks.find(at);
        if (b == blocks.end()) break;
        at = b->second.parent;
      }
    }
    return out;
  }

  // Roots of the requests waiting (named by CCQ, at most 5 minutes old).
  std::unordered_set<uint64_t> ccQueuedRoots() {
    std::unordered_set<uint64_t> out;
    const auto now = Clock::now();
    for (const CcQueued &q : ccQueue) {
      if (now - q.at > std::chrono::minutes(5)) continue;
      if (const uint64_t id = blockAt(q.name))
        if (auto b = blocks.find(id); b != blocks.end() && b->second.root) out.insert(b->second.root);
    }
    return out;
  }

  void handle(const std::string &line) {
    char op[16] = {};
    unsigned long long seq = 0;
    int consumed = 0;
    if (std::sscanf(line.c_str(), "%15s %llu %n", op, &seq, &consumed) < 2) return;
    // The rest of the line is the path, which may hold spaces.
    const std::string path = consumed > 0 && static_cast<size_t>(consumed) <= line.size() ? line.substr(consumed) : "";
    const int n = path.empty() ? 2 : 3;
    const std::string o = op;
    if (o == "UPOK") {
      std::lock_guard lock(mutex);
      uploaded(seq);
      work.notify_one();
    } else if (o == "UPFAIL") {
      std::lock_guard lock(mutex);
      ++uploadFailures;
      ::unlink((staging + "/up-" + std::to_string(seq) + ".seg").c_str());
      failUpload(seq);
      work.notify_one();
    } else if (o == "GETOK" && n == 3) {
      fetched(seq, path, true);
    } else if (o == "GETFAIL") {
      fetched(seq, "", false);
    } else if (o.rfind("CC", 0) == 0) {
      std::lock_guard lock(mutex);
      ccHint(o, seq, path);
      work.notify_one();
    }
  }

  void applyLabel(uint32_t file, uint32_t index, const std::byte *data, size_t n) {
    File &f = files[file];
    SlotState &s = f.slots[index];
    if (file == kvFile && n >= 16) {
      uint64_t id = 0, parent = 0;
      std::memcpy(&id, data, 8);
      std::memcpy(&parent, data + 8, 8);
      s.block = id;
      s.parent = parent;
      s.labeled = true;
      const bool fresh = blocks.find(id) == blocks.end();  // not a label applied again (a copy fetched back)
      Block &b = blocks[id];
      b.index = index;
      b.gen = s.gen;
      b.parent = parent;
      if (ccOn && parent) {
        if (auto w = ccWait.find(parent); fresh && w != ccWait.end()) {
          // The first page of a thread that started from `parent`.
          if (--w->second.first == 0) ccWait.erase(w);
          ccTips[id] = Clock::now();
          ccBusyDirty = true;
        } else if (auto t = ccTips.find(parent); t != ccTips.end()) {
          const auto at = t->second;
          ccTips.erase(t);
          ccTips[id] = at;
          ccBusyDirty = true;
        }
      }
      // A session is named by its root block's tokens, not its id: a chain
      // that is lost and recomputed comes back under new ids but the same
      // tokens, and so as the same session.
      uint64_t pageKey = 1469598103934665603ull;
      for (size_t i = 40; i < std::min<size_t>(n, 168); ++i) pageKey = (pageKey ^ static_cast<uint8_t>(data[i])) * 1099511628211ull;
      pageKey = pageKey ? pageKey : 1;
      if (b.pageKey != pageKey) {
        b.pageKey = pageKey;
        byPage[pageKey].push_back(id);
      }
      if (!parent) {
        b.root = pageKey;
        b.depth = 32;
      }
      else if (auto pb = blocks.find(parent); pb != blocks.end() && pb->second.root && pb->second.depth) {
        b.root = pb->second.root;
        b.depth = pb->second.depth + 32;
      } else { b.root = 0; b.depth = 0; }  // parent not seen yet: filled in when it is
      if (b.root && b.depth) connect(id);
      if (parent) {
        Block &p = blocks[parent];
        if (std::find(p.children.begin(), p.children.end(), id) == p.children.end()) p.children.push_back(id);
      }
      if (ccOn) ccInherit(id);
    } else if (file == stateFile && n >= 20) {
      uint64_t block = 0;
      uint32_t tokens = 0;
      std::memcpy(&block, data, 8);
      std::memcpy(&tokens, data + 16, 4);
      s.block = block;
      s.tokens = tokens;
      s.labeled = true;
      Block &b = blocks[block];
      b.stateIndex = index;
      b.stateGen = s.gen;
      active(block, true, s.order, tokens);
    }
  }

  // A block whose root and depth are known passes them down to children
  // that came before it (a reclaim writes leaves before their parents).
  void connect(uint64_t id) {
    std::vector<uint64_t> stack{id};
    while (!stack.empty()) {
      const uint64_t at = stack.back();
      stack.pop_back();
      const Block &b = blocks[at];
      const uint64_t root = b.root;
      const uint32_t depth = b.depth;
      const std::vector<uint64_t> children = b.children;
      for (uint64_t c : children) {
        Block &cb = blocks[c];
        if (cb.root == root && cb.depth == depth + 32) continue;
        cb.root = root;
        cb.depth = depth + 32;
        if (ccOn) ccInherit(c);
        stack.push_back(c);
      }
    }
  }

  void unlinkBlock(uint32_t file, const SlotState &s) {
    if (!s.labeled) return;
    auto it = blocks.find(s.block);
    if (it == blocks.end()) return;
    if (file == kvFile && it->second.gen == s.gen) {
      it->second.index = UINT32_MAX;
      it->second.gen = 0;
    } else if (file == stateFile && it->second.stateGen == s.gen) {
      it->second.stateIndex = UINT32_MAX;
      it->second.stateGen = 0;
    }
    if (it->second.index == UINT32_MAX && it->second.stateIndex == UINT32_MAX && it->second.children.empty()) {
      if (auto p = blocks.find(it->second.parent); p != blocks.end()) {
        auto &c = p->second.children;
        c.erase(std::remove(c.begin(), c.end(), s.block), c.end());
      }
      if (auto pg = byPage.find(it->second.pageKey); pg != byPage.end()) {
        auto &v = pg->second;
        v.erase(std::remove(v.begin(), v.end(), s.block), v.end());
        if (v.empty()) byPage.erase(pg);
      }
      blocks.erase(it);
    }
  }

  void runStats() {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      std::string line;
      {
        std::lock_guard lock(mutex);
        const auto t = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch()).count();
        char b[4096];
        std::snprintf(b, sizeof b,
                      "{\"ev\":\"stats\",\"t\":%lld,\"local\":%llu,\"staging\":%llu,\"budget\":%llu,\"remote_only\":%llu,"
                      "\"lost\":%llu,\"inflight\":%llu,\"uploaded_bytes\":%llu,\"uploaded_objects\":%llu,"
                      "\"fetched_bytes\":%llu,\"fetched_objects\":%llu,\"demand_fetches\":%llu,\"prefetches\":%llu,"
                      "\"fetch_wait_us\":%llu,\"lost_reads\":%llu,\"lossy_bytes\":%llu,\"lossy_recovered\":%llu,"
                      "\"punched_bytes\":%llu,\"upload_dropped\":%llu,\"fetch_failures\":%llu,\"upload_failures\":%llu,"
                      "\"deferred_states\":%llu,\"dead_bytes\":%llu,\"waited_for_upload\":%llu,\"blocks\":%llu,"
                      "\"chain_fetches\":%llu,\"declined\":%llu,\"accepted\":%llu,\"down_mbs\":%.1f,"
                      "\"readahead_requests\":%llu,\"readahead_segs\":%llu,\"predictions\":%llu,"
                      "\"predicted_segs\":%llu,\"sessions\":%llu,\"down_fetches\":%llu,\"protected_skips\":%llu,"
                      "\"sacrifices\":%llu,\"promoted_states\":%llu,\"fail_fast\":%llu,\"idle_prefetches\":%llu,"
                      "\"lossy_deferred\":%llu,\"lossy_sacrificed\":%llu,\"lossy_fragments\":%llu,\"lossy_last\":%llu,"
                      "\"unaffordable\":%llu,\"staging_recoveries\":%llu,\"declined_room\":%llu,"
                      "\"constrained\":%d,\"mode_switches\":%llu,\"declined_slow\":%llu,\"bounded_walks\":%llu,"
                      "\"rank_evictions\":%llu,\"visit_prefetch_segs\":%llu,\"visit_prefetch_bytes\":%llu,"
                      "\"visits\":%llu,\"predicted_next\":%llu,\"current\":%llu,\"cold_lossy\":%llu,\"hot_evictions\":%llu,\"refetch_events\":%llu,\"failed_state_reads\":%llu,\"replay_seen\":%d,\"cheap_deferred_drops\":%llu}",
                      static_cast<long long>(t), (unsigned long long)local, (unsigned long long)stagingBytes,
                      (unsigned long long)budget, (unsigned long long)remoteOnly, (unsigned long long)lost,
                      (unsigned long long)inflight, (unsigned long long)uploadedBytes,
                      (unsigned long long)uploadedObjects, (unsigned long long)fetchedBytes,
                      (unsigned long long)fetchedObjects, (unsigned long long)demandFetches,
                      (unsigned long long)prefetches, (unsigned long long)fetchWaitUs,
                      (unsigned long long)lostReads, (unsigned long long)lossyBytes,
                      (unsigned long long)lossyRecovered, (unsigned long long)punchedBytes,
                      (unsigned long long)uploadDropped, (unsigned long long)fetchFailures,
                      (unsigned long long)uploadFailures, (unsigned long long)deferredStates,
                      (unsigned long long)deadBytes, (unsigned long long)waitedForUpload,
                      (unsigned long long)blocks.size(), (unsigned long long)chainFetches,
                      (unsigned long long)declined, (unsigned long long)accepted, downMBs,
                      (unsigned long long)readaheadRequests, (unsigned long long)readaheadSegs,
                      (unsigned long long)predictions, (unsigned long long)predictedSegs,
                      (unsigned long long)sessions.size(), (unsigned long long)downFetches,
                      (unsigned long long)protectedSkips, (unsigned long long)sacrifices,
                      (unsigned long long)promotedStates, (unsigned long long)failFast,
                      (unsigned long long)idlePrefetches, (unsigned long long)lossyDeferred,
                      (unsigned long long)lossySacrificed, (unsigned long long)lossyFragments,
                      (unsigned long long)lossyLast, (unsigned long long)unaffordable,
                      (unsigned long long)stagingRecoveries, (unsigned long long)declinedRoom,
                      constrained ? 1 : 0, (unsigned long long)modeSwitches, (unsigned long long)declinedSlow,
                      (unsigned long long)boundedWalks, (unsigned long long)rankEvictions,
                      (unsigned long long)visitPrefetchSegs, (unsigned long long)visitPrefetchBytes,
                      (unsigned long long)visitPrefetchRuns, (unsigned long long)predictedNext,
                      (unsigned long long)currentSession, (unsigned long long)coldLossy,
                      (unsigned long long)hotEvictions, (unsigned long long)refetchEvents,
                      (unsigned long long)failedStateReads, replaySeen ? 1 : 0,
                      (unsigned long long)cheapDeferredDrops);
        line = b;
        char c[768];
        std::snprintf(c, sizeof c,
                      "{\"ev\":\"cc_stats\",\"t\":%lld,\"hints\":%llu,\"dead_marks\":%llu,\"dead_blocks\":%llu,"
                      "\"dead_pending\":%llu,\"dead_drops\":%llu,\"dead_drop_bytes\":%llu,\"queue_hints\":%llu,"
                      "\"queue_segs\":%llu,\"queue_bytes\":%llu,\"end_marks\":%llu,\"live_marks\":%llu,\"empty_picks\":%llu,\"busy_marks\":%llu,\"idle_marks\":%llu,\"back_segs\":%llu,\"back_bytes\":%llu,\"spare_state_drops\":%llu,\"tips\":%llu,\"busy_blocks\":%llu,\"wake_marks\":%llu,\"wake_asked\":%llu,\"turn_pended\":%llu,\"turn_late\":%llu,\"use_clears\":%llu}",
                      static_cast<long long>(t), (unsigned long long)ccHints, (unsigned long long)ccDeadMarks,
                      (unsigned long long)ccDeadBlocks, (unsigned long long)ccPendingDead.size(),
                      (unsigned long long)ccDeadDrops, (unsigned long long)ccDeadDropBytes,
                      (unsigned long long)ccQueueHints, (unsigned long long)ccQueueSegs, (unsigned long long)ccQueueBytes,
                      (unsigned long long)ccEndMarks, (unsigned long long)ccLiveMarks, (unsigned long long)emptyPicks,
                      (unsigned long long)ccBusyMarks, (unsigned long long)ccIdleMarks,
                      (unsigned long long)ccBackSegs, (unsigned long long)ccBackBytes, (unsigned long long)cheapDeferredDrops,
                      (unsigned long long)ccTips.size(), (unsigned long long)ccBusySet.size(),
                      (unsigned long long)ccWakeMarks, (unsigned long long)ccWakeAsked,
                      (unsigned long long)ccTurnPended, (unsigned long long)ccTurnLate, (unsigned long long)ccUseClears);
        if (ccOn && ccHints) line += std::string("\n") + c;
      }
      event(line);
    }
  }
};

RemoteTier *RemoteTier::instance() noexcept {
  static RemoteTier *tier = []() -> RemoteTier * {
    const char *socketPath = std::getenv("HY4_REMOTE_SOCKET");
    if (!socketPath || !*socketPath) return nullptr;
    auto *impl = new Impl;
    impl->budget = envU64("HY4_REMOTE_LOCAL_BYTES", 4ull << 30);
    impl->lowWater = impl->budget - std::min<uint64_t>(impl->budget / 50, 64ull << 20);
    const char *staging = std::getenv("HY4_REMOTE_STAGING");
    impl->staging = staging ? staging : "/tmp";
    impl->uploadDelayMs = envU64("HY4_REMOTE_UPLOAD_DELAY_MS", 2000);
    impl->inflightLimit = envU64("HY4_REMOTE_INFLIGHT_BYTES", 96ull << 20);
    impl->prefetch = envU64("HY4_REMOTE_PREFETCH", 0);
    impl->kvSegmentSlots = static_cast<uint32_t>(envU64("HY4_REMOTE_SEGMENT_SLOTS", 64));
    impl->anchorTokens = static_cast<uint32_t>(envU64("HY4_REMOTE_ANCHOR_TOKENS", 8192));
    impl->idleMs = envU64("HY4_REMOTE_IDLE_MS", 30000);
    impl->chainAware = envU64("HY4_REMOTE_CHAIN_AWARE", 1) != 0;
    impl->decide = envU64("HY4_REMOTE_DECIDE", 1) != 0;
    impl->readaheadBytes = envU64("HY4_REMOTE_READAHEAD_BYTES", 256ull << 20);
    impl->predict = envU64("HY4_REMOTE_PREDICT", 1) != 0;
    impl->downCap = envU64("HY4_REMOTE_DOWN_BYTES", 1ull << 30);
    impl->minSessionTokens = static_cast<uint32_t>(envU64("HY4_REMOTE_SESSION_TOKENS", 8192));
    impl->sessionLossy = envU64("HY4_REMOTE_SESSION_LOSSY", 1) != 0;
    impl->visitGapMs = envU64("HY4_REMOTE_VISIT_GAP_MS", 20000);
    impl->quietMs = envU64("HY4_REMOTE_QUIET_MS", 10000);
    impl->idleTriggerMs = envU64("HY4_REMOTE_IDLE_TRIGGER_MS", 8000);
    impl->prefetchAtVisit = envU64("HY4_REMOTE_PREFETCH_AT_VISIT", 0) != 0;
    impl->spareCurrent = envU64("HY4_REMOTE_SPARE_CURRENT", 0) != 0;
    impl->promote = envU64("HY4_REMOTE_PROMOTE", 1) != 0;
    if (const char *v = std::getenv("HY4_REMOTE_FETCH_FRACTION")) impl->fetchFraction = std::atof(v);
    if (const char *v = std::getenv("HY4_REMOTE_SACRIFICE_HYSTERESIS")) impl->sacrificeHysteresis = std::atof(v);
    impl->sacrificeHoldMs = envU64("HY4_REMOTE_SACRIFICE_HOLD_MS", 120000);
    impl->freshMs = envU64("HY4_REMOTE_FRESH_MS", 30000);
    if (const char *v = std::getenv("HY4_REMOTE_READAHEAD_MIN_MBS")) impl->readaheadMinMBs = std::atof(v);
    if (const char *v = std::getenv("HY4_REMOTE_FETCH_MARGIN")) impl->fetchMargin = std::atof(v);
    impl->valueUploads = envU64("HY4_REMOTE_VALUE_UPLOADS", 1) != 0;
    impl->rankEvict = envU64("HY4_REMOTE_RANK_EVICT", 1) != 0;
    impl->recentSuccessor = envU64("HY4_REMOTE_RECENT_SUCCESSOR", 1) != 0;
    impl->newSessionVisits = envU64("HY4_REMOTE_NEW_SESSION_VISITS", 1) != 0;
    impl->hotProtect = envU64("HY4_REMOTE_HOT_PROTECT", 1) != 0;
    impl->hotMs = envU64("HY4_REMOTE_HOT_MS", 45000);
    impl->chainWindow = static_cast<uint32_t>(envU64("HY4_REMOTE_CHAIN_WINDOW", 16));
    impl->failAfterState = envU64("HY4_REMOTE_FAIL_AFTER_STATE", 1) != 0;
    impl->marginalSacrifice = envU64("HY4_REMOTE_MARGINAL_SACRIFICE", 1) != 0;
    impl->cheapDeferred = envU64("HY4_REMOTE_CHEAP_DEFERRED", 1) != 0;
    impl->refetchMs = envU64("HY4_REMOTE_REFETCH_MS", 120000);
    impl->hotHoldMs = envU64("HY4_REMOTE_HOT_HOLD_MS", 300000);
    impl->visitPrefetchOn = envU64("HY4_REMOTE_VISIT_PREFETCH", 1) != 0;
    impl->visitPrefetchStreams = static_cast<uint32_t>(envU64("HY4_REMOTE_VISIT_PREFETCH_STREAMS", 4));
    impl->visitPrefetchMargin = envU64("HY4_REMOTE_VISIT_MARGIN_BYTES", std::max<uint64_t>(256ull << 20, impl->budget / 8));
    if (!std::getenv("HY4_REMOTE_PREDICT_FRACTION")) impl->predictFraction = 0.5;
    if (const char *v = std::getenv("HY4_REMOTE_PREDICT_FRACTION")) impl->predictFraction = std::atof(v);
    if (const char *v = std::getenv("HY4_REMOTE_DOWN_MBS")) impl->downMBs = std::atof(v);
    if (const char *v = std::getenv("HY4_REMOTE_LATENCY_S")) impl->latencyS = std::atof(v);
    if (const char *v = std::getenv("HY4_REMOTE_PREFILL_CURVE"); v && *v) {
      std::vector<std::pair<double, double>> c{{0, 0}};
      std::string spec = v;
      size_t pos = 0;
      while (pos < spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        const size_t colon = item.find(':');
        if (colon != std::string::npos) c.emplace_back(std::atof(item.substr(0, colon).c_str()), std::atof(item.substr(colon + 1).c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
      if (c.size() >= 3) impl->curve = c;
    }
    if (const char *logPath = std::getenv("HY4_REMOTE_LOG"); logPath && *logPath)
      impl->log = std::fopen(logPath, "a");
    impl->sock = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socketPath, sizeof addr.sun_path - 1);
    if (impl->sock < 0 || ::connect(impl->sock, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) {
      std::fprintf(stderr, "remote tier: cannot connect to %s: %s\n", socketPath, std::strerror(errno));
      std::abort();
    }
    auto *t = new RemoteTier(impl);
    impl->reader = std::thread([impl] { impl->runReader(); });
    impl->manager = std::thread([impl] { impl->runManager(); });
    impl->stats = std::thread([impl] { impl->runStats(); });
    impl->reader.detach();
    impl->manager.detach();
    impl->stats.detach();
    impl->event("{\"ev\":\"start\",\"budget\":" + std::to_string(impl->budget) +
                ",\"chain_aware\":" + std::to_string(impl->chainAware) + ",\"anchor_tokens\":" +
                std::to_string(impl->anchorTokens) + ",\"idle_ms\":" + std::to_string(impl->idleMs) +
                ",\"prefetch\":" + std::to_string(impl->prefetch) + "}");
    return t;
  }();
  return tier;
}

uint32_t RemoteTier::registerFile(const std::string &name, int descriptor, uint64_t slotBytes) {
  std::lock_guard lock(impl_->mutex);
  File f;
  f.name = name;
  f.fd = descriptor;
  f.slotBytes = slotBytes;
  // KV pages are small: a segment packs many; a state is one object.
  f.perSegment = slotBytes < (8ull << 20) ? impl_->kvSegmentSlots : 1;
  f.isState = name.rfind("state", 0) == 0;
  impl_->files.push_back(std::move(f));
  const auto id = static_cast<uint32_t>(impl_->files.size() - 1);
  if (name.rfind("kv", 0) == 0) impl_->kvFile = id;
  if (name.rfind("state", 0) == 0) impl_->stateFile = id;
  impl_->event("{\"ev\":\"file\",\"id\":" + std::to_string(id) + ",\"name\":\"" + name +
               "\",\"slot_bytes\":" + std::to_string(slotBytes) + "}");
  return id;
}

void RemoteTier::written(uint32_t file, uint32_t index, uint64_t gen, uint64_t storedBytes) noexcept {
  std::lock_guard lock(impl_->mutex);
  File &f = impl_->files[file];
  if (f.slots.size() <= index) f.slots.resize(index + 1);
  if (f.slots[index].res != Res::Free) impl_->leave(f, index);
  SlotState &s = f.slots[index];
  s = SlotState{};
  s.gen = gen;
  s.bytes = storedBytes;
  s.used = ++impl_->tick;
  s.order = ++impl_->writeOrder;
  s.writtenAt = Clock::now();
  s.usedAt = s.writtenAt;
  impl_->lastIo = s.writtenAt;
  impl_->enter(f, index, Res::Local);
  if (auto it = impl_->earlyLabels.find({file, index}); it != impl_->earlyLabels.end()) {
    if (it->second.first == gen) impl_->applyLabel(file, index, it->second.second.data(), it->second.second.size());
    impl_->earlyLabels.erase(it);
  }
  impl_->work.notify_one();
}

void RemoteTier::labeled(uint32_t file, uint32_t index, uint64_t gen, const std::byte *data, size_t bytes) noexcept {
  std::lock_guard lock(impl_->mutex);
  File &f = impl_->files[file];
  if (index < f.slots.size() && f.slots[index].gen == gen && f.slots[index].res != Res::Free)
    impl_->applyLabel(file, index, data, bytes);
  else
    impl_->earlyLabels[{file, index}] = {gen, std::vector<std::byte>(data, data + bytes)};
}

void RemoteTier::freed(uint32_t file, uint32_t index, uint64_t gen) noexcept {
  std::lock_guard lock(impl_->mutex);
  File &f = impl_->files[file];
  if (f.slots.size() <= index) return;
  SlotState &s = f.slots[index];
  if (s.res == Res::Free || s.gen != gen) return;
  impl_->leave(f, index);
  impl_->unlinkBlock(file, s);
  s = SlotState{};
}

bool RemoteTier::acquire(uint32_t file, uint32_t index, uint64_t gen) noexcept {
  std::unique_lock lock(impl_->mutex);
  impl_->lastIo = Clock::now();
  File &f = impl_->files[file];
  if (f.slots.size() <= index || f.slots[index].res == Res::Free || f.slots[index].gen != gen) {
    ++impl_->untrackedReads;
    return true;
  }
  if (file == impl_->stateFile && f.slots[index].labeled) {
    const SlotState &s0 = f.slots[index];
    impl_->restoreTarget = s0.block;
    impl_->restoreTargetAt = Clock::now();
    static const char *names[] = {"free", "local", "uploading", "synced", "remote", "fetching", "lost"};
    impl_->event("{\"ev\":\"state_read\",\"block\":" + std::to_string(s0.block) + ",\"tokens\":" +
                 std::to_string(s0.tokens) + ",\"res\":\"" + names[static_cast<int>(s0.res)] +
                 "\",\"session\":" + std::to_string(impl_->rootOf(s0.block)) + ",\"predicted\":" +
                 std::to_string(impl_->predictedNext) + "}");
  }
  // A restore through a lost block cannot succeed: fail its state (and any
  // remote page of it) before waiting on a single fetch, so the engine falls
  // back to a shallower state, or recomputes, at once.
  // Never for a state: failing it leaves its chain's blocks in the engine's
  // graph as copies on disk, so a recompute links its new state to the same
  // broken chain and fails again. The engine drops a block (and all below
  // it) only when a read of the block itself fails: so the lost block's own
  // read fails, and a remote page with a lost block above it, or between it
  // and the restore's target, fails before any fetch (the restore would
  // fail there anyway).
  if (impl_->chainAware && f.slots[index].labeled && file == impl_->kvFile) {
    const SlotState &s0 = f.slots[index];
    // (Not blocks above it: a restore reads root first, so those are read
    // already or still in RAM, where a lost disk copy does not matter.)
    if (s0.res == Res::Remote && impl_->pathBroken(s0.block)) {
      ++impl_->failFast;
      ++impl_->lostReads;
      return false;
    }
    if (s0.res == Res::Remote && impl_->afterFailedState(s0.block)) {
      ++impl_->failedStateReads;
      return false;
    }
  }
  const auto start = Clock::now();
  bool waited = false;
  for (;;) {
    SlotState &s = f.slots[index];
    if (s.gen != gen || s.res == Res::Free) return true;
    switch (s.res) {
    case Res::Local:
    case Res::Uploading:
    case Res::Synced:
      ++s.pins;
      impl_->touch(f, index);
      // Read: a fetched copy needs no more protection than any other.
      s.landedAt = {};
      if (file == impl_->stateFile && s.labeled) {
        impl_->stateOkBlock = s.block;
        impl_->stateOkAt = Clock::now();
        impl_->noteStateRead(impl_->rootOf(s.block), s.tokens);
      }
      if (file == impl_->stateFile && s.labeled && impl_->chainAware) {
        impl_->active(s.block, false, 0, s.tokens);
        impl_->readahead(s.block);
      }
      if (waited)
        impl_->fetchWaitUs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count());
      return true;
    case Res::Lost: {
      // Punched before its upload landed, but its bytes are in the upload's
      // staging file on this volume: copy them back now (an upload on a slow
      // link can take minutes). Failing that, wait briefly for the upload.
      auto it = impl_->segments.find(s.seg);
      if (s.captured && it != impl_->segments.end() && it->second.state == SegState::Uploading &&
          impl_->restoreFromStaging(f, index, s.seg)) {
        ++impl_->stagingRecoveries;
        break;
      }
      if (s.captured && it != impl_->segments.end() &&
          (it->second.state == SegState::Uploading || it->second.state == SegState::Reading) &&
          Clock::now() - start < std::chrono::seconds(2)) {
        if (!waited) ++impl_->waitedForUpload;
        waited = true;
        impl_->changed.wait_for(lock, std::chrono::milliseconds(200));
        break;
      }
      ++impl_->lostReads;
      if (file == impl_->stateFile && s.labeled) impl_->stateFailed(s.block);
      return false;
    }
    case Res::Remote: {
      const uint64_t seq = s.seg;
      if (file == impl_->stateFile && s.labeled && impl_->chainAware &&
          !impl_->worthFetching(s.block, s.tokens, s.bytes)) {
        impl_->stateFailed(s.block);
        return false;  // the engine falls back to a shallower state
      }
      // The first remote page of a restore: the rest of its chain must fit
      // in what the budget can give, or the fetch thrashes. Failing it keeps
      // the local prefix; the engine recomputes from here.
      if (file == impl_->kvFile && s.labeled && impl_->chainAware && impl_->decide &&
          !impl_->inChainRun(seq)) {
        uint32_t endDepth = 0;
        const uint64_t down = impl_->remoteDown(s.block, &endDepth);
        if (down > impl_->fetchRoom()) {
          ++impl_->declinedRoom;
          return false;
        }
        // Fetch or recompute, for a chain whose state is local: the remote
        // pages at the measured link against what failing this read costs.
        // Failing drops this block and everything below it, local pages
        // too, so the restore recomputes from here to its end (the target's
        // depth), not just the remote pages' tokens. A slow link recomputes
        // rather than waits.
        auto b = impl_->blocks.find(s.block);
        const uint32_t depth = b != impl_->blocks.end() ? b->second.depth : 0;
        if (depth && down) {
          const double tokens = static_cast<double>(down) / static_cast<double>(f.slotBytes) * 32.0;
          const double end = std::max<double>(endDepth, depth + tokens);
          const double fetchS = impl_->latencyS + static_cast<double>(down) / (std::max(0.5, impl_->downMBs) * 1e6);
          const double recomputeS = impl_->prefillAt(end) - impl_->prefillAt(depth);
          // A margin for the estimate: a long fetch on a slow link is the
          // one whose time is least certain, and a wrong fetch is slower
          // than recompute, which the tier must never be.
          if (fetchS * impl_->fetchMargin > recomputeS) {
            ++impl_->declinedSlow;
            impl_->event("{\"ev\":\"decline_kv\",\"depth\":" + std::to_string(depth) + ",\"remote\":" +
                         std::to_string(down) + ",\"fetch_s\":" + std::to_string(fetchS) + ",\"recompute_s\":" +
                         std::to_string(recomputeS) + "}");
            return false;
          }
        }
      }
      impl_->requestFetch(seq, true);
      if (impl_->chainAware && s.labeled) {
        // A state's restore reads its block's chain; a KV page's, the chain
        // above it. Ask for all of it at once.
        impl_->fetchChain(file == impl_->stateFile ? s.block : s.parent);
        // Once per run of the chain: a page whose segment an earlier walk
        // already asked for needs no walk of its own.
        if (file == impl_->kvFile && !impl_->inChainRun(seq)) impl_->fetchChainDown(s.block);
        // A page of a queued segment the restore reached before the window
        // did: the window moves up to it.
        if (impl_->chainQueued.count(seq)) {
          impl_->chainQueued.erase(seq);
          impl_->chainQueue.erase(std::remove(impl_->chainQueue.begin(), impl_->chainQueue.end(), seq),
                                  impl_->chainQueue.end());
        }
      }
      // Blind prefetch: the next segments of the same file in upload order.
      uint64_t asked = 0;
      for (auto it = impl_->segments.upper_bound(seq);
           it != impl_->segments.end() && asked < impl_->prefetch; ++it) {
        if (it->second.file != file) continue;
        if (it->second.state == SegState::Remote) { impl_->requestFetch(it->first, false); ++asked; }
        else if (it->second.state == SegState::Fetching) ++asked;
      }
      [[fallthrough]];
    }
    case Res::Fetching:
      if (s.res == Res::Fetching) {
        auto it = impl_->segments.find(s.seg);
        if (it != impl_->segments.end()) impl_->requestFetch(s.seg, true);
      }
      waited = true;
      impl_->changed.wait(lock);
      break;
    case Res::Free:
      return true;
    }
  }
}

void RemoteTier::release(uint32_t file, uint32_t index) noexcept {
  std::lock_guard lock(impl_->mutex);
  File &f = impl_->files[file];
  if (f.slots.size() <= index) return;
  if (f.slots[index].pins) --f.slots[index].pins;
}

} // namespace splash::model
