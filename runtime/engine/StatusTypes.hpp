#pragma once
#include "ops/PagedKv.hpp"
#include "model/RopeScaling.hpp"
#include <string>

namespace splash::engine {
// The status wire schema retains the upstream split counters. F4s leaves them off.
struct AneFfnSnapshot {
  // Off: the start left the GPU alone; Split: the split serves; Stopped: it
  // stopped while serving, and the GPU runs alone until the engine restarts.
  enum class State : uint8_t { Off, Split, Stopped };
  State state = State::Off;
  // The start's outcome (AneFfnOutcome), or why the split stopped.
  std::string reason;
  // The split's share and least chunk rows; 0 when off.
  double share = 0.0;
  uint32_t minimumRows = 0;
  // What it ran (ops::AneFfn::Served).
  uint64_t commands = 0, evaluations = 0;
  double aneMilliseconds = 0.0;
};

// What /status reports of the loaded model, the build and the KV pages.
// Both digests are SHA-256 in lowercase hex.
struct RuntimeCacheIdentity {
  // The combined manifest of every model the runtime loaded.
  std::string modelLayoutSha256;
  std::string buildId;
  kv::Layout kvLayout;
  // The target's RoPE scaling, which every key the KV pages hold went
  // through.
  model::RopeScaling ropeScaling;
  // The target model's manifest.
  std::string targetModelSha256;
};
}
