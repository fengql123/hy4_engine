#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace splash::model {

// A remote tier below the persistent slot files.
//
// With HY4_REMOTE_SOCKET set, the engine runs with a large disk budget and
// this layer keeps at most HY4_REMOTE_LOCAL_BYTES of slot payloads on the
// local volume: slots are uploaded through a sidecar (the socket) in
// segments, an uploaded slot's local blocks are punched when the local
// budget needs room, and a read of a punched slot fetches its segment back
// first. A slot punched before its upload landed is lost: its reads fail,
// which the cache treats as a miss. Without the variable every hook is a
// no-op and instance() is null.
class RemoteTier {
public:
  static RemoteTier *instance() noexcept;
  static constexpr uint32_t kNoFile = UINT32_MAX;

  // A persistent slot file as it opens (fresh: no adopted slots).
  uint32_t registerFile(const std::string &name, int descriptor, uint64_t slotBytes);
  // A write of slot `index` landed: `gen` names its bytes (Slot::id), and
  // `storedBytes` is what the write stored (whole host pages).
  void written(uint32_t file, uint32_t index, uint64_t gen, uint64_t storedBytes) noexcept;
  // The slot is freed; its index may be written again afterwards.
  void freed(uint32_t file, uint32_t index, uint64_t gen) noexcept;
  // The slot's persistent label (engine/DiskLabels.hpp): a KV block's id and
  // parent, or a state's block and boundary; may come before written().
  void labeled(uint32_t file, uint32_t index, uint64_t gen, const std::byte *data, size_t bytes) noexcept;
  // Before reading slot `index` holding write `gen`: true once its bytes are
  // local, fetching them first if they are remote, and pinned there until
  // release(); false when they are lost.
  bool acquire(uint32_t file, uint32_t index, uint64_t gen) noexcept;
  void release(uint32_t file, uint32_t index) noexcept;

  struct Impl;

private:
  explicit RemoteTier(Impl *impl) : impl_(impl) {}
  Impl *impl_;
};

// Pins a slot for the duration of a read.
class RemotePin final {
public:
  RemotePin(uint32_t file, uint32_t index, uint64_t gen) noexcept
      : file_(file), index_(index) {
    RemoteTier *tier = file == RemoteTier::kNoFile ? nullptr : RemoteTier::instance();
    ok_ = !tier || tier->acquire(file, index, gen);
    held_ = tier && ok_;
  }
  ~RemotePin() {
    if (held_)
      RemoteTier::instance()->release(file_, index_);
  }
  RemotePin(const RemotePin &) = delete;
  RemotePin &operator=(const RemotePin &) = delete;
  [[nodiscard]] bool ok() const noexcept { return ok_; }

private:
  uint32_t file_;
  uint32_t index_;
  bool ok_ = true;
  bool held_ = false;
};

} // namespace splash::model
