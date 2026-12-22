#pragma once
#include "model/Model.hpp"
#include "model/SlotFile.hpp"
#include "metal/kernels/hy4/hy4_abi.h"

namespace splash::hy4 {

// All retained target information lives in the KV and index planes at
// page boundaries. The next n-gram uses the admitted request's token ids.
// The position in the state slot also checks that the restored page and
// the state have the same boundary before the lane can run.
static_assert(kv::kPageTokens%HY4_INDEX_GROUP==0);
struct Boundary final : CompositeState,StateReservation {
    using File=model::SlotFile;
    uint32_t position;
    std::shared_ptr<File> file;
    std::shared_ptr<File::Slot> slot;
    explicit Boundary(uint32_t n,std::shared_ptr<File> f={},std::shared_ptr<File::Slot> s={});
    // Promotion retains the same logical footprint. SlotFile accounts for disk padding.
    uint64_t bytes() const noexcept override {return sizeof(Boundary);}
    uint64_t residentBytes() const noexcept override {return slot?0:sizeof(Boundary);}
    bool writable() const noexcept override {return file && !slot;}
    bool canOffload(bool inUse) const noexcept override {return writable() && file->takesWrite(inUse);}
    void label(std::vector<std::byte> data) const override;
    std::unique_ptr<StateOffload> offload(std::function<void()> done) const override;
    std::unique_ptr<StateOffload> persist(std::function<void()> done) const override {
        return offload(std::move(done));
    }
    std::unique_ptr<StateRestore> load(std::function<void()> done) const;
    static std::shared_ptr<const CompositeState> adopt(std::shared_ptr<File>,uint32_t,const model::SlotRecord &);
};
}
