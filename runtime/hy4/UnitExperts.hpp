#pragma once
#include "ane/Queue.hpp"
#include "cpu/MatrixUnits.hpp"
#include "format/Manifest.hpp"
#include "metal/kernels/hy4/hy4_abi.h"
#include "store/ExpertStore.hpp"
#include <functional>
#include <map>
#include <memory>

namespace splash::hy4 {

// Routed experts of a prompt pass on the processor's matrix units (cpu/MatrixUnits.hpp), beside the GPU's products of the others and the Neural
// Engine's (hy4/NeuralExperts.hpp). The GPU says when the rows' latents are there, and before it adds up the rows' experts it waits for the units'
// outputs, which lie where its own do.
class UnitExperts final {
public:
    using Point=ane::Queue::Point;
    [[nodiscard]] static bool available() {return cpu::MatrixUnits::available();}
    UnitExperts(metal::MetalBackend &,const format::Manifest &,std::shared_ptr<cpu::MatrixUnits>);
    ~UnitExperts();

    static constexpr uint32_t kFewest=64;   // rows of a pass
    [[nodiscard]] static bool takes(uint32_t rows) {return rows>=kFewest;}
    // The GPU's seconds that the units save in one of theirs, about.
    static constexpr double kSaves=.5;
    bool wake();   // 20 ms ahead of a pass's first job or more; whether they were awake
    // A layer's points: the GPU raises `ready` once the latents are there; `done` is raised in any case.
    struct Points {Point ready,done;};
    [[nodiscard]] Points points();

    // On the host, whose experts are resident: gives the units experts with all their picks but the first taken[e], which go another way, for as long as
    // the GPU's part, `gpu` seconds so far, takes longer, and counts them in `taken`. The job starts at points.ready. `sorted`: the pass's picks by
    // expert, counts[e] from first[e] on; `alone`: the GPU's seconds for some picks of an expert; latents [row][width], out [pick][width].
    void plan(const Points &,const prefetch::ExpertStore &,uint32_t layer,std::span<const uint32_t> counts,std::span<const uint32_t> first,
              std::span<const uint32_t> sorted,std::array<uint32_t,HY4_EXPERTS> &taken,double gpu,
              const std::function<double(uint32_t expert,uint32_t picks)> &alone,const float *latents,_Float16 *out);

private:
    struct State;
    std::shared_ptr<State> state_;   // shared with the events' reports
    struct Kind {uint32_t channels=0,code=0;};
    std::map<uint32_t,std::vector<Kind>> kinds_;   // of each layer's experts
};

} // namespace splash::hy4
