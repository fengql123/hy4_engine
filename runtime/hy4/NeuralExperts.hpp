#pragma once
#include "ane/Queue.hpp"
#include "format/Manifest.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/kernels/hy4/hy4_abi.h"
#include "metal/kernels/hy4/neural_abi.h"
#include "store/ExpertStore.hpp"
#include <atomic>
#include <functional>
#include <map>
#include <span>

namespace splash::hy4 {

// The routed experts that most rows of a prompt pass picked, on the Neural Engine, beside the GPU's own products of the others (hy4/Products.hpp).
// It takes pieces, up to 128, 256 or 512 picks of an expert each, several of a size in one evaluation, a batch. Around them the GPU unpacks the
// matrices to whole numbers of 8 bits, prepares and rounds the inputs, computes the activation, and puts the outputs where those of its own
// products go (w/hy4cd_neural.metal, x_weights in w/hy4cd_experts.metal).
// The GPU works in groups of steps that run at once, a signal after each. The batches come in waves: wave w's inputs are made in group w, its
// hidden values in group w + kToDown, its outputs read in group w + kToOutputs. Several waves are under way, so the units need not wait for each
// other while the groups take equally long. The host chooses the pieces from the pass's picks alone: the same picks always go the same ways.
class NeuralExperts final {
public:
    using MetalBackend=metal::MetalBackend;
    using MetalBuffer=metal::MetalBuffer;
    using CommandGraph=metal::CommandGraph;
    using Point=ane::Queue::Point;
    static constexpr uint32_t kEach=2,kToDown=3,kToOutputs=6,kWaves=16,kGroups=kWaves+kToOutputs;

    // `idle`: shared memory that other steps leave alone while the experts run.
    NeuralExperts(MetalBackend &,const format::Manifest &,std::vector<MetalBuffer> idle);
    void load(AwakeClock::duration limit,const std::atomic<bool> &leave);   // as Neural's

    // Whether a pass of `rows` rows sends experts this way: fewer pick no expert often enough.
    static constexpr uint32_t kFewest=384;
    [[nodiscard]] bool takes(uint32_t rows) const {return loaded_.load() && rows>=kFewest && rows<=SPLASH_PREFILL_TOKEN_BUDGET && !queue_.retired();}
    [[nodiscard]] static constexpr uint32_t waves(uint32_t rows) {return std::clamp(2+rows/112,4u,kWaves);}
    [[nodiscard]] static constexpr uint32_t groups(uint32_t rows) {return waves(rows)+kToOutputs;}
    // The shared expert's products run beside the waves, a block of 512 rows at a time (`plan` leaves them the time): those with its gate and up, in
    // turn, the first kSharedFirst before the waves, while the units plan and route, the others from the end of group kShared on, one after each group;
    // then in gatedGroup() the GPU makes the inputs of its down product, whose blocks follow in the same way.
    static constexpr uint32_t kSharedFirst=4,kShared=1;
    [[nodiscard]] static constexpr uint32_t sharedBlocks(uint32_t rows) {return (rows+511)/512;}
    [[nodiscard]] static constexpr uint32_t gatedGroup(uint32_t rows) {return kShared+std::max(2*sharedBlocks(rows),kSharedFirst)-kSharedFirst+2;}
    [[nodiscard]] static constexpr bool sharedFits() {
        for (uint32_t r=kFewest;r<=SPLASH_PREFILL_TOKEN_BUDGET;++r) if (gatedGroup(r)+sharedBlocks(r)>waves(r)+kToDown) return false;
        return true;
    }
    [[nodiscard]] uint64_t bytes() const {return bytes_;}
    [[nodiscard]] bool settle() {return queue_.settle();}   // as Neural's
    [[nodiscard]] std::string reason() const {return queue_.reason();}
    void retire(std::string why) {queue_.retire(std::move(why));}
    bool restart() {return queue_.restart();}

    // The points of a layer's groups and batches: taken as its steps are encoded, and used by the host's plan once the picks are there.
    struct Points {
        uint32_t waves=0;
        std::vector<Point> groups;                                    // the ends of those that an evaluation waits for
        std::array<std::array<Point,kEach>,kWaves> gated{},down{};    // the ends of the batches' two evaluations
    };
    [[nodiscard]] std::shared_ptr<const Points> points(uint32_t rows);

    // On the host. `counts`: the picks of each expert that may go this way, from first[e] on in the pass's sorted picks (sorted()). `alone`: the
    // seconds the GPU's own products take for some picks of an expert; `others`: those that further units save the GPU in a second of theirs. Chooses the
    // pieces, writes the tables of their steps and queues the evaluations. taken: the picks of each expert that go this way, the first ones; seconds: the
    // GPU's in each group for them; beside: those of the evaluations that the Neural Engine can start as the group does.
    struct Share {
        std::array<uint32_t,HY4_EXPERTS> taken{};
        std::array<double,kGroups> seconds{},beside{};
    };
    [[nodiscard]] Share plan(const Points &,uint32_t layer,uint32_t rows,std::span<const uint32_t> counts,std::span<const uint32_t> first,
                             const std::function<double(uint32_t expert,uint32_t picks)> &alone,double others=0);
    [[nodiscard]] std::span<uint32_t> sorted() const {return {static_cast<uint32_t *>(sorted_.contents()),sorted_.sizeBytes()/4};}
    [[nodiscard]] std::vector<MetalBuffer> tables() const {return {sorted_,pieces_,grids_};}   // what the host writes

    // In group g: what it waits for, its steps, all of which may run at once, and its end. x: the rows' latents, float [rows][width]; out: half
    // [pick][width].
    void wait(CommandGraph &,const Points &,uint32_t group) const;
    void steps(CommandGraph &,const Points &,uint32_t group,uint32_t layer,const prefetch::LayerBuffers &,const MetalBuffer &x,const MetalBuffer &out) const;
    static void end(CommandGraph &,const Points &,uint32_t group);

private:
    // The sizes of a piece, rows by hidden outputs, and how many make a batch.
    static constexpr std::array<uint32_t,3> kRows{128,256,512},kChannels{1024,1280,1536},kPieces{4,4,2};
    static constexpr uint32_t kMostPieces=4,kMostRows=1024;
    enum Step : uint32_t {GatedWeights,Inputs,Activation,DownWeights,Outputs,kSteps};
    struct Slot {MetalBuffer weights,inputs,sums;};
    using Bindings=std::array<std::array<ane::Program::Binding,kChannels.size()>,kRows.size()>;
    struct Class {float unit=0,middle=0;};

    MetalBuffer pieces(uint32_t wave,uint32_t batch) const;
    MetalBuffer scales(bool down,uint32_t wave,uint32_t batch) const;   // of the rows of a batch's inputs
    MetalBuffer grid(uint32_t wave,uint32_t batch,Step step,uint64_t &offset) const;
    static uint32_t slot(uint32_t wave,uint32_t batch,uint32_t waves) {return wave%waves*kEach+batch;}
    void bind(bool down);

    MetalBackend &backend_;
    ane::Queue queue_;
    std::map<uint32_t,std::vector<Class>> classes_;                 // of each layer's experts
    std::map<uint32_t,std::vector<uint32_t>> channels_;
    std::array<Slot,kToDown*kEach> gated_;                          // of the last waves: gate and up
    std::array<Slot,(kToOutputs-kToDown)*kEach> down_;
    std::array<std::unique_ptr<ane::Program>,2> programs_;          // gate and up; down
    std::array<std::vector<Bindings>,2> bindings_;                  // of each slot
    uint32_t ends_=0;
    std::array<std::array<uint32_t,kEach>,kWaves> gatedEvents_{},downEvents_{};
    MetalBuffer sorted_,pieces_,grids_;
    MetalBuffer scales_;   // each wave its own: a group writes the next wave's while it reads the last one's, whose slot this wave takes over
    uint64_t bytes_=0;
    std::atomic<bool> loaded_{false};
};

} // namespace splash::hy4
