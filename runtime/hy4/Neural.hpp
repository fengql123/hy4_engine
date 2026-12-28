#pragma once
#include "ane/Queue.hpp"
#include "cpu/MatrixUnits.hpp"
#include "hy4/Weights.hpp"
#include "metal/kernels/hy4/neural_abi.h"
#include <algorithm>
#include <atomic>
#include <map>
#include <optional>
#include <span>

namespace splash::hy4 {

// The products of a prompt pass's rows with the matrices of fixed weights on the Neural Engine, and the GPU's steps around them
// (kernels/w/hy4cd_neural.metal). It multiplies whole numbers of 8 bits: the GPU unpacks a layer's matrices to them, into regions that the
// next layer's take over, and rounds the rows' inputs with a step for each row and matrix. A product then takes these steps, in a command's
// order: inputs (GPU), ready (the GPU says that they are there), run (Neural Engine), wait (the GPU, for its sums), and the step that makes
// of the sums what the pass goes on with. The processor's matrix units can run parts of a product too, from and to the same memory and to the same
// bits.
class Neural final {
public:
    // A layer's matrices; from SharedGate on its feed-forward block's, the last three of one without experts.
    enum Role : uint32_t {QueryA,KeyA,Gate,QueryB,KeyB,Output,SharedGate,SharedUp,RoutedDown,SharedDown,RoutedUp,DenseGate,DenseUp,DenseDown,kRoles};
    using Point=ane::Queue::Point;
    // Rows of a block, the blocks of a pass (its rows', and those of the tokens before them), and the blocks of kv_b's sums there is memory for.
    static constexpr uint32_t kBlock=512,kBlocks=SPLASH_PREFILL_TOKEN_BUDGET/kBlock+2,kKeySums=3;
    static constexpr uint32_t kFewest=160;   // rows of a pass
    // In a pass of fewer rows the GPU would wait for the Neural Engine for more than a seventh of the time, and macOS would lower its clock, by up to
    // a half: see occupy().
    static constexpr uint32_t kIdle=768;
    // A part of a pass's rows, which one product takes: from `first` on, a multiple of kBlock, `rows` of the `whole`. The products of KeyB, Output and
    // a dense feed-forward block take a block at a time, KeyB's of any tokens.
    struct Part {
        uint32_t first=0,rows=0,whole=0;
        Part(uint32_t rows) : rows(rows),whole(rows) {}
        Part(uint32_t first,uint32_t rows,uint32_t whole) : first(first),rows(rows),whole(whole) {}
    };
    // `rows` rows in parts of `most`.
    static std::vector<Part> parts(uint32_t rows,uint32_t most=kBlock) {
        std::vector<Part> all;
        for (uint32_t at=0;at<rows;at+=most) all.emplace_back(at,std::min(most,rows-at),rows);
        return all;
    }

    // `gates` and `queries` are shared memory for a pass's widest rows in half precision each: the gates' sums, then the output product's
    // inputs; the queries, and later that product's sums.
    Neural(MetalBackend &,const Weights &,MetalBuffer gates,MetalBuffer queries,MetalBuffer more);
    // Compiles and loads the programs, which takes seconds: on any thread, once. takes() says no until it is done.
    void load(AwakeClock::duration limit,const std::atomic<bool> &leave);

    // Whether `rows` rows go this way. Fewer are faster on the GPU, and the processor's matrix units, alone.
    [[nodiscard]] bool takes(uint32_t rows) const {return loaded_.load() && rows>=kFewest && rows<=kRows.back() && !queue_.retired();}
    [[nodiscard]] uint64_t bytes() const {return bytes_;}
    // Once a pass's commands have ended: whether all its products ran. If not, its results are worthless, and no later pass goes this way.
    [[nodiscard]] bool settle() {return queue_.settle();}
    [[nodiscard]] std::string reason() const {return queue_.reason();}
    void retire(std::string why) {queue_.retire(std::move(why));}
    bool restart() {return queue_.restart();}   // after the pass was done again

    // Matrices of a layer into their regions, unless they are there. No product with the matrix that had one may still run.
    void unpack(CommandGraph &,uint32_t layer,std::initializer_list<Role> roles);
    // The regions of an attention's matrices but the output's, side by side: other steps may write there once its products are done, after forget().
    [[nodiscard]] MetalBuffer lent() const {return backend_.view(room_,weights_[QueryA].at,weights_[Output].at-weights_[QueryA].at);}
    // The places of KeyB's sums that no other product's share: free during an attention that has none.
    [[nodiscard]] MetalBuffer idleKeys() const {return place(sums_[KeyB],0,(kKeySums-1)*sums_[KeyB].bytes);}
    // Whether the gates' further sums lie behind all rows' first: where the last layer's experts' outputs do until all of them are summed.
    [[nodiscard]] bool behindGates(uint32_t layer) const {return 4ull*kRows.back()*product(layer,Gate).form.outputs<=gates_.sizeBytes();}
    void forget() {for (uint32_t r=QueryA;r<Output;++r) held_[r]=UINT32_MAX;}

    // The inputs of up to three products of the same rows, x [rows][inputs]: half where they are a branch's, else float. This and all steps below
    // take the memory of the part's rows.
    void inputs(CommandGraph &,uint32_t layer,const MetalBuffer &x,const Part &,std::initializer_list<Role> roles);
    // What a branch gives for a part's rows: the sums of a product of a layer, or of two that add up.
    struct Sums {uint32_t layer; Role role; std::optional<Role> other; Part part;};
    // rows() of these, the update of the rows' streams with them, the next branch's inputs, and inputs() of those, in one step. `streams`: the
    // memory for the update (n_between's buffers from `after` to `y`). The next branch's inputs themselves stay only if `keep` says so.
    void between(CommandGraph &,const Sums &from,const std::vector<MetalBuffer> &streams,const Hy4AdvanceParams &,uint32_t layer,const Part &,
                 std::initializer_list<Role> roles,bool keep);
    // Those of SharedDown from the sums of SharedGate and SharedUp.
    void gatedInputs(CommandGraph &,uint32_t layer,uint32_t rows);
    // Those of a block of Output from the sums of Gate and the heads' outputs before their gates, half [rows][heads][256]. They take the place of its
    // gates' sums. All products of the first factors are done and read.
    void mixedInputs(CommandGraph &,uint32_t layer,const Part &,const MetalBuffer &values);
    // Those of a block of DenseDown from the sums of DenseGate and DenseUp; `room`: kBlock x their width halves. The matrices of a dense
    // feed-forward block take the place of its attention's: DenseGate and DenseUp once all products but Output are done, DenseDown after that too.
    void denseInputs(CommandGraph &,uint32_t layer,const Part &,const MetalBuffer &room);

    // Signals that all steps before are done; what a product waits for.
    Point ready(CommandGraph &);
    // The product of a part's inputs, once `after` are reached. A block of KeyB leaves its sums in place block % kKeySums. The Neural Engine takes of
    // the evaluations that may start the one that got ready first. To keep it about to the order of these calls, each also waits for the last but
    // one given before it; it would stand idle for about 0.15 ms after the end of the last one.
    void run(uint32_t layer,Role role,const Part &,std::vector<Point> after);
    // A product's evaluations, each of which gives some of the outputs, or the sums over some of the inputs; one of them alone.
    [[nodiscard]] uint32_t evaluations(uint32_t layer,Role role) const {const Product &p=product(layer,role); return p.units()*p.parts();}
    void run(uint32_t layer,Role role,const Part &,uint32_t evaluation,std::vector<Point> after);
    // Evaluations for the processor, one after the other once `after` are reached.
    struct Share {Role role; Part part; uint32_t evaluation;};
    void lendUnits(std::shared_ptr<cpu::MatrixUnits> units) {units_=std::move(units);}
    [[nodiscard]] bool hasUnits() const {return bool(units_);}
    void runOnUnits(uint32_t layer,std::span<const Share>,std::vector<Point> after);
    // Holds the command until all of a product's evaluations are done for the block from `first` on; `last` is the point at which the last is.
    void wait(CommandGraph &,Role role,uint32_t first=0) const;
    // Keeps the GPU at work, on nothing, for about as long as the Neural Engine takes for so many evaluations of a part of a product.
    void occupy(CommandGraph &,uint32_t layer,Role role,const Part &,uint32_t evaluations) const;
    // Where the last evaluation of the block's part ends.
    [[nodiscard]] Point end(Role role,uint32_t first=0) const {return waits_[role][first/kBlock].back();}
    [[nodiscard]] Point last(Role role,uint32_t first=0) const {return waits_[role][first/kBlock].back();}

    // The results: y [rows][outputs], half where they are a branch's, else float; the queries in the memory of the Queries, turned to their
    // positions (win_turn), or as window.metal takes them, with their factors in `back` (win_pair); and a block's keys and values in its rings.
    void rows(CommandGraph &,uint32_t layer,Role role,const MetalBuffer &y,const Part &) const;
    void queries(CommandGraph &,uint32_t layer,const Part &,const MetalBuffer &positions,const MetalBuffer &frequencies,bool turned,
                 const MetalBuffer &back={}) const;
    void keys(CommandGraph &,uint32_t layer,const Part &,const Products::Ring &ring) const;

private:
    // Of the programs: a block's rows, the fewer the less time they take, or those of a pass of several requests.
    static constexpr std::array<uint32_t,6> kRows{128,256,384,512,1024,2048};
    static constexpr uint32_t kUnits=4,kSteps=kRoles*kRows.back()*kUnits+kBlocks*kBlock;   // the steps of all products' inputs
    // How a matrix is multiplied: evaluations of at most `most` `inputs` by `outputs`, whose inputs come in segments. The Neural Engine keeps its best
    // rate to 8,192 of either (16,384 outputs of few inputs), and to 2,048 inputs in a product, whose sums the program adds up.
    struct Form {
        uint32_t inputs=0,segment=0,outputs=0;
        auto operator<=>(const Form &) const=default;
        static Form of(const format::Matrix &a,uint32_t most);
        uint32_t segments() const {return inputs/segment;}
    };
    struct Product {                       // a matrix of a layer
        const Projection *matrix=nullptr;
        Form form;
        float scale=0,unit=0;              // of its code's values to whole numbers, and what a sum of theirs stands for
        uint32_t units() const {return matrix->matrix->in/form.inputs;}
        uint32_t parts() const {return matrix->matrix->out/form.outputs;}
    };
    struct Region {uint64_t at=0,bytes=0;};
    struct Key {uint32_t role,first,capacity,size;Form form;uint32_t evaluations; auto operator<=>(const Key &) const=default;};

    const Product &product(uint32_t layer,Role role) const {return layers_[layer][role];}
    static uint32_t sizeFor(uint32_t rows);
    MetalBuffer place(const Region &r,uint64_t offset,uint64_t bytes) const {return backend_.view(room_,r.at+offset,bytes);}
    // A product's inputs lie as [segments][capacity][segment] bytes, its sums as [units][parts][capacity][outputs] halves: memory for the whole pass's
    // rows, in which a part has its own, or for a block alone.
    static bool byBlock(Role role) {return role==KeyB || role==Output || role>=DenseGate;}
    static uint32_t capacity(Role role,const Part &p) {return byBlock(role) ? kBlock : std::max(kBlock,kRows[sizeFor(p.whole)]);}
    // The memory for all segments, units and parts from the part's first row in the first of them on.
    MetalBuffer inputPlace(const Product &p,Role role,const Part &) const;
    MetalBuffer sumPlace(const Product &p,Role role,const Part &,uint32_t evaluation=0) const;
    // A step for a row's inputs; [rows][units] of a product of several whose sums rows() reads.
    MetalBuffer steps(Role role,uint32_t first=0,uint32_t units=1) const;
    const std::vector<ane::Program::Binding> &bindings(const Product &p,Role role,const Part &);
    // The scales, the places and the steps of the inputs of up to three products, behind `buffers`.
    void addInputs(std::vector<MetalBuffer> &buffers,uint32_t layer,const Part &,std::initializer_list<Role> roles) const;
    // Where an evaluation of a part ends: noted for the blocks it covers.
    void note(Role role,const Part &,uint32_t evaluation,uint32_t evaluations,const Point &);

    MetalBackend &backend_;
    ane::Queue queue_;
    std::vector<std::array<Product,kRoles>> layers_;
    std::vector<Form> forms_;                              // first those of the products that take more than a block
    size_t whole_=0;                                       // how many these are
    uint64_t bytes_=0;
    std::array<std::unique_ptr<ane::Program>,kRows.size()> programs_;
    std::atomic<bool> loaded_{false};
    MetalBuffer room_,gates_,queries_;
    MetalBuffer more_;                                     // a window layer's gates' sums over the second half of their inputs, as gates_ those over the first
    std::array<Region,kRoles> weights_{},inputs_{},sums_{};
    Region steps_;
    std::array<uint32_t,kRoles> held_;                     // whose matrix a role's region holds: a layer
    std::map<Key,std::vector<ane::Program::Binding>> bindings_;
    uint32_t ready_=0;
    std::array<std::optional<Point>,2> lately_{};          // the ends of the last two evaluations given
    std::array<std::array<std::vector<uint32_t>,kBlocks>,kRoles> events_;   // one an evaluation of the product of a role's part, by its first block
    std::array<std::array<std::vector<Point>,kBlocks>,kRoles> waits_;       // an evaluation's end each, for every block
    std::shared_ptr<cpu::MatrixUnits> units_;
    std::array<std::array<std::vector<Point>,kBlocks>,kRoles> unitEnds_;    // the last given to the processor: events of its own
};

} // namespace splash::hy4
