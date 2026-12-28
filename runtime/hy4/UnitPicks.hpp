#pragma once
#include "cpu/MatrixUnits.hpp"
#include "metal/CommandGraph.hpp"
#include <memory>
#include <optional>
#include <vector>

namespace splash::hy4 {

// Rows of a prompt pass's sparse layers on the processor's matrix units (cpu/MatrixUnits.hpp), beside the GPU: what all but the first rows attend,
// and the attention of the last ones, of as many as are done when the GPU has attended the others. A layer's steps come in the order given here.
class UnitPicks final {
public:
    UnitPicks(metal::MetalBackend &,std::shared_ptr<cpu::MatrixUnits>);
    ~UnitPicks();
    UnitPicks(const UnitPicks &)=delete;

    // The first row that chooses there and the first that attends there, both multiples of 32, where the pass's last row has so many groups before
    // its own and there is room for the attention of `most`. None: the GPU does it all.
    struct Share {uint32_t choose=0,attend=0;};
    [[nodiscard]] static std::optional<Share> share(uint32_t rows,uint32_t groups,uint32_t most);

    // The indexer's queries, shares and keys are there. The job's reports are set here.
    void choose(metal::CommandGraph &,cpu::MatrixUnits::Sparse);
    // The queries as latents and the tokens' pages are.
    void attend(metal::CommandGraph &) const;
    // Hold the GPU until the lists of the rows before `row` are there, one of the job's marks, or their weighted latents, one of its ends.
    void awaitLists(metal::CommandGraph &,uint32_t row) const;
    void awaitLatents(metal::CommandGraph &,uint32_t row) const;

private:
    struct State;
    const std::shared_ptr<State> state_;   // shared with the events' reports
    uint64_t layer_=0;                     // the number of the layer whose steps are added, among all so far
    std::vector<uint32_t> marks_,ends_;    // its job's
};

} // namespace splash::hy4
