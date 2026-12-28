#pragma once
#include "cpu/MatrixUnits.hpp"
#include "hy4/Weights.hpp"
#include "metal/CommandGraph.hpp"
#include <memory>
#include <span>

namespace splash::hy4 {

// The token history of a prompt pass on the processor's matrix units (cpu/MatrixUnits.hpp). All but the step's last part depends on the tokens alone:
// the units do it ahead, while the pass's other jobs leave them idle, for one of the layers with token history after the other, and for a layer one of the
// command's blocks of rows after the other. A job begins once its rows are read and the GPU has used the results of the one before, whose place it takes.
class UnitHistory final {
public:
    UnitHistory(metal::MetalBackend &,const Weights &,std::shared_ptr<cpu::MatrixUnits>,uint32_t capacity);
    ~UnitHistory();
    UnitHistory(const UnitHistory &)=delete;

    // Before the reads for a command's blocks start, of so many rows each: ends what one that was given up has left.
    void begin(std::span<const uint32_t> rows);
    // From any thread: x [rows][16][96] of a block is there for the `index`th of the layers. None: it will not be, and the pass fails.
    void rowsRead(uint32_t index,uint32_t block,const uint16_t *x);
    // The layer's step: adds the gated values to the streams, half [rows][4][3072], of the rows with a mask.
    void add(metal::CommandGraph &,uint32_t index,uint32_t block,const metal::MetalBuffer &streams,const metal::MetalBuffer &mask) const;

private:
    struct State;
    const std::shared_ptr<cpu::MatrixUnits> units_;
    const std::shared_ptr<State> state_;   // shared with the job and the events' reports
    struct Layer {metal::MetalBuffer weights,scales,gamma;};
    std::vector<Layer> layers_;
    metal::MetalBuffer keys_,steps_,values_;
    uint32_t capacity_;
};

} // namespace splash::hy4
