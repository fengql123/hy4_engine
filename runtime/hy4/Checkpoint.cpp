#include "hy4/Checkpoint.hpp"

namespace splash::hy4 {
namespace {
using File=model::SlotFile;
struct Write final : StateOffload {
    std::shared_ptr<const CompositeState> copy;
    std::shared_ptr<File::Operation> io;
    ~Write() override {if (io && !io->ready()) io->drain();}
    bool ready() const noexcept override {return io->ready();}
    bool finish() override {return io->wait();}
    const std::shared_ptr<const CompositeState> &state() const noexcept override {return copy;}
};
struct Read final : StateRestore {
    std::shared_ptr<Boundary> copy;
    uint32_t actual{};
    std::shared_ptr<File::Operation> io;
    ~Read() override {if (io && !io->ready()) io->drain();}
    bool ready() const noexcept override {return io->ready();}
    bool finish() override {return io->wait() && copy->position==actual;}
    void cancel() noexcept override {io->cancel();}
    std::shared_ptr<const CompositeState> snapshot() override {return copy;}
};
}
Boundary::Boundary(uint32_t n,std::shared_ptr<File> f,std::shared_ptr<File::Slot> s)
    :position(n),file(std::move(f)),slot(std::move(s)) {
    if (!n || n%kv::kPageTokens) throw std::logic_error("unaligned Hy4 checkpoint");
}
void Boundary::label(std::vector<std::byte> data) const {
    if (slot) file->label(slot,std::move(data));
}
std::unique_ptr<StateOffload> Boundary::offload(std::function<void()> done) const {
    if (!writable()) return {};
    auto target=file->acquire(sizeof(position));
    if (!target) return {};
    auto ticket=std::make_unique<Write>();
    auto copy=std::make_shared<Boundary>(position,file,target);
    ticket->copy=copy;
    ticket->io=file->write(target,{std::as_bytes(std::span(&copy->position,1))},std::move(done));
    if (!ticket->io) return {};
    return ticket;
}
std::unique_ptr<StateRestore> Boundary::load(std::function<void()> done) const {
    if (!slot) return {};
    auto ticket=std::make_unique<Read>();
    ticket->copy=std::make_shared<Boundary>(position,file);
    ticket->io=file->read(slot,{std::as_writable_bytes(std::span(&ticket->actual,1))},std::move(done));
    return ticket;
}
std::shared_ptr<const CompositeState> Boundary::adopt(std::shared_ptr<File> file,uint32_t n,
                                                      const model::SlotRecord &record) {
    if (!n || n%kv::kPageTokens || record.payloadBytes!=sizeof(n)) return {};
    auto slot=file->adopt(record);
    if (!slot) return {};
    return std::make_shared<Boundary>(n,std::move(file),std::move(slot));
}
}
