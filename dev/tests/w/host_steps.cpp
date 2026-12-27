// A command in parts whose first part has a plain host step and whose second has the first awake ones: the check of the GPU's
// spin then passes in the middle of the command, whose runner must still find the counter that ends the spins.
#include "metal/MetalBackend.hpp"
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace splash;
int main() try {
    for (int round=0;round<5;++round) {
        metal::MetalBackend gpu;
        std::atomic<int> ran{0};
        const auto step=[&](metal::HostStepGpu how) {
            metal::EventStep s;
            s.kind=metal::EventStep::Kind::Host;
            s.gpu=how;
            s.work=[&ran] {++ran;};
            return s;
        };
        const std::vector<metal::EventStep> parts[]={{step(metal::HostStepGpu::Idle)},
            {step(metal::HostStepGpu::Awake),step(metal::HostStepGpu::Awake)},{step(metal::HostStepGpu::Awake)}};
        const auto from=gpu.allocateBuffer(1024,metal::BufferStorage::Shared,"from"),to=gpu.allocateBuffer(1024,metal::BufferStorage::Shared,"to");
        const uint32_t shape[4]={64,64,0,0};
        const std::vector<metal::ComputeDispatch> work{{"hy4_scatter",{{0,from},{1,to}},{{2,shape,sizeof(shape)}},{1,1,1},{64,1,1}}};
        size_t part=0;
        static_cast<void>(gpu.submitCommandPartsAsync([&] {return part<std::size(parts)?metal::Command{work,parts[part++]}:metal::Command{};}).wait());
        if (ran!=4) throw std::runtime_error("a host step did not run");
    }
    std::puts("host steps PASS");
} catch (const std::exception &e) {
    std::fprintf(stderr,"host steps FAIL: %s\n",e.what());
    return 1;
}
