// Row tile check: one layer's dense trunk products at 9..40 rows with the old
// trunk tile heights (HY4_TRUNK_STEP=8: 16/24/32) and the new ones (4 and 2).
// Same inputs, same weights; prints the largest absolute difference per
// matrix and row count (numbers only). usage: rowtile-test [layer] [maxrows]
#include "hy4/Activation.hpp"
#include "hy4/Runtime.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace w=splash::hy4;
using namespace splash;

int main(int argc,char **argv) try {
    const uint32_t layer=argc>1?std::stoul(argv[1]):5;
    const uint32_t maxRows=argc>2?std::stoul(argv[2]):32;
    const char *root=std::getenv("HY4_TEST_ROOT");
    if (!root) {std::fputs("set HY4_TEST_ROOT to the weights\n",stderr); return 2;}
    auto m=format::Manifest::load(root);
    metal::MetalBackend gpu;
    std::vector<metal::ExpertProgram> programs;
    for (auto &[i,l]:m.experts) programs.push_back({i,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs);
    auto tile=w::tileCapacity(metal::WeightPolicy::select(gpu.capabilities(),false));
    if (maxRows<9 || maxRows>tile) throw std::invalid_argument("row range");
    const std::vector<uint32_t> steps{8,4,2};
    std::vector<std::unique_ptr<w::Products>> products;
    for (auto s:steps) {
        setenv("HY4_TRUNK_STEP",std::to_string(s).c_str(),1);
        products.push_back(std::make_unique<w::Products>(gpu,m,tile));
    }
    const std::string tag=".layers."+std::to_string(layer)+".";
    uint32_t checked=0;
    double worst=0;
    for (auto &[name,a]:m.matrices) {
        if (name.find(tag)==std::string::npos || !a.n || a.readout || a.scaleGroup) continue;
        w::Projection p(gpu,a);
        auto x=gpu.allocateBuffer(4ull*maxRows*a.in,metal::BufferStorage::Shared,"rowtile x");
        auto *xv=static_cast<float *>(x.contents());
        uint64_t seed=0x726f7774ull^a.in^(uint64_t(a.out)<<20);
        for (uint64_t i=0;i<uint64_t(maxRows)*a.in;++i) {
            seed=seed*6364136223846793005ull+1442695040888963407ull;
            xv[i]=float(int32_t(seed>>40)-(1<<23))/float(1<<23);
        }
        std::vector<metal::MetalBuffer> y;
        for (size_t s=0;s<steps.size();++s)
            y.push_back(gpu.allocateBuffer(4ull*maxRows*a.out,metal::BufferStorage::Shared,"rowtile y"));
        for (uint32_t rows=9;rows<=maxRows;++rows) {
            for (size_t s=0;s<steps.size();++s) {
                std::fill_n(static_cast<float *>(y[s].contents()),uint64_t(maxRows)*a.out,NAN);
                metal::CommandGraph graph;
                products[s]->linear(graph,p,x,y[s],rows);
                (void)gpu.submitCommandAsync(graph.command()).wait();
            }
            const auto *ref=static_cast<const float *>(y[0].contents());
            double refMax=0;
            for (uint64_t i=0;i<uint64_t(rows)*a.out;++i) refMax=std::max(refMax,double(std::fabs(ref[i])));
            for (size_t s=1;s<steps.size();++s) {
                const auto *v=static_cast<const float *>(y[s].contents());
                double diff=0;
                uint64_t bad=0,unequal=0;
                for (uint64_t i=0;i<uint64_t(rows)*a.out;++i) {
                    if (!std::isfinite(v[i]) || !std::isfinite(ref[i])) { ++bad; continue; }
                    diff=std::max(diff,double(std::fabs(v[i]-ref[i])));
                    unequal+=v[i]!=ref[i];
                }
                worst=std::max(worst,bad?INFINITY:diff/std::max(refMax,1e-30));
                std::printf("MEASURED rowtile layer %u matrix %s k %u n %u rows %u step %u vs 8 maxabs %.6g refmax %.6g rel %.3g unequal %llu nonfinite %llu\n",
                            layer,name.c_str(),a.in,a.out,rows,steps[s],diff,refMax,diff/std::max(refMax,1e-30),
                            (unsigned long long)unequal,(unsigned long long)bad);
            }
        }
        ++checked;
    }
    std::printf("MEASURED rowtile matrices %u worst_rel %.3g\n",checked,worst);
    return checked?0:1;
} catch (const std::exception &e) {
    std::cerr<<"rowtile: "<<e.what()<<"\n";
    return 2;
}
