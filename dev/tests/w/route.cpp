// The two routers of the expert layers. With no expert away, the one with the penalty gives the other's picks, order and weights bit for bit. With some
// away it takes the best of score less penalty, the lower number first among equals. And it sees what the end of a read says of an expert
// (ExpertStore::away) while the command that routes already runs.
#include "AwakeClock.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/kernels/hy4/hy4_abi.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace splash;
using U=uint32_t;
namespace {
constexpr U rows=8,experts=HY4_EXPERTS,top=HY4_TOP_K;
constexpr float scale=1.5f,penalty=.2f;
void require(bool ok,const char *what) {if (!ok) throw std::runtime_error(what);}
struct Router {
    metal::MetalBackend gpu;
    metal::MetalBuffer buffer(size_t n) {return gpu.allocateBuffer(n,metal::BufferStorage::Shared,"route");}
    template<class T> static T *at(const metal::MetalBuffer &b) {return static_cast<T *>(b.contents());}
    metal::MetalBuffer logits=buffer(rows*experts*4),bias=buffer(experts*4),away=buffer(experts*4);
    struct Out {metal::MetalBuffer chosen,weights,exact;};
    Out out() {return {buffer(rows*top*4),buffer(rows*top*4),buffer(rows*top*4)};}
    void plain(metal::CommandGraph &g,const Out &to) {
        g.add("hy4_route",{logits,bias,to.chosen,to.weights},Hy4RouteParams{rows,experts,top,scale},{rows,1,1},{experts,1,1});
    }
    void biased(metal::CommandGraph &g,const Out &to,const metal::MetalBuffer &marks) {
        g.add("hy4_route_bias",{logits,bias,to.chosen,to.weights,marks,to.exact},Hy4RouteBiasParams{rows,experts,top,scale,penalty},{rows,1,1},{experts,1,1});
    }
    void run(metal::CommandGraph &g) {static_cast<void>(gpu.submitCommandAsync(g.command()).wait());}
    static bool same(const metal::MetalBuffer &a,const metal::MetalBuffer &b) {return !std::memcmp(a.contents(),b.contents(),a.sizeBytes());}

    void draw(std::mt19937 &random,bool ties) {
        std::normal_distribution<float> normal(-2,2);
        for (U i=0;i<rows*experts;++i) at<float>(logits)[i]=ties ? float(int(random()%48)-24)/8 : normal(random);
        for (U e=0;e<experts;++e) at<float>(bias)[e]=ties ? 0 : normal(random)/50;
    }
    void agrees(std::mt19937 &random) {
        const auto a=out(),b=out();
        for (U round=0;round<40;++round) {
            draw(random,round%2);
            std::fill_n(at<U>(away),experts,0u);
            metal::CommandGraph g;
            plain(g,a);
            biased(g,b,away);
            run(g);
            require(same(a.chosen,b.chosen) && same(a.weights,b.weights) && same(a.chosen,b.exact),"the routers differ with no expert away");
        }
    }
    void prefers(std::mt19937 &random) {
        const auto a=out();
        U changed=0;
        for (U round=0;round<40;++round) {
            draw(random,round%2);
            for (U e=0;e<experts;++e) at<U>(away)[e]=random()%3==0;
            metal::CommandGraph g;
            biased(g,a,away);
            run(g);
            for (U r=0;r<rows;++r) {
                const float *x=at<float>(logits)+r*experts;
                const U *mark=at<U>(away),*got=at<U>(a.chosen)+r*top,*want=at<U>(a.exact)+r*top;
                const auto score=[&](U e) {return 1/(1+std::exp(-double(x[e])));};
                const auto worth=[&](U e) {return score(e)+at<float>(bias)[e]-(mark[e] ? double(penalty) : 0);};
                const auto alike=[&](U e,U f) {return x[e]==x[f] && mark[e]==mark[f] && at<float>(bias)[e]==at<float>(bias)[f];};
                std::vector<bool> taken(experts);
                double sum=0;
                for (U k=0;k<top;++k) {
                    require(got[k]<experts && !taken[got[k]],"a pick twice");
                    taken[got[k]]=true;
                    sum+=score(got[k]);
                    changed+=std::find(want,want+top,got[k])==want+top;
                    if (k) require(worth(got[k])<=worth(got[k-1])+1e-6 && (!alike(got[k],got[k-1]) || got[k]>got[k-1]),"picks out of order");
                }
                for (U e=0;e<experts;++e) if (!taken[e]) for (U k=0;k<top;++k)
                    require(worth(e)<=worth(got[k])+1e-6 && (!alike(e,got[k]) || e>got[k]),"a better expert was passed over");
                for (U k=0;k<top;++k)
                    require(std::abs(at<float>(a.weights)[r*top+k]-score(got[k])/sum*scale)<1e-5,"a pick's weight");
            }
        }
        require(changed,"the penalty changed no pick");
        std::printf("MEASURED picks changed by the penalty %u of %u\n",changed,40*rows*top);
    }
    // The marks change a while after the GPU began the command buffer whose last work reads them, as they do when a read ends.
    void seesReadsEnd(std::mt19937 &random) {
        const auto here=out(),gone=out(),busy=out(),got=out();
        const auto others=buffer(experts*4);
        std::fill_n(at<U>(others),experts,0u);
        draw(random,false);
        for (const U mark:{0u,1u}) {
            // Every second expert, so that the penalty has something to prefer.
            for (U e=0;e<experts;++e) at<U>(away)[e]=mark && e%2;
            metal::CommandGraph g;
            biased(g,mark ? gone : here,away);
            run(g);
        }
        require(!same(here.chosen,gone.chosen),"marks without effect");
        const auto started=gpu.newSharedEvent();
        U seen=0,valid=0,work=400;
        double least=1e9;
        for (U round=0;round<30;++round) {
            const bool lands=round%3;   // mostly an expert that arrives, at times one that leaves
            for (U e=0;e<experts;++e) at<U>(away)[e]=lands && e%2;
            metal::CommandGraph g;
            g.signal(started,round+1);
            for (U i=0;i<work;++i) biased(g,busy,others);
            biased(g,got,away);
            auto ticket=gpu.submitCommandAsync(g.command());
            while (started.value()<round+1) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            for (U e=0;e<experts;++e) __atomic_store_n(at<U>(away)+e,U(!lands && e%2),__ATOMIC_RELEASE);
            const double wrote=awakeMilliseconds();
            const auto timing=ticket.wait();
            const double left=1000*(timing.gpuBeginSeconds+timing.gpuSeconds)-wrote;
            if (left<.5) {work*=2; continue;}   // the router may have run before
            ++valid;
            least=std::min(least,left);
            seen+=same(got.chosen,lands ? here.chosen : gone.chosen);
        }
        std::printf("MEASURED marks written while the command ran: %u of %u seen, the GPU at work for %.2f ms or more after them\n",seen,valid,least);
        require(valid>=15,"the GPU was done too soon to tell");
        require(seen==valid,"a router did not see what the end of a read said");
    }
};
}
int main() try {
    Router test;
    std::mt19937 random(7);
    test.agrees(random);
    test.prefers(random);
    test.seesReadsEnd(random);
    std::puts("route PASS");
} catch (const std::exception &e) {
    std::fprintf(stderr,"route FAIL: %s\n",e.what());
    return 1;
}
