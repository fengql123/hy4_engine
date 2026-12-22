#pragma once
// Only linked in the benchmark. One process owns one measured decode request.
#include "store/Staging.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <vector>
#include <cmath>
#include <unordered_map>

namespace splash::benchmark::reads {
using namespace prefetch;
using Clock=std::chrono::steady_clock;
using Count=unsigned long long;
inline std::atomic<Count> step{0};
inline std::atomic<Count> concurrent{0};
inline std::mutex fitLock;
struct Fit {
    Count n=0;
    double x=0,y=0,xx=0,xy=0,yy=0;
    void add(double mb,double ms) {
        ++n; x+=mb; y+=ms; xx+=mb*mb; xy+=mb*ms; yy+=ms*ms;
    }
};
inline Fit fit;
inline std::vector<double> idle;
inline Count issued=0, early=0, complete=0, readyRecords=0, same=0, later=0, epoch=0;
struct Stamp { Count step,ready; };
// Stream mutex protects all stamps. Reuse a place's entry only at a new issue.
inline std::unordered_map<const Place::Piece *,Stamp> stamps;
inline void issue(const Place::Piece *piece,bool sure) {
    auto n=step.load();
    stamps[piece]={n,0};
    if (!n) return;
    issued+=piece->bytes;
    if (sure) early+=piece->bytes;
}
inline void landed(const Place::Piece *piece) { stamps.at(piece).ready=epoch; }
inline void consume(const Place &place) {
    auto n=step.load();
    if (!n) return;
    auto &r=place.record;
    size_t ready=0;
    for (auto &piece:place.pieces) if (piece.ahead) {
        auto it=stamps.find(&piece);
        if (it==stamps.end() || !it->second.step) continue;
        uint64_t from=place.base+piece.offset;
        auto bytes=std::min(from+piece.bytes,r.offset+r.bytes)-std::max(from,r.offset);
        if (it->second.ready<epoch) ready+=bytes;
        (it->second.step==n?same:later)+=bytes;
    }
    if (ready==r.bytes) {complete+=ready; ++readyRecords;}
}

// Low bits count outstanding transfers. High bits count starts so even a
// competing transfer that finished during this record excludes the sample.
struct Transfer {
    static constexpr Count start=(1ull<<32)+1;
    Count entry=0;
    Clock::time_point begin;
    void open() {
        if (entry || !step.load()) return;
        entry=concurrent.fetch_add(start)+start;
        begin=Clock::now();
    }
    void close(size_t bytes=0) {
        if (!entry) return;
        auto end=Clock::now();
        auto last=concurrent.fetch_sub(1);
        if (bytes && last==entry && (entry&0xffffffffu)==1) {
            double ms=std::chrono::duration<double,std::milli>(end-begin).count();
            std::lock_guard guard(fitLock);
            fit.add(bytes*1e-6,ms);
        }
        entry=0;
    }
    ~Transfer(){close();}
};
inline void report() {
    std::sort(idle.begin(),idle.end());
    auto q=[](double f){return idle.empty()?0.:idle.at(size_t(std::ceil(idle.size()*f))-1);};
    std::printf("MEASURED windows n %zu median %.9f p90 %.9f\n",idle.size(),q(0.5),q(0.90));
    std::printf("MEASURED router issued %llu early %llu complete %llu full %llu same %llu later %llu unused %llu\n",
        issued,early,complete,readyRecords,same,later,issued-same-later);
    std::printf("MEASURED fit n %llu x %.12g y %.12g xx %.12g xy %.12g yy %.12g\n",
        fit.n,fit.x,fit.y,fit.xx,fit.xy,fit.yy);
}
}
