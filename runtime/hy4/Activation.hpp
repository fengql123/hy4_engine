#pragma once
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include "device/WeightPolicy.hpp"

namespace splash::hy4 {
// Select a complete arithmetic contract before loading any Metal units.
inline bool p1Arithmetic() {
    static const bool use=[] {
        const auto *value=std::getenv("HY4_ARITHMETIC");
        if (!value || std::string_view(value)=="p1i") return true;
        if (std::string_view(value)=="splash") return false;
        throw std::invalid_argument("expected HY4_ARITHMETIC=p1i or splash");
    }();
    return use;
}
inline uint32_t mixThreads() {
    static const uint32_t width=[] {
        const auto *value=std::getenv("HY4_MIX_THREADS");
        if (!value || std::string_view(value)=="1024") return 1024;
        if (std::string_view(value)=="512") return 512;
        if (std::string_view(value)=="256") return 256;
        throw std::invalid_argument("invalid HY4_MIX_THREADS");
    }();
    return width;
}
// One choice for the whole process. KV pages, index storage, packed
// products and immutable checkpoint tensors retain their own data types.
inline bool fullPrecision() {
    if (p1Arithmetic()) return true;
    static const bool enabled=[]{
        auto value=std::getenv("HY4_F32");
        return !value || std::string_view(value)=="1";
    }();
    return enabled;
}
inline uint32_t activationBytes() {return fullPrecision()?4:2;}
inline std::string_view projectionMode() {
    const auto *value=std::getenv("HY4_MLA_TILES");
    std::string_view mode=value?value:(p1Arithmetic()?"0":"1");
    if (mode=="0" || mode=="1" || mode=="absorb" || mode=="expand") return mode;
    if ((mode=="matrix" || mode=="core" || mode=="wide" || mode=="ref" || mode=="edge") && p1Arithmetic()) return mode;
    throw std::invalid_argument("unsupported HY4_MLA_TILES");
}
// The KV page format (kv::Format) for the whole process: HY4_KV_FORMAT=int8 (the Splash fork's Format::Int8,
// hy4_kv_int8; the default, unset) or bf16 (the A/B switch: today's BF16 pages and kernels).
inline bool kvInt8() {
    static const bool use=[] {
        const auto *e=std::getenv("HY4_KV_FORMAT");
        if (!e || std::string_view(e)=="int8") return true;
        if (std::string_view(e)=="bf16") return false;
        throw std::invalid_argument("expected HY4_KV_FORMAT=int8 or bf16");
    }();
    return use;
}
// What a page keeps of the layers no window bounds once it left every window (kv::PageForm::Slim): 4-bit codes
// (kernels/hy4/kv_pack.h; those layers' K/V in a rotated basis throughout), the default with INT8 pages, or with
// HY4_KV_OLD=int8 the page's INT8 as it is.
inline bool kvPack4() {
    static const bool use=[] {
        const auto *e=std::getenv("HY4_KV_OLD");
        if (!e) return kvInt8();
        if (std::string_view(e)=="int8") return false;
        if (std::string_view(e)!="pack4") throw std::invalid_argument("expected HY4_KV_OLD=int8 or pack4");
        if (!kvInt8()) throw std::invalid_argument("HY4_KV_OLD=pack4 packs INT8 pages");
        return true;
    }();
    return use;
}
// Benchmark-only check: BF16 pages holding the INT8 format's dequantised values (hy4_kv_int8_dq).
inline bool kvQdq() {
    static const bool use=[]{const auto *e=std::getenv("HY4_KV_QDQ"); return e && std::string_view(e)=="1";}();
    return use && !kvInt8();
}
// The suffix of the kernels that read KV pages of the process's format.
inline const char *kvSuffix() {return kvInt8()?"_q8":"";}
inline bool affineKv() {
    // HY4_KV_AFFINE=0 (check runs): BF16 pages without the 8-bit affine step, also under p1i.
    static const bool off=[]{const auto *e=std::getenv("HY4_KV_AFFINE"); return e && std::string_view(e)=="0";}();
    if (off) return false;
    if (p1Arithmetic()) return true;
    static const bool use=[] {
        const auto *e=std::getenv("HY4_KV8");
        return e && std::string_view(e)=="1";
    }();
    return use;
}
// The strip threshold controls matrix kernel selection. The scratch
// capacity limits how many rows of the enclosing prompt share one load.
inline uint32_t tileCapacity(metal::WeightPolicy policy) {
    if (auto value=std::getenv("HY4_PREFILL_TILE")) {
        if (std::string_view(value)=="128") return 128;
        if (std::string_view(value)=="256") return 256;
        if (std::string_view(value)=="512") return 512;
        throw std::invalid_argument("unsupported HY4_PREFILL_TILE");
    }
    return policy.prefillRows;
}
}
