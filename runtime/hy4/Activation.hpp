#pragma once
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include "device/WeightPolicy.hpp"

namespace splash::hy4 {
inline constexpr uint32_t activationBytes() {return 4;}
// What a page keeps of the layers no window bounds once it left every window (kv::PageForm::Slim): 4-bit codes
// (kernels/hy4/kv_pack.h; those layers' K/V in a rotated basis throughout), the default with INT8 pages, or with
// HY4_KV_OLD=int8 the page's INT8 as it is.
inline bool kvPack4() {
    static const bool use=[] {
        const auto *e=std::getenv("HY4_KV_OLD");
        if (!e) return true;
        if (std::string_view(e)=="int8") return false;
        if (std::string_view(e)!="pack4") throw std::invalid_argument("expected HY4_KV_OLD=int8 or pack4");
        return true;
    }();
    return use;
}
// The strip threshold controls matrix kernel selection. The scratch
// capacity limits how many rows of the enclosing prompt share one load.
inline uint32_t tileCapacity(metal::WeightPolicy policy) {
    return policy.prefillRows;
}
}
