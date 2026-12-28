#pragma once

#include "device/DeviceCapabilities.hpp"
#include "device/KernelTable.hpp"
#include <algorithm>
#include <array>
#include <optional>
#include <cstdlib>
#include <string_view>
#include <stdexcept>
#include <string>

namespace splash::metal {

struct ExpertProgram {
  uint32_t layer, hidden;
  std::string definitions;
};
struct ExpertTile {
  bool direct, narrow, shortProduct;
  uint32_t group, bins;
  std::array<uint32_t,4> constants;
};
struct RouterTile {
  std::string function;
  uint32_t rows, columns, threads, splits=0;
};
struct TrunkTile {
  std::string function;
  uint32_t rows, width, splits, columnGroups;
  bool fused;
};

// Scheduling chunks and tile lengths are independent. These choices
// describe one dispatch inside a chunk. K, N and codes come from the file.
struct WeightPolicy {
  uint32_t narrowEarly, narrowLate, stripRows, fusedColumns;
  uint32_t projectionTile,prefillRows;
  struct ProjectionPolicy {
    uint32_t matrixEdge, linearEdge, shortKeys;
    // Above eight rows, pad absorb to a multiple of four unless six or eight
    // already divides the row count. Pad expand to an even count. Extra rows
    // touch only their own scratch, so attention, KV writes and acceptance
    // still see just the live rows.
    uint32_t padded(uint32_t rows,uint32_t capacity,bool expand) const {
      if (rows<=8) return rows;
      const uint32_t to=expand ? (rows+1)/2*2 : rows%6==0 || rows%8==0 ? rows : (rows+3)/4*4;
      return to<=capacity ? to : rows;
    }
    uint32_t batch(uint32_t rows,bool expand) const {
      if (rows>8) {
        if (expand) return rows%4==0 ? 4 : rows%2==0 ? 2 : 0;
        return rows%8==0 ? 8 : rows%6==0 ? 6 : rows%4==0 ? 4 : 0;
      }
      if (rows!=4 && rows!=6 && rows!=8) return 0;
      return expand ? (rows%4==0 ? 4 : 2) : std::min(8u,rows);
    }
  } projection{};
  uint32_t splitAttentionRows=8;
  // A 9-32-row matrix trunk tile covers up to trunkTail rows past
  // its last 8-row block as t_xmma's vector tail (live rows only), in a
  // height rounded up to trunkStep; past trunkTail it rounds up to the next
  // 8 rows.
  // MEASURED: a tail of 1-2 rows is cheaper than an 8-row block,
  // 3-4 rows about break even or slower, 5-6 rows clearly slower.
  static constexpr uint32_t trunkStep=2, trunkTail=2;
  static constexpr uint32_t trunkChains=18;
  static constexpr uint32_t kvbRows=8;
  static uint32_t kvbHeight(uint32_t rows) { return rows<=8?8:rows<=16?16:rows<=24?24:32; }
  uint32_t trunkHeight(uint32_t rows) const {
    if (rows<=8) return 8;
    if (rows>32) return 32;
    const uint32_t step=trunkStep, tail=rows%8;
    if (tail==0 || tail>trunkTail) return (rows+7)/8*8;
    return (rows+step-1)/step*step;
  }
  static bool packedKV(uint32_t rows) { return rows>=1 && rows<=kvbRows; }
  bool matrixVerify(uint32_t k,uint32_t n,uint32_t rows) const {
    if (rows==7) {
      if ((k==1024 && n>=8192) || (k==1536 && n==3072) || (k==3072 && n==1536) ||
          (k==3072 && (n==8192 || n==16384)) || (n==3072 && (k==8192 || k==16384))) return true;
    }
    if (rows==6 || rows==8) {
      if (k==1024 && n>=8192) return true;
      if ((k==1536 && n==3072) || (k==3072 && n==1536)) return true;
      if (rows==6 && k==3072 && n>=8192) return true;
    }
    return rows==8 && uint64_t(k)*n>=8192*3072;
  }
  static WeightPolicy select(const DeviceCapabilities &device);
  std::string defines(uint32_t layer) const {
    std::string prefix;
    // Apple9, 512 rows. Early layers have one bin. Late layers retain
    // their two bins to preserve which visits use the scalar tail.
    if (prefillRows==512 && layer>1)
      prefix+=layer<18 ? "#define HY4CD_X32 8192u\n" : "#define HY4CD_X32 4096u\n";
    if (layer<18) return prefix+"#define HY4CD_X16 1\n";
    return prefix+"#define HY4CD_X15 "+(layer>=27 && layer<=37?"3\n":"4\n");
  }
  // The measured codes are 1 for the vector product and 2 for the
  // matrix product. Without a measurement the row threshold decides.
  uint32_t routerFrom=4;
  RouterTile router(uint32_t rows,uint32_t inputs,uint32_t outputs) const {
    if (!(outputs%16)) {
      const auto code=KernelTable::instance().choice(KernelTable::routerKey(inputs,outputs),rows);
      if (code==2 || (code!=1 && rows>=routerFrom)) {
        const uint32_t splits=rows<=64?8:rows<=128?4:3;
        const uint32_t height=rows%32==0?32:rows>16 && rows<=24?24:rows<=8?8:16;
        if (inputs%(128*splits)==0)
          return {"trunk/r10mma_"+std::to_string(height)+"_16",height,16,32,splits};
      }
    }
    // The last vector group guards its tail.
    const uint32_t group=rows<=1?1:rows<=2?2:4;
    return {"trunk/r_gemv_"+std::to_string(group)+"_2_4",group,8,128};
  }
  // the measured expert code for (layer group, rows): 1 narrow, 2 wide; 0 the rule below. Narrow needs
  // e_group's 256-slot window: at most 16 rows in the early layers (one bin), 64 in the late (up to 4 bins).
  int16_t expertChoice(uint32_t layer,uint32_t rows) const {
    const int16_t v=KernelTable::instance().choice(KernelTable::expertKey(KernelTable::expertGroup(layer)),rows);
    if (v==1 && rows>(layer<18?16u:64u)) return 0;
    return v==1 || v==2 ? v : int16_t(0);
  }
  ExpertTile expert(uint32_t layer,uint32_t rows) const {
    if (!rows || !layer) throw std::invalid_argument("empty expert tile");
    // Sushi strict assigns the first routed layer to the two-part down product.
    bool early=layer<18;
    // Sushi x14Cfg uses the wide down reduction at the first routed
    // layer even where the rest of the early layers keep two K parts.
    const int16_t code=expertChoice(layer,rows);
    bool firstMatrix=layer==1 && rows>12 && code!=1;
    bool narrow=code==1 ? true : code==2 ? false : !firstMatrix && rows<=(early?narrowEarly:narrowLate);
    // One top-k list contains no repeated expert, including in late layers.
    bool direct=rows==1, kil=narrow && !early;
    bool small=narrow || (early && !firstMatrix && rows<=64);
    // Late layers put small per-expert tails on a scalar dot. A wider
    // histogram would choose different rows for that summation order.
    uint32_t bins=!early && rows==512?2u:1u;
    // A late narrow product past 16 rows groups its slots in bins of
    // at most 256 (e_group's threadgroup).
    if (kil && rows>16) bins=rows<=32?2u:4u;
    return {direct,narrow,small,direct?1u:small?4u:8u,bins,
            {1,early && small?2u:1u,kil?4u:2u,uint32_t(kil)}};
  }
  // The most rows a prompt pass's tail of an expert leaves to the scalar product; more pad a tile of 8.
  static uint32_t tailRows(uint32_t layer) {return layer>=27 && layer<=37?3u:4u;}
  // Function constants of a prompt pass's expert kernels: whole inputs, SIMD groups a threadgroup, an item each.
  static constexpr std::array<uint32_t,4> passConstants{1,1,2,0};
  const char *product(const ExpertTile &t) const {
    return t.direct?"one":t.shortProduct?"short":"m8";
  }
  // t_gemvc reads and writes only the valid rows, while its split
  // scratch and prep geometry use the template's padded row count.
  uint32_t vectorRows(uint32_t rows) const {
    if (rows>8) return 16;
    return rows;
  }
  // Only large projections repay a separate input transform at verify widths.
  static bool stagedVector(uint32_t k,uint32_t n,uint32_t rows) {
    return rows>=4 && rows<=8 && (k>=8192 || (k==3072 && n>=8192 && n<=16384));
  }
  // the measured trunk code of this projection shape at `rows` (KernelTable TrunkVariant), 0 = the rule.
  int16_t trunkChoice(uint32_t k,uint32_t n,uint32_t block,uint32_t rows,bool readout,uint32_t rate) const {
    return KernelTable::instance().choice(KernelTable::trunkKey(k,n,block,readout,rate),rows);
  }
  TrunkTile trunk(uint32_t k,uint32_t n,uint32_t block,uint32_t rows,bool readout=false,uint32_t rate=0) const {
    if (!rows || !k || !n || !block) throw std::invalid_argument("empty trunk tile");
    if (const int16_t code=trunkChoice(k,n,block,rows,readout,rate))
      if (auto tile=trunkVariant(k,n,block,rows,readout,TrunkVariant::of(code))) return *tile;
    return trunkSeed(k,n,block,rows,readout);
  }
  // A GEMV split of k into `splits` parts has a chunk (Products.cpp vectorChunk) for `templateRows` rows.
  static bool vectorChunks(uint32_t k,uint32_t splits,uint32_t templateRows) {
    if (!splits || k%splits) return false;
    for (uint32_t c=128;c<=k/splits;c+=128)
      if ((k/splits)%c==0 && templateRows*c<=4096) return true;
    return false;
  }
  // the tile of one structural alternative (the kernels hy4cd_trunk.metal instantiates), or none where it
  // does not apply at this shape and row count.
  std::optional<TrunkTile> trunkVariant(uint32_t k,uint32_t n,uint32_t block,uint32_t rows,bool readout,
                                        TrunkVariant v) const {
    if (!rows || rows>=stripRows) return std::nullopt;
    if (v.kind==1 || v.kind==2) {
      const uint32_t r=vectorRows(rows);
      if (rows>16) return std::nullopt;
      if (v.kind==2) {
        if (readout || r<3 || r>8 || !vectorChunks(k,4,r)) return std::nullopt;
        return TrunkTile{"t_staged_"+std::to_string(r),1,32,4,std::min(block/32,rows>=5?4u:2u),false};
      }
      const uint32_t splits=readout || k%512?1:4;
      if (!vectorChunks(k,splits,r)) return std::nullopt;
      return TrunkTile{"t_gemvc_"+std::to_string(r)+"_2",1,32,splits,std::min(block/32,rows>=5 || readout?4u:2u),false};
    }
    if (v.kind!=3) return std::nullopt;
    uint32_t height;
    if (rows>32) height=32;
    else if (v.height==0) height=trunkHeight(rows);
    else {
      const uint32_t step=v.height==1?8:v.height==2?2:4;
      height=std::max(8u,(rows+step-1)/step*step);
    }
    // Keep the K partition in units of 32 outputs for reproducible sums.
    // The unrolled kernel covers half that width per group.
    const uint32_t width=32;
    uint32_t splits=1;
    if (v.splits) {
      splits=1u<<(v.splits-1);
      if (splits>8 || k%(splits*128)) return std::nullopt;
    } else {
      const uint32_t target=rows<=16?768:rows<=64?2048:rows==128?3072:4096;
      while (splits<8 && (n/width)*((rows+height-1)/height)*splits<target && k%(splits*256)==0) splits*=2;
    }
    std::string name="t_xmma_"+std::to_string(height);
    if (v.chains==0) {
      const uint32_t unroll=trunkChains%10==8 && height>16?4:trunkChains%10;
      if (height%8==0 && height<=32 && (k/(16*splits))%unroll==0)
        name="t_xmmb_"+std::to_string(height)+"_"+std::to_string(trunkChains/10)+"_"+std::to_string(unroll);
    } else if (v.chains>=2) {
      if (v.chains-2u>=kTrunkChains.size()) return std::nullopt;
      const auto [S,U]=kTrunkChains[v.chains-2];
      if (height%8 || height>32 || (U==8 && height>16) || (k/(16*splits))%U) return std::nullopt;
      name="t_xmmb_"+std::to_string(height)+"_"+std::to_string(S)+"_"+std::to_string(U);
    }
    return TrunkTile{name,height,name.starts_with("t_xmmb_")?16u:width,splits,1,false};
  }
  TrunkTile trunkSeed(uint32_t k,uint32_t n,uint32_t block,uint32_t rows,bool readout=false) const {
    if (!rows || !k || !n || !block) throw std::invalid_argument("empty trunk tile");
    if (rows<=8 && (readout || !matrixVerify(k,n,rows))) {
      if (!readout && stagedVector(k,n,rows))
        return {"t_staged_"+std::to_string(vectorRows(rows)),1,32,4,std::min(block/32,rows>=5?4u:2u),false};
      // Sushi's output vocabulary uses ordinary GEMV with no split reduction.
      uint32_t splits=readout || k%512?1:4;
      return {"t_gemvc_"+std::to_string(vectorRows(rows))+"_2",1,32,splits,
              std::min(block/32,rows>=5 || readout?4u:2u),false};
    }
    bool strip=rows>=stripRows && !(rows%64);
    uint32_t height=strip?(n<=1536?32:64):trunkHeight(rows);
    uint32_t width=strip?16:32, splits=1;
    uint32_t target=rows<=16?768:rows<=64?2048:rows==128?3072:4096;
    while (splits<8 && (n/width)*((rows+height-1)/height)*splits<target && k%(splits*256)==0) splits*=2;
    bool fused=strip && splits==1 && block==128 && n>=fusedColumns && n%128==0;
    auto name=fused?"tf16_64_16":std::string(strip?"t_strip_":"t_xmma_")+std::to_string(height);
    // Unroll 8 only up to 16 rows (registers); taller tiles unroll 4.
    const uint32_t unroll=trunkChains%10==8 && height>16?4:trunkChains%10;
    if (!fused && !strip && height%8==0 && height<=32 && (k/(16*splits))%unroll==0)
      name="t_xmmb_"+std::to_string(height)+"_"+std::to_string(trunkChains/10)+"_"+std::to_string(unroll);
    return {name,height,name.starts_with("t_xmmb_")?16u:width,splits,1,fused};
  }
};
} // namespace splash::metal
