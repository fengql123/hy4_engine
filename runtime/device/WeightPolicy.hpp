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
  bool integerPrefill;
  uint32_t narrowEarly, narrowLate, stripRows, fusedColumns;
  uint32_t absorbRows,expandRows;
  uint32_t routerThreshold,routerShort,projectionTile,prefillRows;
  bool matrixRouter=false,gatherBlocks=false,sharedMix=false;
  struct ProjectionPolicy {
    uint32_t matrixEdge, linearEdge, shortKeys;
    bool reuseKV;
    // R12: past 8 rows (several lanes' verify rows) the batched absorb and
    // expand cover every row count their batches divide, not only 16; the
    // others fell back to one dispatch row at a time. Up to 8 rows unchanged.
    bool wideBatch=true;
    // R12: past 8 rows a row count no batch divides runs the batched absorb
    // and expand on a few more rows: absorb up to a multiple of 4 (unless 6
    // or 8 divides), expand up to an even count. Rows are independent and
    // row-major; an extra row reads and writes only its own scratch row,
    // which no later dispatch reads, so attention, the KV write and
    // acceptance see the real rows only.
    bool padOdd=true;
    uint32_t padded(uint32_t rows,uint32_t capacity,bool expand) const {
      if (!reuseKV || !wideBatch || !padOdd || rows<=8) return rows;
      const uint32_t to=expand ? (rows+1)/2*2 : rows%6==0 || rows%8==0 ? rows : (rows+3)/4*4;
      return to<=capacity ? to : rows;
    }
    uint32_t batch(uint32_t rows,bool expand) const {
      if (!reuseKV) return 0;
      if (rows>8 && wideBatch) {
        if (expand) return rows%4==0 ? 4 : rows%2==0 ? 2 : 0;
        return rows%8==0 ? 8 : rows%6==0 ? 6 : rows%4==0 ? 4 : 0;
      }
      if (rows!=4 && rows!=6 && rows!=8 && rows!=16) return 0;
      return expand ? (rows%4==0 ? 4 : 2) : std::min(8u,rows);
    }
  } projection{};
  bool pairFragments=false,foldExpert=false,fixedStripSplits=false;
  bool exactOddRows=false;
  bool matrixIndex=false;
  bool directKV=false,verifyMatrix=false,verifyByShape=false;
  uint32_t splitAttentionRows=8;
  // R11: 9-16-row decode passes keep the vector trunk (the 16-row GEMV,
  // live rows only) instead of the matrix tiles.
  bool wideVector=false;
  // R12: a 33-64-row matrix trunk in one 64-row tile (one read of the
  // weights) instead of two 32-row tiles.
  bool tallTrunk=false;
  // a 9-32-row matrix trunk tile covers up to trunkTail rows past
  // its last 8-row block as t_xmma's vector tail (live rows only), in a
  // height rounded up to trunkStep; past trunkTail it rounds up to the next
  // 8 rows as before. HY4_TRUNK_STEP=8 restores the 16/24/32-row tiles.
  // MEASURED: a tail of 1-2 rows is cheaper than an 8-row block,
  // 3-4 rows about break even or slower, 5-6 rows clearly slower.
  uint32_t trunkStep=2, trunkTail=2;
  // TRUNK: a matrix trunk tile of at most 16 rows splits K into any
  // divisor of k/128 (not only 1/2/4/8 dividing k/256), the smallest that
  // gives at least trunkGroups threadgroups (most 32 splits).
  // HY4_TRUNK_TG=N; 0 (default) keeps the power-of-two rule.
  uint32_t trunkGroups=0;
  // TRUNK: matrix trunk tiles of 8/16/24/32 rows run t_xmmb_R_S_U (S
  // accumulator sets, K loop unrolled U tiles, loads first) instead of
  // t_xmma_R. HY4_TRUNK_CHAINS=SU (12, 14, 18, 21, 22, 42, 24); default 18
  // (bit-identical at 8 and 16 rows in the bench); 0 restores t_xmma.
  uint32_t trunkChains=18;
  // decode passes of at least kvbRows rows run the kv_b key and value
  // products as t_kvb_mma (packed tiles read once for up to 32 rows, 8x8
  // simdgroup products) instead of t_kvb_R (<= 8 rows) or the bf16 copy
  // (9+ rows, read once per 4-8 rows). HY4_KVB_ROWS=N; default 8; 0 restores the older dispatches.
  uint32_t kvbRows=8;  // 8 (was 16): with kvbFrag 1, t_kvb_mmd beats kvb_product at 8 rows (4.18 vs 5.47 ms)
  // t_kvb_mma at heights 8 / 16 runs as t_kvb_mmd (weights decoded in fragment layout, no shuffles; key
  // bit-identical, value as the transposed product with the same products and order: bit-identical). HY4_KVB_FRAG=0/1.
  uint32_t kvbFrag=1;
  static uint32_t kvbHeight(uint32_t rows) { return rows<=8?8:rows<=16?16:rows<=24?24:32; }
  uint32_t trunkHeight(uint32_t rows) const {
    if (rows<=8) return 8;
    if (rows>32) return 32;
    const uint32_t want=trunkStep;
    const uint32_t step=want==2 || want==4 ? want : 8, tail=rows%8;
    if (step==8 || tail==0 || tail>trunkTail) return (rows+7)/8*8;
    return (rows+step-1)/step*step;
  }
  static bool packedKV(uint32_t rows) {
    return rows==1 || rows==2 || rows==4 || rows==8 || (rows>=5 && rows<=7);
  }
  bool matrixVerify(uint32_t k,uint32_t n,uint32_t rows) const {
    if (!verifyMatrix) return false;
    if (verifyByShape && rows==7) {
      if ((k==1024 && n>=8192) || (k==1536 && n==3072) || (k==3072 && n==1536) ||
          (k==3072 && (n==8192 || n==16384)) || (n==3072 && (k==8192 || k==16384))) return true;
    }
    if (verifyByShape && (rows==6 || rows==8)) {
      if (k==1024 && n>=8192) return true;
      if ((k==1536 && n==3072) || (k==3072 && n==1536)) return true;
      if (rows==6 && k==3072 && n>=8192) return true;
    }
    return rows==8 && uint64_t(k)*n>=8192*3072;
  }
  static WeightPolicy select(const DeviceCapabilities &device,bool enableInteger);
  std::string defines(uint32_t layer) const {
    std::string prefix="#define F4S_ADDRESSED 1\n#define HY4CD_X14 1\n#define HY4CD_X9 1\n";
    if (integerPrefill) prefix+="#define F4S_INTEGER 1\n";
    // Apple9, 512 rows. Early layers have one bin. Late layers retain
    // their two bins to preserve which visits use the scalar tail.
    if (prefillRows==512 && matrixRouter && !integerPrefill && !pairFragments && layer>1)
      prefix+=layer<18 ? "#define HY4CD_X32 8192u\n" : "#define HY4CD_X32 4096u\n";
    if (layer<18 && pairFragments) return prefix+"#define HY4CD_X16 2\n";
    if (layer<18) return prefix+"#define HY4CD_X16 1\n";
    return prefix+"#define HY4CD_X15 "+(layer>=27 && layer<=37?"3\n":"4\n");
  }
  // first row count on the matrix router (r10mma, 8/16/24/32-row
  // tiles, rows past the live count guarded). 16 (routerThreshold) was the
  // previous choice (HY4_ROUTER_FROM=16 restores it): rows 5-15 then ran
  // r_gemv_8, one 8-row group after another. MEASURED (41 routers,
  // ms): r_gemv 0.31 / 0.35 / 0.54 at 1-3 rows against r10mma 0.53; rows
  // 4-8 0.77-1.38 against 0.53; rows 9-15 2.81-8.33 against 0.84-0.89.
  uint32_t routerFrom=4;
  uint32_t routerStart() const { return routerFrom; }
  // the measured router code for (inputs, outputs, rows): 1 r_gemv, 2 r10mma, 3 r_full; 0 the rule below.
  int16_t routerChoice(uint32_t rows,bool bf16,uint32_t inputs,uint32_t outputs) const {
    if (bf16) return 0;
    const int16_t v=KernelTable::instance().choice(KernelTable::routerKey(inputs,outputs),rows);
    if (v==2 && !(matrixRouter && !(outputs%16))) return 0;
    if (v==3 && rows%4) return 0;
    return v>=1 && v<=3 ? v : int16_t(0);
  }
  RouterTile router(uint32_t rows,bool bf16,uint32_t inputs,uint32_t outputs) const {
    const int16_t code=routerChoice(rows,bf16,inputs,outputs);
    if (code) return routerVariant(rows,inputs,outputs,code);
    return routerSeed(rows,bf16,inputs,outputs);
  }
  RouterTile routerVariant(uint32_t rows,uint32_t inputs,uint32_t,int16_t code) const {
    if (code==2) {
      const auto grid=fixedStripSplits?std::min(rows,stripRows):rows;
      const uint32_t splits=grid<=64?8:grid<=128?4:3;
      const uint32_t height=rows%32==0?32:rows>16 && rows<=24?24:rows<=8?8:16;
      if (inputs%(128*splits)==0)
        return {"trunk/r10mma_"+std::to_string(height)+"_16",height,16,32,splits};
    }
    if (code==3 && rows%4==0) {
      uint32_t group=rows<routerShort && rows%8==0?8:4;
      return {"trunk/r_full_"+std::to_string(group)+"_4_2",group,8,64};
    }
    uint32_t group=rows<=1?1:rows<=2?2:rows<=4?4:8;
    return {"trunk/r_gemv_"+std::to_string(group)+"_2_4",group,8,128};
  }
  RouterTile routerSeed(uint32_t rows,bool bf16,uint32_t inputs,uint32_t outputs) const {
    if (matrixRouter && !bf16 && rows>=routerStart() && !(outputs%16)) {
      // Match the fork's wide launch. The same complete reduction strip
      // needs the same sum order when restored from a prefix checkpoint.
      const auto grid=fixedStripSplits?std::min(rows,stripRows):rows;
      const uint32_t splits=grid<=64?8:grid<=128?4:3;
      const uint32_t height=rows%32==0?32:rows>16 && rows<=24?24:rows<=8?8:16;
      if (inputs%(128*splits)==0)
        return {"trunk/r10mma_"+std::to_string(height)+"_16",height,16,32,splits};
    }
    if (!bf16 && rows>=routerThreshold && rows%4==0) {
      uint32_t group=rows<routerShort && rows%8==0?8:4;
      return {"trunk/r_full_"+std::to_string(group)+"_4_2",group,8,64};
    }
    uint32_t group=rows<=1?1:rows<=2?2:rows<=4?4:8;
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
    bool firstMatrix=matrixRouter && layer==1 && rows>12 && code!=1;
    bool narrow=code==1 ? true : code==2 ? false : !firstMatrix && rows<=(early?narrowEarly:narrowLate);
    bool direct=early && rows==1, kil=narrow && !early;
    bool small=narrow || (early && !firstMatrix && (matrixRouter?rows<=64:rows==64));
    // Late layers put small per-expert tails on a scalar dot. A wider
    // histogram would choose different rows for that summation order.
    uint32_t bins=!early && rows==512?2u:1u;
    if (fixedStripSplits && !early && rows>stripRows && rows%stripRows==0)
      bins=rows/stripRows;
    // R11: a late narrow product past 16 rows groups its slots in bins of
    // at most 256 (e_group's threadgroup).
    if (kil && rows>16) bins=rows<=32?2u:4u;
    return {direct,narrow,small,direct?1u:small?4u:8u,bins,
            {1,early && small?2u:1u,kil?4u:2u,uint32_t(kil)}};
  }
  const char *product(const ExpertTile &t,uint32_t rows) const {
    return t.direct?"one":t.shortProduct?"short":integerPrefill && rows>=stripRows?"i8":"m8";
  }
  bool integerTile(bool byteGrid,uint32_t rows,uint32_t k,uint32_t n,uint32_t block,
                   uint32_t hidden,uint32_t widestGate) const {
    return integerPrefill && byteGrid && rows>=stripRows && !(rows%64) && block==128 &&
           k==hidden && n==widestGate && !(k%128) && !(n%128) && n>=fusedColumns;
  }
  // t_gemvc reads and writes only the valid rows, while its split
  // scratch and prep geometry use the template's padded row count.
  // Apple9 uses the actual number of live accumulators for every verify
  // width. Keep the existing padded dispatch on unmeasured GPU classes.
  uint32_t vectorRows(uint32_t rows) const {
    if (rows>8) return 16;
    if (exactOddRows) return rows;
    return rows==5 || rows==7 ? rows+1 : rows;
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
    if (rows>32) height=!tallTrunk?32:rows<=64?64:32;
    else if (v.height==0) height=trunkHeight(rows);
    else {
      const uint32_t step=v.height==1?8:v.height==2?2:4;
      height=std::max(8u,(rows+step-1)/step*step);
    }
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
      if (trunkChains && height%8==0 && height<=32 && (k/(16*splits))%unroll==0)
        name="t_xmmb_"+std::to_string(height)+"_"+std::to_string(trunkChains/10)+"_"+std::to_string(unroll);
    } else if (v.chains>=2) {
      if (v.chains-2u>=kTrunkChains.size()) return std::nullopt;
      const auto [S,U]=kTrunkChains[v.chains-2];
      if (height%8 || height>32 || (U==8 && height>16) || (k/(16*splits))%U) return std::nullopt;
      name="t_xmmb_"+std::to_string(height)+"_"+std::to_string(S)+"_"+std::to_string(U);
    }
    return TrunkTile{name,height,width,splits,1,false};
  }
  TrunkTile trunkSeed(uint32_t k,uint32_t n,uint32_t block,uint32_t rows,bool readout=false) const {
    if (!rows || !k || !n || !block) throw std::invalid_argument("empty trunk tile");
    if ((rows<=8 || (wideVector && rows<=16)) && (readout || !matrixVerify(k,n,rows))) {
      if (!readout && stagedVector(k,n,rows))
        return {"t_staged_"+std::to_string(vectorRows(rows)),1,32,4,std::min(block/32,rows>=5?4u:2u),false};
      // Sushi's output vocabulary uses ordinary GEMV with no split reduction.
      uint32_t splits=readout || k%512?1:4;
      return {"t_gemvc_"+std::to_string(vectorRows(rows))+"_2",1,32,splits,
              std::min(block/32,rows>=5 || readout?4u:2u),false};
    }
    bool strip=rows>=stripRows && !(rows%64);
    uint32_t height=strip?(n<=1536?32:64):rows<=32?trunkHeight(rows):!tallTrunk?32:rows<=64?64:32;
    uint32_t width=strip?16:32, splits=1;
    // The grid may span several full strips. Keep the original partition
    // along K when testing reuse independently of the summation order.
    uint32_t gridRows=fixedStripSplits && strip && rows%stripRows==0?stripRows:rows;
    uint32_t target=gridRows<=16?768:gridRows<=64?2048:gridRows==128?3072:4096;
    if (trunkGroups && !strip && gridRows<=16 && k%128==0) {
      const uint32_t units=k/128, columns=(n/width)*((gridRows+height-1)/height);
      for (uint32_t s=1;s<=units && s<=32;++s)
        if (units%s==0) { splits=s; if (columns*s>=trunkGroups) break; }
    } else
    while (splits<8 && (n/width)*((gridRows+height-1)/height)*splits<target && k%(splits*256)==0) splits*=2;
    bool fused=strip && splits==1 && block==128 && n>=fusedColumns && n%128==0;
    auto name=fused?"tf16_64_16":std::string(strip?"t_strip_":"t_xmma_")+std::to_string(height);
    // Unroll 8 only up to 16 rows (registers); taller tiles unroll 4.
    const uint32_t unroll=trunkChains%10==8 && height>16?4:trunkChains%10;
    if (!fused && !strip && trunkChains && height%8==0 && height<=32 && (k/(16*splits))%unroll==0)
      name="t_xmmb_"+std::to_string(height)+"_"+std::to_string(trunkChains/10)+"_"+std::to_string(unroll);
    return {name,height,width,splits,1,fused};
  }
};
} // namespace splash::metal
