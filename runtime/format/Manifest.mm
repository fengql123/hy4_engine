#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include "format/Manifest.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include "metal/kernels/hy4/hy4_abi.h"
#include <cstring>
#include <cstdlib>
#include <charconv>
#include <random>
#include <set>
#include <stdexcept>

namespace splash::format {
namespace {
namespace fs=std::filesystem;

void check(bool good,const std::string &reason) {
  if (!good) throw std::runtime_error("Hy4: "+reason);
}
NSString *string(id value) {
  check([value isKindOfClass:NSString.class],"string required");
  return value;
}
std::string text(id value) {
  NSString *s=string(value);
  check(std::strlen(s.UTF8String)==[s lengthOfBytesUsingEncoding:NSUTF8StringEncoding],"embedded NUL");
  return s.UTF8String;
}
NSDictionary *dict(id value) {
  check([value isKindOfClass:NSDictionary.class],"object required");
  return value;
}
NSArray *array(id value) {
  check([value isKindOfClass:NSArray.class],"array required");
  return value;
}
uint64_t number(id v) {
  check([v isKindOfClass:NSNumber.class] && [v longLongValue]>=0 &&
        [v doubleValue]==double([v unsignedLongLongValue]),"unsigned integer required");
  return [v unsignedLongLongValue];
}
uint32_t small(uint64_t n) {
  check(n<=UINT32_MAX,"dimension out of range");
  return uint32_t(n);
}
uint32_t parse(std::string_view s,int base=10) {
  uint32_t v{};
  auto end=s.data()+s.size();
  auto [p,e]=std::from_chars(s.data(),end,v,base);
  check(p==end && e==std::errc{},"invalid number");
  return v;
}
uint32_t hex(id v) {
  auto s=text(v);
  check(s.starts_with("0x"),"invalid codebook word");
  return parse(s.substr(2),16);
}
std::vector<uint64_t> shape(id value) {
  std::vector<uint64_t> result;
  for (id dim in array(value)) result.push_back(number(dim));
  return result;
}
uint64_t product(const std::vector<uint64_t> &dims) {
  uint64_t n=1;
  for (uint64_t d:dims) {
    check(d && d<=UINT64_MAX/n,"tensor shape overflow");
    n*=d;
  }
  return n;
}
NSDictionary *json(const Source &s,uint64_t pos=0,uint64_t count=0) {
  if (!pos) count=s->bytes();
  check(count && count<=64u<<20 && pos<=s->bytes() && count<=s->bytes()-pos,"JSON length");
  auto data=[NSMutableData dataWithLength:count];
  s->readFile(pos,{static_cast<uint8_t *>(data.mutableBytes),size_t(count)});
  return dict([NSJSONSerialization JSONObjectWithData:data options:0 error:nil]);
}
std::string digest(const Source &s) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<uint8_t> chunk(4<<20);
  for (uint64_t p=0;p<s->bytes();p+=chunk.size()) {
    size_t count=std::min<uint64_t>(chunk.size(),s->bytes()-p);
    s->readFile(p,{chunk.data(),count});
    CC_SHA256_Update(&ctx,chunk.data(),CC_LONG(count));
  }
  uint8_t hash[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(hash,&ctx);
  std::string out;
  for (auto byte:hash) {
    constexpr char chars[]="0123456789abcdef";
    out+=chars[byte>>4]; out+=chars[byte&15];
  }
  return out;
}

struct Sections {
  Source file;
  std::map<uint64_t,uint64_t> extents;
  explicit Sections(Source s):file(std::move(s)) {}
  Tensor add(std::string dtype,std::vector<uint64_t> dims,uint64_t start,uint64_t bytes) {
    static const std::map<std::string,int> widths={{"I8",1},{"U16",2},{"F16",2},{"BF16",2},{"F32",4},{"I32",4}};
    auto width=widths.at(dtype);
    auto size=file->bytes()-file->dataOffset();
    check(start<=size && bytes<=size-start && bytes%width==0 && bytes/width==product(dims),"tensor byte extent");
    check(extents.emplace(start,bytes).second,"duplicate extent");
    return {file.get(),std::move(dtype),std::move(dims),start,bytes};
  }
  void validate(uint64_t start,bool contiguous) const {
    for (auto [offset,n]:extents) {
      check(offset>=start,"overlapping tensors");
      // DFly aligns the confidence head to an eight-byte boundary.
      if (contiguous && offset!=start) {
        check(offset%8==0 && offset-start<8,"unexpected tensor gap");
        std::array<uint8_t,8> padding{};
        file->readData(start,{padding.data(),size_t(offset-start)});
        check(std::ranges::all_of(padding,[](auto b){return b==0;}),"nonzero padding");
      }
      start=offset+n;
    }
    if (contiguous) check(start==file->bytes()-file->dataOffset(),"trailing bytes");
    file->checkUnchanged();
  }
};

void trunk(Manifest &m,const Source &s) {
  uint64_t prefix[2];
  s->readFile(0,{reinterpret_cast<uint8_t *>(prefix),sizeof(prefix)});
  check(!std::memcmp(prefix,"HY4TRK\0\0",8),"trunk magic");
  NSDictionary *header=json(s,16,prefix[1]);
  check(text(header[@"format"])=="hy4-codesign-v0-trunk" && number(header[@"version"])==0,"trunk version");
  Sections ranges(s);
  for (id v in array(header[@"tensors"])) {
    auto t=dict(v);
    auto name=text(t[@"name"]);
    auto dims=shape(t[@"shape"]);
    check(dims.size()==2,"matrix rank");
    auto sections=dict(t[@"sections"]);
    auto take=[&](NSString *key,std::string dtype,std::vector<uint64_t> d) {
      auto ab=shape(sections[key]);
      check(ab.size()==2,"section range");
      return ranges.add(dtype,std::move(d),ab[0],ab[1]);
    };
    Matrix a;
    a.group=text(t[@"group"]); a.in=small(dims[1]); a.out=small(dims[0]);
    check(a.in && a.out,"empty matrix");
    auto code=text(t[@"code"]);
    if (code=="int8") {
      a.scaleGroup=small(number(t[@"scale_group"]));
      check(a.group=="router" && a.scaleGroup && a.in%a.scaleGroup==0 &&
            text(t[@"scale_dtype"])=="f32","router layout");
      a.data=take(@"q","I8",dims);
      a.outputScale=take(@"s","F32",{a.out,a.in/a.scaleGroup});
    } else {
      a.n=small(number(t[@"n"]));
      a.window=small(number(t[@"window"]));
      if (code=="quad" || code=="pair") {
        a.code=code=="quad" ? Matrix::Code::Quad : Matrix::Code::Pair;
        a.rot=small(number(t[@"rot"]));
        a.mult=hex(t[@"mult"]); a.mask=hex(t[@"mask0"]); a.mask1=hex(t[@"mask1"]);
        id f=t[@"factor"];
        check([f isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)f)!=CFBooleanGetTypeID(),
              "matrix factor");
        a.factor=[f floatValue];
        if (code=="quad") {
          check(a.window==20 && a.rot==13 && a.factor==8192 && a.mask1==0x8ec08ec0 &&
                ((a.n==40 && a.mult==0x6a42e9db && a.mask==0x8f408f00) ||
                 (a.n==48 && a.mult==0xd859c273 && a.mask==0x8f808f80)), "QUAD codebook");
        } else {
          check(a.rot==3 && a.factor==4096 && a.mask1==0x8f808f80 &&
                ((a.n==56 && a.window==18 && a.mult==0x42c63f17 && a.mask==0x8f008e80) ||
                 (a.n==64 && a.window==16 && a.mult==0xa55a0439 && a.mask==0x8f808f80)), "PAIR codebook");
        }
      } else {
        a.mult=hex(t[@"spec1_mult"]); a.mask=hex(t[@"spec1_mask"]);
        check(code=="spec1" && a.window==16 && number(t[@"bits"])==a.n/16 &&
              ((a.n==80 && a.mult==0x80040719 && a.mask==0x8ff08ff8) ||
               (a.n==96 && a.mult==0xc0001b27 && a.mask==0x8ff88ff4)), "SPEC1 codebook");
      }
      a.blockIn=small(number(t[@"in_had_block"])); a.blockOut=small(number(t[@"out_had_block"]));
      check(a.blockIn==128 &&
            (a.blockOut==64 || a.blockOut==128) && !(a.in%a.blockIn) && !(a.out%a.blockOut),"trunk layout");
      a.data=take(@"tiles","U16",{a.in/16,a.out/16,a.n});
      a.inputScale=take(@"suh","F16",{a.in});
      a.outputScale=take(@"svh","F16",{a.out});
      if (id mix=t[@"in_mix"];mix && mix!=NSNull.null) {
        auto info=dict(mix);
        auto nb=small(number(info[@"nb"]));
        a.mixGroup=small(number(info[@"g"]));
        check(text(info[@"kind"])=="t3_partial_cross_head" && number(info[@"I"])==a.in &&
              nb==a.in/a.blockIn && a.mixGroup && nb%a.mixGroup==0 && std::has_single_bit(a.mixGroup),"input mix");
        std::vector<bool> occupied(nb);
        for (auto x:shape(info[@"perm"])) {
          check(x<nb && !occupied[x],"mix permutation");
          occupied[x]=true; a.permutation.push_back(uint32_t(x));
        }
        check(a.permutation.size()==nb,"mix length");
        std::mt19937 gen(small(number(info[@"seed"])));
        for (uint32_t i=0;i<a.in;++i) a.signs.push_back(int(gen()&1)*2-1);
      }
    }
    check(m.matrices.emplace(name,std::move(a)).second,"duplicate matrix "+name);
  }
  ranges.validate(16+prefix[1],false);
}

void safe(Manifest &m,const Source &s,const std::string &cls) {
  uint64_t count;
  s->readFile(0,{reinterpret_cast<uint8_t *>(&count),8});
  auto header=json(s,8,count);
  s->setDataOffset(count+8);
  Sections ranges(s);
  std::vector<std::string> banks;
  for (NSString *key in header) {
    auto name=text(key);
    if (name=="__metadata__") continue;
    auto entry=dict(header[key]);
    auto range=shape(entry[@"data_offsets"]);
    check(range.size()==2 && range[1]>=range[0],"tensor offsets");
    auto t=ranges.add(text(entry[@"dtype"]),shape(entry[@"shape"]),range[0],range[1]-range[0]);
    check(m.tensors.emplace(name,t).second,"duplicate tensor "+name);
    if (name.ends_with(".trellis")) banks.push_back(name.substr(0,name.size()-8));
  }
  ranges.validate(0,true);
  if (cls!="embedding" && cls!="drafter") return;
  auto meta=dict(header[@"__metadata__"]);
  check(text(meta[@"format"])=="stq" && !banks.empty(),"STQ metadata");
  auto code=text(meta[@"codebook"]);
  auto n=small(16ull*parse(text(meta[@"k"])));
  Matrix grid;
  grid.group=cls; grid.n=n;
  if (code=="pair") {
    check(cls=="drafter" && n==64 && text(meta[@"n"])=="64" && text(meta[@"window"])=="16","PAIR STQ layout");
    grid.code=Matrix::Code::Pair;
    grid.window=16;
    grid.mult=hex(meta[@"mult"]); grid.mask=hex(meta[@"mask0"]); grid.mask1=hex(meta[@"mask1"]);
    grid.rot=parse(text(meta[@"rot"]));
    auto scale=text(meta[@"factor"]);
    auto end=scale.data()+scale.size();
    auto [pos,ec]=std::from_chars(scale.data(),end,grid.factor);
    check(grid.rot==3 && grid.mult==0xa55a0439 && grid.mask==0x8f808f80 && grid.mask1==grid.mask &&
          ec==std::errc{} && pos==end && grid.factor==4096,
          "PAIR STQ constants");
  } else {
    check(cls=="embedding" && code=="spec1" && n==96 && text(meta[@"window"])=="15",
          "embedding codebook");
    grid.window=15;
    grid.mult=0xd0003751;
    grid.mask=0x8ff98fff;
  }
  for (auto &base:banks) {
    Matrix a=grid;
    a.data=m.tensors.at(base+".trellis");
    a.inputScale=m.tensors.at(base+".suh");
    a.outputScale=m.tensors.at(base+".svh");
    auto &d=a.data.shape;
    check(d.size()==3 && n && d[2]==n && a.data.dtype=="U16" &&
          a.inputScale.dtype=="F16" && a.outputScale.dtype=="F16","STQ tiles");
    a.in=small(d[0]*16); a.out=small(d[1]*16);
    check(a.inputScale.bytes==2ull*a.in && a.outputScale.bytes==2ull*a.out,"STQ scales");
    a.blockIn=a.blockOut=128; // format of the STQ transform
    check(m.matrices.emplace(base+".weight",std::move(a)).second,"duplicate STQ matrix");
  }
}

void describe(Manifest &m) {
  auto &d=m.descriptor;
  auto &head=m.matrices.at("lm_head.weight");
  head.readout=true;
  auto &embed=m.matrices.at("model.embed_tokens.weight");
  d.hidden=head.in; d.vocabulary=head.out;
  check(embed.in==d.hidden && embed.out==d.vocabulary,"head and embedding");
  check(!m.experts.empty() && m.experts.rbegin()->first<64,"layer count");
  d.layers=m.experts.rbegin()->first+1;
  d.experts=small(m.experts.at(1).records.size());
  d.routedWidth=m.experts.at(1).hidden;
  for (uint32_t i=0;i<d.layers;++i) {
    auto base="model.layers."+std::to_string(i)+".";
    if (m.tensors.contains(base+splash::hy4::historyModule+"_layer.lookup_table")) d.tokenHistoryLayers|=1ull<<i;
    if (m.tensors.contains(base+"self_attn.compressed_indexer.intra_group_ape")) d.sparseLayers|=1ull<<i;
    check(m.matrices.at(base+"self_attn.o_proj.weight").out==d.hidden,"attention output");
    if (!i) continue;
    auto &l=m.experts.at(i);
    auto &router=m.matrices.at(base+"mlp.gate.weight");
    check(l.index==i && l.records.size()==d.experts && l.hidden==d.routedWidth &&
          router.in==d.hidden && router.out==d.experts && router.scaleGroup,"router or layer");
  }
  check(d.tokenHistoryLayers && d.sparseLayers,"missing model components");
}
} // namespace

Manifest Manifest::load(const fs::path &path,bool verify) {
  @autoreleasepool {
    Manifest m;
    auto root=fs::canonical(path);
    auto manifest=std::make_shared<model::WeightSource>(root/"manifest.json");
    auto top=json(manifest);
    auto list=array(top[@"files"]);
    m.name=text(top[@"name"]);
    const auto identity=digest(manifest);
    bool shipped=m.name==hy4::Descriptor::weight &&
          identity==hy4::Descriptor::manifestSha256 &&
          text(top[@"codec"])=="HY4TRK v0 with QUAD and shifted PAIR";
    check(shipped && number(top[@"parts"])==list.count,"manifest identity");
    std::map<std::string,uint64_t> totals;
    std::set<fs::path> seen;
    for (id value in list) @autoreleasepool {
      auto entry=dict(value);
      fs::path p=text(entry[@"path"]);
      auto cls=text(entry[@"cls"]);
      check(!p.empty() && *p.begin()=="pack" && p.lexically_normal()==p &&
            fs::canonical(root/p)==root/p && seen.insert(p).second,"invalid or duplicate path");
      auto s=std::make_shared<model::WeightSource>(root/p);
      check(s->bytes()==number(entry[@"bytes"]) && s->bytes()<=UINT64_MAX-m.bytes,"file size "+p.string());
      if (verify) check(digest(s)==text(entry[@"sha256"]),"digest "+p.string());
      m.files.push_back(s);
      m.bytes+=s->bytes(); totals[cls]+=s->bytes();
      try {
        if (cls=="experts") {
          auto stem=p.stem().string();
          check(stem.starts_with('L') && p.extension()==".hy4x","expert file");
          auto index=parse(stem.substr(1));
          check(m.experts.emplace(index,readLayer(s)).second,"duplicate expert layer");
        } else if (cls=="trunk") trunk(m,s);
        else if (cls=="bf16_rest" || cls=="embedding" || cls=="drafter") safe(m,s,cls);
        // Remaining files in this pinned pack are outside the text graph.
        // Their byte counts and optional payload digests are still checked.
        s->checkUnchanged();
      } catch (const std::exception &e) {
        throw std::runtime_error(p.string()+": "+e.what());
      }
    }
    auto expected=dict(top[@"totals"]);
    check(m.bytes==number(top[@"total_bytes"]) && totals.size()==expected.count ,"incomplete file set");
    for (NSString *key in expected) check(totals.at(text(key))==number(expected[key]),"class total");
    describe(m);
    auto config=root/"tokenizer/config.json";
    if (fs::exists(config)) {
      auto cfg=json(std::make_shared<model::WeightSource>(config));
      auto &d=m.descriptor;
      auto text=dict(cfg[@"text_config"]);
      auto count=[&](NSString *key) {return small(number(text[key]));};
      auto real=[](id v) {
        check([v isKindOfClass:NSNumber.class] && [v floatValue]>0 && std::isfinite([v floatValue]),
              "bad architecture coefficient");
        return [v floatValue];
      };
      auto rope=dict(text[@"rope_parameters"]);
      d.queryRank=count(@"q_lora_rank");
      d.sparseHeads=count(@"num_attention_heads");
      d.denseHeads=count(@"swa_num_attention_heads");
      d.picks=count(@"num_experts_per_tok");
      d.window=count(@"sliding_window");
      d.pad=count([NSString stringWithFormat:@"%s_pad_id", splash::hy4::historyModule]);d.bos=count(@"bos_token_id");d.eos=count(@"eos_token_id");
      d.sparseTheta=real(dict(rope[@"deepseek_sparse_attention"])[@"rope_theta"]);
      d.windowTheta=real(dict(rope[@"sliding_attention"])[@"rope_theta"]);
      d.expertScale=real(text[@"routed_scaling_factor"]);
      d.normEps=real(text[@"rms_norm_eps"]);
      d.hyperEps=real(text[@"hc_eps"]);
      d.hyperMagnitude=real(text[@"hc_magnitude"]);
      d.clamp=real(text[@"swiglu_limit"]);
      check(count(@"num_hidden_layers")==d.layers && count(@"n_routed_experts")==d.experts &&
            count(@"routed_expert_hidden_size")==d.routedWidth && count(@"hidden_size")==d.hidden &&
            count(@"vocab_size")==d.vocabulary && d.pad<d.vocabulary && d.eos<d.vocabulary &&
            d.bos<d.vocabulary && d.window && d.picks==HY4_TOP_K && count(@"kv_lora_rank")==HY4_LATENT &&
            count(@"qk_rope_head_dim")==HY4_ROPE_DIMS && count(@"v_head_dim")==HY4_VALUE_DIMS &&
            count(@"qk_nope_head_dim")==HY4_NOPE_DIMS && count([NSString stringWithFormat:@"%s_max_%s_size",hy4::historyModule,hy4::historyModule+1])==3 &&
            count([NSString stringWithFormat:@"%s_n_head_per_%s",hy4::historyModule,hy4::historyModule+1])*2==HY4_TOKEN_HISTORY_HEADS &&
            count([NSString stringWithFormat:@"%s_n_embed_per_%s",hy4::historyModule,hy4::historyModule+1])==HY4_TOKEN_HISTORY_HEADS/2*HY4_TOKEN_HISTORY_DIM &&
            count(@"compressed_indexer_group_topk")==HY4_INDEX_TOP+1 &&
            count(@"compressed_indexer_compress_ratio")==HY4_INDEX_GROUP &&
            count(@"index_topk")==HY4_INDEX_LIST*HY4_INDEX_GROUP && count(@"hc_mult")==HY4_STREAMS &&
            count(@"index_n_heads")==HY4_INDEX_HEADS && count(@"index_head_dim")==HY4_INDEX_DIM,
            "incompatible Hy4 tensor ABI or text configuration");
      d.draftBlock=small(number(cfg[@"dfly_block_size"]));
      d.draftMask=small(number(cfg[@"dfly_mask_token_id"]));
      auto targets=array(cfg[@"dfly_target_kv_layers"]);
      check(d.draftBlock>=2 && d.draftMask<d.vocabulary &&
            targets.count && targets.count==number(cfg[@"dfly_num_hidden_layers"]) &&
            [targets isEqual:array(cfg[@"dfly_target_index_layer"])],"DFly2 configuration");
      for (id v in targets) {
        auto i=small(number(v));
        check(i<d.layers && ((d.sparseLayers>>i)&1),"DFly2 target must carry sparse KV");
        d.draftTargets.push_back(i);
      }
    }
    manifest->checkUnchanged();
    return m;
  }
}
} // namespace splash::format
