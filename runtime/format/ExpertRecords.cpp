#include "format/ExpertRecords.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace splash::format {
namespace {
static_assert(std::endian::native == std::endian::little);
void require(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(std::string("Hy4 expert directory: ") + why);
}

struct Bytes {
  std::vector<uint8_t> data;
  Bytes(const Source &src, uint64_t offset, size_t n) : data(n) {
    src->readFile(offset, data);
  }
  template<class T> T at(size_t pos) const {
    require(pos <= data.size() && sizeof(T) <= data.size()-pos, "short field");
    T v;
    std::memcpy(&v, data.data()+pos, sizeof(T));
    return v;
  }
  uint8_t u8(size_t i) const { return at<uint8_t>(i); }
  uint16_t u16(size_t i) const { return at<uint16_t>(i); }
  uint32_t u32(size_t i) const { return at<uint32_t>(i); }
  uint64_t u64(size_t i) const { return at<uint64_t>(i); }
};
uint32_t bits(float v) { return std::bit_cast<uint32_t>(v); }
uint32_t narrow(uint64_t v) {
  require(v <= UINT32_MAX, "GPU offset overflow");
  return uint32_t(v);
}

// A rate identifies a single exact grid. The last two fields are the
// little-endian words of the signed lane table's SHA-256 prefix.
struct Grid {
  uint32_t n, mult, rotation, mask0, mask1, exponent;
  float unit;
  uint64_t low, high;
};

Case decode(const Bytes &b, size_t p) {
  static constexpr Grid grids[] = {
    {16, 0x7bbcc9e1,  3, 0x8ec08f00, 0x8f808f00, 18, 0.01928611285984516f,
     0xe8dc3fef7f836224ull, 0x5024bff546005957ull},
    {20, 0x4a0fa671,  3, 0x8e808ec0, 0x8f408f40, 18, 0.019514013081789017f,
     0x1291609ba172c5ffull, 0xbd5a94158f0e4a4aull},
    {24, 0x82439e6f, 19, 0x8e408e40, 0x8e808ec0, 18, 0.02047024853527546f,
     0xc996d4137153a177ull, 0x3bf7a0cec3f5cb2dull},
    {28, 0x4709cabf, 29, 0x8e808e80, 0x8e808e80, 17, 0.04069702327251434f,
     0xc2325bd3503caf63ull, 0x396f988a690294f8ull},
    {32, 0x8db540c9, 19, 0x8ec08e80, 0x8f008e80, 18, 0.019980601966381073f,
     0x1dc5321674cd4f5bull, 0x72587d92b036f9f5ull},
    {36, 0x75639e49,  3, 0x8ec08ec0, 0x8f808f00, 18, 0.019404439255595207f,
     0xeb4ea0e8f7fd60e1ull, 0xcce7262d30f68483ull},
    {40, 0x6a42e9db, 13, 0x8f408f00, 0x8ec08ec0, 18, 0.019519522786140442f,
     0x95c6620d26919b83ull, 0xd3bd1405a91638a3ull},
    {44, 0xcc19c271, 13, 0x8f408f00, 0x8ec08ec0, 18, 0.01951967552304268f,
     0x21849cf3cfc83be3ull, 0x5c9d8c2ebda42746ull},
    {48, 0xd859c273, 13, 0x8f808f80, 0x8ec08ec0, 18, 0.019184527918696404f,
     0x2e12c988d4e9da8dull, 0x3c810a7e8d40e941ull},
    {52, 0x215b4db9,  3, 0x8e808f80, 0x8f008f80, 17, 0.027112586423754692f,
     0xeb1f1dcef606cc4aull, 0x7cd9b144a0411cfaull},
    {56, 0x42c63f17,  3, 0x8f008e80, 0x8f808f80, 17, 0.02711014822125435f,
     0xcd72d784afc89cf9ull, 0xa2d09db0d6156ca2ull},
    {60, 0x215b5da9,  3, 0x8e808f80, 0x8f808f80, 17, 0.026810666546225548f,
     0x6f5b13033c173afcull, 0x6002b64fefb838faull},
    {64, 0x215b4db9,  3, 0x8f808f80, 0x8f808f80, 17, 0.026241566985845566f,
     0x4d236ab5abe6ccfdull, 0x988d02fbc3619391ull},
    {72, 0x46c63e17,  3, 0x8f808f80, 0x8f808f80, 17, 0.026237258687615395f,
     0x78c716f97c456554ull, 0x603a49311cea229bull},
  };
  uint32_t n=b.u8(p+3);
  auto g=std::ranges::find(grids,n,&Grid::n);
  require(g!=std::end(grids),"expert rate");
  const bool pair=n>48;
  require(b.u8(p+2)==pair && b.u8(p+4)==(pair?2:4) && b.u8(p+5)==18 &&
          b.u8(p+6)==4 && b.u8(p+7)==g->exponent && b.at<double>(p+8)==g->unit,
          "expert class");
  require(b.u32(p+16)==g->mult && b.u32(p+20)==g->rotation && b.u32(p+24)==g->mask0 &&
          b.u32(p+28)==g->mask1 && b.u64(p+48)==g->low && b.u64(p+56)==g->high,
          "expert codebook");
  return {pair,n,18,g->mult,g->rotation,g->mask0,g->mask1,bits(std::ldexp(g->unit,int(g->exponent))),g->exponent};
}

struct Part {
  Source src;
  uint64_t directory{}, data{};
  std::map<uint16_t, uint32_t> keys;
  Bytes table;
  Part(const Source &s, Layer &layer) : src(s), table(s,0,256) {
    const auto *h=table.data.data();
    require(std::memcmp(h,"HY4EXV1\0",8)==0 && table.u32(8)==3 && table.u64(56)==s->bytes(),
            "magic, version or file size");
    require(!table.u32(28) && !table.u32(144),"expert flags");
    auto index=table.u32(12), count=table.u32(16), hidden=table.u32(20);
    require(index && count==512 && hidden==1536, "dimensions");
    layer.hidden=hidden; layer.index=index;
    layer.records.resize(count); layer.desc.resize(count);
    uint32_t nc=table.u32(24);
    uint64_t co=table.u64(32);
    directory=table.u64(40);
    data=table.u64(48);
    require(nc && nc<=UINT16_MAX && co==256 && directory==co+64*nc &&
            data==directory+64*count && data<=s->bytes(), "directory extents");
    s->setDataOffset(data);
    table=Bytes(s,0,data);
    for (uint64_t p=co; p<co+64*nc; p+=64) {
      auto id=table.u16(p);
      require(keys.emplace(id,layer.cases.size()).second,"duplicate class");
      layer.cases.push_back(decode(table,p));
    }
    std::vector<std::pair<uint64_t,uint32_t>> intervals;
    for (uint32_t i=0;i<count;++i) {
      uint64_t p=directory+64*i;
      bool keep=(table.u8(64+i/8)>>(i%8))&1;
      require(table.u16(p)==i && table.u16(p+2)==keep, "mask or record id");
      if (!keep) continue;
      auto &r=layer.records[i];
      r.width=table.u16(p+4);
      r.size=narrow(table.u64(p+16));
      r.offset=table.u64(p+8);
      require(r.width>=768 && r.width<=hidden && !(r.width%128) && r.offset>=data && r.offset<=s->bytes() &&
              r.size && r.size<=s->bytes()-r.offset && !(r.offset%64) && !(r.size%64), "record extent");
      r.scaleBytes=4*hidden+6*r.width;
      intervals.emplace_back(r.offset,r.size);
    }
    std::sort(intervals.begin(),intervals.end());
    uint64_t end=data;
    for (auto [off,sz]:intervals) {
      require(off==end,"overlap or gap");
      end+=sz;
    }
    require(end==s->bytes(),"trailing payload");
  }

};

void addRecord(Layer &l, Part &f, uint32_t e) {
  auto &r=l.records[e];
  uint32_t h=l.hidden, k=r.width;
  auto &d=l.desc[e];
  d={0,k,0,narrow(l.items.size()),0,0,0,0};
  const uint64_t rel=r.offset-f.data;
  // The record prefix ends after the row permutation. Read no tile data.
  const uint32_t ng=k/16, nd=h/16;
  auto prefix=std::min(r.size, uint32_t(256+2*(2*ng+nd+k)));
  Bytes b(f.src,r.offset,prefix);
  require(b.u16(0)==k && b.u16(2)==ng && b.u16(4)==nd && b.u16(6)==4096 && b.u32(36)==k/128,"v1 dimensions or permutation mode");
  uint32_t cls=b.u32(8), perm=b.u32(12), sc=b.u32(20), w=b.u32(24);
  require(cls==64 && uint64_t(cls)+2*(2*ng+nd)<=perm &&
          uint64_t(perm)+2*k<=sc && sc%2==0 && uint64_t(sc)+r.scaleBytes<=w &&
          w%4==0 && uint64_t(w)+b.u32(28)==r.size,"v1 offsets");
  std::vector<uint8_t> seen(h);
  for (uint32_t j=0;j<k;++j) {
    auto dest=b.u16(perm+2*j);
    require(dest<h && !seen[dest]++,"permutation index");
  }
  d[2]=narrow((rel+sc)/2);
  l.items.resize(l.items.size()+ng+nd/2);
  uint64_t words=0;
  // Gate, up and down share a single class. Panels are interleaved in pairs.
  const uint16_t id=b.u16(cls);
  for (uint32_t i=1;i<2*ng+nd;++i) require(b.u16(cls+2*i)==id,"mixed expert classes");
  const auto key=f.keys.at(id);
  auto pair=[&](uint32_t dst,uint32_t tiles,uint32_t &bytes) {
    l.items[d[3]+dst]={key,narrow((rel+w)/4+words)};
    uint32_t count=tiles*l.cases[key][1];
    words+=count;
    bytes+=4*count;
  };
  for (uint32_t i=0;i<ng;i+=2) {
    pair(i/2,nd,r.gateBytes);
    pair((ng+i)/2,nd,r.upBytes);
  }
  require(words*4==b.u32(32),"panel floor or down offset");
  for (uint32_t i=0;i<nd;i+=2) pair(ng+i/2,ng,r.downBytes);
  require(words*4==b.u32(28),"v1 panel sizes");
}
} // namespace

Layer readLayer(const Source &file) {
  Layer l;
  l.source=file;
  Part part(file,l);
  for (uint32_t i=0; i<l.records.size(); ++i)
    if (l.records[i]) addRecord(l,part,i);
  file->checkUnchanged();
  return l;
}

std::string Layer::definitions() const {
  std::string s="#define HY4CD_CASES(X)";
  uint32_t i=0;
  for (auto &c:cases) {
    char t[256];
    std::snprintf(t,sizeof(t)," X(%uu, %uu, %uu, %uu, 0x%08xu, %uu, 0x%08xu, 0x%08xu, 0x%08xu)",
                  i++,c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]);
    s+=t;
  }
  return s;
}

uint32_t Layer::rebase(uint32_t id,uint64_t slot) const {
  const auto &r=records.at(id);
  require(r && !(slot%4),"unaligned slot or masked record");
  return narrow(slot/4)-narrow((r.offset-source->dataOffset())/4);
}
} // namespace splash::format
