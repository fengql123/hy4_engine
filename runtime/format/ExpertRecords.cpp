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
  if (!ok) throw std::runtime_error(std::string("F4s expert directory: ") + why);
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

// RM_MAXROUND uses the exact maximum of the generated lanes. PAIR1 rounds
// the sum of each pair of halves to half before measuring that maximum.
float maximum(const Case &c) {
  float m = 0;
  for (uint32_t i=0; i<(1u<<c[2]); ++i) {
    uint32_t p=i*c[3];
    for (uint32_t x : {p & c[5], std::rotl(p,int(c[4])) & c[6]}) {
      auto a=std::bit_cast<_Float16>(uint16_t(x));
      auto b=std::bit_cast<_Float16>(uint16_t(x>>16));
      if (c[0]) m=std::max(m,std::abs(float(_Float16(float(a)+float(b)))));
      else m=std::max({m,std::abs(float(a)),std::abs(float(b))});
    }
  }
  require(std::isfinite(m) && m>0, "invalid lane magnitude");
  return m;
}

Case decode(const Bytes &b, size_t p, bool v1) {
  auto type=b.u8(p+2);
  uint32_t form=v1 ? type&15 : type-1;
  uint32_t variant=v1 ? type>>4 : 0;
  uint32_t n=v1 ? b.u8(p+3) : b.u16(p+4);
  uint32_t w=v1 ? b.u8(p+5) : b.u8(p+6);
  require(form<=1 && (!variant || variant==(form?4u:5u)), "unsupported code family");
  require(!(n%2) && n>=16 && n<=64 && (w==16 || (v1 && (w==18 || w==20))), "code width");
  require(b.u8(p+(v1?4:3))==(form?2:4), "code dimension");
  auto row=p+(v1?16:8);
  Case c{form,n,w,b.u32(row),b.u32(row+4)%32,b.u32(row+8),b.u32(row+12),0,0,bits(1),0};
  double unit=v1 ? b.at<double>(p+8) : b.at<float>(p+32);
  require(float(unit)==unit && std::isfinite(unit) && unit>0, "code unit");
  if (variant) {
    c[7]=1; c[8]=bits(maximum(c)); c[10]=bits(float(unit));
  } else if (v1 || (b.u8(p+7)&1)) {
    c[10]=bits(std::ldexp(float(unit),int(b.at<int8_t>(p+(v1?7:36)))));
  } else {
    require(b.u8(p+7)&2, "v0 rounding flags");
    c[7]=2; c[8]=b.u32(p+28); c[9]=form?bits(1):b.u32(p+24); c[10]=bits(float(unit));
  }
  return c;
}

struct Part {
  Source src;
  bool v1{};
  uint64_t directory{}, data{};
  std::vector<std::pair<uint16_t, Case>> codes;
  std::map<uint16_t, uint32_t> keys;
  Bytes table;
  Part(const Source &s, Layer &layer, uint32_t fid) : src(s), table(s,0,256) {
    const auto *h=table.data.data();
    v1=std::memcmp(h,"HY4EXV1\0",8)==0;
    require(v1 || std::memcmp(h,"HY4EXP\0\0",8)==0,"magic");
    require(table.u32(8)==(v1?3u:0u) && table.u64(56)==s->bytes(), "version or file size");
    require(!v1 || !table.u32(144), "hybrid table");
    auto index=table.u32(12), count=table.u32(16), hidden=table.u32(20);
    require(index && count && count<=64*8 && hidden && hidden%32==0 && hidden<=UINT16_MAX, "dimensions");
    require(v1 || table.u32(24)==hidden, "v0 intermediate");
    if (!fid) {
      layer.hidden=hidden; layer.index=index;
      layer.records.resize(count); layer.desc.resize(count);
    }
    require(layer.index==index && layer.hidden==hidden && count==layer.records.size(),"overlay mismatch");
    uint32_t nc=table.u32(v1?24:28);
    uint64_t co=table.u64(32);
    directory=table.u64(40);
    data=table.u64(48);
    require(nc && nc<=UINT16_MAX && co>=256 && co<=directory && directory<=data &&
            data<=s->bytes() && data%64==0 && nc<=(directory-co)/64 &&
            count<=(data-directory)/64 && data<=(16u<<20), "directory extents");
    s->setDataOffset(data);
    table=Bytes(s,0,data);
    for (uint64_t p=co; p<co+64*nc; p+=64) {
      auto id=table.u16(p);
      require(keys.emplace(id,0).second,"duplicate class");
      codes.emplace_back(id, decode(table,p,v1));
    }
    keys.clear();
    std::vector<std::pair<uint64_t,uint32_t>> intervals;
    for (uint32_t i=0;i<count;++i) {
      uint64_t p=directory+64*i;
      bool keep=(table.u8(64+i/8)>>(i%8))&1;
      require(table.u16(p)==i && (v1?table.u16(p+2):table.u8(p+2))==keep, "mask or record id");
      if (!keep) continue;
      auto &r=layer.records[i];
      require(!r,"duplicate overlay record");
      r.file=fid; r.width=v1?table.u16(p+4):hidden;
      r.size=v1?narrow(table.u64(p+16)):table.u32(p+20);
      r.offset=table.u64(p+(v1?8:24));
      require(r.width && !(r.width%128) && r.offset>=data && r.offset<=s->bytes() &&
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

  uint32_t key(Layer &layer, uint16_t id) {
    if (keys.contains(id)) return keys.at(id);
    for (auto &[cid,c]:codes) {
      if (!v1 && cid!=id) continue;
      auto &list=layer.cases;
      auto it=std::find(list.begin(),list.end(),c);
      uint32_t k=narrow(it-list.begin());
      require(k<UINT16_MAX,"class index overflow");
      if (it==list.end()) list.push_back(c);
      keys.emplace(cid,k);
    }
    require(keys.contains(id),"unknown panel class");
    return keys.at(id);
  }
};

void addRecord(Layer &l, Part &f, uint32_t e) {
  auto &r=l.records[e];
  uint32_t h=l.hidden, k=r.width;
  auto p=f.directory+64*e;
  auto &d=l.desc[e];
  d={r.file,k,0,narrow(l.items.size()),bits(1),0,0,0};
  const uint64_t rel=r.offset-f.data;
  if (!f.v1) {
    d[2]=narrow(rel/2); d[4]=f.table.u32(p+16);
    require(std::isfinite(f.table.at<float>(p+16)),"gain");
    uint64_t pos=r.scaleBytes;
    for (uint32_t proj=0;proj<3;++proj) {
      auto key=f.key(l,f.table.u8(p+10+proj));
      auto n=l.cases[key][1];
      require(f.table.u16(p+4+2*proj)==n && f.table.u64(p+32+8*proj)==r.offset+pos,"v0 stream");
      for (uint32_t pair=0;pair<h/32;++pair) {
        l.items.push_back({key|(key<<16),narrow((rel+pos)/4)});
        pos+=4*(h/16)*n;
      }
      (proj==0?r.gateBytes:proj==1?r.upBytes:r.downBytes)=narrow(uint64_t(h)*h/128*n);
    }
    require(pos==r.size,"v0 payload");
    return;
  }
  // The record prefix ends after the row permutation. Read no tile data.
  const uint32_t ng=k/16, nd=h/16;
  auto prefix=std::min(r.size, uint32_t(256+2*(2*ng+nd+k)));
  Bytes b(f.src,r.offset,prefix);
  require(b.u16(0)==k && b.u16(2)==ng && b.u16(4)==nd && !(b.u16(6)&3),"v1 dimensions or permutation mode");
  uint32_t cls=b.u32(8), perm=b.u32(12), sc=b.u32(20), w=b.u32(24);
  require(cls>=48 && uint64_t(cls)+2*(2*ng+nd)<=perm &&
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
  auto pair=[&](uint32_t i,uint32_t dst,uint32_t tiles,uint32_t &bytes) {
    auto a=f.key(l,b.u16(cls+2*i)), c=f.key(l,b.u16(cls+2*i+2));
    l.items[d[3]+dst]={a|(c<<16),narrow((rel+w)/4+words)};
    uint32_t count=tiles*(l.cases[a][1]+l.cases[c][1])/2;
    words+=count;
    bytes+=4*count;
  };
  for (uint32_t i=0;i<ng;i+=2) {
    pair(i,i/2,nd,r.gateBytes);
    pair(ng+i,(ng+i)/2,nd,r.upBytes);
  }
  require(words*4==b.u32(32),"panel floor or down offset");
  for (uint32_t i=0;i<nd;i+=2) pair(2*ng+i,ng+i/2,ng,r.downBytes);
  require(words*4==b.u32(28),"v1 panel sizes");
}
} // namespace

Layer readLayer(std::span<const Source> files) {
  require(!files.empty() && files.size()<=2,"expected main and optional overlay");
  Layer l;
  std::vector<Part> parts;
  for (auto &file:files) {
    parts.emplace_back(file,l,narrow(parts.size()));
    l.sources.push_back(file);
  }
  for (uint32_t i=0; i<l.records.size(); ++i)
    if (auto &r=l.records[i]) addRecord(l,parts[r.file],i);
  for (auto &s:files) s->checkUnchanged();
  return l;
}

std::string Layer::definitions() const {
  std::string s="#define HY4CD_CASES(X)";
  uint32_t i=0;
  for (auto &c:cases) {
    char t[256];
    std::snprintf(t,sizeof(t)," X(%uu, %uu, %uu, %uu, 0x%08xu, %uu, 0x%08xu, 0x%08xu, %uu, 0x%08xu, 0x%08xu, 0x%08xu)",
                  i++,c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7],c[8],c[9],c[10]);
    s+=t;
  }
  return s;
}

uint32_t Layer::rebase(uint32_t id,uint64_t slot) const {
  const auto &r=records.at(id);
  require(r && !(slot%4),"unaligned slot or masked record");
  return narrow(slot/4)-narrow((r.offset-sources.at(r.file)->dataOffset())/4);
}
} // namespace splash::format
