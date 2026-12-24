#include "device/KernelTable.hpp"
#include <tuple>
#include "format/Manifest.hpp"
#include <iostream>
#include <set>

int main(int argc,char **argv) try {
  if (argc<2) return 2;
  auto m=splash::format::Manifest::load(argv[1],argc>2);
  std::map<std::string,int> groups;
  std::set<uint32_t> sizes;
  using Shape=std::tuple<uint32_t,uint32_t,uint32_t,bool,uint32_t>;
  std::map<uint64_t,Shape> shapes;
  using Code=splash::format::Matrix::Code;
  using Counts=std::map<std::tuple<Code,uint32_t,uint32_t>,uint32_t>;
  Counts trunk;
  std::map<uint32_t,uint32_t> routed;
  for (auto &[name,a]:m.matrices) {
    groups[a.group]++;
    if (a.n) {
      const Shape shape{a.in,a.out,a.blockOut,a.readout,a.rateCode()};
      auto key=std::apply(splash::metal::KernelTable::trunkKey,shape);
      if (shapes.emplace(key,shape).first->second!=shape)
        throw std::runtime_error("aliased trunk calibration key for "+name);
    }
    if (a.group=="drafter") {
      if (a.code!=Code::Pair || a.n!=64 || a.window!=16) return 4;
    } else if (a.group=="embedding") {
      if (a.code!=Code::Spec1 || a.n!=96 || a.window!=15) return 4;
    } else if (!a.scaleGroup) ++trunk[{a.code,a.n,a.window}];
    for (auto *t:{&a.inputScale,&a.outputScale,&a.data}) {
      if (!t->file) continue;
      uint8_t last;
      t->read(t->bytes-1,{&last,1});
      try { t->read(t->bytes,{&last,1}); return 3; }
      catch (const std::exception &) {}
    }
  }
  for (auto &[i,l]:m.experts) for (size_t e=0;e<l.records.size();++e) {
    if (!l.records[e]) continue;
    sizes.insert(l.records[e].size);
    auto &c=l.cases.at(l.items.at(l.desc[e][3])[0]);
    if (c[2]!=18 || c[0]!=(c[1]>=52)) return 5;
    ++routed[c[1]];
  }
  const Counts expected{
      {{Code::Quad,40,20},52},{{Code::Quad,48,20},28},
      {{Code::Pair,56,18},56},{{Code::Pair,64,16},72},
      {{Code::Spec1,80,16},80},{{Code::Spec1,96,16},173}};
  const std::map<uint32_t,uint32_t> experts{
      {16,2437},{20,784},{24,1075},{28,1751},{32,2626},{36,2218},{40,2543},
      {44,1919},{48,216},{52,2979},{56,236},{60,805},{64,220},{72,20}};
  auto &head=m.matrices.at("lm_head.weight");
  if (head.code!=Code::Spec1 || head.n!=80 || head.window!=16 || !head.readout ||
      groups["router"]!=41 || groups["embedding"]!=1 || groups["drafter"]!=44 ||
      trunk!=expected || routed!=experts) throw std::runtime_error("unexpected class counts");
  auto &d=m.descriptor;
  std::cout<<"MEASURED files bytes layers hidden vocab latent experts sizes sparse tokenHistory "
           <<m.files.size()<<" "<<m.bytes<<" "<<d.layers<<" "<<d.hidden<<" "<<d.vocabulary<<" "
           <<d.routedWidth<<" "<<d.experts<<" "<<sizes.size()<<" "<<d.sparseLayers<<" "<<d.tokenHistoryLayers<<"\n";
  std::cout<<"tensors matrices "<<m.tensors.size()<<" "<<m.matrices.size()<<"\n";
  for (auto &[g,n]:groups) std::cout<<g<<" "<<n<<"\n";
  for (auto &[key,count]:trunk) {
    auto [code,n,w]=key;
    std::cout<<"MEASURED "<<(code==Code::Quad?"QUAD ":code==Code::Pair?"PAIR ":"SPEC1 ")
             <<n<<" W"<<w<<" count "<<count<<"\n";
  }
  std::cout<<"PASS directory and tensor boundaries\n";
} catch (const std::exception &e) {
  std::cerr<<e.what()<<"\n"; return 1;
}
