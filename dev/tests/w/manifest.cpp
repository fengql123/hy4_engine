#include "format/Manifest.hpp"
#include <iostream>
#include <set>

int main(int argc,char **argv) try {
  if (argc<2) return 2;
  auto m=splash::format::Manifest::load(argv[1],argc>2);
  std::map<std::string,int> groups;
  std::set<uint32_t> rates,sizes;
  for (auto &[name,a]:m.matrices) {
    groups[a.group]++;
    if (a.n) rates.insert(a.rateCode());
    for (auto *t:{&a.inputScale,&a.outputScale,&a.data}) {
      if (!t->file) continue;
      uint8_t last;
      t->read(t->bytes-1,{&last,1});
      try { t->read(t->bytes,{&last,1}); return 3; }
      catch (const std::exception &) {}
    }
  }
  for (auto &[i,l]:m.experts) for (auto &r:l.records) if (r) sizes.insert(r.size);
  auto &d=m.descriptor;
  std::cout<<"MEASURED files bytes layers hidden vocab latent experts sizes sparse tokenHistory "
           <<m.files.size()<<" "<<m.bytes<<" "<<d.layers<<" "<<d.hidden<<" "<<d.vocabulary<<" "
           <<d.routedWidth<<" "<<d.experts<<" "<<sizes.size()<<" "<<d.sparseLayers<<" "<<d.tokenHistoryLayers<<"\n";
  std::cout<<"tensors matrices "<<m.tensors.size()<<" "<<m.matrices.size()<<"\n";
  for (auto &[g,n]:groups) std::cout<<g<<" "<<n<<"\n";
  for (auto n:rates) std::cout<<"MEASURED "<<(n>255?"stagger ":"SPEC1 ")<<(n&255)<<"\n";
  std::cout<<"PASS directory and tensor boundaries\n";
} catch (const std::exception &e) {
  std::cerr<<e.what()<<"\n"; return 1;
}
