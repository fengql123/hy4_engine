#pragma once

#include "format/ExpertRecords.hpp"
#include "hy4/Descriptor.hpp"
#include <bit>

namespace splash::format {
using Tensor = model::SourceTensor;
struct Matrix {
  std::string group;
  bool readout=false;
  uint32_t in{}, out{}, n{}, mult{}, mask{}, blockIn{}, blockOut{};
  enum class Code : uint32_t { Spec1=0, Pair=2, Quad=3 };
  Code code=Code::Spec1;
  uint32_t window{}, rot{}, mask1{};
  float factor=1;
  bool custom() const { return code!=Code::Spec1; }
  uint32_t rateCode() const { return n | (uint32_t(code)<<8); }
  bool sameDecoder(const Matrix &m) const {
    return rateCode()==m.rateCode() && mult==m.mult && mask==m.mask &&
           window==m.window && rot==m.rot && mask1==m.mask1 &&
           std::bit_cast<uint32_t>(factor)==std::bit_cast<uint32_t>(m.factor);
  }
  std::vector<uint32_t> constants() const {
    std::vector<uint32_t> c{rateCode(),mult,mask,blockOut};
    if (!custom() && window==16) c.push_back(window);
    if (custom()) c.insert(c.end(),{window|(rot<<8),mask1,std::bit_cast<uint32_t>(factor)});
    return c;
  }
  uint32_t scaleGroup{}, mixGroup{};
  std::vector<uint32_t> permutation;
  std::vector<int8_t> signs;
  Tensor data, inputScale, outputScale;
};
struct Manifest {
  hy4::Descriptor descriptor;
  std::string name;
  std::vector<Source> files;
  uint64_t bytes{};
  std::map<uint32_t, Layer> experts;
  std::map<std::string, Matrix> matrices;
  std::map<std::string, Tensor> tensors;
  // Reads only directories. verify=true additionally checks every payload.
  static Manifest load(const std::filesystem::path &root, bool verify=false);
};
} // namespace splash::format
