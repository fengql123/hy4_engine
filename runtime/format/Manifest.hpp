#pragma once

#include "format/ExpertRecords.hpp"
#include "hy4/Descriptor.hpp"

namespace splash::format {
using Tensor = model::SourceTensor;
struct Matrix {
  std::string group;
  bool byteGrid=false, readout=false, stagger=false;
  uint32_t in{}, out{}, n{}, mult{}, mask{}, blockIn{}, blockOut{};
  // A separate Metal specialization for stagger, without changing the
  // number of words per tile or the existing SPEC1 pipeline keys.
  uint32_t rateCode() const { return n | (stagger ? 256u : 0u); }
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
  static Manifest load(const std::filesystem::path &root, bool verify=false,
                       const std::filesystem::path &tables="install");
};
} // namespace splash::format
