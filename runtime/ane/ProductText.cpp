#include "ane/ProductText.hpp"
#include "ane/Program.hpp"

namespace splash::ane {

std::string productText(const std::string &name, uint32_t rows, uint32_t inputs, uint32_t outputs, uint32_t count, Join join) {
  using Element = Surface::Element;
  const auto tensor = [](const char *type, uint32_t r, uint32_t w) {
    return std::string("tensor<") + type + ", [1, 1, " + std::to_string(r) + ", " + std::to_string(w) + "]>";
  };
  std::string head, body, result;
  const auto line = [&](const std::string &s) { body += "        " + s + ";\n"; };
  const auto input = [&](const std::string &n, uint32_t r, uint32_t w) {
    head += (head.empty() ? "" : ", ") + Surface::bufferType(r, w, Element::Int8) + " " + n;
    line(tensor("int8", r, w) + " " + n + "_t = tensor_buffer_to_tensor<ios17>(input = " + n + ")");
    line(tensor("fp16", r, w) + " " + n + "_d = dequantize(input = " + n + "_t, scale = fp16(0x1p-7))");
  };
  const uint32_t all = join == Join::Stack ? count * rows : rows;
  for (uint32_t i = 0; i < count; ++i) {
    const std::string n = std::to_string(i);
    input("w" + n, inputs, outputs);
    input("x" + n, rows, inputs);
    line(tensor("fp16", rows, outputs) + " m" + n + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = x" + n + "_d, y = w" + n + "_d)");
    if (!i || join == Join::Stack) result += (i ? ", m" : "m") + n;
    else {
      line(tensor("fp16", rows, outputs) + " s" + n + " = add(x = " + result + ", y = m" + n + ")");
      result = "s" + n;
    }
  }
  if (join == Join::Stack && count > 1) {
    line(tensor("fp16", all, outputs) + " all = concat(axis = int32(2), interleave = bool(false), values = (" + result + "))");
    result = "all";
  }
  line(Surface::bufferType(all, outputs, Element::Float16) + " y = tensor_to_tensor_buffer<ios17>(input = " + result +
       ", interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + Surface::strides(all, outputs, Element::Float16) + "))");
  return "    func " + name + "<ios18>(" + head + ") {\n" + body + "    } -> (y);\n";
}

} // namespace splash::ane
