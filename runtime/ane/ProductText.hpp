#pragma once

#include <cstdint>
#include <string>

namespace splash::ane {

// The text of a function of a program (Program): `count` products of whole numbers of 8 bits, x_i [rows][inputs] by w_i [inputs][outputs], both over 128,
// whose results in half precision it adds up, or stacks as [count x rows][outputs]. Its inputs are named w0, x0, w1, x1, ..., its output y.
enum class Join : uint8_t { Sum, Stack };
[[nodiscard]] std::string productText(const std::string &name, uint32_t rows, uint32_t inputs, uint32_t outputs, uint32_t count, Join join);

} // namespace splash::ane
