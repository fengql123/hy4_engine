// Derived from Splash (Apache-2.0): dev/tests/engine/native_loop_test_main.cpp at upstream commit d40c250f. Unchanged.
#include "TestMetalMemory.hpp"
#include "TestRegistry.hpp"

#include <span>

using namespace splash;

std::span<const test::TestCase> wireTests();
std::span<const test::TestCase> weightsTests();
std::span<const test::TestCase> memoryTests();

int main(int argc, char **argv) {
  const test::TestGroup groups[] = {{"wire", wireTests()}, {"weights", weightsTests()}, {"memory", memoryTests()}};
  return test::runTests("native-engine-loop", groups, argc, argv, [] { test::metalStatistics() = {}; });
}
