// Derived from Splash (Apache-2.0): dev/benchmarks/decode_profile.mm at upstream commit d40c250f. Modified for the Hy4 engine.
// Splash dispatch attribution. Called only by the isolated profile build.
#include "metal/BackendInstrumentation.hpp"
#include "DispatchReplay.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>
namespace splash::benchmark::profile {
struct Attribution final {
  uint64_t dispatches = 0;
  double gpuSeconds = 0.0;
};

using Table = std::map<std::string, Attribution>;

void accumulate(Table &table, std::span<const metal::DispatchTiming> timings) {
  for (const metal::DispatchTiming &timing : timings) {
    Attribution &entry = table[timing.pipelineName];
    ++entry.dispatches;
    entry.gpuSeconds += timing.gpuSeconds;
  }
}

// `fusedGpuSeconds` is already per unit of work; the table accumulated
// `divisor` units.
void print(const std::string &title, const Table &table, double divisor,
           double fusedGpuSeconds) {
  std::vector<std::pair<std::string, Attribution>> rows(table.begin(),
                                                        table.end());
  std::sort(rows.begin(), rows.end(), [](const auto &left, const auto &right) {
    return left.second.gpuSeconds > right.second.gpuSeconds;
  });
  double total = 0.0;
  uint64_t dispatches = 0;
  for (const auto &[_, entry] : rows) {
    total += entry.gpuSeconds;
    dispatches += entry.dispatches;
  }
  std::printf("\n== %s: %.2f ms fused, %.2f ms as %llu separate dispatches ==\n",
              title.c_str(), fusedGpuSeconds * 1e3, total * 1e3 / divisor,
              static_cast<unsigned long long>(dispatches / divisor));
  std::printf("%-44s %9s %10s %6s\n", "pipeline", "count", "gpu_ms", "share");
  for (const auto &[name, entry] : rows) {
    std::printf("%-44s %9.1f %10.3f %5.1f%%\n", name.c_str(),
                entry.dispatches / divisor, entry.gpuSeconds * 1e3 / divisor,
                entry.gpuSeconds / total * 100.0);
  }
}

std::map<uint32_t, std::pair<uint64_t, Table>> &rowTables();
void reset(metal::MetalBackend &backend) {
  metal::BackendInstrumentation::setDispatchProfiling(backend,true);
}
void finish(metal::MetalBackend &backend) {
  Table table;
  auto timings=metal::BackendInstrumentation::takeDispatchProfile(backend);
  metal::BackendInstrumentation::setDispatchProfiling(backend,false);
  accumulate(table,timings);
  if (table.empty() && rowTables().empty()) throw std::runtime_error("no dispatch data");
  for (const auto &[name,entry]:table)
    std::printf("MEASURED isolated %s %llu %.6f\n",name.c_str(),
        static_cast<unsigned long long>(entry.dispatches),entry.gpuSeconds*1e3);
}
// The dispatches since the last call, filed under a pass's row count.
std::map<uint32_t, std::pair<uint64_t, Table>> &rowTables() {
  static std::map<uint32_t, std::pair<uint64_t, Table>> tables;
  return tables;
}
void takeRows(metal::MetalBackend &backend, uint32_t rows) {
  auto timings = metal::BackendInstrumentation::takeDispatchProfile(backend);
  auto &entry = rowTables()[rows];
  ++entry.first;
  accumulate(entry.second, timings);
}
void printRows() {
  for (const auto &[rows, entry] : rowTables())
    for (const auto &[name, a] : entry.second)
      std::printf("MEASURED rowprofile rows %u passes %llu %s %llu %.6f\n", rows,
                  static_cast<unsigned long long>(entry.first), name.c_str(),
                  static_cast<unsigned long long>(a.dispatches), a.gpuSeconds * 1e3);
  rowTables().clear();
}
} // namespace splash::benchmark::profile
