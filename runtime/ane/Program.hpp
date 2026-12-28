// Derived from Splash (Apache-2.0): runtime/ane/Program.hpp at upstream commit d40c250f. Modified for the Hy4 engine.
#pragma once

#include "AwakeClock.hpp"
#include "metal/MetalBackend.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ane {

// A matrix the GPU and the Neural Engine share without a copy: rows of fp16 or int8 elements, each row padded to 64
// bytes, from the first page of a Shared buffer's view on. The IOSurface over them that the Neural Engine takes lies on
// the buffer's own memory, so any scratch of the GPU's can hold one.
struct Surface final {
  enum class Element : uint8_t { Float16, Int8 };

  [[nodiscard]] static Surface over(const metal::MetalBuffer &memory, uint32_t rows, uint32_t width, Element element);
  // The bytes of a row, and the whole pages such a matrix takes.
  [[nodiscard]] static uint32_t rowBytes(uint32_t width, Element element) noexcept;
  [[nodiscard]] static uint64_t bytes(uint32_t rows, uint32_t width, Element element) noexcept;
  // The MIL type of the leading `rows` rows of such a matrix as a program reads or writes them.
  [[nodiscard]] static std::string bufferType(uint32_t rows, uint32_t width, Element element);
  [[nodiscard]] static std::string strides(uint32_t rows, uint32_t width, Element element);

  std::shared_ptr<void> surface;
  metal::MetalBuffer memory;
};

// Where programs keep their sources, which the service's compilations are named after: hy4-ane in the per-user cache
// directory. Throws if macOS names no such directory.
[[nodiscard]] std::filesystem::path cacheDirectory();

// Why no Program can run in this process: the private interface it uses does not load, or lacks or changed a class or
// method; none when one can. Compiles nothing.
[[nodiscard]] std::optional<std::string> unavailable();

// A MIL program compiled and loaded on the Neural Engine through the private AppleNeuralEngine client, the service
// behind Core ML. Each of its functions is a procedure of the loaded model. Evaluations run asynchronously, ordered
// against Metal work by shared events; two that are ready at once run in either order. A program throws a
// std::runtime_error for a class or selector the client lacks, a method whose type encoding differs from the one this
// client declares, a step the service refuses and an Objective-C exception it raises.
class Program final {
public:
  // How long a caller waits for the service to compile, load or unload a program, and what ends the wait before. The
  // service's work for every Program of the process runs in turn on one queue; work whose caller stopped waiting runs to
  // its end.
  explicit Program(std::string_view mil, AwakeClock::duration limit, const std::atomic<bool> *leave = nullptr,
                   const std::filesystem::path &cache = cacheDirectory());
  ~Program();
  Program(const Program &) = delete;
  Program &operator=(const Program &) = delete;

  // The procedure of the function named `function`, and its input names in the order bind() takes their surfaces.
  [[nodiscard]] uint32_t procedure(std::string_view function) const;
  [[nodiscard]] const std::vector<std::string> &inputs(uint32_t procedure) const;

  // A procedure over fixed surfaces as the service takes an evaluation of it. It keeps the surfaces alive; copies share it.
  class Binding final {
  public:
    Binding() = default;
    explicit operator bool() const noexcept { return bool(state_); }
  private:
    struct State;
    explicit Binding(std::shared_ptr<const State> state) : state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
    friend class Program;
  };
  [[nodiscard]] Binding bind(uint32_t procedure, std::span<const Surface> inputs, const Surface &output) const;

  // An event value an evaluation waits for, or raises the event to once it is done.
  struct Point final {
    metal::SharedEvent event;
    uint64_t value = 0;
  };
  // Queues one evaluation of `binding` that starts once every point of `after` is reached and then raises `then`. Throws
  // if it cannot be queued; `done` is then never called. Otherwise `done` is called at most once, on a thread of the
  // service's or before this returns, with whether the evaluation ran: a failed one does not raise its event.
  static void enqueue(const Binding &binding, std::span<const Point> after, const Point &then,
                      std::function<void(bool)> done);

private:
  struct Impl;
  std::shared_ptr<Impl> impl_;   // shared with the work queued for the service
  AwakeClock::duration limit_;
};

} // namespace splash::ane
