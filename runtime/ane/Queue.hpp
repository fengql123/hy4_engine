#pragma once

#include "AwakeClock.hpp"
#include "ane/Program.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace splash::ane {

// Evaluations in the order they are added, on their way to the Neural Engine: a thread of the queue's hands the service as
// many at a time as it takes. The events they raise belong to the queue. If an evaluation fails or cannot start, or one that
// is ready does not end within `bound`, the queue retires: it raises every event to the highest value it handed out, so
// that no wait of the GPU's is left hanging, and drops what it still holds. What the GPU then computes is worthless, which
// settle() tells; the caller does the work again without the Neural Engine, and may then take the queue up again.
class Queue final {
public:
  using Point = Program::Point;

  Queue(metal::MetalBackend &backend, AwakeClock::duration bound);
  ~Queue();
  Queue(const Queue &) = delete;
  Queue &operator=(const Queue &) = delete;

  // A new event of the queue's, and the next value of one, which only the evaluation or command it is given to raises.
  [[nodiscard]] uint32_t event();
  [[nodiscard]] Point next(uint32_t event);

  void add(const Program::Binding &binding, std::vector<Point> after, const Point &then);

  // Once the commands that wait for them have ended: whether every evaluation added since the last call ran.
  [[nodiscard]] bool settle();
  void retire(std::string reason);
  // Takes evaluations again after it retired, if none of the earlier ones is still under way and it retired fewer than three
  // times. Whether it takes any.
  bool restart();
  [[nodiscard]] bool retired() const;
  [[nodiscard]] std::string reason() const;   // the first failure's; empty until it retires

private:
  struct State;
  std::shared_ptr<State> state_;   // shared with the evaluations' reports, which may come late
};

} // namespace splash::ane
