#include "ane/Queue.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace splash::ane {
namespace {
// The service holds some 120 evaluations; two layers of a prompt pass add fewer than this.
constexpr size_t kInFlight = 64;
constexpr auto kLook = std::chrono::milliseconds(250);   // how often the thread looks for one that hangs
constexpr uint32_t kFailures = 3;   // the last of these is for good
}

struct Queue::State final {
  struct Job { Program::Binding binding; std::vector<Point> after; Point then; uint64_t id = 0; AwakeClock::time_point ready{}; };
  struct Event { metal::SharedEvent event; uint64_t last = 0; };

  State(metal::MetalBackend &backend, AwakeClock::duration bound) : backend(backend), bound(bound) {}

  // Under `mutex`.
  void retire(std::string why) {
    if (!retired) { reason = std::move(why); ++failures; }
    retired = true;
    waiting.clear();
    for (const Event &e : events) e.event.signal(e.last);
    changed.notify_all();
  }
  // Under `mutex`: the evaluations in the service whose points are all reached, and whether one of them has hung.
  bool hung() {
    const auto now = AwakeClock::now();
    for (Job &job : running) {
      if (job.ready == AwakeClock::time_point{}) {
        if (std::ranges::all_of(job.after, [](const Point &p) { return p.event.value() >= p.value; })) job.ready = now;
      } else if (now - job.ready > bound) return true;
    }
    return false;
  }

  metal::MetalBackend &backend;
  const AwakeClock::duration bound;
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<Event> events;
  std::deque<Job> waiting;
  std::list<Job> running;
  uint64_t lastId = 0;
  uint32_t failures = 0;
  bool retired = false, stopping = false;
  std::string reason;
  std::thread thread;
};

Queue::Queue(metal::MetalBackend &backend, AwakeClock::duration bound) : state_(std::make_shared<State>(backend, bound)) {
  state_->thread = std::thread([state = state_] {
    std::unique_lock lock(state->mutex);
    while (!state->stopping) {
      if (state->waiting.empty() || state->running.size() >= kInFlight) {
        state->changed.wait_for(lock, std::chrono::duration_cast<std::chrono::nanoseconds>(kLook));
        if (!state->retired && state->hung()) state->retire("an evaluation did not end in time");
        continue;
      }
      const uint64_t id = ++state->lastId;
      State::Job job = std::move(state->waiting.front());
      state->waiting.pop_front();
      job.id = id;
      const State::Job &kept = state->running.emplace_back(std::move(job));
      const Program::Binding binding = kept.binding;
      const std::vector<Point> after = kept.after;
      const Point then = kept.then;
      lock.unlock();
      std::string failure;
      try {
        Program::enqueue(binding, after, then, [state, id](bool success) {
          std::lock_guard guard(state->mutex);
          std::erase_if(state->running, [&](const State::Job &j) { return j.id == id; });
          if (!success && !state->retired) state->retire("an evaluation failed");
          state->changed.notify_all();
        });
      } catch (const std::exception &error) {
        failure = error.what();
      }
      lock.lock();
      if (!failure.empty()) {
        std::erase_if(state->running, [&](const State::Job &j) { return j.id == id; });
        state->retire(std::move(failure));
      }
    }
  });
}

Queue::~Queue() {
  {
    std::lock_guard lock(state_->mutex);
    if (!state_->running.empty() || !state_->waiting.empty()) state_->retire("the queue ended");
    state_->stopping = true;
    state_->changed.notify_all();
  }
  state_->thread.join();
}

uint32_t Queue::event() {
  std::lock_guard lock(state_->mutex);
  state_->events.push_back({state_->backend.newSharedEvent()});
  return static_cast<uint32_t>(state_->events.size() - 1);
}

Queue::Point Queue::next(uint32_t event) {
  std::lock_guard lock(state_->mutex);
  State::Event &e = state_->events.at(event);
  ++e.last;
  if (state_->retired) e.event.signal(e.last);
  return {e.event, e.last};
}

void Queue::add(const Program::Binding &binding, std::vector<Point> after, const Point &then) {
  std::lock_guard lock(state_->mutex);
  if (state_->retired) return;   // next() raised the event already
  state_->waiting.push_back({binding, std::move(after), then});
  state_->changed.notify_all();
}

bool Queue::settle() {
  std::unique_lock lock(state_->mutex);
  state_->changed.wait(lock, [&] { return state_->retired || (state_->waiting.empty() && state_->running.empty()); });
  return !state_->retired;
}

void Queue::retire(std::string reason) {
  std::lock_guard lock(state_->mutex);
  state_->retire(std::move(reason));
}

bool Queue::restart() {
  std::lock_guard lock(state_->mutex);
  if (state_->retired && state_->running.empty() && state_->failures < kFailures) state_->retired = false;
  return !state_->retired;
}

bool Queue::retired() const {
  std::lock_guard lock(state_->mutex);
  return state_->retired;
}

std::string Queue::reason() const {
  std::lock_guard lock(state_->mutex);
  return state_->reason;
}

} // namespace splash::ane
