// The strip a prompt leaves for the next request with the same prompt (hy4/PromptTail.hpp): found by its checkpoint, its
// tokens and the lengths of its memory, kept by its holder while the budget drops it, and copied back whole.
#include "TestChecks.hpp"
#include "hy4/PromptTail.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

using splash::hy4::PromptTail;
using splash::test::rejects;
using splash::test::require;

namespace {
struct Memory {
  std::vector<std::byte> page, logits;
  std::array<PromptTail::Bytes, 2> pieces;
  Memory(std::size_t pageBytes, std::size_t logitBytes, int fill)
      : page(pageBytes, std::byte(fill)), logits(logitBytes, std::byte(fill + 1)), pieces{page, logits} {}
};
} // namespace

int main() {
  try {
    const std::vector<uint32_t> prompt{1, 2, 3}, other{1, 2, 4};
    auto checkpoint = std::make_shared<const int>(7);
    Memory first(4096, 512, 10), second(4096, 512, 20), target(4096, 512, 0);
    PromptTail tails(6000);
    require(!tails.find(checkpoint, prompt, target.pieces), "an empty store found a strip");
    tails.save(checkpoint, prompt, first.pieces);
    require(tails.bytes() > 4096 + 512 && tails.bytes() <= 6000, "the bytes of a strip");
    require(!tails.find({}, prompt, target.pieces), "a strip without a checkpoint");
    require(!tails.find(std::make_shared<const int>(7), prompt, target.pieces), "a strip of another checkpoint");
    require(!tails.find(checkpoint, other, target.pieces), "a strip of another prompt");
    Memory shorter(4096, 256, 0);
    require(!tails.find(checkpoint, prompt, shorter.pieces), "a strip of other lengths");

    // A command finds the strip before its first pass and restores it after its last; the budget may drop it between.
    const auto held = tails.find(checkpoint, prompt, target.pieces);
    require(held && held->suffix == prompt, "the strip saved for the prompt");
    tails.save(checkpoint, other, second.pieces);
    require(!tails.find(checkpoint, prompt, target.pieces), "the budget holds one strip");
    held->restore(target.pieces);
    require(target.page == first.page && target.logits == first.logits, "the strip its holder kept");
    rejects([&] { held->restore(shorter.pieces); }, "does not fit", "a strip copied to other lengths");

    // Its checkpoint gone, no request can find it, and the next strip takes its place.
    const auto next = std::make_shared<const int>(8);
    checkpoint.reset();
    tails.save(next, prompt, first.pieces);
    require(tails.find(next, prompt, target.pieces) != nullptr, "the strip after an expired one");
    Memory large(8192, 512, 1);
    tails.save(next, other, large.pieces);
    require(!tails.find(next, other, large.pieces) && tails.find(next, prompt, target.pieces),
            "a strip above the budget is not kept and drops none");
    std::cout << "prompt tail: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "prompt tail: " << error.what() << "\n";
    return 1;
  }
}
