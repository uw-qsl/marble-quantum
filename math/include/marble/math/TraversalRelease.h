#pragma once

#include <ranges>
#include <utility>
#include <vector>

namespace marble {

// The children of a node being destroyed, released without a native call per level: called from the node's
// destructor, it hands them to the outermost release in progress (of the same kind of child), which drops them one at
// a time, so that a child's destructor hands its own children on in turn. A chain of nodes nested 100,000 deep is
// released in one loop. What waits holds at most the nodes of the structure, and nothing is allocated unless a child
// dropped has children of its own to hand on. Example: a node owning `std::vector<std::shared_ptr<const Node>> parts`
// calls releaseChildrenIteratively(parts) in ~Node().
template <std::ranges::range Children> void releaseChildrenIteratively(Children &children) noexcept {
  using Owner = std::ranges::range_value_t<Children>;
  static thread_local std::vector<Owner> *outermost = nullptr;
  if (outermost != nullptr) {
    for (Owner &child : children) {
      if constexpr (requires(const Owner &owner) { owner.use_count(); }) {
        if (child.use_count() > 1) { // others still own it: dropped here, nothing of it released
          child.reset();
          continue;
        }
      }
      if (child) {
        outermost->push_back(std::move(child));
      }
    }
    return;
  }
  std::vector<Owner> waiting;
  outermost = &waiting;
  for (Owner &child : children) {
    const Owner dropped = std::move(child); // where it goes, its own children wait
  }
  while (!waiting.empty()) {
    const Owner last = std::move(waiting.back()); // dropped at the end of this step, its children waiting
    waiting.pop_back();
  }
  outermost = nullptr;
}

} // namespace marble
