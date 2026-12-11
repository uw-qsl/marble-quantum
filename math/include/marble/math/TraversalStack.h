#pragma once

#include <utility>
#include <vector>

namespace marble {

// Frames are bounded by the input being traversed. Their storage stays off the native stack.
template <class Frame> class TraversalStack {
public:
  ~TraversalStack() {
    while (!frames_.empty()) {
      frames_.pop_back();
    }
  }
  [[nodiscard]] bool empty() const { return frames_.empty(); }
  [[nodiscard]] Frame &top() { return frames_.back(); }
  void push(Frame frame) { frames_.push_back(std::move(frame)); }
  void pop() { frames_.pop_back(); }

private:
  std::vector<Frame> frames_;
};

} // namespace marble
