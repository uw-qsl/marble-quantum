#pragma once

// Values kept once each, in their exact order where every comparison that places them is decided, and apart where one
// is not. A value is placed in the order only where its comparisons with both neighbours it would sit between are
// decided, so the ordered values are always in their true order (every comparison between neighbours decided), and a
// value kept before is never taken for the one being placed, nor removed. A value some comparison leaves undecided is
// kept apart and compared with every later one by equality alone. The comparisons are the code's own, the same on
// every platform (marble::OrderedTree): a search asks one ordered value a level, and placing a value asks nothing
// again.
//
// Example: selection's interning of α values (Selector::interned). Math decides most comparisons by enclosures, the
// rest exactly, and a few not at all (a decision stopped at its limit): 3·(3·√5) is found equal to an earlier 9·√5 in
// about log n comparisons among n values, and a value whose comparison with its neighbour is undecided is kept apart.

#include "Support/KeptWords.h"
#include "marble/math/Searching.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace marble::select {

// Order: order(a, b) for two different values is whether a < b where that is decided, none where it is not. Same:
// same(a, b) is whether a = b is decided true. Value is compared by == for identity (an expression's id).
template <class Value, class Order, class Same> class ValueOrder {
public:
  ValueOrder(Order order, Same same) : order_(std::move(order)), same_(std::move(same)) {}
  ValueOrder(const ValueOrder &) = delete;
  ValueOrder &operator=(const ValueOrder &) = delete;
  ValueOrder(ValueOrder &&) = delete;
  ValueOrder &operator=(ValueOrder &&) = delete;
  ~ValueOrder() = default;

  // The words a value kept takes (Support/KeptWords.h): an entry of the ordered values (a tree's node: its three links
  // and its priority beside the value), or an entry of those kept apart.
  static constexpr std::uint64_t kOrderedWords = kTreeEntryWords<Value>;
  static constexpr std::uint64_t kApartWords = kKeptWords<Value>;

  struct Kept {
    Value value;             // the value kept equal to the one asked, else the one asked, kept now
    std::uint64_t words = 0; // the words kept now: none where an equal value was kept before
  };

  // The kept value equal to `v`, else `v`, kept now: in the order where its place there is decided, else apart.
  Kept keep(const Value &v) {
    for (const Value &other : apart_) {
      if (other == v || same_(other, v)) {
        return {.value = other};
      }
    }
    undecided_ = false;
    // the first ordered value not decided less than v; every one the search went past is decided less than v, the one
    // before `at` among them
    const auto at = ordered_.lower_bound([&](const Value &kept) { return less(kept, v); });
    if (at != ordered_.end() && (*at == v || same_(*at, v))) {
      return {.value = *at}; // equal by math, wherever the search ended
    }
    // its place: after the one before it (decided less than v by the search) and before the one at it (v decided less
    // than it)
    if (!undecided_ && (at == ordered_.end() || less(v, *at)) && !undecided_) {
      ordered_.insert(at, v);
      return {.value = v, .words = kOrderedWords};
    }
    apart_.push_back(v);
    return {.value = v, .words = kApartWords};
  }

  // The values in the order, least first, and those kept apart.
  [[nodiscard]] std::vector<Value> inOrder() const { return {ordered_.begin(), ordered_.end()}; }
  [[nodiscard]] const std::vector<Value> &apart() const { return apart_; }

private:
  // a decided a < b; a comparison not decided answers false and is recorded (undecided_), so that nothing is placed on
  // it
  bool less(const Value &a, const Value &b) {
    if (a == b) {
      return false;
    }
    const std::optional<bool> answer = order_(a, b);
    undecided_ = undecided_ || !answer.has_value();
    return answer.value_or(false);
  }
  Order order_;
  Same same_;
  bool undecided_ = false;
  OrderedTree<Value> ordered_;
  std::vector<Value> apart_;
};

} // namespace marble::select
