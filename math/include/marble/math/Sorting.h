#pragma once

// The orderings of MARBLE's C++, written here so that every standard library makes the same comparisons in the same
// order: marble::sort in place of std::sort, std::stable_sort, their ranges forms, llvm::sort and qsort;
// marble::push_heap, marble::pop_heap and marble::PriorityQueue in place of the standard heaps and std::priority_queue
// (tools/check_names.py enforces both). libc++ and libstdc++ sort and sift by different algorithms, so with them a
// comparator that memoizes (Context::compare keeps each pair of symbols it compares and charges steps for a new one;
// the ordinal run's compare holds and charges steps) would charge different counts on different platforms, and a tie
// could fall either way, so a compilation's report could differ between platforms.
//
// marble::sort is a stable merge sort: equal elements keep their order; O(n log n) comparisons, and a buffer of n/2
// elements past the insertion runs. The heaps are binary max-heaps under `comp` (its greatest on top), as the standard
// ones: push sifts the new last element up, pop sifts the last element down from the top, each by the fewest
// comparisons its own rule makes.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

#include "marble/math/TraversalStack.h"

namespace marble {
namespace sort_detail {

// Runs this short are sorted by insertion, with no buffer: most of MARBLE's sorts are of a monomial's few factors.
inline constexpr std::ptrdiff_t kInsertionRun = 16;

template <class It, class Comp, class Proj> void insertion(const It &first, const It &last, Comp &comp, Proj &proj) {
  if (first == last) {
    return;
  }
  for (It i = std::next(first); i != last; ++i) {
    It j = i; // where *i goes: after the last element not greater than it (stable)
    while (j != first && std::invoke(comp, std::invoke(proj, *i), std::invoke(proj, *(j - 1)))) {
      --j;
    }
    std::rotate(j, i, std::next(i));
  }
}

template <class It, class Buffer, class Comp, class Proj>
void merge_sort(const It &first, const It &last, Buffer &buffer, Comp &comp, Proj &proj) {
  struct Frame {
    It begin;
    It end;
    bool merge = false;
  };
  TraversalStack<Frame> frames;
  frames.push({.begin = first, .end = last});
  while (!frames.empty()) {
    const auto [begin, end, merge] = frames.top();
    frames.pop();
    const std::ptrdiff_t count = end - begin;
    if (count <= kInsertionRun) {
      insertion(begin, end, comp, proj);
      continue;
    }
    const It mid = begin + count / 2;
    if (!merge) {
      // Keep the comparisons in the same left, right, merge order.
      frames.push({.begin = begin, .end = end, .merge = true});
      frames.push({.begin = mid, .end = end});
      frames.push({.begin = begin, .end = mid});
      continue;
    }
    if (!std::invoke(comp, std::invoke(proj, *mid), std::invoke(proj, *(mid - 1)))) {
      continue; // already in order
    }
    buffer.clear();
    buffer.insert(buffer.end(), std::make_move_iterator(begin), std::make_move_iterator(mid));
    auto left = buffer.begin();
    It right = mid;
    It out = begin;
    while (left != buffer.end() && right != end) { // the left run's element begin on a tie: stable
      if (std::invoke(comp, std::invoke(proj, *right), std::invoke(proj, *left))) {
        *out++ = std::move(*right++);
      } else {
        *out++ = std::move(*left++);
      }
    }
    std::move(left, buffer.end(), out); // what is left of the right run is in place already
  }
}

} // namespace sort_detail

template <std::random_access_iterator It, std::sentinel_for<It> S, class Comp = std::ranges::less,
          class Proj = std::identity>
  requires std::sortable<It, Comp, Proj>
void sort(const It &first, const S &last_sentinel, Comp comp = {}, Proj proj = {}) {
  const It last = std::ranges::next(first, last_sentinel);
  if (last - first <= sort_detail::kInsertionRun) {
    sort_detail::insertion(first, last, comp, proj);
    return;
  }
  std::vector<std::iter_value_t<It>> buffer;
  buffer.reserve(static_cast<std::size_t>((last - first) / 2 + 1));
  sort_detail::merge_sort(first, last, buffer, comp, proj);
}

template <std::ranges::random_access_range R, class Comp = std::ranges::less, class Proj = std::identity>
  requires std::sortable<std::ranges::iterator_t<R>, Comp, Proj>
void sort(R &&range, Comp comp = {}, Proj proj = {}) {
  marble::sort(std::ranges::begin(range), std::ranges::end(range), std::move(comp), std::move(proj));
}

namespace heap_detail {

// The hole at `hole` (of the heap [first, first + n)) filled by `value`, moved up past each parent less than it.
template <class It, class T, class Comp> void sift_up(It first, std::ptrdiff_t hole, T value, Comp &comp) {
  while (hole > 0) {
    const std::ptrdiff_t parent = (hole - 1) / 2;
    if (!std::invoke(comp, *(first + parent), value)) {
      break;
    }
    *(first + hole) = std::move(*(first + parent));
    hole = parent;
  }
  *(first + hole) = std::move(value);
}

// The hole at the top of the heap [first, first + n) filled by `value`, moved down past each greater child (the
// greater of two, the left on a tie).
template <class It, class T, class Comp> void sift_down(It first, std::ptrdiff_t n, T value, Comp &comp) {
  std::ptrdiff_t hole = 0;
  for (std::ptrdiff_t child = 1; child < n; child = 2 * hole + 1) {
    if (child + 1 < n && std::invoke(comp, *(first + child), *(first + child + 1))) {
      ++child;
    }
    if (!std::invoke(comp, value, *(first + child))) {
      break;
    }
    *(first + hole) = std::move(*(first + child));
    hole = child;
  }
  *(first + hole) = std::move(value);
}

} // namespace heap_detail

// [first, last − 1) a heap: *(last − 1) taken into it, so that [first, last) is one.
template <std::random_access_iterator It, class Comp = std::ranges::less>
  requires std::sortable<It, Comp>
void push_heap(It first, It last, Comp comp = {}) {
  if (last - first > 1) {
    heap_detail::sift_up(first, last - first - 1, std::move(*(last - 1)), comp);
  }
}

// [first, last) a heap: its top moved to last − 1, and [first, last − 1) a heap of the rest.
template <std::random_access_iterator It, class Comp = std::ranges::less>
  requires std::sortable<It, Comp>
void pop_heap(It first, It last, Comp comp = {}) {
  if (last - first > 1) { // the top to the end, the old end sifted down from the top
    heap_detail::sift_down(first, last - first - 1, std::exchange(*(last - 1), std::move(*first)), comp);
  }
}

// std::priority_queue's interface on marble::push_heap and marble::pop_heap: the greatest under `Comp` on top.
template <class T, class Comp = std::less<T>> class PriorityQueue {
public:
  PriorityQueue() = default;
  explicit PriorityQueue(Comp comp) : comp_(std::move(comp)) {}

  [[nodiscard]] bool empty() const { return items_.empty(); }
  [[nodiscard]] std::size_t size() const { return items_.size(); }
  [[nodiscard]] const T &top() const { return items_.front(); }
  void push(T value) {
    items_.push_back(std::move(value));
    marble::push_heap(items_.begin(), items_.end(), comp_);
  }
  void pop() {
    marble::pop_heap(items_.begin(), items_.end(), comp_);
    items_.pop_back();
  }

private:
  std::vector<T> items_;
  Comp comp_{};
};

} // namespace marble
