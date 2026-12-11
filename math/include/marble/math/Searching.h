#pragma once

// The searches of MARBLE's C++, written here so that every standard library makes the same comparisons: a standard
// library decides for itself how many comparisons a search, a merge, a set operation or an ordered container's lookup
// makes, and of which values (libc++'s std::set asks a node both ways round where libstdc++'s asks it once), so with a
// comparison that charges the meter or fills a memo (an exact comparison) the same compilation would charge different
// steps on different platforms. The C++ gives such a comparison to marble::lower_bound and marble::OrderedTree instead
// (tools/check_names.py enforces it); LLVM's ADT has no ordered container that takes a comparison with state.
//
// marble::lower_bound is the bisection: the middle of what is left asked each time, about log2(n) comparisons.
// marble::OrderedTree keeps values in an order the caller's own comparisons find, and compares nothing by itself:
// lower_bound walks down from the root, asking the caller of one value a level whether it lies before the place sought;
// insert puts a value at a place such a search found, and erase takes one out, both by rotations alone. Its shape is a
// treap's (each value takes a priority from a fixed generator as it comes), so the same calls make the same
// comparisons everywhere, about 1.4 log2(n) a search among n values. A value stays where it was put (its iterators stay
// valid) until it is erased.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <ranges>
#include <type_traits>
#include <utility>

#include "marble/math/TraversalRelease.h"

namespace marble {

// The first element of `range` (ordered by comp of the projections) whose projection comp does not put before `value`;
// the end where it puts every one before it.
template <std::ranges::random_access_range R, class T, class Comp = std::ranges::less, class Proj = std::identity>
std::ranges::borrowed_iterator_t<R> lower_bound(R &&range, const T &value, Comp comp = {}, Proj proj = {}) {
  auto first = std::ranges::begin(range);
  auto left = std::ranges::distance(range);
  while (left > 0) {
    const auto half = left / 2;
    const auto middle = first + half;
    if (std::invoke(comp, std::invoke(proj, *middle), value)) {
      first = middle + 1;
      left -= half + 1;
    } else {
      left = half;
    }
  }
  return first;
}

template <class Value> class OrderedTree {
  struct Node {
    explicit Node(Value v, std::uint64_t p) : value(std::move(v)), priority(p) {}
    Node(const Node &) = delete;
    Node &operator=(const Node &) = delete;
    Node(Node &&) = delete;
    Node &operator=(Node &&) = delete;
    // its subtrees released without a native call per level of the tree
    ~Node() {
      std::array<std::unique_ptr<Node>, 2> children{std::move(left), std::move(right)};
      releaseChildrenIteratively(children);
    }

    Value value;
    std::uint64_t priority;
    Node *parent = nullptr;
    std::unique_ptr<Node> left;
    std::unique_ptr<Node> right;
  };

  template <bool Constant> class Iterator {
  public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = Value;
    using difference_type = std::ptrdiff_t;
    using pointer = std::conditional_t<Constant, const Value *, Value *>;
    using reference = std::conditional_t<Constant, const Value &, Value &>;

    Iterator() = default;
    // a value's place, from where it may be changed to where it may only be read
    template <bool Other>
      requires(Constant && !Other)
    Iterator(const Iterator<Other> &other) : node_(other.node_), tree_(other.tree_) {}

    reference operator*() const { return node_->value; }
    pointer operator->() const { return &node_->value; }
    Iterator &operator++() {
      node_ = OrderedTree::next(node_);
      return *this;
    }
    Iterator operator++(int) {
      Iterator before = *this;
      ++*this;
      return before;
    }
    // the end's previous is the last value
    Iterator &operator--() {
      node_ = node_ == nullptr ? OrderedTree::last(tree_->root_.get()) : OrderedTree::previous(node_);
      return *this;
    }
    Iterator operator--(int) {
      Iterator before = *this;
      --*this;
      return before;
    }
    friend bool operator==(const Iterator &a, const Iterator &b) { return a.node_ == b.node_; }

  private:
    friend class OrderedTree;
    template <bool> friend class Iterator;
    Iterator(Node *node, const OrderedTree *tree) : node_(node), tree_(tree) {}
    Node *node_ = nullptr;
    const OrderedTree *tree_ = nullptr;
  };

public:
  using value_type = Value;
  using iterator = Iterator<false>;
  using const_iterator = Iterator<true>;

  OrderedTree() = default;
  OrderedTree(const OrderedTree &) = delete;
  OrderedTree &operator=(const OrderedTree &) = delete;
  OrderedTree(OrderedTree &&) = delete; // its iterators refer to it
  OrderedTree &operator=(OrderedTree &&) = delete;
  ~OrderedTree() = default;

  [[nodiscard]] std::size_t size() const { return size_; }
  [[nodiscard]] bool empty() const { return size_ == 0; }
  iterator begin() { return {first(root_.get()), this}; }
  iterator end() { return {nullptr, this}; }
  [[nodiscard]] const_iterator begin() const { return {first(root_.get()), this}; }
  [[nodiscard]] const_iterator end() const { return {nullptr, this}; }

  // The first value `before` does not put before the place sought (end where it puts every value there): from the
  // root down, before(value) asked of one value a level, the next lower where it answers false, higher where true.
  template <class Before> iterator lower_bound(Before &&before) {
    Node *found = nullptr;
    for (Node *n = root_.get(); n != nullptr;) {
      if (before(std::as_const(n->value))) {
        n = n->right.get();
      } else {
        found = n;
        n = n->left.get();
      }
    }
    return {found, this};
  }

  // `value` put just before `at` (the end: after every value), comparing nothing: where it belongs is the caller's to
  // have found (lower_bound). Its place is returned.
  iterator insert(const_iterator at, Value value) {
    seed_ = (seed_ * 6364136223846793005ULL) + 1442695040888963407ULL;  // Knuth's linear congruential generator
    auto made = std::make_unique<Node>(std::move(value), seed_ >> 11U); // the generator's high bits
    Node *node = made.get();
    Node *beside = at.node_;
    if (root_ == nullptr) {
      root_ = std::move(made);
    } else if (beside != nullptr && beside->left == nullptr) {
      node->parent = beside;
      beside->left = std::move(made); // the leftmost below the value it goes before
    } else {
      Node *above = beside == nullptr ? last(root_.get()) : last(beside->left.get());
      node->parent = above;
      above->right = std::move(made); // the rightmost below the value it goes after
    }
    while (node->parent != nullptr && node->priority > node->parent->priority) {
      rotateUp(node);
    }
    ++size_;
    return {node, this};
  }

  // The value at `at` taken out, comparing nothing; the place after it is returned.
  iterator erase(const_iterator at) {
    Node *node = at.node_;
    Node *after = next(node);
    while (node->left != nullptr || node->right != nullptr) { // down to a leaf, the higher priority child above it
      Node *child = node->left == nullptr                          ? node->right.get()
                    : node->right == nullptr                       ? node->left.get()
                    : node->left->priority > node->right->priority ? node->left.get()
                                                                   : node->right.get();
      rotateUp(child);
    }
    ownerOf(node).reset();
    --size_;
    return {after, this};
  }

private:
  static Node *first(Node *n) {
    while (n != nullptr && n->left != nullptr) {
      n = n->left.get();
    }
    return n;
  }
  static Node *last(Node *n) {
    while (n != nullptr && n->right != nullptr) {
      n = n->right.get();
    }
    return n;
  }
  static Node *next(Node *n) {
    if (n->right != nullptr) {
      return first(n->right.get());
    }
    while (n->parent != nullptr && n->parent->right.get() == n) {
      n = n->parent;
    }
    return n->parent;
  }
  static Node *previous(Node *n) {
    if (n->left != nullptr) {
      return last(n->left.get());
    }
    while (n->parent != nullptr && n->parent->left.get() == n) {
      n = n->parent;
    }
    return n->parent;
  }
  // The pointer that holds n: the root's, or its parent's on its side.
  std::unique_ptr<Node> &ownerOf(const Node *n) {
    if (n->parent == nullptr) {
      return root_;
    }
    return n->parent->left.get() == n ? n->parent->left : n->parent->right;
  }
  // n takes its parent's place, the parent becoming n's child on the other side; the order is unchanged.
  void rotateUp(Node *n) {
    Node *parent = n->parent;
    std::unique_ptr<Node> &holder = ownerOf(parent);
    const bool fromLeft = parent->left.get() == n;
    std::unique_ptr<Node> &side = fromLeft ? parent->left : parent->right; // holds n
    std::unique_ptr<Node> &inner = fromLeft ? n->right : n->left;          // goes to the parent, where n was
    std::unique_ptr<Node> taken = std::move(side);
    side = std::move(inner);
    if (side != nullptr) {
      side->parent = parent;
    }
    n->parent = parent->parent;
    inner = std::move(holder); // the parent, under n
    parent->parent = n;
    holder = std::move(taken);
  }

  std::unique_ptr<Node> root_;
  std::size_t size_ = 0;
  std::uint64_t seed_ = 0x9E3779B97F4A7C15ULL;
};

} // namespace marble
