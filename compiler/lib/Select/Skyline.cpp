#include "Skyline.h"

#include <format>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/TraversalRelease.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::select {

std::optional<CountKey> countKey(math::ExactExprs &x, const math::OpenInteger &count) {
  if (const math::Integer *digits = count.written(); digits != nullptr) {
    if (const std::optional<std::uint64_t> word =
            digits->as_natural_at_most(std::numeric_limits<std::uint64_t>::max())) {
      return CountKey::word(*word);
    }
  }
  std::optional<math::Dyadic> place = countPlace(x, count);
  if (!place) {
    return std::nullopt;
  }
  return CountKey::wide(*std::move(place));
}

SkylineMember memberOf(math::ExactExprs &x, const Realization &p, const Values &v, std::size_t slot, std::size_t target,
                       bool cliffords) {
  SkylineMember out{.realization = &p, .slot = slot, .efficient = p.efficient, .serial = p.serial.value};
  if (v.past.empty() || !v.ordered(target) || v.open[target] != Values::Open::none || !v.alphaBounds[target]) {
    return out;
  }
  const Values::Counts its = v.countsAt(target); // written counts, or those past a budget
  const std::optional<CountKey> t = countKey(x, its.t);
  const std::optional<CountKey> r = countKey(x, its.r);
  const std::optional<CountKey> qubits = countKey(x, its.qubits);
  const std::optional<CountKey> counted = cliffords ? countKey(x, its.cliffords) : std::optional(CountKey());
  if (!t || !r || !qubits || !counted) {
    return out; // a count kept open with no place: always looked at
  }
  out.t = *t;
  out.r = *r;
  out.qubits = *qubits;
  out.cliffords = *counted;
  out.keyed = true;
  out.lo = v.alphaBounds[target]->first;
  out.hi = v.alphaBounds[target]->second;
  return out;
}

struct Skyline::Node {
  Node() = default;
  Node(const Node &) = delete;
  Node &operator=(const Node &) = delete;
  Node(Node &&) = delete;
  Node &operator=(Node &&) = delete;
  // Its subtrees released without a native call per level of the tree.
  ~Node() {
    std::array<std::unique_ptr<Node>, 2> children{std::move(left), std::move(right)};
    releaseChildrenIteratively(children);
  }

  const SkylineMember *member = nullptr;
  std::uint64_t priority = 0;
  std::unique_ptr<Node> left;
  std::unique_ptr<Node> right;
  // the members below it (it among them) with the least and the greatest T, R, qubits and Cliffords, and the greatest
  // upper end of α: read through them, so that pulling a node up copies no number (a member stays where it is while it
  // is in the index, and every node above it is pulled again when it leaves)
  const SkylineMember *minT = nullptr, *minR = nullptr, *minQ = nullptr, *minC = nullptr;
  const SkylineMember *maxT = nullptr, *maxR = nullptr, *maxQ = nullptr, *maxC = nullptr, *maxHi = nullptr;
  // The words its fields take where it is kept (Support/KeptWords.h): its member, priority and two subtrees, and the
  // nine members holding its aggregates. A field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(member)> + kKeptWords<decltype(priority)> +
                                          kKeptWords<decltype(left)> + kKeptWords<decltype(right)> +
                                          (kKeptWords<const SkylineMember *> * 9);
};

namespace {

using Node = Skyline::Node;
using NodePtr = std::unique_ptr<Node>;

// (lo, creation number): the tree's order, total, and the same in every run
bool before(const SkylineMember &a, const SkylineMember &b) { return a.lo != b.lo ? a.lo < b.lo : a.serial < b.serial; }

void pull(Node &n) {
  n.minT = n.maxT = n.minR = n.maxR = n.minQ = n.maxQ = n.minC = n.maxC = n.maxHi = n.member;
  for (const Node *c : {n.left.get(), n.right.get()}) {
    if (c == nullptr) {
      continue;
    }
    n.minT = c->minT->t < n.minT->t ? c->minT : n.minT;
    n.minR = c->minR->r < n.minR->r ? c->minR : n.minR;
    n.minQ = c->minQ->qubits < n.minQ->qubits ? c->minQ : n.minQ;
    n.minC = c->minC->cliffords < n.minC->cliffords ? c->minC : n.minC;
    n.maxT = c->maxT->t > n.maxT->t ? c->maxT : n.maxT;
    n.maxR = c->maxR->r > n.maxR->r ? c->maxR : n.maxR;
    n.maxQ = c->maxQ->qubits > n.maxQ->qubits ? c->maxQ : n.maxQ;
    n.maxC = c->maxC->cliffords > n.maxC->cliffords ? c->maxC : n.maxC;
    n.maxHi = c->maxHi->hi > n.maxHi->hi ? c->maxHi : n.maxHi;
  }
}

// What a search does at a node once its left subtree is searched: stop, found; pass the node and its right subtree;
// or look at its right subtree.
enum class Search : std::uint8_t { found, skipRight, goRight };

// The tree's operations walk one path down, without a native call per level; the nodes passed, whose subtrees
// changed, then have their aggregates pulled up from the deepest.
using Passed = llvm::SmallVector<Node *, 32>;
void pullPassed(const Passed &passed) {
  for (Node *n : llvm::reverse(passed)) {
    pull(*n);
  }
}

// Splits into the nodes before `m` in the order and the rest: each node passed hangs on its side, and the next one of
// that side goes below it.
void split(NodePtr root, const SkylineMember &m, NodePtr &lessThan, NodePtr &atLeast) {
  Passed passed;
  NodePtr *less = &lessThan;
  NodePtr *rest = &atLeast;
  while (root) {
    Node *n = root.get();
    passed.push_back(n);
    if (before(*n->member, m)) {
      NodePtr next = std::move(n->right);
      *less = std::move(root);
      less = &n->right;
      root = std::move(next);
    } else {
      NodePtr next = std::move(n->left);
      *rest = std::move(root);
      rest = &n->left;
      root = std::move(next);
    }
  }
  pullPassed(passed);
}

// The two trees as one, every node of `a` before every node of `b`: the higher priority above, down one path.
NodePtr merge(NodePtr a, NodePtr b) {
  Passed passed;
  NodePtr out;
  NodePtr *slot = &out;
  while (a && b) {
    NodePtr &above = a->priority > b->priority ? a : b;
    Node *n = above.get();
    passed.push_back(n);
    NodePtr &inner = &above == &a ? n->right : n->left; // where the rest of the other tree goes
    NodePtr next = std::move(inner);
    *slot = std::move(above);
    slot = &inner;
    above = std::move(next);
  }
  *slot = a ? std::move(a) : std::move(b);
  pullPassed(passed);
  return out;
}

bool remove(NodePtr &root, const SkylineMember &m) {
  Passed passed;
  NodePtr *at = &root;
  while (*at && (*at)->member != &m) {
    Node *n = at->get();
    passed.push_back(n);
    at = before(m, *n->member) ? &n->left : &n->right;
  }
  if (!*at) {
    return false;
  }
  *at = merge(std::move((*at)->left), std::move((*at)->right));
  pullPassed(passed);
  return true;
}

// Dominators of p (above): lower end at most p's upper end, T, R, qubits and Cliffords at most p's. Dominated by p:
// upper end at least p's lower end, those at least p's. Returns whether visit stopped the search.
// The searches visit the tree in order on an explicit path (a hot loop: a frame a node would cost more than the
// search): the nodes whose left subtree is being searched, the nearest last. `enter` is asked of each subtree's root
// when it is reached: whether to search it.
std::expected<void, math::Error> chargeVisit(const math::Context &account, SkylineWork &work) {
  MARBLE_RETURN_IF_ERROR(account.spend_ops(math::SaturatingCount(1), "searching the frontier index"));
  ++work.looked;
  return {};
}

std::expected<bool, math::Error> inOrder(const Node *root, const math::Context &account, SkylineWork &work,
                                         llvm::function_ref<bool(const Node &)> enter,
                                         llvm::function_ref<Search(const Node &)> atNode) {
  llvm::SmallVector<const Node *, 32> path;
  for (const Node *n = root;;) {
    while (n != nullptr) {
      MARBLE_RETURN_IF_ERROR(chargeVisit(account, work));
      if (!enter(*n)) {
        break;
      }
      path.push_back(n);
      n = n->left.get();
    }
    if (path.empty()) {
      return false;
    }
    const Node *at = path.pop_back_val();
    switch (atNode(*at)) {
    case Search::found:
      return true;
    case Search::skipRight:
      n = nullptr; // the rest of this subtree is passed: its parent's turn
      break;
    case Search::goRight:
      n = at->right.get();
      break;
    }
  }
}

std::expected<bool, math::Error> descend(const Node *root, const SkylineMember &p, bool above,
                                         const math::Context &account, SkylineWork &work, Skyline::Visit visit) {
  return inOrder(
      root, account, work,
      [&](const Node &n) {
        return above ? n.minT->t <= p.t && n.minR->r <= p.r && n.minQ->qubits <= p.qubits &&
                           n.minC->cliffords <= p.cliffords
                     : n.maxT->t >= p.t && n.maxR->r >= p.r && n.maxQ->qubits >= p.qubits &&
                           n.maxC->cliffords >= p.cliffords && n.maxHi->hi >= p.lo;
      },
      [&](const Node &n) {
        if (above && n.member->lo > p.hi) {
          return Search::skipRight; // the order: nothing from here on has a lower end that low
        }
        const bool fits = above ? n.member->t <= p.t && n.member->r <= p.r && n.member->qubits <= p.qubits &&
                                      n.member->cliffords <= p.cliffords
                                : n.member->t >= p.t && n.member->r >= p.r && n.member->qubits >= p.qubits &&
                                      n.member->cliffords >= p.cliffords && n.member->hi >= p.lo;
        return fits && visit(*n.member) ? Search::found : Search::goRight; // the member as it is now: its slot moves
      });
}

// Every member below n, in order.
std::expected<bool, math::Error> walk(const Node *root, const math::Context &account, SkylineWork &work,
                                      Skyline::Visit visit) {
  return inOrder(
      root, account, work, [](const Node &) { return true; },
      [&](const Node &n) { return visit(*n.member) ? Search::found : Search::goRight; });
}

} // namespace

Skyline::Skyline() = default;
Skyline::~Skyline() = default;
Skyline::Skyline(Skyline &&) noexcept = default;
Skyline &Skyline::operator=(Skyline &&) noexcept = default;

std::expected<Skyline::Paid, math::Error> Skyline::pay(const SkylineMember &m, const math::Context &account) const {
  // the member's entry, its place (and the set's shared pointer to it), and where keyed its node and its lower end's
  // count, beside the realizations a frontier now keeps
  const std::uint64_t entry = kHashEntryWords<decltype(members_)::value_type> +
                              kKeptWords<decltype(places_)::value_type> + kKeptWords<RealizationRef> +
                              (m.keyed ? kKeptWords<Node> + kTreeEntryWords<decltype(loCount_)::value_type> : 0);
  if (auto kept = payForKeeping(*m.realization, entry, account); !kept) {
    return std::unexpected(std::move(kept).error());
  }
  return Paid(m.realization);
}

std::expected<bool, math::Error> Skyline::add(const SkylineMember &given, Paid paid) {
  if (paid.realization_ != given.realization) {
    return math::internal_error(std::format(
        "Expected the frontier member paid for to be added, but realization {} was not paid for", given.serial));
  }
  auto [it, inserted] = members_.try_emplace(given.realization, given);
  if (!inserted) {
    return math::internal_error(std::format(
        "Expected a new frontier member, but realization {} already occupies slot {}", given.serial, it->second.slot));
  }
  SkylineMember &m = it->second;
  m.slot = places_.size();
  places_.push_back(&m);
  if (!m.keyed) {
    unkeyed_.push_back(&m);
    return false;
  }
  const bool tied = loCount_[m.lo]++ > 0;
  seed_ = (seed_ * 6364136223846793005ULL) + 1442695040888963407ULL;
  auto node = std::make_unique<Node>();
  node->member = &m;
  node->priority = seed_ >> 11U; // the generator's high bits
  pull(*node);
  NodePtr a;
  NodePtr b;
  split(std::move(keyed_[m.efficient ? 1 : 0]), m, a, b);
  keyed_[m.efficient ? 1 : 0] = merge(merge(std::move(a), std::move(node)), std::move(b));
  return tied;
}

std::expected<void, math::Error> Skyline::removeSlot(std::size_t slot) {
  if (slot >= places_.size()) {
    return math::internal_error(
        std::format("Cannot remove slot {} from a frontier with {} slots", slot, places_.size()));
  }
  const SkylineMember &m = *places_[slot];
  if (!m.keyed) {
    const auto position = std::ranges::find(unkeyed_, &m);
    if (position == unkeyed_.end()) {
      return math::internal_error(std::format("Expected 1 unkeyed member for slot {}, found 0", slot));
    }
    unkeyed_.erase(position);
  } else {
    const auto count = loCount_.find(m.lo);
    if (count == loCount_.end() || count->second == 0) {
      return math::internal_error(
          std::format("Expected a positive member count at lower bound {}, found 0", m.lo.to_double()));
    }
    if (!remove(keyed_[m.efficient ? 1 : 0], m)) {
      return math::internal_error(std::format("Expected 1 indexed member for slot {}, found 0", slot));
    }
    if (--count->second == 0) {
      loCount_.erase(count);
    }
  }
  if (slot + 1 != places_.size()) {
    places_[slot] = places_.back();
    places_[slot]->slot = slot;
  }
  places_.pop_back();
  members_.erase(m.realization);
  return {};
}

std::expected<bool, math::Error> Skyline::search(const SkylineMember &p, bool above, const math::Context &account,
                                                 SkylineWork &work, Visit visit) const {
  if (p.keyed) {
    // An efficient p is dominated by efficient members only, and dominates both. An inefficient p does the converse.
    for (const int kind : {1, 0}) {
      if ((above && p.efficient && kind == 0) || (!above && !p.efficient && kind == 1)) {
        continue;
      }
      if (auto found = descend(keyed_[kind].get(), p, above, account, work, visit); !found || *found) {
        return found;
      }
    }
  } else { // no place: every member, in the tree's order and then the unplaced in theirs
    for (const auto &tree : keyed_) {
      if (auto found = walk(tree.get(), account, work, visit); !found || *found) {
        return found;
      }
    }
  }
  for (const SkylineMember *member : unkeyed_) {
    MARBLE_RETURN_IF_ERROR(chargeVisit(account, work));
    if (visit(*member)) {
      return true;
    }
  }
  return false;
}

GridCell gridCell(const math::Dyadic &v, int bits) {
  constexpr GridCell lowest{std::numeric_limits<std::int64_t>::min(), 0};
  constexpr GridCell highest{std::numeric_limits<std::int64_t>::max(), 0};
  if (v.sign() <= 0) {
    return lowest;
  }
  const std::optional<std::int64_t> exponent = v.exponent(); // v = fraction·2^exponent, fraction in [1/2, 1)
  if (!v.finite() || !exponent) {
    return !v.finite() || v > math::Dyadic(1) ? highest : lowest;
  }
  if (bits < 0) {
    const auto step = static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(-bits));
    return {(*exponent / step) - ((*exponent % step != 0 && *exponent < 0) ? 1 : 0), 0}; // floor
  }
  bits = std::min(bits, kMantissaBits - 1); // the cell holds the leading one and `bits` below it: bits ≤ 52
  return {*exponent, v.leading_bits(static_cast<unsigned>(bits))};
}

} // namespace marble::select
