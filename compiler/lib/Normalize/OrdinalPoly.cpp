// An ordinal as a polynomial over its leaves (OrdinalReducer.h): sums and minus nodes give the terms, products give
// monomials (leaves with multiplicities), and shared nodes are weighted by their path counts, so a DAG costs its nodes,
// not its paths.

#include <algorithm>

#include "llvm/ADT/MapVector.h"

#include "OrdinalReducer.h"
#include "marble/math/Sorting.h"

namespace marble::normalize {

namespace {

using Integer = math::Integer;
using Node = Ordinal::Node;
using Key = Reducer::Key;
using Poly = Reducer::Poly;

// The paths from a value to each node under it, in the order a walk first reaches the nodes, which their ids decide and
// never their addresses: a caller that reads them in their own order (a polynomial's monomials, each charged as its
// leaves are read) does the same work in every run (tests/test_same_work_every_run.py).
using Paths = llvm::MapVector<const Node *, Integer>;

// Visits the nodes under a for which `inside` holds, each once with the number of paths from a that reach it, and
// counts the paths to the nodes they lead to (the atoms) likewise. A node is made before every node that reaches it, so
// taking nodes by decreasing id visits each only after all its paths are counted. `visit` says to stop (walk returns
// false), to go on down, or to leave what is under the node (it accounts for that itself). The walk is a frame of the
// shared frames and `visit` makes a child frame, so that a visit may read a node's own polynomial (leaves: a shared
// product's leaves) at any depth of nesting. `inside` and `visit` are named by the caller: the frame borrows them.
// `weight` keeps the nodes in the order the walk first reaches them (Paths).
enum class Go : std::uint8_t { stop, down, leave };
template <class Inside, class Visit>
Traversal<bool> walk(const Ordinal &a, const Inside &inside, const Visit &visit, Paths &weight) {
  marble::PriorityQueue<std::pair<std::uint64_t, const Node *>> queue;
  weight.try_emplace(a.node(), Integer(1));
  if (inside(*a.node())) {
    queue.push({a.node()->id, a.node()});
  }
  while (!queue.empty()) {
    const Node *n = queue.top().second;
    queue.pop();
    const Integer w = weight.find(n)->second; // a copy: adding the parts grows the map
    const Go go = co_await [&] { return visit(*n, w); };
    if (go == Go::stop) {
      co_return false;
    }
    for (const Ordinal &p : n->parts) {
      if (go == Go::leave) {
        break;
      }
      const auto [at, fresh] = weight.try_emplace(p.node(), Integer(0));
      at->second += w;
      if (fresh && inside(*p.node())) {
        queue.push({p.node()->id, p.node()});
      }
    }
  }
  co_return true;
}

} // namespace

Key Reducer::merged(const Key &a, const Key &b) {
  Key out;
  out.reserve(a.size() + b.size());
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].first->id < b[j].first->id)) {
      out.push_back(a[i++]);
    } else if (i == a.size() || b[j].first->id < a[i].first->id) {
      out.push_back(b[j++]);
    } else {
      out.emplace_back(a[i].first, a[i].second + b[j].second);
      ++i;
      ++j;
    }
  }
  return out;
}

bool Ordinals::Cache::KeyLess::operator()(const Key &a, const Key &b) const {
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    if (a[i].first != b[i].first) {
      return a[i].first->id < b[i].first->id;
    }
    if (const std::strong_ordering c = a[i].second <=> b[i].second; c != 0) {
      return c < 0;
    }
  }
  return a.size() < b.size();
}

void Reducer::add(Poly &into, const Key &key, const Integer &coefficient) {
  Integer &c = into[key];
  c += coefficient;
  if (c.is_zero()) {
    into.erase(key);
  }
}

const Poly *Reducer::poly(const Ordinal &a) {
  if (a.isZero()) {
    return &run_.pool().cache_.noPoly;
  }
  auto &kept = run_.pool().cache_.polys;
  if (const auto found = kept.find(a.node()); found != kept.end()) {
    return found->second.get();
  }
  Poly out;
  Paths paths; // the paths to each node from a
  const auto additive = [](const Node &n) { return n.kind == OrdinalKind::sum || n.kind == OrdinalKind::minus; };
  const auto visitNode = [&](const Node &n, const Integer &w) -> Traversal<Go> {
    if (n.kind == OrdinalKind::minus) {
      add(out, {}, -(w * n.number));
    }
    co_return spend(std::max<std::size_t>(1, n.parts.size())) ? Go::down : Go::stop; // one step per part followed
  };
  const bool walked = Traversal<bool>::run([&] { return walk(a, additive, visitNode, paths); });
  if (!walked) {
    return nullptr;
  }
  for (const auto &[n, w] : paths) { // each node that is not a sum or a minus is one monomial
    if (additive(*n)) {
      continue;
    }
    if (n->kind == OrdinalKind::natural) {
      add(out, {}, w * n->number);
    } else {
      const std::optional<Key> key = leaves(Ordinal(n));
      if (!key.has_value()) {
        return nullptr;
      }
      add(out, *key, w);
    }
  }
  if (!spend(0)) { // only checks the run: the monomials were charged as their parts were followed
    return nullptr;
  }
  std::uint64_t held = 1;
  for (const auto &[key, c] : out) {
    held += 1 + key.size();
  }
  run_.hold(held);
  return kept.try_emplace(a.node(), std::make_unique<Poly>(std::move(out))).first->second.get();
}

std::optional<Key> Reducer::leaves(const Ordinal &a) {
  return Traversal<std::optional<Key>>::run(visit(&Reducer::leavesStep, this, a));
}

Traversal<std::optional<Key>> Reducer::leavesStep(const Ordinal &a) {
  Paths mult;                                          // the paths to each node from a
  std::vector<std::pair<const Key *, Integer>> reused; // the keys of shared products met, with their paths
  const auto product = [](const Node &n) { return n.kind == OrdinalKind::product; };
  const auto visitNode = [&](const Node &n, const Integer &w) -> Traversal<Go> {
    if (&n == a.node()) {
      co_return spend(n.parts.size()) ? Go::down : Go::stop;
    }
    // a product shared across this reduction's values (F in F·a₁ + F·a₂ + …) has its leaves computed once
    const auto known = products_.find(&n);
    if (known != products_.end()) {
      reused.emplace_back(&known->second, w);
      co_return spend(1) ? Go::leave : Go::stop; // one step for the lookup
    }
    if (++met_[&n] < 2) {
      co_return spend(n.parts.size()) ? Go::down : Go::stop;
    }
    std::optional<Key> own = co_await visit(&Reducer::leavesStep, this, Ordinal(&n));
    if (!own.has_value()) {
      co_return Go::stop;
    }
    reused.emplace_back(&products_.emplace(&n, std::move(*own)).first->second, w);
    co_return Go::leave;
  };
  const bool walked = co_await [&] { return walk(a, product, visitNode, mult); };
  if (!walked) {
    co_return std::nullopt;
  }
  for (const auto &[key, w] : reused) {
    for (const auto &[leaf, count] : *key) {
      mult.try_emplace(leaf, Integer(0)).first->second += count * w;
    }
  }
  Key out;
  for (const auto &[n, m] : mult) {
    if (n->kind != OrdinalKind::product) {
      out.emplace_back(n, m);
    }
  }
  marble::sort(out, [](const auto &x, const auto &y) { return x.first->id < y.first->id; });
  co_return out; // its size was charged as the parts were followed
}

Ordinal Reducer::build(const Key &key, const Integer &coefficient) {
  Ordinal out = run_.pool().magnitude(coefficient);
  for (const auto &[leaf, count] : key) {
    out = run_.pool().times(out, power(Ordinal(leaf), count));
  }
  run_.step(key.size());
  return out;
}

} // namespace marble::normalize
