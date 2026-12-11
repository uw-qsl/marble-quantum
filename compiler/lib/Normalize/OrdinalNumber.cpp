// Reading ordinals as numbers (OrdinalImpl.h, Run::number), and an ordinal's finite part. A value with no ω in it is a
// natural, and two such values are compared as numbers where building them is affordable; the symbolic reading (leaves
// with multiplicities) is for those too large to build. A number is built within the steps the caller will spend (the
// run's meter, one step per math::kStepOps limb operations) and cached, so it costs nothing again. The finite part
// serves `minus`, whose precondition it is.

#include "OrdinalImpl.h"

namespace marble::normalize {

namespace {} // namespace

const math::Integer *Run::number(const Ordinal &a) {
  return Traversal<const math::Integer *>::run(visit(&Run::numberStep, this, a));
}

Traversal<const math::Integer *> Run::numberStep(const Ordinal &a) {
  if (a.isZero()) {
    co_return &pool_.cache_.zero;
  }
  const Ordinal::Node *n = a.node();
  if (n->bits == Ordinal::Node::kNotNumber || over_ || n->bits > bits_) {
    co_return nullptr; // an ω, or a number past the bits budget
  }
  auto &values = pool_.cache_.numbers;
  if (const auto found = values.find(n); found != values.end()) {
    co_return found->second.get();
  }
  // Once the run is over, which reading an earlier part may cause, a part's number is null, and so is this one.
  math::Integer out;
  switch (n->kind) {
  case OrdinalKind::natural:
    out = n->number;
    break;
  case OrdinalKind::omega:
    break;
  case OrdinalKind::sum:
    for (const Ordinal &p : n->parts) {
      const math::Integer *x = co_await visit(&Run::numberStep, this, p);
      if (x == nullptr) {
        co_return nullptr;
      }
      out += *x;
    }
    break;
  case OrdinalKind::product: {
    const math::Integer *x = co_await visit(&Run::numberStep, this, n->parts[0]);
    const math::Integer *y = x == nullptr ? nullptr : co_await visit(&Run::numberStep, this, n->parts[1]);
    if (y == nullptr) {
      co_return nullptr;
    }
    step(stepsOf(limbs(*x) * limbs(*y))); // charged before the product is made
    if (over_) {
      co_return nullptr;
    }
    out = *x * *y;
    break;
  }
  case OrdinalKind::minus: {
    const math::Integer *x = co_await visit(&Run::numberStep, this, n->parts[0]);
    if (x == nullptr) {
      co_return nullptr;
    }
    out = *x - n->number;
    break;
  }
  }
  step(stepsOf(limbs(out)));
  hold(limbs(out));
  co_return values.try_emplace(n, std::make_unique<math::Integer>(std::move(out))).first->second.get();
}

// The finite part of a (the coefficient of ω^0), clamped at `cap`, without computing a finite part that is a power of
// a power; `exact` says no clamp was met below. With cap = n + K, where K is the sum of the numbers of the minus nodes
// under a (`taken`, counted along every path, which only raises it), every node's clamped value f̃ satisfies
// min(f, cap − K_node) ≤ f̃ ≤ f, K_node being that of its own subDAG. By induction: a sum and a product (factors at
// least 1, or one of them 0) keep the bound, and a minus node takes k off its operand's value, whose K_node is k less.
// So f̃ ≥ n exactly where f ≥ n at the top. The cache keeps each node's value with its cap and exactness (an exact
// value answers every cap, an inexact one every cap up to its own, where the bound still holds), so a node is looked at
// once per cap and a DAG costs its nodes, not its paths; each look is counted in `finiteVisits_`.
std::pair<math::Integer, bool> Ordinals::finiteCapped(const Ordinal &a, const math::Integer &cap) {
  using Frame = TraversalFrame<const Ordinal *, std::pair<math::Integer, bool>>; // parts nested at any depth
  return Frame::run(&a, [&](const Ordinal *value) -> Frame {
    const Ordinal::Node *n = value->node();
    if (n == nullptr || n->kind == OrdinalKind::omega) {
      co_return std::pair(math::Integer(), true);
    }
    if (const auto found = cache_.finite.find(n); found != cache_.finite.end()) {
      const auto &[at, cached, exact] = found->second;
      if (exact || cap <= at) { // clamp the cached value at this cap; exact only if it was exact and fits
        co_return std::pair(cached < cap ? cached : cap, exact && cached <= cap);
      }
    }
    ++finiteVisits_;
    math::Integer out;
    bool exact = true;
    switch (n->kind) { // each part's finite part, the first part first
    case OrdinalKind::natural:
      out = n->number;
      break;
    case OrdinalKind::omega:
      break;
    case OrdinalKind::sum:
      for (const Ordinal &p : n->parts) {
        const auto [part, whole] = co_await &p;
        exact = exact && whole;
        out += part;
      }
      break;
    case OrdinalKind::product: {
      const auto [first, firstWhole] = co_await &n->parts[0];
      const auto [second, secondWhole] = co_await &n->parts[1];
      exact = exact && firstWhole && secondWhole;
      out = first * second;
      break;
    }
    case OrdinalKind::minus: {
      const auto [part, whole] = co_await &n->parts[0];
      exact = exact && whole;
      out = part - n->number;
      break;
    }
    }
    if (out > cap) {
      out = cap;
      exact = false;
    }
    cache_.finite.insert_or_assign(n, std::make_tuple(cap, out, exact));
    ++cache_.held;
    co_return std::pair(out, exact);
  });
}

// a less n. The cap is one past n + K, so the clamped finite part equals n only where the true one does, and a value
// with no ω becomes 0 exactly where its clamped finite part is n. A value of 0 must be the null handle, never a node:
// term streams mark the finite part by a null exponent, and a node of value 0 as an exponent (ω^0 = 1) or a factor
// (making the product 0) would be a zero the streams could not tell from theirs.
std::optional<Ordinal> Ordinals::minus(const Ordinal &a, const math::Integer &n) {
  if (n.is_zero()) {
    return a;
  }
  if (a.isZero()) {
    return std::nullopt;
  }
  const math::Integer finite = finiteCapped(a, n + a.node()->taken + math::Integer(1)).first;
  if (finite < n) {
    return std::nullopt;
  }
  if (a.node()->bits != Ordinal::Node::kNotNumber && finite == n) {
    return Ordinal(); // no ω in it, and nothing left
  }
  if (a.node()->kind == OrdinalKind::natural) { // a natural less n is a natural
    return magnitude(a.node()->number - n);
  }
  return intern(Ordinal::Node{.kind = OrdinalKind::minus, .number = n, .parts = {a}});
}

} // namespace marble::normalize
