// Cancelling what two ordinals share before reading further (OrdinalImpl.h, Run::reduced). The values the termination
// order compares repeat parts from one side to the other (a rule changes one operand of a product of k and leaves the
// others; distribution writes P·(u₁ + u₂ + 2) as P·u₁ + P·u₂ + 2). The natural sum and product are strictly monotone
// and distribute, so a against b is the positive part of a − b against its negative part. a − b is read as a
// polynomial: a sum of monomials, each a natural coefficient times a multiset of leaves (the nodes that are not sums,
// products or minus nodes; naturals multiplied stay symbolic: 3^(2^k) is the leaf 3 with multiplicity 2^k, never the
// number). Leaves are interned nodes, so equal ones are one, and every monomial reduced is a step of the run, charged
// as it is made. The leaves every monomial shares are kept whole as G and the rest is expanded: a − b = G·D₁ + c, so a
// against b is G·D₁⁺ + c⁺ against G·D₁⁻ + c⁻. The whole is an attempt with an allowance; it fails without ending the
// run, and the caller tries again with a longer one.

#include <algorithm>

#include "OrdinalReducer.h"

namespace marble::normalize {

namespace {

// The steps allowed per monomial of the difference for its expansion and build: distributing a shared factor over m
// summands costs about 4 per summand, and 8 leaves slack so that one attempt is enough.
constexpr std::uint64_t kStepsPerMonomial = 8;

using Integer = math::Integer;
using Key = Reducer::Key;
using Poly = Reducer::Poly;
constexpr auto add = Reducer::add;

// The leaves both have, with the least multiplicity of each (both by id).
Key shared(const Key &a, const Key &b) {
  Key out;
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i].first == b[j].first) {
      out.emplace_back(a[i].first, std::min(a[i].second, b[j].second));
      ++i;
      ++j;
    } else if (a[i].first->id < b[j].first->id) {
      ++i;
    } else {
      ++j;
    }
  }
  return out;
}

// key with `common` divided out.
Key quotient(const Key &key, const Key &common) {
  Key out;
  std::size_t j = 0;
  for (const auto &[leaf, count] : key) {
    while (j < common.size() && common[j].first->id < leaf->id) {
      ++j;
    }
    const Integer left = j < common.size() && common[j].first == leaf ? count - common[j].second : count;
    if (!left.is_zero()) {
      out.emplace_back(leaf, left);
    }
  }
  return out;
}

} // namespace

Run::Reduction Run::reduced(const Ordinal &a, const Ordinal &b, std::uint64_t budget) {
  Ordinal x = a;
  Ordinal y = b;
  while (!x.isZero() && !y.isZero() && x.node()->kind == OrdinalKind::minus && y.node()->kind == OrdinalKind::minus &&
         x.node()->number == y.node()->number) { // both finite parts hold n: a − n against b − n is a against b
    const Ordinal next = x.node()->parts[0];
    y = y.node()->parts[0];
    x = next;
  }
  if (x.isZero() || y.isZero() || !(compound(x) || compound(y))) {
    return {.x = x, .y = y};
  }
  const Reduction undone{.x = a, .y = b, .done = false};
  Reducer reducer(*this);
  reducer.allow(std::max(budget, remaining() / 2)); // building the polynomials reads only the values' own nodes
  const Poly *px = reducer.poly(x);
  const Poly *py = px == nullptr ? nullptr : reducer.poly(y);
  if (py == nullptr) {
    return undone;
  }
  Poly d = *px;
  bool overlap = false;
  for (const auto &[key, c] : *py) {
    overlap = overlap || d.contains(key);
    add(d, key, -c);
  }
  if (d.empty()) {
    return {.x = Ordinal(), .y = Ordinal()}; // equal
  }
  // Expanding costs at least a step per monomial of d, and a few more: allow that even where the phase gives less
  reducer.allow(std::max(budget, kStepsPerMonomial * d.size()));
  // G: the leaves every monomial with leaves has, each at its least multiplicity, kept whole
  Key common;
  std::size_t withLeaves = 0;
  for (const auto &[key, c] : d) {
    if (!key.empty()) {
      common = withLeaves++ == 0 ? key : shared(common, key);
    }
  }
  Poly rest;       // D₁: what is left of the monomials with leaves once G is divided out, expanded
  Integer natural; // the monomials with no leaves
  bool factored = withLeaves >= 2 && !common.empty();
  if (factored) {
    for (const auto &[key, c] : d) {
      if (key.empty()) {
        natural += c;
        continue;
      }
      const std::optional<Poly> e = reducer.expanded(quotient(key, common));
      if (!e.has_value()) {
        factored = false;
        break;
      }
      for (const auto &[k, ec] : *e) {
        add(rest, k, ec * c);
      }
    }
    if (!factored && reducer.spent()) {
      return undone; // out of steps, not a shape that cannot factor: a later phase may afford it
    }
  }
  if (!factored) { // d's monomials as they are, or expanded when that is affordable
    std::optional<Poly> all;
    if (std::ranges::any_of(d, [](const auto &m) { return Reducer::expandable(m.first); })) {
      all = reducer.expandedAll(d);
      if (!all.has_value() && reducer.spent()) {
        return undone;
      }
    }
    if (!all.has_value() && !overlap) {
      return {.x = x, .y = y};
    }
    rest = all.has_value() ? std::move(*all) : d;
    natural = Integer(0);
    if (const auto it = rest.find({}); it != rest.end()) {
      natural = it->second;
      rest.erase(it);
    }
  }
  const auto side = [&](bool positive) -> Ordinal {
    std::vector<Ordinal> parts;
    for (const auto &[key, c] : rest) {
      if ((c.sign() > 0) == positive) {
        parts.push_back(reducer.build(key, positive ? c : -c));
      }
    }
    Ordinal inner = pool_.sum(parts);
    if (factored && !inner.isZero()) {
      inner = pool_.times(reducer.build(common, Integer(1)), inner);
    }
    const Integer c = positive ? natural : -natural;
    return c.sign() > 0 ? pool_.plus(inner, pool_.magnitude(c)) : inner;
  };
  return {.x = side(true), .y = side(false)};
}

} // namespace marble::normalize
