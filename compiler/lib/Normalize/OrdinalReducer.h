#pragma once

// Ordinals as polynomials over their leaves (OrdinalPoly.cpp), the form in which a run reads a difference to cancel
// what two values share (Run::reduced, OrdinalReduce.cpp). A monomial is a multiset of leaves (the nodes that are not
// sums, products or minus nodes: the naturals and the ω-powers), and a polynomial maps monomials to coefficients. A
// polynomial is built in one pass over the sum nodes under the value, each visited once with the number of paths that
// reach it (and a monomial likewise over the product nodes), so a value used twice costs its nodes and a chain of n
// sums costs n, not the n² of copying a map from level to level. Only the polynomials of the values a reduction asks
// about are kept (in the pool, until what it holds passes a comparison's limit), not those of the levels between.

#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"

#include "OrdinalImpl.h"

namespace marble::normalize {

class Reducer {
public:
  using Key = Ordinals::Cache::Key; // leaves by id, with multiplicities
  using Poly = Ordinals::Cache::Poly;

  explicit Reducer(Run &run) : run_(run) {}

  static void add(Poly &into, const Key &key, const math::Integer &coefficient);
  // The leaves of two monomials together (both by id).
  static Key merged(const Key &a, const Key &b);

  // The polynomial of a (kept in the pool for later reductions that ask again), and the leaves of a product; null and
  // nullopt where the attempt's allowance was spent.
  const Poly *poly(const Ordinal &a);
  std::optional<Key> leaves(const Ordinal &a);
  // The value of c·(the leaves) as a node. A leaf with multiplicity m becomes the product of the squares the bits of m
  // select, so it takes O(bits of m) nodes however large m is (3^(2^24) is 24 nodes, never a number).
  Ordinal build(const Key &key, const math::Integer &coefficient);

  // Lets the attempts below spend at most `steps` more of the run's steps. Past that, or at a coefficient wider than
  // the bits budget, they fail (nullopt) while the run goes on with what it has left; `spent()` says an attempt failed
  // for lack of steps.
  void allow(std::uint64_t steps) {
    until_ = run_.steps() + steps;
    spent_ = false;
  }
  [[nodiscard]] bool spent() const { return spent_; }
  // The polynomial of the monomial `key` with every leaf that is a sum or a difference expanded.
  std::optional<Poly> expanded(const Key &key);
  // d with every monomial expanded.
  std::optional<Poly> expandedAll(const Poly &d);
  // Whether a monomial has a leaf that expands.
  [[nodiscard]] static bool expandable(const Key &key);

private:
  // leaves' step on the shared frames: a shared product's own leaves are a child, at any depth of nesting.
  Traversal<std::optional<Key>> leavesStep(const Ordinal &a);
  // Charges n steps; false once the attempt's allowance, or the run's, is spent.
  bool spend(std::uint64_t n) {
    run_.step(n);
    spent_ = spent_ || run_.over() || run_.steps() > until_;
    return !spent_;
  }
  Ordinal power(const Ordinal &leaf, const math::Integer &m);
  std::optional<Poly> multiplied(const Poly &x, const Poly &y);

  Run &run_;
  // The leaves of products met more than once in this reduction (F in F·a₁ + F·a₂ + …), and how often each was met.
  std::map<const Ordinal::Node *, Key> products_;
  llvm::DenseMap<const Ordinal::Node *, std::uint32_t> met_;
  std::uint64_t until_ = 0;
  bool spent_ = false;
};

} // namespace marble::normalize
