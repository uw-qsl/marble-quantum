#pragma once

// The tower of quadratic extensions that decides exactly whether a value of nested square roots is 0. An element is a
// sparse sum over Q of products of generators, each product a 64-bit mask of the generators it holds. The arithmetic
// and the entry point are in ExactTower.cpp, square roots and signs in ExactTowerRoots.cpp.

#include <bit>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include <flint/arb.h>

#include "Cost.h"
#include "marble/math/Context.h"
#include "marble/math/ExactExpr.h"

namespace marble::math::tower {

using Mono = std::uint64_t;
using Elem = std::map<Mono, Rational>;

// An owning arb ball, freed when it goes out of scope.
class Ball {
public:
  Ball() { arb_init(v_); }
  ~Ball() { arb_clear(v_); }
  Ball(const Ball &) = delete;
  Ball &operator=(const Ball &) = delete;
  arb_t &get() { return v_; }

private:
  arb_t v_;
};

// the ball of a rational at `bits` of precision
void set(arb_t out, const Rational &r, std::int64_t bits);

class Tower {
public:
  Tower(Context &ctx, const ExactExprs &x) : ctx_(ctx), x_(x) {}

  // decide caps an element's terms for a decision over `nodes` operations: each operation is at most terms² products,
  // and all of them fit the decision's limit (Budget::decision_steps), so a value too large fails as soon as an element
  // passes the cap rather than after the limit is spent; the cap is also within Budget::value_size. value gives c's
  // element, or nullopt where c is not of the supported kind, a root has no decided sign, or the tower passes its
  // budgets.
  void decide(std::uint64_t nodes);
  std::optional<Elem> value(XId c);

private:
  static Elem constant(const Rational &q) { return q.is_zero() ? Elem{} : Elem{{0, q}}; }
  static Elem add(Elem a, const Elem &b);
  static Elem negated(Elem a);
  static Elem halved(Elem a);
  [[nodiscard]] std::optional<Elem> within(Elem a) const;
  // the level: i for a mask whose highest generator is g_i (its highest bit + 1), so it lies in F_i; 0 for a rational
  static unsigned level(Mono m) { return m == 0 ? 0 : static_cast<unsigned>(std::bit_width(m)); }
  static unsigned level(const Elem &a) { return a.empty() ? 0 : level(a.rbegin()->first); }
  // Charges the tower's optional exact work to the decision's recipe (a step per product plus the fractions' sizes);
  // false past its limit.
  [[nodiscard]] bool charge(std::uint64_t pairs, std::uint64_t limbs);
  static std::uint64_t limbsOf(const Elem &a);
  // g^S·g^T: disjoint sets join; otherwise the highest shared g_i squares to d_i, which holds only lower generators
  std::optional<Elem> monomial(Mono s, Mono t);
  std::optional<Elem> multiply(const Elem &a, const Elem &b);
  std::optional<Elem> power(const Elem &base, std::int64_t k);
  // x = a + b·g_i for the highest generator i it holds: a without it, b with it
  static std::pair<Elem, Elem> split(const Elem &x, unsigned i);
  // b·g_i for b without g_i
  static Elem times(const Elem &b, unsigned i);
  // the inverse of a nonzero a + b·g: (a − b·g)/N, with N = a² − d·b² in the field below
  std::optional<Elem> invert(const Elem &x);
  // a y with y² = x in F_level (outer nullopt: past the budgets; inner nullopt: x is no square there)
  std::optional<std::optional<Elem>> squareRoot(const Elem &x, unsigned lvl);
  // the ball of an element at `bits`: Σ c_S Π g_i, each g_i the positive root of d_i's ball
  void ball(arb_t out, const Elem &x, std::int64_t bits);
  // g_i's ball at `bits`, computed once and cached
  arb_t &generator(unsigned i, std::int64_t bits);
  // the sign of a nonzero element's value: from its ball, at growing precisions; nullopt where no ball excludes 0
  std::optional<int> sign(const Elem &a);
  // √x for the value x ≥ 0: an element of the field already, or the generator adjoined after deciding it is no square
  std::optional<Elem> root(const Elem &x);

  Context &ctx_;
  const ExactExprs &x_;
  std::uint64_t terms_ = 0; // the most terms an element may have in the decision being made
  std::uint64_t nodes_ = 1;
  [[nodiscard]] bool fitsTerms(std::size_t terms) const;
  std::vector<Elem> gens_; // d_i = g_i², an element of the generators below g_i
  std::map<std::uint32_t, Elem>
      memo_; // elements found, by node; refusals are not kept, as the next decision's cap may differ
  std::map<std::pair<Mono, Mono>, Elem> monomials_;
  std::map<std::pair<unsigned, std::int64_t>, std::unique_ptr<Ball>> values_;
};

} // namespace marble::math::tower
