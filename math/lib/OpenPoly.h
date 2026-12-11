#pragma once

// Closed forms of sums for evaluate: a sum over Range(E) of a body that is a polynomial in the bound variable is a
// polynomial in E (Faulhaber), so evaluate needs no iteration over E's values, which would be linear in E (2^100 for a
// 100-qubit register).
//
// OpenPoly is a polynomial with rational coefficients in the components of the binders being summed in closed form,
// the "open slots", numbered from 0. It is a value for evaluate only, never interned.

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

#include "Store.h"

namespace marble::math::detail {

class OpenPoly {
public:
  using Exponents = std::vector<std::uint32_t>; // per slot, without trailing zeros, so equal monomials are equal

  OpenPoly() = default; // 0
  explicit OpenPoly(const Rational &constant);
  static OpenPoly slot(std::size_t index);

  // The value, when no slot occurs.
  [[nodiscard]] std::optional<Rational> constant() const;
  // The largest total degree of a term; 0 for a constant.
  [[nodiscard]] std::uint64_t degree() const;
  // The value with slot k at point[k] (every slot that occurs has a value; the caller bounds the degree).
  [[nodiscard]] Rational at(std::span<const Integer> point) const;
  [[nodiscard]] const std::map<Exponents, Rational> &terms() const { return terms_; }

  // Adds coefficient * the monomial; trailing zero exponents are dropped here, so callers need not.
  void add(Exponents exponents, const Rational &coefficient);
  OpenPoly &operator+=(const OpenPoly &other);
  OpenPoly &operator-=(const OpenPoly &other);
  // Every coefficient times `factor`.
  [[nodiscard]] OpenPoly scaled(const Rational &factor) const;
  friend bool operator==(const OpenPoly &, const OpenPoly &) = default;

private:
  std::map<Exponents, Rational> terms_;
};

// a * b, a unit of work per term product; refused when an exponent passes 2^32 - 1.
std::expected<OpenPoly, Error> multiply(const OpenPoly &a, const OpenPoly &b, Meter &meter);
// p^k by square-and-multiply.
std::expected<OpenPoly, Error> raise(const OpenPoly &p, std::uint32_t k, Meter &meter);

// Bounds on p over the box where each slot s ranges over [0, max[s]]: every monomial is >= 0 there, so the constant
// plus the negative (or positive) terms at the maxima bound it. nullopt when a slot occurring in p has no known
// maximum.
struct Bounds {
  Rational low;
  Rational high;
};
std::expected<std::optional<Bounds>, Error> bounds(const OpenPoly &p, const std::vector<std::optional<Integer>> &max,
                                                   Meter &meter);

// The sum of `body` over slot `index` in [0, extent): each slot^a becomes S_a(extent), with
// S_a(E) = sum_{x=0}^{E-1} x^a = 1/(a+1) * sum_{j=0}^{a} C(a+1, j) B_j E^(a+1-j) (B_1 = -1/2). Exact for every integer
// extent >= 0; the caller makes sure of that. `extent` must not mention `index`.
std::expected<OpenPoly, Error> sum_out(const OpenPoly &body, std::size_t index, const OpenPoly &extent, Meter &meter);

// The coefficients of S_a(E) = Σ_{x<E} x^a, from the Bernoulli numbers b (at least a + 1): out[i] is the coefficient of
// E^i. One row, built where a sum needs it, since all rows up to the top exponent would hold Θ(top²) large numbers.
std::vector<Rational> power_sum(std::uint32_t a, std::span<const Rational> b);
// Its cost in limb operations (Cost.h): for each j ≤ a, the product of C(a + 1, j) (below 2^(a + 1)) by B_j, and the
// quotient by a + 1.
SaturatingCount power_sum_ops(std::uint32_t a, std::span<const Rational> b);

// The Bernoulli numbers B_0, ..., B_(n-1), with B_1 = -1/2 (FLINT's convention), their cost charged first.
std::expected<std::vector<Rational>, Error> bernoulli(std::size_t n, Meter &meter);

} // namespace marble::math::detail
