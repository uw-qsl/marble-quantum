#pragma once

// A product of canonical polynomials read off its factors, never multiplied out: whether it is zero and what it reads
// (Reads.cpp), and whether two such products are equal (equal, Canonical.cpp). A product of k sums multiplied out has
// about k² coefficients; its factors have k.

#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "Store.h"

namespace marble::math::detail {

// Whether every term of p is a monomial of free indeterminates: parameters, variables, and the atoms no canonical
// product reduces. A bracket, a sign (-1)^m, a power, im, exp, sqrt and an inverse are not, since their products can
// vanish or collapse ([b]·(1 - [b]) = 0, ((-1)^m)^2 = 1, 2^n·2^-n = 1, x·inv(x) = 1). Nonzero polynomials over free
// indeterminates multiply in a polynomial ring over Q, an integral domain: their product is not zero and reads every
// indeterminate any of them reads, with its arguments.
std::expected<bool, Error> over_free_indeterminates(const Context &ctx, PolyId p, Meter &meter);

// A product of polynomials up to the order and scaling of its factors: a coefficient, and each factor's primitive part
// (its coefficients' content taken out and its first term made positive, in the scalars) with its multiplicity, in id
// order. Products with equal normal forms are equal; products with unequal ones may still be equal ((N - 1)·(N + 1)
// and N^2 - 1), which the caller decides by other means. A zero factor makes the coefficient 0 and no factors. None
// where the coefficient would pass the budget's bits for a number (a large content at a large multiplicity).
struct NormalProduct {
  Rational coefficient{1};
  std::vector<std::pair<std::uint32_t, std::uint64_t>> factors;
  friend bool operator==(const NormalProduct &, const NormalProduct &) = default;
};
std::expected<std::optional<NormalProduct>, Error>
normal_product(Context &ctx, std::span<const std::pair<PolyId, std::uint64_t>> factors, Meter &meter);

// The product of `factors`, each a polynomial over free indeterminates, at one point of their ring modulo the Mersenne
// prime 2^61 - 1: each indeterminate (a parameter, a variable, a free atom) given a value fixed by its id, each factor
// evaluated term by term. Polynomials over free indeterminates are equal exactly when they are equal in that ring,
// where evaluation is a homomorphism: values that differ prove the products differ (the canonical product reduces
// nothing among free indeterminates). Values agree for distinct products of degree d at most d/2^61 of the points
// (Schwartz-Zippel), and then the caller multiplies out. nullopt where a coefficient's denominator is a multiple of
// the prime. Work linear in the factors' terms.
std::expected<std::optional<std::uint64_t>, Error>
free_ring_value(const Context &ctx, std::span<const std::pair<PolyId, std::uint64_t>> factors, Meter &meter);

} // namespace marble::math::detail
