#pragma once

// The exponent lattice of monomials (Powers.cpp). A monomial is a product of powers of bases: a variable or an opaque
// symbol to a natural number, and a prime or a parameter to an exponent polynomial (a parameter d alone is d^c;
// d^L * d = d^(L + 1)). Its vector has one coordinate per base and monomial of that base's exponent, and the vector
// of a product is the sum of the vectors: monomials multiply as their vectors add.

#include <compare>
#include <cstdint>
#include <expected>
#include <map>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "Monomials.h"
#include "Store.h"

namespace marble::math::detail {

// A vector of the exponent lattice: (coordinate, value) pairs by coordinate, the values nonzero.
using Vector = std::vector<std::pair<std::uint32_t, Rational>>;

// a + x * b.
Vector combine(const Vector &a, const Rational &x, const Vector &b);

// v_j - v_0 for j >= 1.
std::vector<Vector> differences(std::span<const Vector> v);

// The leading coordinates of an echelon basis of `rows`, ascending, by elimination: a row is reduced by the kept rows
// while its leading coordinate leads one of them, and kept when it no longer does. Their number is the rank, and a
// vector of the rows' span is determined by its values there: in a nonzero combination, the kept row of least leading
// coordinate is alone in being nonzero at it.
std::expected<std::vector<std::uint32_t>, Error> pivots(std::vector<Vector> rows, Meter &meter);

// The base of a coordinate: a prime, or the id of a variable, an opaque symbol or a parameter. Bases only key maps
// here, and no result depends on the maps' order, since ids carry no meaningful order of their own.
using Base = std::variant<Integer, std::uint32_t>;

// The coordinates met so far, and the maps between monomials and vectors.
class Lattice {
public:
  explicit Lattice(Context *ctx) : ctx_(*ctx), one_(intern_monomial(*ctx, {})) {}

  // The vector of a canonical monomial.
  std::expected<Vector, Error> vector_of(MonomialId m);
  // The canonical monomial of a vector, as a number times a monomial (computed under `meter`).
  std::expected<CanonicalMonomial, Error> monomial_of(const Vector &v, Meter &meter);

private:
  std::uint32_t index(const Base &base, MonomialId exponent);

  Context &ctx_;
  MonomialId one_;
  std::map<std::pair<Base, std::uint32_t>, std::uint32_t> indices_;
  std::vector<std::pair<Base, MonomialId>> coordinates_;
};

} // namespace marble::math::detail
