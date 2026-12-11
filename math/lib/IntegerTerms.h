#pragma once

// Terms over integer atoms (IntegerTerms.cpp), and whether their sum is an integer at every integer point
// (IntegerValued.cpp), for the index reader and the floors' exact bounds (Integrality.cpp). Internal to math/lib.

#include <concepts>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "Store.h"
#include "marble/math/Hash.h"

namespace marble::math::detail {

// A term as integers: its coefficient and its atoms, each by a key of the reading (0, 1, ...) and with its exponent.
struct IntegerTerm {
  Rational coefficient;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> unknowns;
};

// The shift s of a prime's power p^(M + s) in an index value, chosen so its exponent is decided >= 0 (only then does
// the reader take p^(M + s) as the power), for t the total of the power's constant and its coefficient's valuation:
// t where M + t >= 0 is decided; else the least s in [t, a] where it is, a the first of `anchors` above t at which it
// is decided, found by bisection (log2 (a - t) decisions, for t of any size); nullopt where no anchor is. What is
// left, p^(t - s), stays in the coefficient: n^2 * 2^n / 2 on n >= 0 keeps its 1/2.
std::expected<std::optional<Integer>, Error> index_shift(Context &ctx, PolyId m, const Integer &t,
                                                         std::span<const Integer> anchors, Meter &meter);
// How far a shift may pass a power's total, its coefficient being c: c's bits plus kMergeShift, so what is left,
// p^(t - s), is a number of about c's size (a far shift would leave a number whose size is a constant's value). The
// last anchor, t + room, finds a shift where the exponent's least value is below its constant: 2^((n + m)^2 - 5(n + m)
// + 5) * m^2 / 2 on n, m >= 1, whose exponent is -1 at (2, 1), is m^2 / 4 * 2^((n + m)^2 - 5(n + m) + 7).
std::uint64_t shift_room(const Rational &c);
// `terms` as integers, or nullopt where their sum is not one by its form: each prime's power an atom with as much of
// its coefficient's valuation as is decided an integer, each other atom an index value's (IntegerTerms.cpp).
std::expected<std::optional<std::vector<IntegerTerm>>, Error> integer_terms(Context &ctx, std::span<const Term> terms,
                                                                            Meter &meter);
// Whether the sum of `terms` is an integer at every integer value of their atoms, decided exactly, by the cheaper of
// two tests, charged to `meter` before it runs.
std::expected<bool, Error> integer_valued(std::span<const IntegerTerm> terms, Meter &meter);

// The two exact tests' shape of the terms (IntegerValued.cpp): their common denominator D, their number of atoms, and
// a product mod D's cost.
struct Shape {
  Integer denominator = Integer(1); // the coefficients' common denominator
  std::uint32_t unknowns = 0;       // their number, k
  SaturatingCount product{0};       // a product mod D: the product, and the number it builds
};
Shape shape_of(std::span<const IntegerTerm> terms);
// Whether D·f, f the sum of `terms`, is 0 mod D, by the cheaper of the two exact tests (the residues, the binomial
// basis), charged before it runs.
std::expected<bool, Error> exactly(std::span<const IntegerTerm> terms, const Shape &shape, Meter &meter);

// The tests' keys hashed: a basis entry's atoms and its j's, a reduced monomial's (atom, exponent) pairs.
struct KeyHash {
  using is_avalanching = void;
  template <class T> std::uint64_t operator()(const std::vector<T> &key) const noexcept {
    std::uint64_t seed = key.size();
    for (const T &item : key) {
      if constexpr (std::integral<T>) {
        seed = hash_mix(seed, item);
      } else {
        seed = hash_mix(hash_mix(seed, item.first), item.second);
      }
    }
    return seed;
  }
};

} // namespace marble::math::detail
