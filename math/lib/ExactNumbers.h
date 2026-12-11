#pragma once

// Number theory for the exact expressions' normal forms (ExactExpr.h): an integer's square part, its largest perfect
// power, and a rational's fractional part.

#include <cstdint>
#include <limits>
#include <optional>

#include "marble/math/Budget.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

// The primes below which an integer's square factors are searched for, by trial division: a larger square factor stays
// under the root, which is still exact, only not in its least form.
inline constexpr unsigned long kSquareTrialBound = 1000;

// n ≥ 1 as square² · free, free with no square of a prime below kSquareTrialBound, and no square at all when what is
// left after the trial division is a perfect square or 1.
struct SquareSplit {
  Integer square;
  Integer free;
};
SquareSplit split_square(const Integer &n);
// split_square's work by n's size (Cost.h): the trial divisions of every integer below the bound (an upper bound on the
// primes) in a pass over n's limbs each, and the square test, a root of n, a product's work.
SaturatingCount split_square_ops(const Integer &n);

// f ≥ 2 as root^exponent with the largest exponent (f itself and 1 where f is no perfect power), in time near-linear in
// f's bits (PerfectPower.cpp), and the operations it took by the cost model (Cost.h), for its caller to charge: log q
// is e·log r by it, one form of a value (ExactExprs::log).
struct PerfectPower {
  Integer root;
  std::uint64_t exponent = 1;
  SaturatingCount ops{0};
};
PerfectPower perfect_power(const Integer &f);

// r − ⌊r⌋, in [0, 1).
Rational fraction_part(const Rational &r);

// q^k, with the conventions: q^0 = 1, and a negative power 1/q^−k with 1/0 = 0; nullopt where its numerator or
// denominator would have more than budget.number_bits bits, or |k| more than 64 (the power is then left as it is, exact
// all the same).
std::optional<Rational> power(const Rational &q, const Integer &k, const Budget &budget);

} // namespace marble::math::detail
