#pragma once

// A polynomial written as a fraction of two index formulas over its least common denominator: how the one reading of
// a phase (IntegerPhase.h) moves every denominator of a turn into the modulus, phase(t, 1) = phase(D·t, D).

#include <optional>

#include "Build.h"

namespace marble::normalize {

// numerator / denominator, both index formulas.
struct IndexFraction {
  math::ExprId numerator;
  math::ExprId denominator;
};

// p as D·p over D, D its least common denominator, where D·p is an index formula. The parts of p's terms that D takes:
// - the least common denominator of the coefficients: x / 3 + 1 / 5 is (5·x + 3) / 15;
// - for each base b of a power b^x, a prime or a parameter (never 0), b^(−x) for the least exponent x of any term (0
//   for a term without b), where x <= 0 and its order against the others' are decided: i·2^(−n) + j·2^(−n − 1) is
//   (2·i + j) / 2^(n + 1);
// - for each 1/y, y an index polynomial decided at least 0, y to its largest power; where y may be 0, only if every
//   term has 1/y, so that at y = 0 both p and D are 0 and phase(D·p, D) = phase(0, 0) = 1 = exp(2πi·p): i / N + j / N
//   is (i + j) / N, and i / N + 1 / 2 is cleared only where N >= 1 is decided.
// nullopt where p has another factor (a scalar such as π or √2, a quotient of a non-index), or an order is undecided.
mlir::FailureOr<std::optional<IndexFraction>> overLeastCommonDenominator(Build &build, const Term &comp, const Env &env,
                                                                         math::PolyId p);

} // namespace marble::normalize
