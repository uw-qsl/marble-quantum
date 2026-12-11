#pragma once

// The integer form of a phase, an index numerator over an index modulus (a·x + b over 2^k or N, integers a and b), and
// the one reading that gives it for any factor whose value is a rational turn, however the program wrote it. Every
// phase construction reads a phase through it (the diagonal, Walsh's half, the characters, Z_N's Fourier), and so does
// every header's pattern phase(exponent, modulus) (Declarations/Matching.cpp).

#include <optional>

#include "Build.h"

namespace marble::normalize {

// phase(e, m) = exp(2πi·e / m), e and m index formulas.
struct IntegerPhase {
  math::ExprId e;
  math::ExprId m;
};

// A factor f whose value is exp(2πi·t), t a quotient of index formulas and rational numbers, as phase(e, m) with e and
// m index formulas and e / m = t; nullopt for any other factor. It reads the value, however f is written:
// - phase(e, m), and a sign (−1)^e as phase(e, 2), from their arguments, by phase(a / d, m) = phase(a, d·m) (both 1 at
//   d = 0 or m = 0, as x / 0 = 0 and phase(x, 0) = 1): a quotient, a fraction p/q, or a power (p/q)^x with x or −x
//   decided at least 0 is cleared in e or in a factor of it, and else e's canonical form is cleared to its least common
//   denominator; phase(i·j / N, 1) is phase(i·j, N), phase(i·2.0^(−n), 1) is phase(i, 2^n), and phase(x / 3 + 1 / 5, 1)
//   is phase(5·x + 3, 15). A modulus written negative is made positive.
// - any other spelling of such a value, such as exp(2·π·im·i·j / 2^n), phase(π·i, 2·π), or a phase whose arguments do
//   not clear, from f's canonical form: a product of exp(π·im·u) and (−1)^v, whose turn t = u / 2 + v / 2 is cleared
//   to its least common denominator, so exp(2·π·im·i·j / 2^n) is phase(i·j, 2^n) and phase(π·i, 2·π) is phase(i, 2).
// A phase whose turn is not rational, such as phase(x·√2, 1) or exp(im·x), is left to the generic constructions.
mlir::FailureOr<std::optional<IntegerPhase>> integerPhaseOf(Build &build, const Term &comp, const Env &env,
                                                            math::ExprId f);

} // namespace marble::normalize
