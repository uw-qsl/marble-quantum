#pragma once
// Polynomials in t = 2^param with exponents of any size (PowersOfTwo.cpp), for the threshold search of the sizes from
// which the certificate's signs hold (Decided.cpp, leastFrom): their terms with integer degrees and offsets, and
// whether P(t) − shift >= 0 for every t >= 2^v, each sign a sum of powers of two decided exactly.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::certify {

// One term c · 2^offset · t^degree of a polynomial in t = 2^param, its degree and offset integers of any size.
struct TwoTerm {
  math::Integer degree;
  math::Integer offset;
  math::Rational coefficient;
};

// p as such terms, where every monomial is a product of powers 2^(a·param + b), a ≥ 1 and b integers (2^(a·e·param +
// b·e) is t^(a·e) times 2^(b·e)); none for another monomial (the parameter itself, another symbol). The exponents stay
// integers: no 2^b and no coefficient per degree is built, so a degree or an offset costs its bits, never its value
// (a prime's power keeps its constant in its exponent: 2^(n - 5000)).
std::optional<std::vector<TwoTerm>> inPowerOfTwo(const math::Context &ctx, math::PolyId p, const std::string &param);

// Whether P(t) − `shift` (shift 0 or 1) is nonnegative for every t ≥ 2^v, P given by its terms, each sign decided by
// sign_of_powers_of_two (exact, its work in the exponents' bits, so a huge degree, offset or v is decided as a small
// one):
// - where the signs of P's coefficients by degree change at most once, exactly (Descartes' rule of signs: P then has at
//   most one positive root, past which it keeps its leading sign; it holds where the lead is positive and
//   P(2^v) − shift >= 0);
// - else by the Taylor test, where P is small enough to hold densely and 2^v has at most kMostExponent bits;
// - else where each sum of P(2^v s)'s coefficients from the top degree down is nonnegative, which makes
//   P(2^v s) − shift >= 0 for every s >= 1 (Abel's summation: s^d does not decrease in d).
bool nonnegativeFrom(const std::vector<TwoTerm> &p, const math::Integer &v, std::uint64_t shift);

} // namespace marble::certify
