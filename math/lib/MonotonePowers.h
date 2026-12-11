#pragma once

// Step 1b of the decider: the sign of a polynomial read off its terms by two facts of powers, before any expansion:
// a power of a base at least 1 to an exponent at least 0 is at least 1, and for a base at least 1, x^a <= x^b exactly
// when a <= b. Each term is read once and exponents are compared, never expanded, so N^(2^20) - N costs what N^2 - N
// does (step 2's shift would build 2^20 + 1 terms). Internal to math/lib.

#include <expected>
#include <optional>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Sign.h"

namespace marble::math::detail {

class Meter;

// nonneg or neg where these facts prove it on the box of the domain's minima, nullopt where they do not (the later
// steps decide); refused where the meter refuses the pass over e's terms. Every symbol of e is at least 0 there (a
// parameter or a variable is a natural number, a power of a base at least 0 is at least 0, 1 / 0 being 0); e with an
// opaque symbol (a lookup, a remainder, a sum) is left to the later steps. A symbol is at least 1 where its least
// value is: a parameter of minimum at least 1, a power of a prime or of such a parameter to an exponent at least 0 by
// its form. Then:
//   - every coefficient at least 0: nonneg; every one at most 0, with a negative constant or a term whose symbols are
//     each at least 1: neg;
//   - one symbol x at least m >= 1: e = S_0 + sum over the degrees d >= 1 of S_d * (x^d - x^(d - 1)), S_d the sum of
//     the coefficients of degree d or more, each x^d - x^(d - 1) at least m - 1 (Abel summation). With every S_d of a
//     degree e has at least 0, e is at least S_0 + (m - 1) * the sum of those S_d: nonneg where that is at least 0,
//     and for -e, neg where it is above 0. N^b - N^a is nonneg for b >= a on N >= 1, and neg for b < a on N >= 2;
//   - several symbols: each positive term c * x^a whose monomial is at least every negative term's (x^a >= x^b where
//     a >= b in each symbol, a symbol whose exponents differ being at least 1) bounds them all; nonneg where those
//     coefficients sum to at least the negative ones' moduli.
std::expected<std::optional<SignKind>, Error> sign_by_monotone_powers(const Context &ctx, PolyId e, Meter &meter);

} // namespace marble::math::detail
