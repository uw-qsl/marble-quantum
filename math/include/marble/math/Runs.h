#pragma once

// Where a polynomial in one parameter is negative on the natural numbers: what a program's sizes say about the least
// value of a parameter. A size constraint e >= bound on one parameter holds on a set of naturals; its complement is a
// union of runs, and the front end's domain is the least k with {0, ..., k - 1} as that union over all the constraints
// of the parameter.

#include <expected>
#include <optional>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::math {

// The naturals first, first + 1, ..., last, at each of which a polynomial is negative; `last` is empty for a run that
// never ends.
struct NegativeRun {
  Integer first;
  std::optional<Integer> last;

  friend bool operator==(const NegativeRun &, const NegativeRun &) = default;
};

// The maximal runs of naturals x at which e(x) < 0, in increasing order: none where e >= 0 at every x. e has at most
// one parameter, whose minimum on the Context's domain is 0 (error.misuse otherwise), and is
// - a polynomial in it: the runs are exact, each found by the decider's one-parameter step (the least x with a sign,
//   then the least x of the other), so there are at most degree + 1 of them;
// - a polynomial and powers whose exponents are polynomials in it (2^(n - 3) - 5, 6^n - n^2, the opaque pow(2, n - 3)
//   of an exponent not yet decided nonnegative): the decider proves e >= 0 from some `high` on, found by doubling and
//   bisection with no shift past kappa (the bits of all the coefficients in e and in its exponents, plus
//   (D + 1) bits(D + 1) for the largest degree D: a shift by k puts a number of k bits in a coefficient, so no step's
//   work grows with a value, and an offset past kappa is undecided), and the at most kappa values below `high` are
//   looked at one by one. A natural where an opaque pow's exponent is negative is in a run: the power is a fraction
//   there, no integer, so a size that reads it is no natural.
// nullopt where that is not decided: e reads an opaque symbol other than pow, or a variable, e is eventually negative
// in the second case, the decider leaves e >= 0 unproved up to kappa, or a budget is met: the search runs in a meter
// scope of its own, so a budget it meets answers "undecided" and the compilation goes on. Another error is
// error.misuse (a minimum) or internal.
std::expected<std::optional<std::vector<NegativeRun>>, Error> negative_runs(Context &ctx, PolyId e);

// The bits of all the coefficients in e, in its exponents and under its atoms: no root of e has more.
std::uint64_t coefficient_bits(const Context &ctx, PolyId e);

} // namespace marble::math
