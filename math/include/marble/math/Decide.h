#pragma once

// The decider: the sign of a polynomial on the box {p >= k_p} of a domain's minima, by a fixed sequence of stages
// (constants, powers by their order, shift, powers, coefficients, one parameter, bounded atoms, witness search),
// within a budget. It is sound and incomplete: what no stage proves is unknown. A variable is a natural number, below
// its extent where the scope gives one.

#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Domain.h"
#include "marble/math/Formula.h"
#include "marble/math/Sign.h"

namespace marble::math {

// nonneg, neg, mixed (with a witness where e < 0: values of its parameters and its variables), or unknown, on the
// Context's domain and, for e's variables, below their extents in `scope`; error.budget_exceeded when a budget cuts
// the decision short (unknown depends only on e, the domain and the scope). Runs the witness search.
std::expected<Sign, Error> sign(Context &ctx, PolyId e, const Scope &scope = {});

// true for nonneg, false for neg, unknown otherwise, or refused as sign is. Skips the witness search, which only
// finds `mixed`.
std::expected<Tri, Error> nonneg(Context &ctx, PolyId e, const Scope &scope = {});

} // namespace marble::math
