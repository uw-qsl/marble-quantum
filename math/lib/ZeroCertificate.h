#pragma once

// The exact certificate of the zero summand (ZeroSummand.h): rational upper bounds on spectral norms, certified through
// the exact characteristic polynomial (TopRoot.h), shared by the one-Z and the per-class forms. Internal to math/lib.

#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

using RationalMatrix = std::vector<std::vector<Rational>>;

bool is_symmetric(const RationalMatrix &m);

// A ≥ ‖diag(√w)·m·diag(√w)‖, w positive (one per row of the square m): the largest root of diag(w)·mᵀ·diag(w)·m's
// characteristic polynomial, similar to XᵀX for that X (TopRoot.h: A² ≥ the root, A < ‖X‖·(1 + 2^−τ)).
std::expected<Rational, Error> weighted_bound(const Context &ctx, const RationalMatrix &m,
                                              const std::vector<Rational> &w);

// A ≥ max_E ‖E·k + Z‖: weighted_bound at w = 1 for each E.
std::expected<Rational, Error> certified_bound(const Context &ctx, const RationalMatrix &k,
                                               const std::vector<Rational> &moduli, const RationalMatrix &z);

} // namespace marble::math::detail
