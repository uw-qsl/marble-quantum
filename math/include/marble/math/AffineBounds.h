#pragma once

#include "marble/math/Context.h"

namespace marble::math {

// Minimum on the box of parameter minima for a nondecreasing affine polynomial.
std::expected<std::optional<Rational>, Error> affine_lower_bound(const Context &ctx, PolyId expression);

} // namespace marble::math
