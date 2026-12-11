#pragma once

#include <expected>
#include <span>

#include "marble/math/Context.h"

namespace marble::math {

// Sum a polynomial with coefficients in ascending order over [lower, upper) in closed form.
// Error.domain where the closed form is too large to build.
std::expected<PolyId, Error> sum_polynomial_over_interval(Context &ctx, std::span<const PolyId> coefficients,
                                                          PolyId lower, PolyId upper);

} // namespace marble::math
