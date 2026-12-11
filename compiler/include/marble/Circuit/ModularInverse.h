#pragma once

#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::circuit {

// The multiplicative inverse of c modulo m, or the failed modulus or gcd check.
std::expected<math::Integer, math::Error> inverseModuloIfUnit(const math::Integer &c, const math::Integer &m);

} // namespace marble::circuit
