#pragma once

#include "marble/math/Circulant.h"

namespace marble::certify {

// The upper end of the squared continuous symbol supremum under the active certificate allowance.
std::optional<math::Rational> supremumSquared(const math::Stencil &stencil, std::uint64_t bits,
                                              const math::ExactExprs &x);

} // namespace marble::certify
