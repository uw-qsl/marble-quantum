#pragma once

// Sums of polynomials over an interval of an index, in closed form:
// Σ_(i = L)^(U − 1) p(i) for p a polynomial in i whose coefficients are polynomials in the parameters (a taper such as
// (i + 1)(E − i), which reads the extent E), L and U polynomials in the parameters, by Faulhaber's formula. The sum is
// the polynomial in the parameters F(U) − F(L), exact for every L ≤ U.

#include <expected>
#include <optional>
#include <vector>

#include "marble/math/Context.h"

namespace marble::certify {

// Coefficients of a polynomial in the index i, ascending (the coefficient of i^k at k); each a polynomial in the
// parameters. Empty is 0.
using IndexPoly = std::vector<math::PolyId>;

// i^power as an index polynomial: [0, …, 0, 1].
std::optional<IndexPoly> monomial(math::Context &ctx, std::uint32_t power);

// a·b, a + b, p(i + d) for an integer d; the error of the ring operation that failed.
std::expected<IndexPoly, math::Error> times(math::Context &ctx, const IndexPoly &a, const IndexPoly &b);
std::expected<IndexPoly, math::Error> plus(math::Context &ctx, const IndexPoly &a, const IndexPoly &b);
std::expected<IndexPoly, math::Error> shifted(math::Context &ctx, const IndexPoly &p, const math::Integer &d);

} // namespace marble::certify
