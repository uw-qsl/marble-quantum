#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::math {

// A power as an explicit polynomial, when the expansion fits both its description and the active budget.
std::expected<std::optional<PolyId>, Error> expand_power_if_compact(Context &ctx, PolyId base, std::uint32_t exponent);

// Equality of legal shape sizes. When compact powers obscure equality, compare their polynomial forms.
std::expected<bool, Error> equal_sizes(Context &ctx, Formulas &formulas, ExprId a, ExprId b);

} // namespace marble::math
