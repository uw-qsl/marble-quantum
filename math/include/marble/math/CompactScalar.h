#pragma once

#include "marble/math/ExactExpr.h"

namespace marble::math {

// A product or quotient of literal powers, grouped by its written bases.
// Returns zero or a compact form with a repeated nonunit base.
std::expected<std::optional<ExprId>, Error> compact_literal_product(const Context &ctx, Formulas &formulas,
                                                                    ExprId expression);

// Read factored arithmetic as exact expressions, retaining long literal powers.
XId factored_scalar(ExactExprs &exact, ExprId expression);

} // namespace marble::math
