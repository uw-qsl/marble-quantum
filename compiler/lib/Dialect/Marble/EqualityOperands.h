#pragma once

#include "marble/math/Formula.h"

namespace marble::detail {

// The first ill-typed equality inside a formula (including under brackets and binders).
std::optional<std::string> equalityError(const math::Formulas &formulas, math::ExprId root);

} // namespace marble::detail
