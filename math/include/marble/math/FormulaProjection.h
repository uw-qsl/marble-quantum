#pragma once

#include "marble/math/Context.h"
#include "marble/math/Rewrite.h"

namespace marble::math {

// Substitute in several roots of one shared formula DAG. The result keeps the roots' order
// and visits a shared node once per binder depth that its replacements depend on.
std::expected<std::vector<ExprId>, Error> substitute_formulas(const Context &ctx, Formulas &formulas,
                                                              std::span<const ExprId> roots,
                                                              std::span<const Substitution> substitutions);

} // namespace marble::math
