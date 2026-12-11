#pragma once

#include "marble/math/GuardSupport.h"
#include "marble/math/Views.h"

namespace marble::math {

// The bracket c in an affine sum equal to 1 - [c]. Signed paths through shared operands
// are counted once per edge. Coefficients must be exact without assigning any names.
std::expected<std::optional<BracketComplement>, Error> excluded_bracket(Context &ctx, Formulas &formulas,
                                                                        ExprId expression);

// Compiler readings keep written occurrences when the formula is a tree. A
// shared component that would be expanded repeatedly contributes one power or
// a signed multiple of its leaves.
std::expected<std::vector<ExprId>, Error> compact_factors(const Context &ctx, Formulas &formulas, ExprId product);
std::expected<std::vector<ExprId>, Error> compact_summands(const Context &ctx, Formulas &formulas, ExprId sum,
                                                           bool distribute = false);
std::expected<std::vector<ExprId>, Error> compact_summands_with_complements(const Context &ctx, Formulas &formulas,
                                                                            ExprId sum);

} // namespace marble::math
