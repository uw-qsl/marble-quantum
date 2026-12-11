#pragma once

#include <optional>
#include <string_view>

#include "marble/math/Formula.h"

namespace marble::math {

// A comparison's active support, such as i < j. The same comparison in the other operand order has the same key.
struct ComparisonSupport {
  FormulaOp op;
  ExprId left;
  ExprId right;

  [[nodiscard]] ComparisonSupport with_ordered_operands() const;
  [[nodiscard]] bool compares_free_variables(const Formulas &formulas, std::string_view first,
                                             std::string_view second) const;
};

// A bracket or its arithmetic complement, such as 1.0 - [i == j].
// bracket is the original condition inside the brackets, predicate is that condition with outer negations peeled off.
struct GuardSupport {
  ExprId bracket;
  ExprId predicate;
  bool arithmeticComplement;
  bool negated;
  std::optional<ComparisonSupport> comparison;
};

// Whether the coefficient is identically one without assigning any inputs.
bool is_exact_one(Formulas &formulas, ExprId expression);

// The condition excluded by 1 - [c], and whether writing that bracket needs a scalar unit.
struct BracketComplement {
  ExprId excluded;
  bool scalarCoefficient;
};

// The exact support of a Boolean-valued factor. Numeric complements require a coefficient proved equal to one.
std::optional<GuardSupport> as_guard_support(Formulas &formulas, ExprId expression, bool negate = false);

} // namespace marble::math
