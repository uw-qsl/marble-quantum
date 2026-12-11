#pragma once

#include "marble/math/ExactExpr.h"

namespace marble::math {

// Queries on closed values, shared by formula denotation and clients evaluating a typed expression.
std::expected<XId, Error> real_part(ExactExprs &expressions, XId value);
// `powers` is how the value's powers were built (ExactExprs::pow or pow_open): the remedy of a refusal depends on it.
std::expected<Integer, Error> floor_of_real(ExactExprs &expressions, XId value, Powers powers);
std::expected<std::optional<Integer>, Error> as_integer(ExactExprs &expressions, XId value, Powers powers);
// The active meter's first error, if an expression builder ran past its budget.
const std::optional<Error> &expression_refusal(const ExactExprs &expressions);

// Display a closed expression, falling back to its self-contained exact text on a precision cut.
struct DisplayedValue {
  std::string text;
  bool rounded = false;
  // When a cell such as sqrt(2) is printed symbolically, the decision that prevented its decimal display.
  std::optional<Error> fallback;
};
std::expected<DisplayedValue, Error> display_value(ExactExprs &expressions, XId value, std::optional<int> digits);
std::expected<std::string, Error> exact_shared_text(const ExactExprs &expressions, XId value);
// A closed value's text as a reader takes it in: the shorter of its two spellings, as a tree (ExactExprs::text) or
// with each subexpression that several places read written once and named (exact_shared_text's form). A value built
// by composition shares most of itself, and its tree repeats each shared part at every use: (#1 + #1 * #1) (#1 = N +
// 3) against (N + 3 + (N + 3) * (N + 3)). A value with nothing shared, or too little for the names to pay, reads as
// its tree; one whose shared spelling is itself past the text budget reads as that budget's marker (Budget.h).
std::string readable_text(const ExactExprs &expressions, XId value);
std::expected<std::string, Error> certified_decimal(ExactExprs &expressions, XId value, int digits);

// Reuse a certified binary64 enclosure of a priced value. The rounded decimal is
// known when all products in the interval round alike at the requested precision.
std::optional<std::string> scaled_decimal_from_bounds(const Context &ctx, std::pair<double, double> bounds,
                                                      const Integer &scale, int digits);

enum class RootBoundary : std::uint8_t { exclusive, inclusive };

// Whether the nonnegative square root of the largest root is below a nonnegative limit
// (allowing equality for an inclusive boundary). The polynomial is real-rooted.
Truth sqrt_largest_root_bounded_by(ExactExprs &x, std::span<const PolyId> coefficients, const Names &names, XId limit,
                                   RootBoundary boundary);

} // namespace marble::math
