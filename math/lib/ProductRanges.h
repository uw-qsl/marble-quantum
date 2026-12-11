#pragma once

// A factor's sign on a scope as its range decides it (ProductRanges.cpp): what a product's sign and its factored range
// read of each factor, kept per factor and scope in the Context (Store.h), so that the products sharing a factor (the
// pieces a weight is peeled into, k of them over the same k factors) read it once.

#include <cstdint>
#include <optional>

#include "marble/math/Interval.h"

namespace marble::math::detail {

// A sign read off the factor's range, an enclosure of its values, not off the values themselves. `crosses_zero` is a
// range whose low end is decided below 0 and whose high end above 0; the values may still all be 0 (i - i over
// Range 3 has the range [-2, 2]), so it decides no sign: a product with such a factor at an odd power has a range that
// crosses zero too, unless another factor is 0. `undecided` is a range whose ends the decider does not settle, or no
// range.
enum class FactorSign : std::uint8_t { zero, positive, nonnegative, negative, nonpositive, crosses_zero, undecided };

struct SignedFactor {
  FactorSign sign = FactorSign::undecided;
  std::optional<Interval> range;  // where it has a sign
  std::optional<ExprId> low_form; // the range's ends as formulas (end_formula), where it has a sign
  std::optional<ExprId> high_form;
};

} // namespace marble::math::detail
