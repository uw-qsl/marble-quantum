#pragma once

// Step 5 of the decider: the sign of a univariate integer polynomial over all integers x >= 0, decided by an exact
// search over the integers that returns the least negative point as a witness. Internal to math/lib.

#include <optional>

#include "Flint.h"
#include "marble/math/Integer.h"

namespace marble::math::detail {

class Meter;

enum class UnivariateSign : std::uint8_t { nonneg, neg, mixed };

struct UnivariateAnswer {
  UnivariateSign sign = UnivariateSign::nonneg;
  std::optional<Integer> witness; // for mixed: the smallest x >= 0 found with e(x) < 0
};

// e(x) at every integer x >= 0: nonneg (e >= 0 at all), neg (e < 0 at all), or mixed with the smallest witness;
// nullopt when the search would pass the meter's budget (a guard against runaway cost, not a time limit).
std::optional<UnivariateAnswer> univariate_sign(IntPoly e, Meter &meter);

} // namespace marble::math::detail
