#pragma once

#include "Normalize/Declarations/DeclarationFormula.h"

namespace marble::declaration {

// The factors of the weight that diagonal_with_entry matched in lhs(): the closed ones, which read no coordinate, and
// the varying ones, which read one. 2 · [1 ≤ row] · [row < n] has one closed factor, 2, and two varying factors.
// A weight that also reads an index outside its entry has no factors here, and no reading of them has a value.
class [[nodiscard]] WeightFactors final : public detail::Value<detail::Sort::weightFactors> {
public:
  static constexpr detail::Sort sort = detail::Sort::weightFactors;

  // The product of the closed factors, 1 when there are none.
  [[nodiscard]] Formula closed_product(source_location source = source_location::current()) const {
    return detail::make<Formula>(detail::Operation::closedProduct, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Index closed_count(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::closedCount, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Index varying_count(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::varyingCount, {detail::Access::id(*this)}, source);
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

[[nodiscard]] inline WeightFactors closed_and_varying_factors(Formula weight,
                                                              source_location source = source_location::current()) {
  return detail::make<WeightFactors>(detail::Operation::closedAndVaryingFactors, {detail::Access::id(weight)}, source);
}

// The one range of a coordinate that comparisons keep, such as Range(1, n) for [1 ≤ row] · [row < n].
class [[nodiscard]] ComparisonRange final : public detail::Value<detail::Sort::intervalSupport> {
public:
  static constexpr detail::Sort sort = detail::Sort::intervalSupport;

  [[nodiscard]] Condition has_value(source_location source = source_location::current()) const {
    return detail::make<Condition>(detail::Operation::hasIntervalSupport, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Range range(source_location source = source_location::current()) const {
    return detail::make<Range>(detail::Operation::intervalLimits, {detail::Access::id(*this)}, source);
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

// It has a value when there is a varying factor and each one compares the whole coordinate with a closed bound by
// <, ≤, >, ≥ or =. The range is clipped to the coordinate's own.
[[nodiscard]] inline ComparisonRange range_kept_by_comparisons(WeightFactors factors,
                                                               source_location source = source_location::current()) {
  return detail::make<ComparisonRange>(detail::Operation::readIntervalSupport, {detail::Access::id(factors)}, source);
}

} // namespace marble::declaration
