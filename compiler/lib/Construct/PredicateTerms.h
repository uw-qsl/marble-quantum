#pragma once

#include "Construct/CircuitTerms.h"
#include "Construct/DiagonalWeightTerms.h"

namespace marble::declaration {

// Boolean conditions on the coordinates, one for each factor, such as [row < a || row ≥ b].
class [[nodiscard]] Predicates final : public detail::Value<detail::Sort::predicateSupport> {
public:
  static constexpr detail::Sort sort = detail::Sort::predicateSupport;

  [[nodiscard]] Condition has_value(source_location source = source_location::current()) const {
    return detail::make<Condition>(detail::Operation::hasPredicateSupport, {detail::Access::id(*this)}, source);
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

// It has a value when there is a varying factor and each one is a comparison of a coordinate's component with a
// closed threshold, a parity of such comparisons, or these joined by and, or and not.
[[nodiscard]] inline Predicates predicates_of(WeightFactors factors,
                                              source_location source = source_location::current()) {
  return detail::make<Predicates>(detail::Operation::readPredicateSupport, {detail::Access::id(factors)}, source);
}

// Keep the coordinate's stored values on which every predicate holds.
[[nodiscard]] inline Circuit postselect_predicates(Index coordinate, Predicates predicates,
                                                   source_location source = source_location::current()) {
  return detail::make<Circuit>(detail::Operation::postselectPredicates,
                               {detail::Access::id(coordinate), detail::Access::id(predicates)}, source);
}

} // namespace marble::declaration
