#pragma once

#include "Construct/RegisterPlanTerms.h"

namespace marble::declaration {

namespace detail {

inline math::XId index_tuple_cardinality(math::ExactExprs &exact, llvm::ArrayRef<math::PolyId> extents) {
  llvm::SmallVector<math::XId> sizes;
  sizes.reserve(extents.size());
  for (const math::PolyId extent : extents)
    sizes.push_back(exact.size(extent));
  return sizes.empty() ? exact.number(math::Rational(1)) : exact.mul(sizes);
}

} // namespace detail

// The sum of exact values, as one exact number.
[[nodiscard]] inline ExactNumber sum_of_exact_numbers(llvm::ArrayRef<math::XId> values,
                                                      std::source_location source = std::source_location::current()) {
  auto *reading = detail::building_register_circuit(source);
  return reading ? reading->exact_number(reading->context.exact.add(values))
                 : detail::RegisterTermAccess::number(Formula{});
}

[[nodiscard]] inline PlacedCircuit placed_registers(construct::declaration::RegisterCircuitChoices choices,
                                                    std::source_location source = std::source_location::current()) {
  auto *reading = detail::building_register_circuit(source);
  return reading ? reading->placed_registers(std::move(choices)) : detail::RegisterTermAccess::unavailableCircuit();
}

} // namespace marble::declaration
