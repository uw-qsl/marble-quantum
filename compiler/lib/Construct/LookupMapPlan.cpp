#include "Construct/LookupMapPlan.h"

#include <array>

namespace marble::construct::lookup_map {

std::span<const Phase> ConstructionPlan::phases(bool perValue) const {
  static constexpr std::array lookup{Phase::allocateAddend, Phase::lookup, Phase::addRegister, Phase::lookup};
  static constexpr std::array constants{Phase::addPerValue};
  return perValue ? std::span<const Phase>(constants) : std::span<const Phase>(lookup);
}

ConstructionPlan plan(math::ExactExprs &expressions, math::XId additionWidth, math::XId indexWidth,
                      std::optional<math::XId> modulus, std::span<const math::XId> values) {
  const math::XId zero = expressions.number(math::Rational(0));
  const math::XId one = expressions.number(math::Rational(1));
  ConstructionPlan result{
      .additionWidth = additionWidth,
      .active = expressions.positive_on_domain(additionWidth),
      .indexHasBits = expressions.positive_on_domain(indexWidth),
      .lookupTemporaries = zero,
      .modulus = modulus,
      .modularAddition =
          modulus ? expressions.positive_on_domain(expressions.sub(expressions.popcount(*modulus), one)) : zero,
      .entries = {}};
  const math::XId equalityTemporaries = expressions.max(zero, expressions.sub(indexWidth, one));
  std::vector<math::XId> scratch{zero};
  for (const math::XId value : values) {
    const math::XId active = expressions.mul(result.active, expressions.positive_on_domain(value));
    const math::XId held = expressions.mul(active, equalityTemporaries);
    result.entries.push_back(Entry{.value = value, .active = active, .equalityTemporaries = held});
    scratch.push_back(held);
  }
  result.lookupTemporaries = expressions.max(scratch);
  return result;
}

} // namespace marble::construct::lookup_map
