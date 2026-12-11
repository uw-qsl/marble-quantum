#include "ComparisonParity.h"
#include "marble/Support/Check.h"
#include "marble/math/GuardSupport.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::construct {

math::XId ComparisonParity::operations(math::ExactExprs &x, llvm::ArrayRef<math::PolyId> extents) const {
  std::vector<math::XId> counts;
  for (const auto &reading : readings) {
    const auto width = x.width(x.size(extents[reading.component]));
    const auto past = [&](const math::Integer &position) {
      return x.positive(x.sub(width, x.number(math::Rational(position))));
    };
    if (reading.position) {
      counts.push_back(past(*reading.position));
    } else if (reading.mask) {
      const auto length = reading.mask->bits();
      for (std::uint64_t position = 0; position < length; ++position) {
        if (math::bit(*reading.mask, position)) {
          counts.push_back(past(math::Integer::from_natural(position)));
        }
      }
      if (reading.mask->sign() < 0) {
        const auto start = x.number(math::Rational(math::Integer::from_natural(length)));
        counts.push_back(x.max(x.number(math::Rational(0)), x.sub(width, start)));
      }
    } else {
      counts.push_back(width);
    }
  }
  return x.add(counts);
}

void ComparisonParity::toggle(circuit::CircuitBuilder &builder, circuit::Qubit parity,
                              llvm::ArrayRef<std::vector<circuit::Qubit>> components) const {
  for (const auto &reading : readings) {
    const auto &bits = components[reading.component];
    if (reading.position) {
      if (const auto position = reading.position->as_natural_at_most(bits.size());
          position && *position < bits.size()) {
        builder.x(parity, {circuit::Control{.qubit = bits[*position], .value = true}});
      }
    } else {
      for (const auto [position, qubit] : llvm::enumerate(bits)) {
        if (!reading.mask || math::bit(*reading.mask, position)) {
          builder.x(parity, {circuit::Control{.qubit = qubit, .value = true}});
        }
      }
    }
  }
}

mlir::FailureOr<std::optional<ParityComparison>> readSignedParity(MatchContext &cx, const normalize::Term &comp,
                                                                  const normalize::Env &env, math::ExprId entry) {
  // This is the signed spelling of the same comparison. Only its exponent
  // is read, and the diagonal writes one postselected flag for the factor.
  using Out = std::optional<ParityComparison>;
  if (!cx.queries.comparisonSignsEnabled()) {
    return Out();
  }
  MARBLE_CHECK(bit, cx.queries.readBitComparison(comp, env, entry));
  if (*bit) {
    return Out(ParityComparison{
        .readings = {{.axis = std::move((*bit)->axis), .position = std::move((*bit)->position), .mask = std::nullopt}},
        .failsOnOdd = (*bit)->failsOnOdd});
  }
  auto &formulas = cx.queries.formulas();
  const auto guard = math::as_guard_support(formulas, entry);
  if (!guard) {
    return Out();
  }
  MARBLE_CHECK(view, cx.queries.comparisonSign(comp, env, guard->predicate));
  if (!*view) {
    return Out();
  }
  const auto &quotient = math::node(formulas, **view);
  const auto &numerator = math::node(formulas, quotient.args[0]);
  const auto &sign = math::node(formulas, numerator.args[1]);
  auto parity = math::parity_of_coordinates(formulas, sign.args[1]);
  if (!parity) {
    return Out();
  }
  return Out(ParityComparison{.readings = std::move(parity->readings),
                              .failsOnOdd = (parity->odd == (numerator.op == math::FormulaOp::sub)) != guard->negated});
}

mlir::FailureOr<std::optional<ComparisonParity>> readComparisonParity(MatchContext &cx, const normalize::Term &comp,
                                                                      const normalize::Env &env, math::ExprId entry) {
  using Out = std::optional<ComparisonParity>;
  MARBLE_CHECK(parity, readSignedParity(cx, comp, env, entry));
  if (!*parity) {
    return Out();
  }
  ComparisonParity result{.failsOnOdd = (**parity).failsOnOdd};
  const auto axes = comp.type.getRows().getSizes().size();
  for (auto &part : (**parity).readings) {
    if ((part.axis.name != comp.row && part.axis.name != comp.col) ||
        !math::path_names_component(part.axis.path, axes)) {
      return Out();
    }
    result.readings.push_back({.component = part.axis.path.empty() ? 0 : part.axis.path.front() - 1,
                               .position = std::move(part.position),
                               .mask = std::move(part.mask)});
  }
  return Out(std::move(result));
}

} // namespace marble::construct
