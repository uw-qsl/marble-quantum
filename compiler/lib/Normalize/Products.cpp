// Formula readings shared by the product rules and the termination measure.

#include "RuleReads.h"
#include "marble/math/Views.h"

namespace marble::normalize {

bool isSign(const math::Formulas &formulas, math::ExprId f) {
  return math::node(formulas, f).op == math::FormulaOp::pow && math::unimodular_exponent(formulas, f).has_value();
}

std::optional<std::size_t> splitOperand(const math::Formula &f) {
  if (f.op == math::FormulaOp::exp || f.op == math::FormulaOp::pow) {
    return f.args.size() - 1;
  }
  return f.op == math::FormulaOp::phase ? std::optional<std::size_t>(0) : std::nullopt;
}

} // namespace marble::normalize
