// The geometric factor of a weight (Geometric.h).

#include "Construct/Geometric.h"

#include "Construct/Magnitude.h"
#include "Construct/Registers.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"

namespace marble::construct {

using math::FormulaOp;
using math::XId;

mlir::FailureOr<std::optional<Geometric>> geometricFactor(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env, math::ExprId f,
                                                          const std::string &d) {
  using Out = std::optional<Geometric>;
  const math::Formulas &formulas = cx.queries.formulas();
  math::ExactExprs &x = cx.exact;
  const math::Formula node = math::node(formulas, f);
  if (node.op == FormulaOp::pow && node.args.size() == 2 && math::is_free_variable(formulas, node.args[1], d)) {
    std::optional<bool> closed = closedReal(cx, comp, env, node.args[0]);
    if (!closed) {
      return mlir::failure();
    }
    const XId base = x.scalar(node.args[0]);
    if (!*closed || x.less(x.number(math::Rational(0)), base) != math::Truth::yes) {
      return Out();
    }
    return Out(Geometric{.ratio = base, .scale = x.number(math::Rational(1))});
  }
  if (node.op != FormulaOp::exp || node.args.size() != 1) {
    return Out();
  }
  // exp(a·d + b): the canonical form of the exponent is linear in d with a and b free of it
  math::Context &ctx = cx.queries.context();
  std::optional<math::PolyId> exponent = cx.queries.canonicalIn(comp, env, node.args[0]);
  std::optional<math::SymbolId> symbol = cx.queries.answered(ctx.var(d));
  std::optional<bool> complex = mayBeComplex(cx, comp, env, node.args[0]);
  if (!exponent || !symbol || !complex) {
    return mlir::failure();
  }
  std::optional<std::optional<Linear>> line = cx.queries.answered(linear(ctx, *exponent, *symbol));
  if (!line) {
    return mlir::failure();
  }
  if (*complex || !line->has_value()) {
    return Out();
  }
  return Out(Geometric{.ratio = x.exp(x.size((*line)->a)), .scale = x.exp(x.size((*line)->b))});
}

} // namespace marble::construct
