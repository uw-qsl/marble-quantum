// Reads a two-phase assembly's phase field `if B then E₁ else E₀` off a diagonal's weight: one conditional whose test
// is a box of comparisons and whose two values are fixed numbers, times a fixed scale.

#include "Construct/Diagonal.h"
#include "Construct/IntervalBounds.h"
#include "Construct/Phases.h"
#include "marble/Support/Check.h"
#include "marble/math/ExactEval.h"

namespace marble::construct {

using math::FormulaOp;
using math::Rational;
using math::XId;

mlir::FailureOr<std::optional<PhaseField>> phaseField(MatchContext &cx, const normalize::Term &comp,
                                                      const normalize::Env &env) {
  using Out = std::optional<PhaseField>;
  MARBLE_CHECK(weight, diagonalOf(cx, comp, env));
  if (!weight->has_value() || (*weight)->readsFamilies) {
    return Out();
  }
  const math::Formulas &formulas = cx.queries.formulas();
  math::ExactExprs &x = cx.exact;
  math::Denoter denoter(x, cx.fixed);
  const auto fixed = [&](math::ExprId e) -> std::optional<Rational> { // a factor that reads no variable
    std::expected<XId, math::Error> v = denoter.scalar(e, {});
    return v.has_value() ? x.rational(*v) : std::nullopt;
  };
  std::optional<math::Formula> conditional;
  Rational scale(1);
  for (const math::ExprId f : (*weight)->factors) {
    if (const math::Formula &g = math::node(formulas, f); g.op == FormulaOp::conditional && !conditional) {
      conditional = g;
      continue;
    }
    const std::optional<Rational> c = fixed(f);
    if (!c) {
      return Out(); // a factor that is neither the field nor a fixed scale
    }
    scale = scale * *c;
  }
  if (!conditional || conditional->args.size() != 3) {
    return Out();
  }
  const std::optional<Rational> inside = fixed(conditional->args[1]);
  const std::optional<Rational> outside = fixed(conditional->args[2]);
  if (!inside || !outside) {
    return Out(); // a nested field (more phases), or a value that reads a parameter
  }
  PhaseField out{.box = {}, .inside = scale * *inside, .outside = scale * *outside};
  std::vector<math::ExprId> pending{conditional->args[0]}; // the box: its conjuncts
  while (!pending.empty()) {
    const math::ExprId e = pending.back();
    pending.pop_back();
    if (const math::Formula &g = math::node(formulas, e); g.op == FormulaOp::logical_and) {
      pending.insert(pending.end(), g.args.rbegin(), g.args.rend());
      continue;
    }
    MARBLE_CHECK(literals, literalsOf(cx, comp, env, e));
    if (!literals->has_value() || (*literals)->never) {
      return Out(); // not a box, or an empty box (Φ is then one value)
    }
    out.box.insert(out.box.end(), (*literals)->literals.begin(), (*literals)->literals.end());
  }
  if (out.box.empty() || out.inside == out.outside) {
    return Out(); // one value everywhere
  }
  return std::optional(std::move(out));
}

} // namespace marble::construct
