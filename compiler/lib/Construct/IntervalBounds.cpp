// Read comparison factors as interval bounds and as threshold literals on a coordinate.

#include "Construct/IntervalBounds.h"
#include "marble/Support/Check.h"

#include "Construct/Diagonal.h"
#include "Construct/Registers.h"
#include "Normalize/Declarations/DeclarationReading.h"
#include "marble/math/Canonical.h"
#include "marble/math/GuardSupport.h"

namespace marble::construct {

using math::FormulaOp;
using math::XId;

mlir::FailureOr<std::optional<Bracket>> bracketOf(MatchContext &cx, const normalize::Term &comp,
                                                  const normalize::Env &env, math::ExprId e) {
  using Out = std::optional<Bracket>;
  auto &formulas = cx.queries.formulas();
  const auto guard = math::as_guard_support(formulas, e);
  if (!guard || !guard->comparison) {
    return Out();
  }
  const auto support = *guard->comparison;
  if (support.op == FormulaOp::ne || math::sort(formulas, support.left) != math::Sort::index ||
      math::sort(formulas, support.right) != math::Sort::index) {
    return Out();
  }
  MARBLE_CHECK(bit, cx.queries.readBitComparison(comp, env, e));
  if (*bit && (*bit)->indexIsNonlinear) {
    return Out();
  }
  // a − b = s·x + c with x the one variable (or component) the bracket reads, s = ±1 and c closed
  std::optional<math::ExprId> difference =
      cx.build.formula(math::Formula{.op = FormulaOp::sub, .args = {support.left, support.right}});
  if (!difference) {
    return mlir::failure();
  }
  MARBLE_CHECK(axes, cx.queries.reads(comp, env, *difference));
  if (axes->size() != 1 || (axes->front().name != comp.row && axes->front().name != comp.col)) {
    return Out();
  }
  MARBLE_CHECK(p, cx.queries.canonicalIn(comp, env, *difference));
  return bracketOnAxis(cx.queries, axes->front(), *p, support.op);
}

mlir::FailureOr<std::optional<Bracket>> bracketOnAxis(normalize::Queries &queries, const math::Axis &axis,
                                                      math::PolyId difference, FormulaOp op) {
  using Out = std::optional<Bracket>;
  math::Context &ctx = queries.context();
  MARBLE_CHECK(symbol, queries.answered(ctx.var(axis.name, axis.path)));
  MARBLE_CHECK(line, queries.answered(linear(ctx, difference, *symbol)));
  if (!line->has_value()) {
    return Out();
  }
  const std::optional<math::Rational> slope = ctx.constant_value((*line)->a);
  if (!slope || (*slope != math::Rational(1) && *slope != math::Rational(-1))) {
    return Out();
  }
  // [x + c ⋈ 0] compares x with τ = −c, [−x + c ⋈ 0] with τ = c turned round: x < τ, x ≤ τ (x < τ + 1), x > τ
  // (x ≥ τ + 1), x ≥ τ or x = τ; a negation exchanges x < τ and x ≥ τ
  const bool up = *slope == math::Rational(1);
  mlir::FailureOr<math::PolyId> tau =
      up ? queries.answered(ctx.sub(ctx.constant(math::Rational(0)), (*line)->b)) : (*line)->b;
  MARBLE_CHECK_OK(tau);
  if (op == FormulaOp::eq) {
    return Out(Bracket{.axis = axis, .kind = Bracket::Kind::equal, .tau = *tau});
  }
  const bool below = (op == FormulaOp::lt || op == FormulaOp::le) == up;
  const bool strict = op == FormulaOp::lt || op == FormulaOp::gt;
  if (below != strict) { // x ≤ τ, x > τ: at τ + 1
    tau = queries.answered(ctx.add(*tau, ctx.constant(math::Rational(1))));
    MARBLE_CHECK_OK(tau);
  }
  return Out(Bracket{.axis = axis, .kind = below ? Bracket::Kind::below : Bracket::Kind::atLeast, .tau = *tau});
}

mlir::FailureOr<bool> intervalBracket(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                      math::ExprId e, Bounds &bounds) {
  MARBLE_CHECK(bracket, bracketOf(cx, comp, env, e));
  if (!bracket->has_value() || !(*bracket)->axis.path.empty()) {
    return false;
  }
  math::ExactExprs &x = cx.exact;
  const XId tau = x.size((*bracket)->tau);
  switch ((*bracket)->kind) {
  case Bracket::Kind::below:
    bounds.highs.push_back(tau);
    break;
  case Bracket::Kind::atLeast:
    bounds.lows.push_back(tau);
    break;
  case Bracket::Kind::equal:
    bounds.lows.push_back(tau);
    bounds.highs.push_back(x.add(tau, x.number(math::Rational(1))));
    break;
  }
  return true;
}

mlir::FailureOr<std::optional<Conjunction>> literalsOf(MatchContext &cx, const normalize::Term &comp,
                                                       const normalize::Env &env, math::ExprId e) {
  using Out = std::optional<Conjunction>;
  mlir::FailureOr<std::optional<Bracket>> bracket = bracketOf(cx, comp, env, e);
  mlir::FailureOr<std::vector<math::PolyId>> extents = cx.queries.extents(comp.type.getRows());
  if (mlir::failed(bracket) || mlir::failed(extents)) {
    return mlir::failure();
  }
  if (!bracket->has_value() || !math::path_names_component((*bracket)->axis.path, extents->size())) {
    return Out();
  }
  const std::size_t component = (*bracket)->axis.path.empty() ? 0 : (*bracket)->axis.path.front() - 1;
  math::Context &ctx = cx.queries.context();
  const math::PolyId one = ctx.constant(math::Rational(1));
  const math::PolyId m = (*extents)[component];
  std::vector<std::pair<math::PolyId, bool>> literals; // (t, above)
  const math::PolyId tau = (*bracket)->tau;
  switch ((*bracket)->kind) {
  case Bracket::Kind::below:
    literals.emplace_back(tau, false);
    break;
  case Bracket::Kind::atLeast:
    literals.emplace_back(tau, true);
    break;
  case Bracket::Kind::equal: {
    MARBLE_CHECK(next, cx.queries.answered(ctx.add(tau, one)));
    literals.emplace_back(tau, true);
    literals.emplace_back(*next, false);
    break;
  }
  }
  // p ≥ 0 decided at every size of the domain
  const auto holds = [&](mlir::FailureOr<math::PolyId> p) -> mlir::FailureOr<bool> {
    MARBLE_CHECK_OK(p);
    return cx.queries.decidedNonnegative(comp, env, *p);
  };
  Conjunction out;
  for (const auto &[t, above] : literals) {
    // [x_d ≥ t] is true everywhere where t ≤ 0, false where t ≥ m
    mlir::FailureOr<bool> allTrue = holds(cx.queries.answered(ctx.sub(ctx.constant(math::Rational(0)), t)));
    mlir::FailureOr<bool> allFalse = holds(cx.queries.answered(ctx.sub(t, m)));
    mlir::FailureOr<bool> fromOne = holds(cx.queries.answered(ctx.sub(t, one)));
    mlir::FailureOr<math::PolyId> last = cx.queries.answered(ctx.sub(m, one));
    mlir::FailureOr<bool> belowM =
        mlir::failed(last) ? mlir::FailureOr<bool>(mlir::failure()) : holds(cx.queries.answered(ctx.sub(*last, t)));
    if (mlir::failed(allTrue) || mlir::failed(allFalse) || mlir::failed(fromOne) || mlir::failed(belowM)) {
      return mlir::failure();
    }
    if (*allTrue || *allFalse) {
      if (*allTrue != above) {
        return Out(Conjunction{.literals = {}, .never = true});
      }
      continue; // true everywhere: no literal
    }
    if (!*fromOne || !*belowM) {
      return Out();
    }
    out.literals.push_back(Literal{.component = component, .threshold = cx.exact.size(t), .above = above});
  }
  return Out(std::move(out));
}

Interval intervalOf(math::ExactExprs &x, Bounds bounds, XId m) {
  bounds.lows.push_back(x.number(math::Rational(0)));
  std::vector<XId> negated{x.neg(m)}; // min(m, highs) = −max(−m, −highs)
  for (const XId h : bounds.highs) {
    negated.push_back(x.neg(h));
  }
  return Interval{.lo = x.max(bounds.lows), .hi = x.neg(x.max(negated))};
}

} // namespace marble::construct

namespace marble::normalize::declaration {

std::optional<DeclarationReading::IntervalSupport> DeclarationReading::intervalSupport(Term term) {
  if (const auto known = intervalSupports_.find(term.position); known != intervalSupports_.end())
    return known->second;
  const auto save = [&](std::optional<IntervalSupport> result) {
    intervalSupports_.try_emplace(term.position, result);
    return result;
  };
  const auto factors = operands(term).front();
  const auto *weight = weightFactors(factors);
  if (!weight || weight->reading.empty())
    return save(std::nullopt);
  const auto &entry = scope_.entry();
  const auto extents = scope_.answer(scope_.queries.extents(entry.type.getRows()));
  if (!extents || extents->size() != 1)
    return save(std::nullopt);
  construct::Bounds bounds;
  for (const auto factor : weight->reading) {
    if (!scope_.answer(construct::intervalBracket(match_, entry, scope_.env, factor, bounds)).value_or(false))
      return save(std::nullopt);
  }
  if (!closedProduct(factors))
    return save(std::nullopt);
  const auto range = construct::intervalOf(exact_, std::move(bounds), exact_.size(extents->front()));
  return save(IntervalSupport{.lower = range.lo, .upper = range.hi});
}

} // namespace marble::normalize::declaration
