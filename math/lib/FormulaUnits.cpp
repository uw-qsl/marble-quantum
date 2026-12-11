// Leaves out a formula's units (0 of a sum, 1 of a product) where a rewriting leaves them behind, as substituting 0
// does in normalization's formulas (Rewrite.h, without_units and pruned). Each node keeps its sort.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <ankerl/unordered_dense.h>

#include "FormulaArena.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

std::expected<ExprId, Error> without_units(Formulas &formulas, Formula f, const Budget &budget) {
  const auto is = [&](ExprId a, std::int64_t k) { // the literal k, an integer (index) or a decimal (scalar)
    const Formula &g = formulas.arena().at(a).formula;
    return (g.op == FormulaOp::integer || g.op == FormulaOp::rational) && g.number == Rational(k);
  };
  const auto scalar = [&](ExprId a) { return sort(formulas, a) == Sort::scalar; };
  // The literal k of f's sort: leaving out a unit must keep the node's sort, so 1.0 * N stays, as N is an index and
  // reads differently, for example as a power's base: 2^(-1) is 0, 2.0^(-1) is 0.5.
  const bool scalars = std::ranges::any_of(f.args, scalar);
  const auto literal = [&](std::int64_t k) {
    return formula(formulas, Formula{.op = scalars ? FormulaOp::rational : FormulaOp::integer, .number = Rational(k)},
                   budget);
  };
  if (f.op == FormulaOp::mul || f.op == FormulaOp::add) {
    const std::int64_t unit = f.op == FormulaOp::mul ? 1 : 0;
    if (unit == 1 && std::ranges::any_of(f.args, [&](ExprId a) { return is(a, 0); })) {
      return literal(0);
    }
    // A scalar unit goes only where a scalar argument other than a unit stays, or an integer literal becomes the
    // decimal that carries the sort: -1 * 1.0 is -1.0, N + 1 + 0.0 is N + 1.0.
    const bool kept = std::ranges::any_of(f.args, [&](ExprId a) { return scalar(a) && !is(a, unit); });
    const auto integer = std::ranges::find_if(
        f.args, [&](ExprId a) { return formulas.arena().at(a).formula.op == FormulaOp::integer && !is(a, unit); });
    const bool carried = scalars && !kept && integer != f.args.end();
    if (carried) {
      MARBLE_ASSIGN_OR_RETURN(
          *integer,
          formula(formulas, Formula{.op = FormulaOp::rational, .number = formulas.arena().at(*integer).formula.number},
                  budget));
    }
    std::erase_if(f.args, [&](ExprId a) { return is(a, unit) && (kept || carried || !scalar(a)); });
    if (f.args.size() < 2) {
      return f.args.empty() ? literal(unit) : std::expected<ExprId, Error>(f.args.front());
    }
  }
  if (f.op == FormulaOp::neg && is(f.args.front(), 0)) {
    return f.args.front();
  }
  if (f.op == FormulaOp::sub && is(f.args.back(), 0) && (scalar(f.args.front()) || !scalar(f.args.back()))) {
    return f.args.front();
  }
  if (f.op == FormulaOp::sub && is(f.args.front(), 0) && (scalar(f.args.back()) || !scalar(f.args.front()))) {
    return formula(formulas, Formula{.op = FormulaOp::neg, .args = {f.args.back()}}, budget);
  }
  return formula(formulas, std::move(f), budget);
}

std::expected<ExprId, Error> pruned(Formulas &formulas, ExprId e, const Budget &budget) {
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> memo;
  using Frame = TraversalFrame<ExprId, std::expected<ExprId, Error>>;
  return Frame::run(e, [&](ExprId x) -> Frame {
    if (const auto found = memo.find(x.value()); found != memo.end()) {
      co_return ExprId(found->second);
    }
    Formula f = formulas.arena().at(x).formula;
    for (ExprId &arg : f.args) {
      MARBLE_CO_TRY(next, (co_await arg));
      arg = next;
    }
    MARBLE_CO_TRY(out, (without_units(formulas, std::move(f), budget)));
    memo.emplace(x.value(), out.value());
    co_return out;
  });
}

} // namespace marble::math
