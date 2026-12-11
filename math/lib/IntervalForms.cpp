// An interval's ends as formulas (Interval.h): the written form the ranges keep for each end as they go, and the end
// or the width written from those forms. Soundness rests on Interval.h's invariant that a form is the formula its
// polynomial was computed from.

#include <cstdlib>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "Canonicalizer.h"
#include "marble/math/Canonical.h"
#include "marble/math/Interval.h"

namespace marble::math {
namespace detail {

Ranges::Form Ranges::make(Formula f) {
  if (!forms_kept_) {
    return std::nullopt;
  }
  const std::expected<ExprId, Error> made = formula(formulas_, std::move(f), ctx_.budget());
  return made.has_value() ? Form(*made) : std::nullopt;
}

Ranges::Form Ranges::join(FormulaOp op, std::initializer_list<Form> args) {
  Formula f{.op = op};
  for (const Form &arg : args) {
    if (!arg.has_value()) {
      return std::nullopt;
    }
    f.args.push_back(*arg);
  }
  return make(std::move(f));
}

Ranges::Form Ranges::number(std::int64_t n) { return make(Formula{.op = FormulaOp::integer, .number = Rational(n)}); }

Ranges::Form Ranges::poly_form(PolyId p) {
  if (!forms_kept_) {
    return std::nullopt;
  }
  const std::expected<ExprId, Error> made = formula_of(ctx_, formulas_, p, ctx_.budget());
  return made.has_value() ? Form(*made) : std::nullopt;
}

Ranges::Form Ranges::end_form(const Interval &r, bool hi) {
  const Form &kept = hi ? r.hi_form : r.lo_form;
  return kept.has_value() ? kept : poly_form(hi ? r.hi : r.lo);
}

} // namespace detail

namespace {

// Whether e holds a literal power of a compound base, as (n - 1)^200, where its polynomial would be an expansion.
// Visits each node once.
bool holdsPowerOfSum(const Formulas &formulas, ExprId e) {
  std::vector<ExprId> work = {e};
  ankerl::unordered_dense::set<std::uint32_t> seen; // the nodes of e, not the arena's
  while (!work.empty()) {
    const ExprId x = work.back();
    work.pop_back();
    if (!seen.insert(x.value()).second) {
      continue;
    }
    const Formula &f = node(formulas, x);
    if (f.op == FormulaOp::pow) {
      const FormulaOp base = node(formulas, f.args.front()).op;
      const Formula &exponent = node(formulas, f.args.back());
      if (base != FormulaOp::param && base != FormulaOp::integer && base != FormulaOp::variable &&
          exponent.op == FormulaOp::integer && exponent.number > Rational(1)) {
        return true;
      }
    }
    work.insert(work.end(), f.args.begin(), f.args.end());
  }
  return false;
}

// The end's form where it holds a literal power of a compound base, else none, so that the end is written from its
// polynomial.
std::optional<ExprId> kept(const Formulas &formulas, const Interval &range, Bound end) {
  const std::optional<ExprId> &form = end == Bound::lo ? range.lo_form : range.hi_form;
  return form.has_value() && holdsPowerOfSum(formulas, *form) ? form : std::nullopt;
}

} // namespace

std::expected<ExprId, Error> end_formula(const Context &ctx, Formulas &formulas, const Interval &range, Bound end,
                                         const Budget &budget) {
  if (const std::optional<ExprId> form = kept(formulas, range, end); form.has_value()) {
    return *form;
  }
  return formula_of(ctx, formulas, end == Bound::lo ? range.lo : range.hi, budget);
}

std::expected<ExprId, Error> width_formula(Context &ctx, Formulas &formulas, const Interval &range,
                                           const Budget &budget) {
  if (!kept(formulas, range, Bound::lo).has_value() && !kept(formulas, range, Bound::hi).has_value()) {
    MARBLE_TRY(spread, ctx.sub(range.hi, range.lo));
    MARBLE_TRY(width, ctx.add(spread, ctx.constant(Rational(1), Sort::index)));
    return formula_of(ctx, formulas, width, budget);
  }
  MARBLE_TRY(hi, end_formula(ctx, formulas, range, Bound::hi, budget));
  const std::optional<Rational> least = ctx.constant_value(range.lo);
  if (least.has_value()) { // hi + (1 − lo), one literal: hi itself for lo = 1
    const Rational k = Rational(1) - *least;
    if (k.is_zero()) {
      return hi;
    }
    MARBLE_TRY(magnitude,
               formula(formulas, Formula{.op = FormulaOp::integer, .number = k.sign() > 0 ? k : -k}, budget));
    return formula(formulas, Formula{.op = k.sign() > 0 ? FormulaOp::add : FormulaOp::sub, .args = {hi, magnitude}},
                   budget);
  }
  MARBLE_TRY(lo, end_formula(ctx, formulas, range, Bound::lo, budget));
  MARBLE_TRY(spread, formula(formulas, Formula{.op = FormulaOp::sub, .args = {hi, lo}}, budget));
  MARBLE_TRY(one, formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(1)}, budget));
  return formula(formulas, Formula{.op = FormulaOp::add, .args = {spread, one}}, budget);
}

} // namespace marble::math
