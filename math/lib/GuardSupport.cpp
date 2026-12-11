#include "marble/math/GuardSupport.h"

#include <array>
#include <utility>

#include "FormulaArena.h"
#include "marble/math/Canonical.h"
#include "marble/math/CompactViews.h"
#include "marble/math/TraversalFrame.h"
#include "marble/math/Views.h"

namespace marble::math {
namespace {

std::optional<FormulaOp> comparison_complement(FormulaOp op) {
  static constexpr std::array<std::pair<FormulaOp, FormulaOp>, 6> kComplements{{
      {FormulaOp::eq, FormulaOp::ne},
      {FormulaOp::ne, FormulaOp::eq},
      {FormulaOp::lt, FormulaOp::ge},
      {FormulaOp::ge, FormulaOp::lt},
      {FormulaOp::le, FormulaOp::gt},
      {FormulaOp::gt, FormulaOp::le},
  }};
  for (const auto &[from, to] : kComplements) {
    if (op == from) {
      return to;
    }
  }
  return std::nullopt;
}

} // namespace

bool is_exact_one(Formulas &formulas, ExprId expression) {
  const Formula &value = node(formulas, expression);
  if (value.op == FormulaOp::integer || value.op == FormulaOp::rational) {
    return value.number == Rational(1);
  }
  if (reads_free(formulas, expression) || free_bound(formulas, expression) != 0) {
    return false;
  }
  auto &known = formulas.arena().exact_ones;
  if (const auto found = known.find(expression.value()); found != known.end()) {
    return found->second;
  }
  // This question assumes no declarations or target values. Equality can reject a product by
  // its value at a point without materializing its canonical form.
  Context context;
  const auto unit = formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(1)}, context.budget());
  const bool one = unit && equal(context, formulas, expression, *unit).value_or(false);
  known.memoize(expression.value(), one);
  return one;
}

ComparisonSupport ComparisonSupport::with_ordered_operands() const {
  if (op == FormulaOp::gt || op == FormulaOp::ge) {
    return {.op = op == FormulaOp::gt ? FormulaOp::lt : FormulaOp::le, .left = right, .right = left};
  }
  if ((op == FormulaOp::eq || op == FormulaOp::ne) && right.value() < left.value()) {
    return {.op = op, .left = right, .right = left};
  }
  return *this;
}

bool ComparisonSupport::compares_free_variables(const Formulas &formulas, std::string_view first,
                                                std::string_view second) const {
  return (is_free_variable(formulas, left, first) && is_free_variable(formulas, right, second)) ||
         (is_free_variable(formulas, right, first) && is_free_variable(formulas, left, second));
}

std::expected<ExprId, Error> negate_condition(Formulas &formulas, ExprId c) {
  const Formula &f = node(formulas, c);
  if (f.op == FormulaOp::logical_not) {
    return f.args[0];
  }
  if (const auto op = comparison_complement(f.op)) {
    return formula(formulas, Formula{.op = *op, .args = f.args});
  }
  return formula(formulas, Formula{.op = FormulaOp::logical_not, .args = {c}});
}

namespace {

std::optional<BracketComplement> excluded_by_arithmetic(Formulas &formulas, ExprId expression) {
  const auto op = node(formulas, expression).op;
  if (op != FormulaOp::sub && op != FormulaOp::add && op != FormulaOp::neg && op != FormulaOp::mul &&
      op != FormulaOp::quotient)
    return std::nullopt;
  auto &known = formulas.arena().excluded_brackets;
  if (const auto found = known.find(expression.value()); found != known.end())
    return found->second;
  // Algebraic guard identities hold independently of the domain and assigned parameter values.
  Context context;
  const auto answer = excluded_bracket(context, formulas, expression);
  if (!answer)
    return std::nullopt;
  known.memoize(expression.value(), *answer);
  return *answer;
}

// The leaf in the orientation used by the writer. A negated equality keeps its original
// comparison as the operand of NOT; there is no intermediate inequality to intern.
std::expected<ExprId, Error> oriented_comparison(Formulas &formulas, ExprId comparison, FormulaOp op) {
  const Formula &f = node(formulas, comparison);
  if (op == FormulaOp::gt || op == FormulaOp::ge)
    return formula(formulas,
                   {.op = op == FormulaOp::gt ? FormulaOp::lt : FormulaOp::le, .args = {f.args[1], f.args[0]}});
  if (op == FormulaOp::ne) {
    ExprId equal = comparison;
    if (f.op != FormulaOp::eq) {
      MARBLE_TRY(written, formula(formulas, {.op = FormulaOp::eq, .args = f.args}));
      equal = written;
    }
    return formula(formulas, {.op = FormulaOp::logical_not, .args = {equal}});
  }
  if (op == f.op)
    return comparison;
  return formula(formulas, {.op = op, .args = f.args});
}

} // namespace

std::expected<ExprId, Error> condition_in_negation_normal_form(const Context &ctx, Formulas &formulas, ExprId condition,
                                                               bool negate) {
  // De Morgan's laws in postorder on (node, polarity). Comparisons keep their operand IDs,
  // including any large numbers or shared arithmetic beneath them.
  using Walk = TraversalFrame<std::pair<ExprId, bool>, std::expected<ExprId, Error>>;
  auto &forms = formulas.arena().condition_forms;
  return Walk::run({condition, negate}, [&](std::pair<ExprId, bool> request) -> Walk {
    const auto [id, opposite] = request;
    auto &known = forms[opposite];
    if (const auto found = known.find(id.value()); found != known.end())
      co_return found->second;
    const Formula &f = node(formulas, id);
    const bool writtenNot = f.op == FormulaOp::logical_not;
    const ExprId leaf = writtenNot ? f.args.front() : id;
    const auto leafOp = node(formulas, leaf).op;
    if (const auto complement = comparison_complement(leafOp))
      co_return oriented_comparison(formulas, leaf, opposite != writtenNot ? *complement : leafOp);
    if (!is_bracket(f.op))
      co_return fail(ErrorCode::misuse, "A Boolean condition must be a comparison or a connective.");

    MARBLE_CO_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(1 + f.args.size()), "reading a Boolean condition"));
    ExprId normal = id;
    if (f.op == FormulaOp::logical_not) {
      MARBLE_CO_TRY(child, co_await std::pair(f.args.front(), !opposite));
      normal = child;
    } else {
      const auto op = !opposite                        ? f.op
                      : f.op == FormulaOp::logical_and ? FormulaOp::logical_or
                                                       : FormulaOp::logical_and;
      MARBLE_CO_TRY(first, co_await std::pair(f.args.front(), opposite));
      MARBLE_CO_TRY(second, co_await std::pair(f.args.back(), opposite));
      if (op != f.op || first != f.args.front() || second != f.args.back()) {
        MARBLE_CO_TRY(compound, formula(formulas, {.op = op, .args = {first, second}}));
        normal = compound;
      }
    }
    known.memoize(id.value(), normal);
    co_return normal;
  });
}

std::expected<std::optional<ExprId>, Error> complement_as_one_bracket(const Context &ctx, Formulas &formulas,
                                                                      ExprId e) {
  using Out = std::optional<ExprId>;
  const Formula &f = node(formulas, e);
  const auto excluded = excluded_by_arithmetic(formulas, e);
  if (!excluded && f.op != FormulaOp::logical_not && f.op != FormulaOp::ne && f.op != FormulaOp::logical_and &&
      f.op != FormulaOp::logical_or)
    return Out();
  MARBLE_TRY(bracket,
             condition_in_negation_normal_form(ctx, formulas, excluded ? excluded->excluded : e, excluded.has_value()));
  if (bracket == e) {
    return Out();
  }
  if (excluded && excluded->scalarCoefficient) {
    MARBLE_TRY(one, formula(formulas, Formula{.op = FormulaOp::rational, .number = Rational(1)}));
    MARBLE_TRY(kept, formula(formulas, Formula{.op = FormulaOp::mul, .args = {one, bracket}}));
    return Out(kept);
  }
  return Out(bracket);
}

std::optional<GuardSupport> as_guard_support(Formulas &formulas, ExprId expression, bool negate) {
  const auto excluded = excluded_by_arithmetic(formulas, expression);
  const bool arithmetic = excluded.has_value();
  const ExprId bracket = excluded ? excluded->excluded : expression;
  if (!is_bracket(node(formulas, bracket).op)) {
    return std::nullopt;
  }
  GuardSupport support{.bracket = bracket,
                       .predicate = bracket,
                       .arithmeticComplement = arithmetic,
                       .negated = arithmetic != negate,
                       .comparison = std::nullopt};
  const Formula *predicate = &node(formulas, bracket);
  while (predicate->op == FormulaOp::logical_not) {
    support.negated = !support.negated;
    support.predicate = predicate->args[0];
    predicate = &node(formulas, support.predicate);
  }
  if (const auto complement = comparison_complement(predicate->op)) {
    support.comparison.emplace(support.negated ? *complement : predicate->op, predicate->args[0], predicate->args[1]);
  }
  return support;
}

} // namespace marble::math
