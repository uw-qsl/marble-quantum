#include "RuleSpellings.h"

#include "marble/Support/Check.h"
#include "marble/math/TraversalFrame.h"
#include "marble/math/Views.h"

namespace marble::normalize::testing {
namespace {

mlir::FailureOr<math::ExprId> spellFormula(Build &build, math::ExprId root, Spelling spelling) {
  using namespace math;
  using enum FormulaOp;
  auto &queries = build.queries();
  auto &formulas = queries.formulas();
  using Frame = TraversalFrame<std::pair<ExprId, bool>, mlir::FailureOr<ExprId>>;
  llvm::DenseMap<std::pair<unsigned, unsigned>, ExprId> memo;
  const auto transform = [&](std::pair<ExprId, bool> input) -> Frame {
    const auto [id, scalar] = input;
    const auto key = std::pair<unsigned, unsigned>{id.value(), scalar};
    if (const auto known = memo.find(key); known != memo.end())
      co_return known->second;
    Formula formula = node(formulas, id);
    for (const auto [index, arg] : llvm::enumerate(formula.args)) {
      MARBLE_CO_CHECK(child, co_await std::pair(arg, !requires_bracket(formula.op, index)));
      formula.args[index] = *child;
    }
    const auto op = formula.op;
    if (spelling == Spelling::operandOrder) {
      if (op == lt || op == gt || op == le || op == ge) {
        formula.op = op == lt ? gt : op == gt ? lt : op == le ? ge : le;
        std::ranges::reverse(formula.args);
      } else if (op == eq || op == ne || op == mul || op == add || op == logical_or || op == logical_and) {
        std::ranges::reverse(formula.args);
      }
    }
    MARBLE_CO_CHECK(written, build.formula(std::move(formula)));
    ExprId result = *written;
    if (is_bracket(op)) {
      if (spelling == Spelling::doubleNegation) {
        MARBLE_CO_CHECK(opposite, build.formula({.op = logical_not, .args = {result}}));
        MARBLE_CO_CHECK(equivalent, build.formula({.op = logical_not, .args = {*opposite}}));
        result = *equivalent;
      } else if (scalar && spelling == Spelling::arithmeticComplement) {
        MARBLE_CO_CHECK(opposite, queries.answered(negate_condition(formulas, result)));
        MARBLE_CO_CHECK(one, build.integer(1));
        MARBLE_CO_CHECK(equivalent, build.formula({.op = sub, .args = {*one, *opposite}}));
        result = *equivalent;
      } else if (spelling == Spelling::deMorgan && (op == logical_and || op == logical_or)) {
        const auto &args = node(formulas, result).args;
        MARBLE_CO_CHECK(a, queries.answered(negate_condition(formulas, args[0])));
        MARBLE_CO_CHECK(b, queries.answered(negate_condition(formulas, args[1])));
        MARBLE_CO_CHECK(opposite,
                        build.formula({.op = op == logical_and ? logical_or : logical_and, .args = {*a, *b}}));
        MARBLE_CO_CHECK(equivalent, queries.answered(negate_condition(formulas, *opposite)));
        result = *equivalent;
      } else if (scalar && spelling == Spelling::definition && is_defined(op)) {
        MARBLE_CO_CHECK(equivalent, queries.answered(unfold(formulas, result)));
        result = *equivalent;
      }
    }
    memo.try_emplace(key, result);
    co_return result;
  };
  return Frame::run({root, true}, transform);
}

} // namespace

mlir::FailureOr<TermId> spell(Build &build, TermId subject, Spelling spelling) {
  using Frame = TraversalFrame<TermId, mlir::FailureOr<TermId>>;
  llvm::DenseMap<TermId, TermId> memo;
  return Frame::run(subject, [&](TermId id) -> Frame {
    if (const auto known = memo.find(id); known != memo.end())
      co_return known->second;
    Term term = build.terms().at(id);
    for (auto &operand : term.operands) {
      MARBLE_CO_CHECK(child, co_await operand);
      operand = *child;
    }
    if (term.kind == Kind::comp || term.kind == Kind::scale) {
      MARBLE_CO_CHECK(value, spellFormula(build, term.formula, spelling));
      term.formula = *value;
    }
    MARBLE_CO_CHECK(result, build.terms().make(std::move(term)));
    memo.try_emplace(id, *result);
    co_return *result;
  });
}

} // namespace marble::normalize::testing
