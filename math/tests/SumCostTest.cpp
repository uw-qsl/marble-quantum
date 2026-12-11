// The canonical forms of sums (CanonicalSums.cpp, BoundIndices.cpp), each
// a check: linear in their input, whatever it shares, and one form whatever the binders' depth. Each cost test
// doubles its input and bounds the growth of the work (TestUtil.h), which tells linear from the quadratic and
// exponential costs.

#include <format>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

ExprId made(Formulas &formulas, Formula node) { return value_or_fail(formula(formulas, std::move(node))); }

ExprId variable(Formulas &formulas, std::uint32_t bound) {
  return made(formulas, Formula{.op = FormulaOp::variable, .bound = bound});
}

ExprId literal(Formulas &formulas, int k) {
  return made(formulas, Formula{.op = FormulaOp::integer, .number = Rational(k)});
}

ExprId summed(Formulas &formulas, ExprId body, ExprId extent) {
  return made(formulas, Formula{.op = FormulaOp::sum, .args = {body}, .shape = {extent}});
}

// A factor leaving a sum is re-indexed once per subterm and depth: rebuilt once per path it would be exponential,
// x_{k+1} = x_k div 2 + x_k div 3 over the outer sum's variable.
TEST(SumCosts, ASharedFactorIsReindexedOnce) {
  const auto levels = [](Context &ctx, std::uint64_t depth) {
    Formulas formulas;
    ExprId x = variable(formulas, 2);
    for (std::uint64_t k = 0; k < depth; ++k) {
      const ExprId half = made(formulas, Formula{.op = FormulaOp::div, .args = {x, literal(formulas, 2)}});
      const ExprId third = made(formulas, Formula{.op = FormulaOp::div, .args = {x, literal(formulas, 3)}});
      x = made(formulas, Formula{.op = FormulaOp::add, .args = {half, third}});
    }
    const ExprId body = made(formulas, Formula{.op = FormulaOp::mul, .args = {variable(formulas, 1), x}});
    const ExprId n = made(formulas, Formula{.op = FormulaOp::param, .name = "N"});
    value_or_fail(canonical(ctx, formulas, summed(formulas, summed(formulas, body, n), n)));
  };
  EXPECT_LT(testing::growth(levels, 20, testing::domain_of("N >= 1")), testing::kLinear);
}

// A sum reads and lowers its terms' factors with one memo, and groups its terms by a map.
TEST(SumCosts, ASumIsLinearInItsBody) {
  const auto terms = [](Context &ctx, std::uint64_t count) {
    Formulas formulas;
    std::vector<ExprId> inner;
    std::vector<ExprId> outer;
    for (std::uint64_t k = 2; k < count + 2; ++k) {
      const ExprId divisor = literal(formulas, static_cast<int>(k));
      inner.push_back(made(formulas, Formula{.op = FormulaOp::div, .args = {variable(formulas, 1), divisor}}));
      outer.push_back(made(formulas, Formula{.op = FormulaOp::div, .args = {variable(formulas, 2), divisor}}));
    }
    const ExprId shared =
        made(formulas,
             Formula{.op = FormulaOp::div,
                     .args = {made(formulas, Formula{.op = FormulaOp::add, .args = outer}), literal(formulas, 7)}});
    const ExprId reads = made(formulas, Formula{.op = FormulaOp::add, .args = inner});
    const ExprId body = made(formulas, Formula{.op = FormulaOp::mul, .args = {reads, shared}});
    const ExprId n = made(formulas, Formula{.op = FormulaOp::param, .name = "N"});
    value_or_fail(canonical(ctx, formulas, summed(formulas, summed(formulas, body, n), n)));
    value_or_fail(canonical(ctx, formulas, summed(formulas, reads, n)));
  };
  EXPECT_LT(testing::growth(terms, 1'000, testing::domain_of("N >= 1")), testing::kLinear);
}

// exp and (-1) of a sum make their product of atoms at once: an atom at a time would intern every partial product.
TEST(SumCosts, ASplitPowerIsBuiltOnce) {
  const auto powers = [](Context &ctx, std::uint64_t terms) {
    std::string sum = "$x0";
    for (std::uint64_t i = 1; i < terms; ++i) {
      sum += std::format(" + $x{}", i);
    }
    Formulas formulas;
    for (const std::string &text : {"exp(" + sum + ")", "(-1) ^ (" + sum + ")"}) {
      const PolyId p = value_or_fail(canonical(ctx, formulas, value_or_fail(parse_formula(formulas, text))));
      EXPECT_EQ(ctx.factors(ctx.terms(p).front().monomial).size(), terms) << text.substr(0, 20);
    }
  };
  EXPECT_LT(testing::growth(powers, 4'000), testing::kLinear);
}

// Bound variables compare by number, so lowering keeps every order: as strings "10" came before "9", and ten
// nested sums were not equal to the same sums with the innermost factored out.
TEST(SumCosts, DeepSumsAreLinearToo) {
  std::string a = "[$1 < $8] * $10";
  for (int k = 10; k >= 1; --k) {
    a = std::format("sum ${} : Range N. ({})", k, a);
  }
  std::string b = "[$1 < $8] * (sum $10 : Range N. $10)";
  for (int k = 9; k >= 1; --k) {
    b = std::format("sum ${} : Range N. ({})", k, b);
  }
  Formulas formulas;
  Context ctx(testing::domain_of("N >= 1"));
  EXPECT_TRUE(value_or_fail(
      equal(ctx, formulas, value_or_fail(parse_formula(formulas, a)), value_or_fail(parse_formula(formulas, b)))));
}

} // namespace
} // namespace marble::math
