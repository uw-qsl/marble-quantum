// The costs of formula operations: each is linear in its input and spends one budget. Work limits sit far above the
// linear costs and far below the quadratic and exponential ones.

#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "FormulaArena.h"
#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Interval.h"
#include "marble/math/Views.h"

namespace marble::math {
namespace {

using testing::growth;
using testing::kLinear;
using testing::value_or_fail;

ExprId read(Formulas &formulas, const std::string &text) { return value_or_fail(parse_formula(formulas, text)); }

Scope over(PolyId extent) { return Scope({{.name = "x", .extents = {extent}}}); }

// [([([$x == 0]) == 0]) == 0]: the reader tried a parenthesized condition, then read the same text again as an
// expression, at every level (its cost doubled at each level). The nodes it makes are counted again
// where it reads again, so 2^40 readings would be refused by the nodes budget; read once, the 40 levels (a bracket
// compared with 0 is a comparison of numbers) are read within a work budget of 1,000.
TEST(FormulaCosts, TheReaderReadsNestedBracketsOnce) {
  std::string nested = "$x == 0";
  for (int i = 0; i < 40; ++i) {
    nested.insert(0, "([");
    nested += "]) == 0";
  }
  Formulas formulas;
  const std::expected<ExprId, Error> e =
      parse_formula(formulas, "[" + nested + "]", Budget{.compilation_steps = 1'000});
  ASSERT_TRUE(e.has_value()) << e.error().message;
  EXPECT_EQ(sort(formulas, *e), Sort::scalar);
}

// e - e, 30 deep: range analysis read a shared subformula once per path:
// read once, it is answered within that budget.
TEST(FormulaCosts, SharedSubformulasAreReadOnce) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000});
  Formulas formulas;
  ExprId e = read(formulas, "n");
  for (int i = 0; i < 30; ++i) {
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::sub, .args = {e, e}}));
  }
  const ExprId modulo =
      value_or_fail(formula(formulas, Formula{.op = FormulaOp::mod, .args = {read(formulas, "$x"), e}}));
  const std::expected<std::optional<Interval>, Error> r =
      interval(ctx, formulas, modulo, over(ctx.symbol(*ctx.param("N"))));
  EXPECT_TRUE(r.has_value()) << r.error().message;
}

// The least and greatest entries of a table, in two passes each (compared pairwise, the cost would be quadratic).
TEST(FormulaCosts, ALookupsRangeIsLinearInItsTable) {
  const auto range = [](Context &ctx, std::uint64_t n) {
    Formulas formulas;
    std::vector<PolyId> entries;
    entries.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
      entries.push_back(ctx.constant(Rational(static_cast<std::int64_t>(n - i))));
    }
    const PolyId size = ctx.constant(Rational(static_cast<std::int64_t>(n)));
    ASSERT_TRUE(declare_table(ctx, Table{.name = "t", .sort = Sort::index, .shape = {size}, .entries = entries}));
    const std::optional<Interval> r = value_or_fail(interval(ctx, formulas, read(formulas, "@t[$x]"), over(size)));
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(ctx.text(r->lo), "1");
    EXPECT_EQ(ctx.text(r->hi), std::to_string(n));
  };
  EXPECT_LT(growth(range, 4'000), kLinear);
}

// p0 + p1 + ... + p39999: the reader made a node per operand, each a copy of the sum so far, and range analysis added
// the ends an operand at a time.
TEST(FormulaCosts, ALongSumIsLinear) {
  const auto text_of = [](std::uint64_t n) {
    std::string text = "p0";
    for (std::uint64_t i = 1; i < n; ++i) {
      text += std::format(" + p{}", i);
    }
    return text;
  };
  // The reader charges no work (it reads with no Context): what it built, the arguments its arena holds, is linear too
  // (a copy of the run at each operand would pass the work's growth).
  const auto held = [&](std::uint64_t n) {
    Formulas formulas;
    read(formulas, text_of(n));
    std::uint64_t args = 0;
    for (const auto &entry : formulas.arena().entries.own()) {
      args += entry.formula.args.size();
    }
    return static_cast<double>(args);
  };
  EXPECT_LT(held(40'000), kLinear * held(20'000));
  const auto sum = [&](Context &ctx, std::uint64_t n) {
    const std::string text = text_of(n);
    Formulas formulas;
    const ExprId e = read(formulas, text);
    EXPECT_EQ(node(formulas, e).args.size(), n); // one node: a run of + read as one, not a copy at each operand
    EXPECT_TRUE(value_or_fail(interval(ctx, formulas, e)).has_value());
  };
  EXPECT_LT(growth(sum, 20'000), kLinear);
}

// p0 * p1 * ... * p(n-1): multiplying the factors a pair at a time would rebuild the
// monomial at each product, quadratic in the factors. The factors of an n-ary product of monomials are merged and
// sorted once.
TEST(FormulaCosts, ALongProductIsLinear) {
  const auto product = [](Context &ctx, std::uint64_t n) {
    std::string text = "p0";
    for (std::uint64_t i = 1; i < n; ++i) {
      text += std::format(" * p{}", i);
    }
    Formulas formulas;
    const ExprId e = read(formulas, text);
    EXPECT_EQ(node(formulas, e).args.size(), n); // one node: a run of * read as one
    EXPECT_TRUE(canonical(ctx, formulas, e).has_value());
  };
  EXPECT_LT(growth(product, 2'000), kLinear);
}

// components() spends one budget for all its summands: and not a budget for each summand's reads.
TEST(FormulaCosts, ComponentsSpendOneBudget) {
  std::string sum;
  for (int i = 0; i < 100; ++i) {
    sum += std::format("{}($x + a + b + c + {})^4", i == 0 ? "" : " + ", i);
  }
  Formulas formulas;
  const ExprId formula = read(formulas, sum);
  const auto parts = value_or_fail(summands(formulas, formula));
  std::uint64_t mostWork = 0;
  for (const ExprId part : parts) {
    Context ctx;
    ASSERT_TRUE(reads(ctx, formulas, part).has_value()) << math::text(formulas, part);
    mostWork = std::max(mostWork, ctx.work_spent());
  }
  ASSERT_GT(mostWork, 0U);
  const Budget budget{.compilation_steps = mostWork};
  for (const ExprId part : parts) {
    Context ctx(Domain(), budget);
    ASSERT_TRUE(reads(ctx, formulas, part).has_value()) << math::text(formulas, part);
  }
  Context ctx(Domain(), budget);
  const std::expected<std::vector<std::vector<ExprId>>, Error> groups = components(ctx, formulas, formula);
  ASSERT_FALSE(groups.has_value());
  EXPECT_EQ(groups.error().code, ErrorCode::budget_exceeded);
}

} // namespace
} // namespace marble::math
