// A text has no sharing: its size is counted on its value's graph before it is
// printed, saturating, so a graph of n nodes whose tree is 2^n costs n to measure. Past the text budget a printer that
// cannot fail prints a marker, never a truncated text, and a reader takes the marker as the refusal again.

#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

// e mod e, nested k deep over $x: k + 1 distinct nodes, a tree of 2^(k + 1) - 1 (mod does not flatten).
ExprId doubled(Formulas &formulas, int k) {
  ExprId e = value_or_fail(parse_formula(formulas, "$x"));
  for (int i = 0; i < k; ++i) {
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::mod, .args = {e, e}}));
  }
  return e;
}

TEST(TextSize, AFormulasTreeIsCountedOnItsGraph) {
  Formulas formulas;
  const TextSize ten = text_size(formulas, doubled(formulas, 10));
  EXPECT_EQ(ten.tree.atMost(std::numeric_limits<std::uint64_t>::max()), (std::uint64_t{1} << 11U) - 1);
  EXPECT_EQ(ten.dag, 11U);
  const TextSize deep = text_size(formulas, doubled(formulas, 200)); // 2^201 nodes, which no walk of the tree visits
  EXPECT_FALSE(deep.tree.decimal().has_value());                     // past 2^128: saturated
  EXPECT_EQ(deep.dag, 201U);
}

TEST(TextSize, PastTheBudgetAFormulaPrintsAMarkerThatReadsAsTheRefusal) {
  Formulas formulas;
  const ExprId e = doubled(formulas, 3); // a tree of 15 nodes
  EXPECT_EQ(value_or_fail(parse_formula(formulas, text(formulas, e, Budget{.text_size = 15}))), e);
  const std::string marker = text(formulas, e, Budget{.text_size = 14});
  EXPECT_TRUE(marker.starts_with("<not printed: ")) << marker;
  EXPECT_NE(marker.find("15 nodes on 4 distinct ones"), std::string::npos) << marker;
  const std::expected<ExprId, Error> read = parse_formula(formulas, marker);
  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().code, ErrorCode::budget_exceeded);
  ASSERT_TRUE(read.error().resource().has_value());
  EXPECT_EQ(read.error().resource()->remedy.kind, BudgetRemedy::Kind::none);
  EXPECT_TRUE(read.error().message.contains("original expression"));
}

TEST(TextSize, AValueSizeOverrideKeepsTheIndependentTextLimit) {
  EXPECT_EQ(Budget{}.text_size, 100'000U);
  EXPECT_EQ(Budget{.value_size = 7}.text_size, Budget{}.text_size);
  EXPECT_EQ((Budget{.value_size = 7, .text_size = 9}.text_size), 9U);
}

// A polynomial's text counts its terms, as its reader builds them, and its symbols' arguments' (2^N's N).
TEST(TextSize, PastTheBudgetAPolynomialPrintsAMarkerThatReadsAsTheRefusal) {
  Context ctx(Domain(), Budget{.text_size = 3});
  const PolyId small = value_or_fail(ctx.parse("N + 1"));
  EXPECT_EQ(ctx.text_size(small).tree.atMost(std::numeric_limits<std::uint64_t>::max()), 2U);
  EXPECT_EQ(value_or_fail(ctx.parse(ctx.text(small))), small);
  const PolyId p = value_or_fail(ctx.parse("N^2 + 2^N + 1"));
  EXPECT_EQ(ctx.text_size(p).tree.atMost(std::numeric_limits<std::uint64_t>::max()), 4U);
  const std::string marker = ctx.text(p);
  EXPECT_TRUE(marker.starts_with("<not printed: ")) << marker;
  const std::expected<PolyId, Error> read = ctx.parse(marker);
  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().code, ErrorCode::budget_exceeded);
  ASSERT_TRUE(read.error().resource().has_value());
  EXPECT_EQ(read.error().resource()->remedy.kind, BudgetRemedy::Kind::none);
  EXPECT_TRUE(read.error().message.contains("original expression"));
}

// A chain built on a shared chain doubles with each level (e * e, e a product): the arena refuses one past
// budget.value_size arguments before it allocates it.
TEST(TextSize, AChainPastTheNodesBudgetIsRefusedBeforeItIsBuilt) {
  Formulas formulas;
  ExprId e = value_or_fail(parse_formula(formulas, "$x * $y"));
  const Budget budget{.value_size = 1'024};
  std::expected<ExprId, Error> next = e;
  int levels = 0;
  while (next.has_value()) {
    e = *next;
    next = formula(formulas, Formula{.op = FormulaOp::mul, .args = {e, e}}, budget);
    ++levels;
  }
  EXPECT_EQ(levels, 10); // 2^10 factors made, 2^11 refused
  EXPECT_EQ(node(formulas, e).args.size(), 1'024U);
  EXPECT_EQ(next.error().code, ErrorCode::budget_exceeded);
}

// A text within the text budget reads back under it: a negative literal is the two nodes its reader makes.
TEST(TextSize, ATextWithinTheBudgetReadsBackUnderIt) {
  Formulas formulas;
  const ExprId e = value_or_fail(parse_formula(formulas, "-1 + -2 + -3 + -4"));
  EXPECT_EQ(text_size(formulas, e).tree.atMost(std::numeric_limits<std::uint64_t>::max()), 9U);
  EXPECT_TRUE(parse_formula(formulas, text(formulas, e), Budget{.value_size = 9}).has_value());
  EXPECT_FALSE(parse_formula(formulas, text(formulas, e), Budget{.value_size = 8}).has_value());
  // A comparison whose left side starts with '(' is read after an attempt as a parenthesized condition, undone with
  // its nodes (counted, [(N + 1) * N == 0], a tree of 7, needed 11).
  const std::string minus(50, '-');
  for (const std::string &source : {std::string("[(N + 1) * N == 0]"), "[(" + minus + "N + 1) * N == 0]",
                                    std::string("if (N + 1) * N == 0 then 1 else 2")}) {
    const ExprId f = value_or_fail(parse_formula(formulas, source));
    const std::optional<std::uint64_t> tree =
        text_size(formulas, f).tree.atMost(std::numeric_limits<std::uint64_t>::max());
    ASSERT_TRUE(tree.has_value()) << source;
    EXPECT_TRUE(parse_formula(formulas, source, Budget{.value_size = *tree}).has_value()) << source;
  }
  Context ctx;
  const PolyId p = value_or_fail(ctx.parse("(x + y + z + 1)^20"));
  EXPECT_EQ(ctx.text_size(p).tree.atMost(std::numeric_limits<std::uint64_t>::max()), ctx.terms(p).size());
  EXPECT_EQ(ctx.text_size(p).dag, ctx.terms(p).size());
}

// A name or a number counts a node more for each word it holds past its first, at each use: the budget bounds the bytes
// printed.
TEST(TextSize, ANameOrANumberCountsItsWordsAtEachUse) {
  Formulas formulas;
  const std::string name(1'000, 'p');
  const std::string big = "1" + std::string(100, '0'); // 333 bits: 5 limbs
  const ExprId e = value_or_fail(parse_formula(formulas, "$" + name + " * $" + name + " + " + big));
  EXPECT_EQ(text_size(formulas, e).tree.atMost(std::numeric_limits<std::uint64_t>::max()),
            (2U * (1U + 125U)) + (1U + 5U) + 2U); // the variables, the literal, + and *
  EXPECT_FALSE(text_size(formulas, e).tree.exceeds(text(formulas, e).size()));
  Context ctx;
  const PolyId q = value_or_fail(ctx.parse(name + "^2 * " + big + " + 1"));
  EXPECT_EQ(ctx.text_size(q).tree.atMost(std::numeric_limits<std::uint64_t>::max()),
            (1U + 5U) + 125U + 1U); // a term with its coefficient's limbs and its factor's name
  EXPECT_FALSE(ctx.text_size(q).tree.exceeds(ctx.text(q).size()));
}

} // namespace

} // namespace marble::math
