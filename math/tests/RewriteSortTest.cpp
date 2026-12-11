// A formula operation keeps its meaning when an Index is supplied by an integer-valued scalar.
#include <array>
#include <format>
#include <string_view>
#include <utility>

#include "FormulaArena.h"
#include "FormulaFixture.h"
#include "marble/math/ExactEval.h"
#include "marble/math/FormulaProjection.h"
#include "marble/math/Rewrite.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

class RewriteSort : public testing::FormulaFixture {
protected:
  // Evaluate the body with k assigned independently of the formula rewrites.
  auto images(ExprId body, ExprId image) {
    const std::array substitution{Substitution{.name = "k", .image = image}};
    const std::array replacement{std::pair{read("$k"), image}};
    return std::array{substitute(formulas, body, substitution),
                      instantiate(formulas, value_or_fail(abstract(formulas, body, "k")), image),
                      replace(formulas, body, replacement),
                      substitute_formulas(ctx, formulas, std::array{body}, substitution)
                          .transform([](const std::vector<ExprId> &roots) { return roots.front(); })};
  }
};

TEST_F(RewriteSort, EachImagePreservesSortAndExactValue) {
  ExactExprs exprs(ctx, formulas);
  const Names names;
  Denoter denoter(exprs, names);
  for (const char *source :
       {"$k", "2 ^ ($k - 1)", "(-2) ^ ($k - 1)", "3 ^ $k", "$k div 2", "$k mod 2", "8 >> $k", "$k << 1", "[$k == 1]",
        "[1 == $k]", "[$k < 0]", "$k xor 1", "[$k == 2 ^ ($k - 1)]", "[2 ^ ($k - 1) == $k]"}) {
    const ExprId body = read(source);
    for (const char *spelling : {"[$i == 0]", "if $i == 0 then -1 else 3", "2", "-3.0", "0.0"}) {
      SCOPED_TRACE(std::string(source) + " with " + spelling);
      const ExprId image = read(spelling);
      for (const auto &answer : images(body, image)) {
        ASSERT_TRUE(answer) << answer.error().message;
        EXPECT_EQ(sort(formulas, *answer), sort(formulas, body));
        for (const int i : {0, 1}) {
          const Denoter::Variables at = {{"i", {Integer(i)}}};
          const XId value = value_or_fail(denoter.scalar(image, at));
          const auto number = exprs.rational(value);
          ASSERT_TRUE(number && number->is_integer());
          auto original = at;
          original.emplace("k", IndexValue{number->numerator()});
          EXPECT_EQ(
              exprs.equals(value_or_fail(denoter.scalar(body, original)), value_or_fail(denoter.scalar(*answer, at))),
              Truth::yes);
        }
      }
    }
  }
}

TEST_F(RewriteSort, AnIncompatibleImageReportsTheVariable) {
  for (const auto source : {"0.5", "($i, $j)", "if $i == 0 then 1 else 0.5"}) {
    for (const auto &answer : images(read("$k"), read(source))) {
      ASSERT_FALSE(answer) << source;
      EXPECT_EQ(answer.error().code, ErrorCode::misuse);
      EXPECT_TRUE(answer.error().message.contains("$k") || answer.error().message.contains("$^1"))
          << answer.error().message;
    }
  }
  const std::array incompatible{std::pair{read("0.5"), read("1")}};
  EXPECT_FALSE(replace(formulas, read("0.5 + 2"), incompatible));
}

TEST_F(RewriteSort, IntegralImagesArePlacedBeforeShiftingUnderBinders) {
  const std::array substitution{Substitution{.name = "k", .image = read("[$^1 == 0]")}};
  EXPECT_EQ(value_or_fail(substitute(formulas, read("sum $a : Range 2. $k * $a"), substitution)),
            read("sum $a : Range 2. ([$^1 == 0] div 1) * $a"));
  const auto huge = read("1267650600228229401496703205376.0");
  for (const auto &answer : images(read("$k"), huge)) {
    ASSERT_TRUE(answer);
    EXPECT_EQ(*answer, read("1267650600228229401496703205376.0 div 1"));
  }
}

TEST_F(RewriteSort, SharedImagesAndBodiesGrowWithTheirGraphs) {
  const auto cost = [&](Context &, std::uint64_t depth) {
    Formulas arena;
    const ExprId k = value_or_fail(parse_formula(arena, "$k"));
    ExprId image = value_or_fail(parse_formula(arena, "[$i == 0]"));
    ExprId body = k;
    for (std::uint64_t level = 0; level < depth; ++level) {
      image = value_or_fail(formula(arena, Formula{.op = FormulaOp::sub, .args = {image, image}}));
      body = value_or_fail(formula(arena, Formula{.op = FormulaOp::sub, .args = {body, body}}));
    }
    const auto before = arena.arena().entries.size();
    const std::array put{Substitution{.name = "k", .image = image}};
    const auto result = value_or_fail(substitute(arena, body, put));
    EXPECT_EQ(sort(arena, result), Sort::index);
    return arena.arena().entries.size() - before;
  };
  for (const auto depth : {8U, 16U, 32U, 64U}) {
    EXPECT_LT(testing::growth(cost, depth), testing::kLinear);
  }
}

TEST_F(RewriteSort, ProjectionReadsTheFirstMatchingComponentBeforeLifting) {
  const std::array roots{read("$k.1"), read("$k.2"), read("sum $a : Range 2. $k.1 * $a")};
  const Substitution whole{.name = "k", .image = read("([$^1 == 0], -2.0)")};
  const Substitution component{.name = "k", .path = {1}, .image = read("1.5")};

  const auto byWhole = substitute_formulas(ctx, formulas, roots, std::array{whole, component});
  ASSERT_TRUE(byWhole) << byWhole.error().message;
  const std::vector expected{read("[$^1 == 0] div 1"), read("-2.0 div 1"),
                             read("sum $a : Range 2. ([$^1 == 0] div 1) * $a")};
  EXPECT_EQ(*byWhole, expected);

  const auto byComponent = substitute_formulas(ctx, formulas, roots, std::array{component, whole});
  ASSERT_FALSE(byComponent);
  EXPECT_EQ(byComponent.error().code, ErrorCode::misuse);
  EXPECT_TRUE(byComponent.error().message.contains("$k.1"));
}

TEST_F(RewriteSort, ProjectionVisitsSharedImagesOnceAtEachShift) {
  std::vector<std::uint64_t> work;
  for (const unsigned count : {16U, 32U, 64U, 128U, 256U}) {
    std::vector<Substitution> substitutions;
    std::vector<ExprId> roots;
    std::vector<ExprId> expected;
    const auto binder = [&](ExprId inside) {
      return value_or_fail(formula(formulas, Formula{.op = FormulaOp::sum, .args = {inside}, .shape = {read("2")}}));
    };
    const auto difference = [&](ExprId previous) {
      return value_or_fail(formula(formulas, Formula{.op = FormulaOp::sub, .args = {previous, read("-2")}}));
    };
    // Disjoint prefixes resolve the meter's fractional unit without changing the tested growth.
    constexpr unsigned seedCount = 16;
    for (unsigned seed = 0; seed < seedCount; ++seed) {
      ExprId image = read(std::format("[$^1 == {}]", seed));
      ExprId lifted = read(std::format("[$^2 == {}]", seed));
      for (unsigned index = 0; index < count; ++index) {
        image = difference(image);
        lifted = difference(lifted);
        std::string name = std::format("k{}_{}", seed, index);
        roots.push_back(binder(read(std::format("${}", name))));
        substitutions.push_back(Substitution{.name = std::move(name), .image = image});
        const auto indexImage =
            value_or_fail(formula(formulas, Formula{.op = FormulaOp::div, .args = {lifted, read("1")}}));
        expected.push_back(binder(indexImage));
      }
    }
    std::expected<std::vector<ExprId>, Error> result;
    work.push_back(testing::steps_in(ctx, [&] { result = substitute_formulas(ctx, formulas, roots, substitutions); }));
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(*result, expected);
  }
  std::string steps;
  for (const auto count : work) {
    steps += std::format("{} ", count);
  }
  RecordProperty("steps", steps);
  ASSERT_GT(work.back(), 0U);
  for (std::size_t rung = work.size() / 2 + 1; rung < work.size(); ++rung) {
    EXPECT_LE(work[rung], 2 * work[rung - 1] + 1);
  }
}

} // namespace
} // namespace marble::math
