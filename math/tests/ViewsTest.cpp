// Structural views: factors, summands and the exponential split's components, on the formula as
// written.

#include <bit>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "FormulaFixture.h"
#include "marble/math/AffineBounds.h"
#include "marble/math/CompactViews.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactEval.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/ParityView.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
using Views = testing::FormulaFixture;
using Texts = std::vector<std::string>;

TEST_F(Views, Factors) {
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("$x * ($y + 1) / @c * -2")))),
            (Texts{"$x", "$y + 1", "1 / @c", "-2"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("-[($x, $y) == ($y, 1)]")))),
            (Texts{"-1", "[$x == $y]", "[$y == 1]"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("1 / @c")))), (Texts{"1 / @c"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("$x + $y")))), (Texts{"$x + $y"}));
  // [b and c] is [b] * [c], its definition: pinned-sum collapse needs it split.
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("[$x == $z and $y == $z] * 2")))),
            (Texts{"[$x == $z]", "[$y == $z]", "2"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("[$x == 1 or $y == 2]")))), (Texts{"[$x == 1 or $y == 2]"}));
  // a conditional with a branch 0: its condition's bracket times the other branch; with none, as written
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("if $x == $y then 2 * $x else 0")))),
            (Texts{"[$x == $y]", "2", "$x"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("if $x < $y then 0 else $y")))), (Texts{"[$x >= $y]", "$y"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("if $x != $y then 0 else 2")))), (Texts{"[$x == $y]", "2"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("if $x == 1 or $y == 2 then 0 else $y")))),
            (Texts{"[not ($x == 1 or $y == 2)]", "$y"}));
  EXPECT_EQ(prints(value_or_fail(factors(formulas, read("if $x < $y then 1 else $y")))),
            (Texts{"if $x < $y then 1 else $y"}));
}

// The one list of what the factors view unfolds, which the termination order reads as a product (BodyViews.cpp): each
// formula it holds factors() unfolds, each other one is its own one factor, so a rule and the order read one product.
TEST_F(Views, ReadsAsProductIsWhatFactorsUnfold) {
  for (const char *text :
       {"$x * $y", "-$x", "[$x == 1 and $y == 2]", "$x / $y", "[($x, $y) == ($y, 1)]", "if $x == $y then 2 * $x else 0",
        "if $x < $y then 0 else $y + 1", "if $x == 1 or $y == 2 then 0 else $y", "if $x < $y then 1 else 0"}) {
    const ExprId e = read(text);
    EXPECT_TRUE(reads_as_product(formulas, e)) << text;
    EXPECT_NE(prints(value_or_fail(factors(formulas, e))), (Texts{print(e)})) << text;
  }
  for (const char *text : {"$x + $y", "[$x == 1 or $y == 2]", "if $x < $y then 1 else $y", "[$x == $y]", "$x", "$x ^ 2",
                           "exp($x)", "if $x < $y then $x else 2 * $y"}) {
    const ExprId e = read(text);
    EXPECT_FALSE(reads_as_product(formulas, e)) << text;
    EXPECT_EQ(prints(value_or_fail(factors(formulas, e))), (Texts{print(e)})) << text;
  }
}

// A conditional with no branch 0 is a sum to the summands view, of its two conditionals with a branch 0 (its
// definition, [c] * a + [not c] * b), each of which the factors view reads as a product; reads_as_sum is the one list
// of what summands() unfolds, which the termination order reads as a sum (BodyViews.cpp).
TEST_F(Views, AConditionalWithNoBranch0IsTheSumOfItsBranches) {
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("if $x < $y then 1 else $y")))),
            (Texts{"if $x < $y then 1 else 0", "if $x < $y then 0 else $y"}));
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("$z + (if $x < $y then $x else 2 * $y) - $x")))),
            (Texts{"$z", "if $x < $y then $x else 0", "if $x < $y then 0 else 2 * $y", "-1 * $x"}));
  // a chain's `else` is one summand: its own sum is read where a rule reads that factor
  const std::vector<ExprId> parts =
      value_or_fail(summands(formulas, read("if $x == $y then 2 else if $x < $y then 1 else $z")));
  EXPECT_EQ(prints(parts), (Texts{"if $x == $y then 2 else 0", "if $x == $y then 0 else if $x < $y then 1 else $z"}));
  ASSERT_EQ(parts.size(), 2U);
  EXPECT_EQ(prints(value_or_fail(factors(formulas, parts[1]))), (Texts{"[$x != $y]", "if $x < $y then 1 else $z"}));
  for (const char *text : {"$x + $y", "$x - $y", "if $x < $y then 1 else $y", "if $x == $y then $x else $x * $y"}) {
    const ExprId e = read(text);
    EXPECT_TRUE(reads_as_sum(formulas, e)) << text;
    EXPECT_EQ(value_or_fail(summands(formulas, e)).size(), 2U) << text;
    EXPECT_EQ(value_or_fail(compact_summands(ctx, formulas, e)).size(), 2U) << text;
  }
  for (const char *text : {"if $x < $y then 1 else 0", "if $x < $y then 0 else $y", "$x * $y", "-($x + $y)",
                           "[$x == $y]", "($x + 1) * $y", "exp($x + $y)"}) {
    const ExprId e = read(text);
    EXPECT_FALSE(reads_as_sum(formulas, e)) << text;
    EXPECT_EQ(prints(value_or_fail(summands(formulas, e))), (Texts{print(e)})) << text;
  }
  // a conditional used twice in one sum is counted once a use, as any shared summand is
  const ExprId twice = read("(if $x < $y then 1 else $y) + (if $x < $y then 1 else $y)");
  EXPECT_EQ(prints(value_or_fail(compact_summands(ctx, formulas, twice))),
            (Texts{"2 * (if $x < $y then 1 else 0)", "2 * (if $x < $y then 0 else $y)"}));
}

TEST_F(Views, Summands) {
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("$x - $y + ($z - @c)")))),
            (Texts{"$x", "-1 * $y", "$z", "-1 * @c"}));
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("($x + 1) * $y")))), (Texts{"($x + 1) * $y"}));
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("[$x == 1 or $y == 2]")))),
            (Texts{"[$x == 1 or $y == 2]"})); // the summand view does not unfold or
}

// Up to distributivity a number times a sum is the sum of its summands times the number, -s of a sum (-1) * s, a sum
// over a number 1/c times it, nested or not, the number on either side; -s of no sum, and a product of a sum with no
// number, as written. The summands as written distribute nothing (the rules and the order read them).
TEST_F(Views, DistributedSummands) {
  const auto distributed = [&](const char *text) {
    return prints(value_or_fail(distributed_summands(formulas, read(text))));
  };
  EXPECT_EQ(distributed("-($x + $y)"), (Texts{"-1 * $x", "-1 * $y"}));
  EXPECT_EQ(distributed("$z - ($x + -$y)"), (Texts{"$z", "-1 * $x", "$y"}));
  EXPECT_EQ(distributed("2 * ($x - 3 * $y)"), (Texts{"2 * $x", "-6 * $y"}));
  EXPECT_EQ(distributed("($x + 1) * -2"), (Texts{"-2 * $x", "-2"}));
  EXPECT_EQ(distributed("-(-($x + $y))"), (Texts{"$x", "$y"}));
  EXPECT_EQ(distributed("-($x - $y * 2)"), (Texts{"-1 * $x", "2 * $y"}));
  EXPECT_EQ(distributed("-($x - 2 * 3)"), (Texts{"-1 * $x", "6"}));
  EXPECT_EQ(distributed("-($x - -1 * $y * $z)"), (Texts{"-1 * $x", "-1 * $y * $z"}));
  EXPECT_EQ(distributed("($x + $y) / 2"), (Texts{"0.5 * $x", "0.5 * $y"}));
  EXPECT_EQ(distributed("-$x"), (Texts{"-$x"}));
  EXPECT_EQ(distributed("$z * ($x + $y)"), (Texts{"$z * ($x + $y)"}));
  EXPECT_EQ(distributed("2 * ($x + $y) * ($x - $y)"), (Texts{"2 * ($x + $y) * ($x - $y)"}));
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("-($x + $y)")))), (Texts{"-($x + $y)"}));
  EXPECT_EQ(prints(value_or_fail(summands(formulas, read("$z - 2 * ($x + $y)")))), (Texts{"$z", "-1 * 2 * ($x + $y)"}));
}

// A summand as a number times the rest: its number factors multiplied, -a's -1 among them.
TEST_F(Views, Coefficient) {
  const auto split = [&](const char *text) {
    const auto [c, a] = coefficient(formulas, read(text));
    return std::pair(c.text(), prints({a}).front());
  };
  EXPECT_EQ(split("-2 * $x"), std::pair(std::string("-2"), std::string("$x")));
  EXPECT_EQ(split("-(3 * $x)"), std::pair(std::string("-3"), std::string("$x")));
  EXPECT_EQ(split("$x * 5 * 2"), std::pair(std::string("10"), std::string("$x")));
  EXPECT_EQ(split("$x * $y"), std::pair(std::string("1"), std::string("$x * $y")));
  EXPECT_EQ(split("$x"), std::pair(std::string("1"), std::string("$x")));
}

// Each group's units, printed.
std::vector<Texts> printed(const Formulas &formulas, const std::vector<std::vector<ExprId>> &groups) {
  std::vector<Texts> out;
  for (const std::vector<ExprId> &units : groups) {
    out.emplace_back();
    for (const ExprId u : units) {
      out.back().push_back(text(formulas, u));
    }
  }
  return out;
}

// exp(x + y) splits; exp(-(x - y)^2) does not, since its summand reads both.
TEST_F(Views, ComponentsOfTheExponentialSplit) {
  const auto groups = [&](const char *s) {
    return printed(formulas, value_or_fail(components(ctx, formulas, read(s), scope)));
  };
  EXPECT_EQ(groups("$x + $y + $x * $z + 3"), (std::vector<Texts>{{"$x", "$x * $z"}, {"$y"}, {"3"}}));
  EXPECT_EQ(groups("-($x - $y) ^ 2"), (std::vector<Texts>{{"-($x - $y) ^ 2"}}));
  EXPECT_EQ(groups("$x - $x + $y"), (std::vector<Texts>{{"$x", "-1 * $x"}, {"$y"}})); // each summand reads x: linked
  // exp(-(x + y)) splits as exp(x + y) does: the negated sum's summands
  EXPECT_EQ(groups("-($x + $y)"), (std::vector<Texts>{{"-1 * $x"}, {"-1 * $y"}}));
  EXPECT_EQ(groups("2 + $x + 3"), (std::vector<Texts>{{"2", "3"}, {"$x"}})); // the closed summands one group
}

// A unimodular factor's exponent at the sides x and y: a summand multiplied out by the names its factors' summands
// read, a closed or one-sided sum kept whole, a summand of one side apart from a mixed one; a real exp's read as
// written.
TEST_F(Views, ComponentsByTheSides) {
  const Splitting sides{.sides = std::pair<std::string_view, std::string_view>("x", "y"), .unimodular = true};
  const auto groups = [&](const char *s, const Splitting &how) {
    return printed(formulas, value_or_fail(components(ctx, formulas, read(s), scope, how)));
  };
  const Splitting plain{.sides = sides.sides};
  EXPECT_EQ(groups("(@c - 1 - $x) * $y", sides), (std::vector<Texts>{{"(@c + -1) * $y"}, {"-1 * $x * $y"}}));
  EXPECT_EQ(groups("(@c - 1 - $x) * $y", plain), (std::vector<Texts>{{"(@c - 1 - $x) * $y"}}));
  EXPECT_EQ(groups("($x + 1) * ($y + 1)", sides), (std::vector<Texts>{{"$x * $y"}, {"$x"}, {"$y"}, {"1"}}));
  EXPECT_EQ(groups("$x * $y - $x", sides), (std::vector<Texts>{{"$x * $y"}, {"-1 * $x"}})); // the mixed apart
  EXPECT_EQ(groups("$x * $y - $x", plain), (std::vector<Texts>{{"$x * $y", "-1 * $x"}}));
  // a power of a sum, a factor of one part, never expanded: its 201 terms would have 59-digit coefficients
  EXPECT_EQ(groups("((@c - 1) ^ 200 * $x + 1) * $y", sides),
            (std::vector<Texts>{{"(@c - 1) ^ 200 * $x * $y"}, {"$y"}}));
  EXPECT_EQ(groups("-($x - $y) ^ 2", sides), (std::vector<Texts>{{"-($x - $y) ^ 2"}})); // a power: one factor
  // z no side, so z * y reads the column alone
  EXPECT_EQ(groups("($x + $z) * $y", sides), (std::vector<Texts>{{"$x * $y"}, {"$z * $y"}}));
  EXPECT_EQ(groups("$z * $y + $z", sides), (std::vector<Texts>{{"$z * $y"}, {"$z"}}));
  // a summand whose parts fall in one group is kept as written
  EXPECT_EQ(groups("($x + 1) * $x", sides), (std::vector<Texts>{{"($x + 1) * $x"}}));
}

// A sign's exponent: its even summands in no group, so the pieces' product is the sign ((−1)^(2a) = 1).
TEST_F(Views, ComponentsOfASign) {
  const Splitting sign{.sides = std::pair<std::string_view, std::string_view>("x", "y"), .parity = true};
  const auto groups = [&](const char *s) {
    return printed(formulas, value_or_fail(components(ctx, formulas, read(s), scope, sign)));
  };
  EXPECT_EQ(groups("2 * $x * $y + $x"), (std::vector<Texts>{{"$x"}}));
  EXPECT_EQ(groups("(2 * $x - $x) * (3 * $y + $y) + $x * $y + $y"), (std::vector<Texts>{{"$x * $y", "$y"}}));
  EXPECT_EQ(groups("2 * $x + 4 * $y"), (std::vector<Texts>{}));
  EXPECT_EQ(groups("$x + $y"), (std::vector<Texts>{{"$x"}, {"$y"}}));
}

TEST_F(Views, ComparisonSignsReadTheSameValue) {
  for (const auto *source :
       {"[parity($x) == ($y & 1)]", "[($x + 3 * $y) mod 4 mod 2 != 1]", "[parity($x xor $y) == 0]",
        "[(-1)^($x - $y) == (-1)^(-$y + $x)]", "[(-1)^parity($x) != (-1)^parity($y)]", "[(($x - 2) & 3) mod 2 == 1]"}) {
    SCOPED_TRACE(source);
    const ExprId original = read(source);
    const auto sign = value_or_fail(comparison_as_sign_sum(ctx, formulas, original, scope));
    ASSERT_TRUE(sign);
    const auto written = value_or_fail(canonical(ctx, formulas, original, scope));
    const auto opened = value_or_fail(canonical(ctx, formulas, *sign, scope));
    for (int x = 0; x < 7; ++x) {
      for (int y = 0; y < 7; ++y) {
        Assignment at;
        at.set(value_or_fail(ctx.param("N")), Integer(7));
        at.set(value_or_fail(ctx.var("x")), Integer(x));
        at.set(value_or_fail(ctx.var("y")), Integer(y));
        EXPECT_EQ(value_or_fail(ctx.evaluate(written, at)), value_or_fail(ctx.evaluate(opened, at)));
      }
    }
  }
  for (const auto *source : {"[$x == $y]", "[0 == 1]", "[parity($x) < 1]", "[$x mod 3 == parity($y)]",
                             "[(-1)^$x == $y mod 2]", "[(-1)^0.5 == (-1)^$x]"}) {
    EXPECT_FALSE(value_or_fail(comparison_as_sign_sum(ctx, formulas, read(source), scope))) << source;
  }
}

TEST_F(Views, AffineLowerBoundsReadTheParameterBox) {
  Context box(testing::domain_of("m >= 3, n >= 1267650600228229401496703205376"));
  const Integer minimum = box.domain().minimum("n");
  for (const std::int64_t coefficient : {0, 1, 3}) {
    for (const std::int64_t offset : {-9, 0, 7}) {
      const auto polynomial = testing::read(box, std::format("{} * n + 2 * m + {}", coefficient, offset));
      const Rational expected(Integer(coefficient) * minimum + Integer(6 + offset));
      EXPECT_EQ(value_or_fail(affine_lower_bound(box, polynomial)), expected);
    }
  }
  for (const auto *source : {"-n + 5 * m", "m^2", "n * m"}) {
    EXPECT_FALSE(value_or_fail(affine_lower_bound(box, testing::read(box, source)))) << source;
  }
}

TEST_F(Views, CoordinateBitTestsAgreeWithTheirValues) {
  const auto x = value_or_fail(ctx.var("x"));
  const auto extent = value_or_fail(ctx.param("N"));
  for (const auto *operand : {"($x & 1)", "(1 & ($x >> 1))", "(($x >> 2) mod 2)"}) {
    for (const auto *relation : {"==", "!=", "<", "<=", ">", ">="}) {
      for (const auto *constant : {"-1", "0", "0.5", "1", "2"}) {
        for (const bool reversed : {false, true}) {
          const auto left = reversed ? constant : operand;
          const auto right = reversed ? operand : constant;
          const std::string bracket = std::format("[{} {} {}]", left, relation, right);
          for (const bool complement : {false, true}) {
            const std::string source = complement ? "(3 - 2) - " + bracket : bracket;
            SCOPED_TRACE(source);
            const ExprId expression = read(source);
            const auto test = value_or_fail(as_coordinate_bit_test(ctx, formulas, expression));
            const auto polynomial = value_or_fail(canonical(ctx, formulas, expression, scope));
            bool sawZero = false;
            bool sawOne = false;
            for (unsigned coordinate = 0; coordinate < 8; ++coordinate) {
              Assignment at;
              at.set(extent, Integer(8));
              at.set(x, Integer::from_natural(coordinate));
              const auto expected = value_or_fail(ctx.evaluate(polynomial, at));
              sawZero |= expected == Rational(0);
              sawOne |= expected == Rational(1);
              if (test) {
                EXPECT_EQ(test->axis, (Axis{.name = "x", .path = {}}));
                const auto position = test->position.as_natural_at_most(3);
                const bool odd = position && ((coordinate >> *position) & 1U) != 0;
                EXPECT_EQ(Rational(odd == test->fails_on_odd ? 0 : 1), expected);
              }
            }
            if (sawZero && sawOne) {
              EXPECT_TRUE(test.has_value());
            }
          }
        }
      }
    }
  }
  const auto huge = value_or_fail(
      as_coordinate_bit_test(ctx, formulas, read("[(($x >> 1267650600228229401496703205376) & 1) == 1]")));
  ASSERT_TRUE(huge.has_value());
  EXPECT_EQ(huge->position.text(), "1267650600228229401496703205376");
  for (const int coordinate : {0, 1, 7}) {
    const auto shifted = value_or_fail(denotation::shr(Integer(coordinate), huge->position, ctx.budget()));
    EXPECT_TRUE(shifted.is_zero());
    EXPECT_FALSE(huge->fails_on_odd);
  }
  for (const auto *source : {"$x - [($x & 1) == 1]", "[($x mod 3) == 1]", "[$x >> 2 == 1]", "[($x & 2) == 1]",
                             "2 - [($x & 1) == 1]", "[(($x >> -1) & 1) == 1]"}) {
    SCOPED_TRACE(source);
    EXPECT_FALSE(value_or_fail(as_coordinate_bit_test(ctx, formulas, read(source))));
  }
}

TEST_F(Views, ShiftedFullRegistersDeclineBeforeProvingParity) {
  for (const int extent : {3, 8, 64}) {
    const auto size = ctx.constant(Rational(extent));
    give_extents("x", {size});
    give_extents("y", {size});
    for (const auto source : {"[$x == $y + 1]", "[$y + 1 != $x]", "[$x == 2 - $y]"}) {
      SCOPED_TRACE(source);
      const auto compared = read(source);
      const auto steps = testing::steps_in(
          ctx, [&] { EXPECT_FALSE(value_or_fail(comparison_as_sign_sum(ctx, formulas, compared, scope))); });
      EXPECT_EQ(steps, 0U);
    }
  }
  const auto two = ctx.constant(Rational(2));
  give_extents("x", {two});
  give_extents("y", {two});
  for (const auto source : {"[$x == 1 - $y]", "[1 - $y != $x]"}) {
    SCOPED_TRACE(source);
    const auto compared = read(source);
    EXPECT_GT(testing::steps_in(ctx,
                                [&] {
                                  const auto signedSum =
                                      value_or_fail(comparison_as_sign_sum(ctx, formulas, compared, scope));
                                  ASSERT_TRUE(signedSum.has_value());
                                  const auto written = value_or_fail(canonical(ctx, formulas, compared, scope));
                                  const auto opened = value_or_fail(canonical(ctx, formulas, *signedSum, scope));
                                  for (const auto x : {0, 1}) {
                                    for (const auto y : {0, 1}) {
                                      Assignment at;
                                      at.set(value_or_fail(ctx.var("x")), Integer(x));
                                      at.set(value_or_fail(ctx.var("y")), Integer(y));
                                      EXPECT_EQ(value_or_fail(ctx.evaluate(written, at)),
                                                value_or_fail(ctx.evaluate(opened, at)));
                                    }
                                  }
                                }),
              0U);
  }
}

TEST_F(Views, ReadsSharedParityWithoutExpandingIt) {
  const ExprId bit = read("$x & 1");
  ExprId canceled = bit;
  for (int depth = 0; depth < 64; ++depth) {
    canceled = value_or_fail(formula(formulas, {.op = FormulaOp::sub, .args = {canceled, canceled}}));
  }
  const ExprId exponent = value_or_fail(formula(formulas, {.op = FormulaOp::add, .args = {canceled, bit}}));
  const auto parity = parity_of_coordinates(formulas, exponent);
  ASSERT_TRUE(parity);
  EXPECT_FALSE(parity->odd);
  ASSERT_EQ(parity->readings.size(), 1U);
  EXPECT_EQ(parity->readings.front().axis.name, "x");
  EXPECT_EQ(parity->readings.front().position, Integer(0));
}

// Every spelling of a complemented condition is read as one bracket, in the orientation the front end writes
// comparisons: an exact one minus a bracket, a negated bracket and an inequality; nothing else, and nothing already
// in that spelling.
TEST_F(Views, AComplementIsReadAsOneBracket) {
  const auto read_as = [&](const char *source) -> std::string {
    const auto bracket = value_or_fail(complement_as_one_bracket(ctx, formulas, read(source)));
    return bracket ? print(*bracket) : "none";
  };
  EXPECT_EQ(read_as("1 - [$x <= $y]"), "[$y < $x]");
  EXPECT_EQ(read_as("[not $x <= $y]"), "[$y < $x]");
  EXPECT_EQ(read_as("1 - [$x < $y]"), "[$y <= $x]");
  EXPECT_EQ(read_as("[not $x < $y]"), "[$y <= $x]");
  EXPECT_EQ(read_as("[not $x > $y]"), "[$x <= $y]");
  EXPECT_EQ(read_as("1 - [$x >= $y]"), "[$x < $y]");
  EXPECT_EQ(read_as("[$x != $y]"), "[not $x == $y]");
  EXPECT_EQ(read_as("1 - [$x == $y]"), "[not $x == $y]");
  EXPECT_EQ(read_as("(2 - 1) - [$x == $y]"), "[not $x == $y]");
  EXPECT_EQ(read_as("[not not $x < $y]"), "[$x < $y]");
  EXPECT_EQ(read_as("1 - [not $x == $y]"), "[$x == $y]");
  EXPECT_EQ(read_as("1.0 - [$x < $y]"), "1.0 * [$y <= $x]"); // a scalar one keeps the scalar sort
  EXPECT_EQ(read_as("[not ($x < $y and $y < 3)]"), "[$y <= $x or 3 <= $y]");
  for (const auto *source : {"[not $x == $y]", "2 - [$x == $y]", "1 - $x", "[$x < $y]", "1 - [$x == $y] * $y"}) {
    EXPECT_EQ(read_as(source), "none") << source;
  }
}

// The expected entries come directly from 1 - int(x < y), independently of both readers.
TEST_F(Views, SignedSummandsReadOneExcludedBracket) {
  ExactExprs exact(ctx, formulas);
  const Names names;
  Denoter denoter(exact, names);
  const ExprId condition = read("[$x < $y]");
  for (const auto *source : {"1 - [$x < $y]", "1 + (-1) * [$x < $y]", "-[$x < $y] + 1", "1 + [$x < $y] * -1.0",
                             "-([$x < $y] - 1)", "(2 - 1) + -[$x < $y]", "(2 - 2 * [$x < $y]) / 2",
                             "1 + (1267650600228229401496703205376 - 1267650600228229401496703205377) * [$x < $y]",
                             "1 - [$x < $y] + [$x == $y] - [$x == $y]"}) {
    SCOPED_TRACE(source);
    const auto original = read(source);
    const auto replacement = value_or_fail(complement_as_one_bracket(ctx, formulas, original));
    const auto guard = as_guard_support(formulas, original);
    EXPECT_TRUE(replacement);
    EXPECT_TRUE(guard);
    if (!replacement || !guard)
      continue;
    EXPECT_EQ(sort(formulas, *replacement), sort(formulas, original));
    EXPECT_EQ(guard->predicate, condition);
    EXPECT_TRUE(guard->negated);
    for (const int x : {-1, 0, 1}) {
      for (const int y : {-1, 0, 1}) {
        const Denoter::Variables at{{"x", {Integer(x)}}, {"y", {Integer(y)}}};
        const auto expected = exact.number(Rational(x >= y));
        EXPECT_EQ(value_or_fail(denoter.scalar(original, at)), expected);
        EXPECT_EQ(value_or_fail(denoter.scalar(*replacement, at)), expected);
      }
    }
  }
  for (const auto *source :
       {"1 + [$x < $y]", "-1 - [$x < $y]", "2 - [$x < $y]", "1 - 2 * [$x < $y]", "1 - 0.5 * [$x < $y]",
        "1 - 0 * [$x < $y]", "1 - [$x < $y] * [$x == $y]", "1 - $x", "1 - [$x < $y] + [$x == $y]"}) {
    SCOPED_TRACE(source);
    const auto original = read(source);
    EXPECT_FALSE(value_or_fail(complement_as_one_bracket(ctx, formulas, original)));
    EXPECT_FALSE(as_guard_support(formulas, original));
  }
}

TEST_F(Views, SharedSignedSummandsCostLinearWork) {
  const auto measure = [&](Context &context, std::uint64_t depth) {
    const auto condition = read("[$x == $y]");
    auto canceled = read("[$x < $y] - [$x < $y]");
    for (std::uint64_t i = 0; i < depth; ++i)
      canceled = value_or_fail(formula(formulas, {.op = FormulaOp::sub, .args = {canceled, canceled}}));
    const auto source =
        value_or_fail(formula(formulas, {.op = FormulaOp::add, .args = {canceled, read("1 + -[$x == $y]")}}));
    return testing::steps_in(context, [&] {
      for (std::uint64_t repeat = 0; repeat < kStepOps / 8; ++repeat) {
        const auto result = value_or_fail(excluded_bracket(context, formulas, source));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->excluded, condition);
      }
      context.settle_work();
    });
  };
  for (const auto depth : {8U, 16U, 32U, 64U})
    EXPECT_LE(testing::growth(measure, depth), testing::kLinear) << depth;
}

TEST_F(Views, NestedNegationsReachTheComparisons) {
  ExactExprs exact(ctx, formulas);
  const Names names;
  Denoter denoter(exact, names);
  const auto normal = [&](ExprId source) {
    return value_or_fail(complement_as_one_bracket(ctx, formulas, source)).value_or(source);
  };
  for (const auto &[source, expected] : std::initializer_list<std::pair<const char *, const char *>>{
           {"[not ($x < 0 or $y <= 0)]", "[0 <= $x and 0 < $y]"},
           {"1 - [not (not $x < 0 and not $y <= 0)]", "[0 <= $x and 0 < $y]"},
           {"[not (($x < 0 and $y == 0) or $z > 0)]", "[(0 <= $x or not $y == 0) and $z <= 0]"},
           {"[not ($x < 0 or ($y <= 0 and ($z == 0 or $t != 0)))]",
            "[0 <= $x and (0 < $y or (not $z == 0 and $t == 0))]"}}) {
    SCOPED_TRACE(source);
    const auto written = read(source);
    const auto result = normal(written);
    EXPECT_EQ(result, read(expected)) << print(result);
    EXPECT_EQ(normal(result), result);
    for (const int x : {-1, 0, 1})
      for (const int y : {-1, 0, 1})
        for (const int z : {-1, 0, 1})
          for (const int t : {-1, 0, 1}) {
            const Denoter::Variables at{
                {"x", {Integer(x)}}, {"y", {Integer(y)}}, {"z", {Integer(z)}}, {"t", {Integer(t)}}};
            EXPECT_EQ(value_or_fail(denoter.scalar(result, at)), value_or_fail(denoter.scalar(written, at)));
          }
  }
}

// The two edges share a child under opposite polarities. Unfolding it makes 2^depth visits.
TEST_F(Views, SharedBooleanConditionsTakeLinearWorkInBothPolarities) {
  const auto measure = [&](Context &context, std::uint64_t depth) {
    Formulas arena;
    std::vector<ExprId> roots;
    // Independent leaves keep each reading cold. Accumulate sub-step costs before settling the meter.
    for (unsigned instance = 0; instance < kStepOps / 8; ++instance) {
      auto value =
          value_or_fail(parse_formula(arena, std::format("[$x{} < 1267650600228229401496703205376]", instance)));
      for (std::uint64_t i = 0; i < depth; ++i) {
        const auto opposite = value_or_fail(formula(arena, {.op = FormulaOp::logical_not, .args = {value}}));
        value = value_or_fail(formula(arena, {.op = FormulaOp::logical_or, .args = {value, opposite}}));
      }
      roots.push_back(value);
    }
    const auto work = testing::work_in(context, [&] {
      for (const ExprId root : roots) {
        const auto normal = value_or_fail(condition_in_negation_normal_form(context, arena, root, true));
        EXPECT_EQ(node(arena, normal).op, FormulaOp::logical_and);
      }
      context.settle_work();
    });
    RecordProperty("depth_" + std::to_string(depth), std::to_string(work));
    return work;
  };
  for (const auto depth : {8U, 16U, 32U, 64U})
    EXPECT_LE(testing::growth(measure, depth), testing::kLinear) << depth;
}

TEST_F(Views, ARefusedBooleanReadingCanBeRetried) {
  for (const bool opposite : {false, true}) {
    const auto nonBoolean = condition_in_negation_normal_form(ctx, formulas, read("2"), opposite);
    ASSERT_FALSE(nonBoolean);
    EXPECT_EQ(nonBoolean.error().code, ErrorCode::misuse);
  }
  const auto source = read("[not ($x < 0 or $y < 0)]");
  const Context limited(Domain(), Budget{.compilation_steps = 0});
  ASSERT_TRUE(limited.spend_ops(SaturatingCount(kStepOps - 1), "setting up the condition reading"));
  EXPECT_TRUE(
      testing::refused(condition_in_negation_normal_form(limited, formulas, source), "reading a Boolean condition"));
  EXPECT_EQ(value_or_fail(condition_in_negation_normal_form(ctx, formulas, source)), read("[0 <= $x and 0 <= $y]"));
}

TEST_F(Views, UnimodularExponents) {
  const auto exponent = [&](const char *s) -> std::string {
    const std::optional<ExprId> e = unimodular_exponent(formulas, read(s));
    return e ? text(formulas, *e) : "none";
  };
  EXPECT_EQ(exponent("phase($x * $y, @c)"), "$x * $y");
  EXPECT_EQ(exponent("(-1) ^ ($x + 1)"), "$x + 1");
  EXPECT_EQ(exponent("2 ^ ($x + 1)"), "none");
  EXPECT_EQ(exponent("exp($x)"), "none");
  EXPECT_EQ(exponent("$x"), "none");
}

TEST_F(Views, CompactSummandsKeepSignedMultiplicities) {
  const ExprId x = read("$x");
  const ExprId y = read("$y");
  const ExprId initial = read("$x - $y");
  const auto make = [&](FormulaOp op, ExprId left, ExprId right) {
    return value_or_fail(formula(formulas, {.op = op, .args = {left, right}}));
  };
  Integer weight(1);
  ExprId value = initial;
  for (const int depth : {1, 2, 3, 4, 8, 16, 32, 64, 100}) {
    SCOPED_TRACE(depth);
    value = initial;
    weight = Integer(1);
    for (int i = 0; i < depth; ++i) {
      value = make(FormulaOp::sub, initial, make(FormulaOp::add, value, value));
      weight = Integer(1) - Integer(2) * weight;
    }
    const auto parts = value_or_fail(compact_summands(ctx, formulas, value, true));
    ASSERT_EQ(parts.size(), 2U);
    const auto sum = make(FormulaOp::add, parts.front(), parts.back());
    const auto exact = value_or_fail(canonical(ctx, formulas, sum, scope));
    for (const int first : {0, 1, 2}) {
      for (const int second : {0, 1, 2}) {
        Assignment at;
        at.set(value_or_fail(ctx.param("N")), Integer(3));
        at.set(value_or_fail(ctx.var("x")), Integer(first));
        at.set(value_or_fail(ctx.var("y")), Integer(second));
        EXPECT_EQ(value_or_fail(ctx.evaluate(exact, at)), Rational(weight * Integer(first - second)));
      }
    }
  }
  EXPECT_EQ(prints(value_or_fail(compact_summands(ctx, formulas, make(FormulaOp::sub, value, value), true))),
            Texts{"0"});
  EXPECT_EQ(value_or_fail(compact_summands(ctx, formulas, make(FormulaOp::add, x, y))), (std::vector<ExprId>{x, y}));
}

TEST_F(Views, CompactViewsChargeWorkForSharedFormulaGraphs) {
  const ExprId x = read("$x");
  const ExprId y = read("$y");
  const ExprId gate = read("[$x < 2]");
  const ExprId zero = read("0");
  const auto make = [&](FormulaOp op, std::vector<ExprId> operands) {
    return value_or_fail(formula(formulas, {.op = op, .args = std::move(operands)}));
  };
  ExprId product = x;
  const ExprId sharedDifference = make(FormulaOp::sub, {x, y});
  ExprId sum = sharedDifference;
  std::vector<std::uint64_t> factorWork;
  std::vector<std::uint64_t> summandWork;
  for (unsigned depth = 1; depth <= 128; ++depth) {
    product = make(FormulaOp::conditional, {gate, make(FormulaOp::mul, {product, product}), zero});
    sum = make(FormulaOp::sub, {x, make(FormulaOp::add, {sum, sum})});
    if (depth < 8 || !std::has_single_bit(depth)) {
      continue;
    }
    SCOPED_TRACE(depth);
    const auto work = [&](const auto &readParts) {
      // Aggregate enough graph visits to measure whole steps even on the smallest sample.
      ctx.settle_work();
      return testing::steps_in(ctx, [&] {
        for (std::uint64_t repeat = 0; repeat < kStepOps / 8; ++repeat) {
          ASSERT_TRUE(readParts().has_value());
        }
        ctx.settle_work();
      });
    };
    factorWork.push_back(work([&] { return compact_factors(ctx, formulas, product); }));
    // Sharing is detected in the first two operands. Only the counted walk reaches the growing operand.
    const ExprId sharedSum = make(FormulaOp::add, {sharedDifference, sharedDifference, sum});
    summandWork.push_back(work([&] { return compact_summands(ctx, formulas, sharedSum, true); }));
  }
  for (const auto &samples : {factorWork, summandWork}) {
    const auto middle = samples.size() / 2;
    EXPECT_GT(samples[middle], 0U);
    EXPECT_GT(samples.back(), samples[middle]);
    // Equally spaced log-depth samples make this the upper-half slope bound.
    const auto bound = testing::kLinear * testing::kLinear;
    EXPECT_LT(static_cast<double>(samples.back()), bound * static_cast<double>(samples[middle]));
  }
}

TEST_F(Views, CompactViewsUseTheActiveWorkAllowance) {
  for (const std::string_view source : {"($x + 1) * $y", "(($x + 1) * $y) * (($x + 1) * $y)"}) {
    SCOPED_TRACE(source);
    const Context limited(Domain(), Budget{.compilation_steps = 0});
    ASSERT_TRUE(limited.spend_ops(SaturatingCount(kStepOps - 1), "setting up a compact view test"));
    EXPECT_TRUE(testing::refused(compact_factors(limited, formulas, read(source)), "steps of work"));
  }
  for (const std::string_view source : {"$x - $y", "($x - $y) + ($x - $y)"}) {
    SCOPED_TRACE(source);
    const Context limited(Domain(), Budget{.compilation_steps = 0});
    ASSERT_TRUE(limited.spend_ops(SaturatingCount(kStepOps - 1), "setting up a compact view test"));
    EXPECT_TRUE(testing::refused(compact_summands(limited, formulas, read(source), true), "steps of work"));
  }
}

TEST_F(Views, CompactFactorsKeepPowersAndIdempotentBrackets) {
  const ExprId leaf = read("$y - 1");
  const ExprId gate = read("[$x < 2]");
  const ExprId zero = read("0");
  const auto make = [&](FormulaOp op, std::vector<ExprId> operands) {
    return value_or_fail(formula(formulas, {.op = op, .args = std::move(operands)}));
  };
  ExprId written = leaf;
  Integer exponent(1);
  for (int depth = 1; depth <= 100; ++depth) {
    written = make(FormulaOp::conditional, {gate, make(FormulaOp::mul, {written, written}), zero});
    exponent *= Integer(2);
    if (depth != 2 && depth != 4 && depth != 8 && depth != 16 && depth != 32 && depth != 64 && depth != 100) {
      continue;
    }
    SCOPED_TRACE(depth);
    const auto parts = value_or_fail(compact_factors(ctx, formulas, written));
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_EQ(parts.front(), gate);
    const auto &power = node(formulas, parts.back());
    ASSERT_EQ(power.op, FormulaOp::pow);
    EXPECT_EQ(power.args.front(), leaf);
    EXPECT_EQ(node(formulas, power.args.back()).number, Rational(exponent));
    if (depth > 4) {
      continue;
    }
    const auto compact = value_or_fail(canonical(ctx, formulas, make(FormulaOp::mul, parts), scope));
    for (const int row : {0, 1, 2}) {
      for (const int column : {0, 1, 2, 3}) {
        Assignment at;
        at.set(value_or_fail(ctx.param("N")), Integer(4));
        at.set(value_or_fail(ctx.var("x")), Integer(row));
        at.set(value_or_fail(ctx.var("y")), Integer(column));
        Rational expected(column - 1);
        for (int i = 0; i < depth; ++i) {
          expected *= expected;
        }
        EXPECT_EQ(value_or_fail(ctx.evaluate(compact, at)), row < 2 ? expected : Rational(0));
      }
    }
  }
}

TEST_F(Views, SharedCancellationSurvivesTheComparisonSignView) {
  const ExprId bit = read("$x & 1");
  const ExprId yBit = read("$y & 1");
  const ExprId minusOne = read("-1");
  const auto make = [&](FormulaOp op, ExprId a, ExprId b) {
    return value_or_fail(formula(formulas, {.op = op, .args = {a, b}}));
  };
  ExprId canceled = bit;
  for (int depth = 1; depth <= 64; ++depth) {
    canceled = make(FormulaOp::sub, canceled, canceled);
    if (depth != 1 && depth != 4 && depth != 8 && depth != 16 && depth != 32 && depth != 64) {
      continue;
    }
    for (const bool reverse : {false, true}) {
      for (const auto cmp : {FormulaOp::eq, FormulaOp::ne}) {
        SCOPED_TRACE(depth);
        const ExprId left = make(FormulaOp::pow, minusOne, make(FormulaOp::add, canceled, bit));
        const ExprId right = make(FormulaOp::pow, minusOne, yBit);
        const ExprId comparison = reverse ? make(cmp, right, left) : make(cmp, left, right);
        const auto opened = comparison_as_sign_sum(ctx, formulas, comparison, scope);
        ASSERT_TRUE(opened.has_value());
        ASSERT_TRUE(opened->has_value());
        const auto &numerator = node(formulas, node(formulas, **opened).args[0]);
        const auto &sign = node(formulas, numerator.args[1]);
        const auto parity = parity_of_coordinates(formulas, sign.args[1]);
        ASSERT_TRUE(parity.has_value());
        EXPECT_FALSE(parity->odd);
        ASSERT_EQ(parity->readings.size(), 2U);
        EXPECT_NE(parity->readings[0].axis.name, parity->readings[1].axis.name);
        EXPECT_EQ(parity->readings[0].position, Integer(0));
        EXPECT_EQ(parity->readings[1].position, Integer(0));
      }
    }
  }
}

} // namespace
} // namespace marble::math
