// Numbers in every numeric operation: the canonical form of an integer operation of a fraction over a
// constant is the integers' (the denominator cleared), of another number the floor atom; a number exponent is the
// principal power; and at every point each form's value is the exact denotation's.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "FormulaFixture.h"
#include "marble/math/ExactEval.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
using Numbers = testing::FormulaFixture;

TEST_F(Numbers, AFractionOverAConstantIsReadByTheIntegersOperations) {
  EXPECT_TRUE(same("($x / 2) div 1", "$x div 2"));
  EXPECT_TRUE(same("($x / 2) div (1 / 3)", "(3 * $x) div 2"));
  EXPECT_TRUE(same("$x div (2 / 3)", "(3 * $x) div 2"));
  EXPECT_TRUE(same("(($x + 1) / 4) div ($y / 2)", "(2 * $x + 2) div (4 * $y)"));
  EXPECT_TRUE(same("(N * (N + 1) / 2) div 1", "N * (N + 1) / 2")); // an integer at every N: itself
  EXPECT_TRUE(same("[$y == $x / 2]", "[2 * $y == $x]"));
  EXPECT_TRUE(same("[$y < $x / 2]", "[2 * $y < $x]"));
  EXPECT_TRUE(same("[$x / 3 <= $y / 2]", "[2 * $x <= 3 * $y]"));
  EXPECT_TRUE(same("[$x / 2 != $y / 2]", "[$x != $y]"));
  EXPECT_TRUE(same("($x / 2) xor 1", "($x div 2) xor 1"));
  EXPECT_TRUE(same("($x / 2) & 3", "($x div 2) & 3"));
  EXPECT_TRUE(same("parity($x / 2)", "parity($x div 2)"));
  EXPECT_TRUE(same("($x / 2) >> 1", "($x div 2) >> 1"));
  EXPECT_TRUE(same("1 << ($x / 2)", "1 << ($x div 2)"));
  EXPECT_TRUE(same("@vel[$x / 2]", "[$x mod 2 == 0] * @vel[$x div 2]"));
  EXPECT_TRUE(same("($x / 3) mod 1", "$x / 3 - $x div 3"));
  EXPECT_TRUE(same("$x mod (1 / 2)", "$x - (2 * $x) div 1 / 2"));
  EXPECT_FALSE(same("($x / 2) div 1", "$x / 2"));
}

// A number that is no fraction over a constant: the atom floor(x), so the operations of a const, a root or a number
// power are formulas with a value, as floor(Re x).
TEST_F(Numbers, ANumberThatIsNoFractionIsReadByItsFloor) {
  EXPECT_EQ(canon("@c div 1"), "floor(value[c]())");
  EXPECT_TRUE(same("@c div 2", "(@c / 2) div 1"));
  EXPECT_TRUE(same("sqrt($x) xor 1", "(sqrt($x) div 1) xor 1"));
  EXPECT_TRUE(same("[@c < $x]", "[@c - $x < 0]"));
  EXPECT_FALSE(same("[@c < $x]", "[$x < @c]"));
}

TEST_F(Numbers, ANumberExponentIsThePrincipalPower) {
  EXPECT_TRUE(same("$x ^ 0.5", "sqrt($x)"));
  EXPECT_TRUE(same("$x ^ (1 / 2)", "sqrt($x)"));
  EXPECT_TRUE(same("$x ^ (3 / 2)", "sqrt($x) ^ 3"));
  EXPECT_TRUE(same("$x ^ (0 - 1 / 2)", "1 / sqrt($x)"));
  EXPECT_TRUE(same("2 ^ ((2 * $x) / 2)", "2.0 ^ $x")); // an exponent that is an integer: the integer's power
  EXPECT_FALSE(same("$x ^ (1 / 3)", "$x"));
  EXPECT_FALSE(same("$x ^ @c", "$x"));
}

// Each canonical form's value (Context::evaluate) is the exact denotation's (Denoter) at every point of N = 1..3 and
// $x, $y below N: the two evaluators share no code for these operations.
TEST_F(Numbers, EachFormIsTheDenotationAtEveryPoint) {
  ExactExprs exprs{ctx, formulas};
  Names names;
  names.tables.emplace("vel", Names::Table{.extents = {Integer(3)}, .entries = {read("1"), read("-1"), read("0")}});
  const std::vector<std::string> texts = {
      "($x / 2) div 1",
      "($x - 3) / 2 div 1",
      "($x / 2) div ($y / 3)",
      "$x div (($y + 1) / 2)",
      "(N / 3) div 1",
      "($x / 3) mod 1",
      "(0 - $x / 3) mod (1 / 2)",
      "($x / 2) xor ($y / 3)",
      "($x / 2) & 1",
      "parity(($x + 1) / 2)",
      "(($x + 3) / 2) >> 1",
      "(1 / 2) << $x",
      "@vel[$x / 2]",
      "@vel[($x + $y) / 3]",
      "[$y == $x / 2]",
      "[$y < ($x + 1) / 3]",
      "[$x / 2 >= $y / 3]",
      "[$x / 2 != 1 / 2]",
      "2.0 ^ ($x - $y)",
      "(1.0 * ($x + 1)) ^ ($y - 1)",
      "(1 / 2) ^ ($x - 2)",
      "[$x == $y] * 3.0 ^ (0 - $x)",
      "phase($x / 2, 3)",
      "phase($x, $y / 2)",
      "4 ^ ($x / 2)",
      "($x * $x) ^ (1 / 2)",
      "$x ^ (3 / 2) - $x * sqrt($x)",
  };
  // their values irrational at some points (the Evaluator's are rationals): compared where they are rationals
  const std::vector<std::string> irrational = {"phase($x / 2, 3)", "phase($x, $y / 2)", "4 ^ ($x / 2)",
                                               "($x * $x) ^ (1 / 2)", "$x ^ (3 / 2) - $x * sqrt($x)"};
  for (const std::string &text : texts) {
    const bool rational = std::ranges::find(irrational, text) == irrational.end();
    const ExprId e = read(text);
    const PolyId form = value_or_fail(canonical(ctx, formulas, e, scope));
    for (std::int64_t n = 1; n <= 3; ++n) {
      names.params["N"] = Integer(n);
      for (std::int64_t x = 0; x < n; ++x) {
        for (std::int64_t y = 0; y < n; ++y) {
          Denoter denoter(exprs, names);
          const XId want = value_or_fail(denoter.scalar(e, {{"x", {Integer(x)}}, {"y", {Integer(y)}}}));
          Assignment at;
          at.set(*ctx.param("N"), Integer(n));
          at.set(*ctx.var("x"), Integer(x));
          at.set(*ctx.var("y"), Integer(y));
          const auto lookup = [&](std::string_view table, std::span<const Integer> index) {
            return denoter.lookup(table, index);
          };
          const std::expected<Rational, Error> got = ctx.evaluate(form, at, lookup);
          if (!got.has_value()) { // a root of unity's value is no rational: the denotation's form decides it
            EXPECT_FALSE(rational) << text << ": " << got.error().message;
            EXPECT_EQ(got.error().code, ErrorCode::misuse) << text << ": " << got.error().message;
            continue;
          }
          EXPECT_EQ(exprs.equals(exprs.number(*got), want), Truth::yes)
              << text << " at N = " << n << ", x = " << x << ", y = " << y << ": " << got->text() << " vs "
              << exprs.text(want);
        }
      }
    }
  }
}

// Each canonical form written back (formula_of) has the formula's exact denotation, at consts that put a bracket on
// either side of its edge, every point of N = 1..3: a rewrite that holds of integers alone is caught where the form's
// atoms are numbers ([-2 < c] is 1 - [c + 1 < 0], which is 0 at c = -3/2 by the integers' flip).
TEST_F(Numbers, EachFormWrittenBackIsTheDenotationAtEveryPoint) {
  ExactExprs exprs{ctx, formulas};
  const std::vector<std::string> texts = {
      "[-2 < @c]",       "[@c > -2]",           "[@c - $x >= 0]",        "[@c < $x / 2]",     "[2 * @c == $x - 3]",
      "[@c <= -3 / 2]",  "[sqrt($x) < @c + 3]", "(@c + 3) xor $y",       "(@c - 1 / 2) >> 1", "parity(@c * $x)",
      "(@c * $x) div 2", "($x + @c) mod 2",     "@vel[$x + @c + 3 / 2]", "[@c * @c < 2]",     "1 - [@c < $y]",
  };
  for (const std::string &text : texts) {
    const ExprId e = read(text);
    const ExprId back = value_or_fail(formula_of(ctx, formulas, value_or_fail(canonical(ctx, formulas, e, scope))));
    for (const Rational &c : {*Rational::fraction(Integer(-3), Integer(2)), *Rational::fraction(Integer(1), Integer(2)),
                              Rational(-2), Rational(2)}) {
      Names names;
      names.consts.emplace("c", exprs.number(c));
      names.tables.emplace("vel", Names::Table{.extents = {Integer(3)}, .entries = {read("1"), read("-1"), read("0")}});
      for (std::int64_t n = 1; n <= 3; ++n) {
        names.params["N"] = Integer(n);
        for (std::int64_t x = 0; x < n; ++x) {
          for (std::int64_t y = 0; y < n; ++y) {
            const Denoter::Variables at = {{"x", {Integer(x)}}, {"y", {Integer(y)}}};
            Denoter denoter(exprs, names);
            const XId want = value_or_fail(denoter.scalar(e, at));
            const XId got = value_or_fail(denoter.scalar(back, at));
            EXPECT_EQ(exprs.equals(got, want), Truth::yes)
                << text << " written back as " << print(back) << " at c = " << c.text() << ", N = " << n
                << ", x = " << x << ", y = " << y;
          }
        }
      }
    }
  }
}

} // namespace
} // namespace marble::math
