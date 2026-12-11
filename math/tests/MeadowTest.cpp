// Inverses as a meadow (Meadow.cpp): x^a · (1/x)^b reduces per atom in every case, x/x is
// 1 only where x ≠ 0 is proved (range analysis under the scope, or known facts about it), never for a const; and the
// canonical forms evaluate as the formulas do at points where an atom is 0.

#include <map>
#include <string>

#include "FormulaFixture.h"
#include "marble/math/Assignment.h"
#include "marble/math/ExactEval.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

class Meadow : public testing::FormulaFixture {
protected:
  using Point = std::map<std::string, std::int64_t>; // x, y and N
  // The formula's value at the point by the denotation (ExactEval's Denoter, not the canonical form).
  Rational value_at(std::string_view formula, const Point &point) {
    ExactExprs exact{ctx, formulas};
    Names names;
    names.params.emplace("N", Integer(point.at("N")));
    const Denoter::Variables at{{"x", {Integer(point.at("x"))}}, {"y", {Integer(point.at("y"))}}};
    Denoter denoter(exact, names);
    return exact.rational(value_or_fail(denoter.scalar(read(formula), at))).value_or(Rational(-999));
  }
  // The canonical form's value at the point (Context::evaluate, its atoms by the denotation: 1/0 = 0).
  Rational canonical_value_at(std::string_view formula, const Point &point) {
    const PolyId form = value_or_fail(canonical(ctx, formulas, read(formula), scope));
    Assignment values;
    values.set(*ctx.param("N"), Integer(point.at("N")));
    values.set(value_or_fail(ctx.var("x", {})), Integer(point.at("x")));
    values.set(value_or_fail(ctx.var("y", {})), Integer(point.at("y")));
    return value_or_fail(ctx.evaluate(form, values));
  }
};

// Every zero-totalized field's: x^a · (1/x)^b is x^(a−b), (1/x)^(b−a), or the indicator x · (1/x), idempotent; for an
// atom that may be 0 ($x on Range N) and for a const alike.
TEST_F(Meadow, ReductionsPerAtom) {
  EXPECT_TRUE(same("$x * $x / $x", "$x"));
  EXPECT_TRUE(same("$x ^ 3 / ($x * $x)", "$x"));
  EXPECT_TRUE(same("$x / ($x * $x)", "1 / $x"));
  EXPECT_TRUE(same("$x / ($x * $x * $x)", "1 / ($x * $x)"));
  EXPECT_TRUE(same("($x / $x) * ($x / $x)", "$x / $x"));
  EXPECT_TRUE(same("$x * $x / ($x * $x)", "$x / $x"));
  EXPECT_TRUE(same("@c * @c / @c", "@c"));
  EXPECT_TRUE(same("@c / (@c * @c * $y)", "1 / (@c * $y)"));
  EXPECT_TRUE(same("1 / (1 / $x)", "$x"));
  EXPECT_TRUE(same("2 * $x * $y / (4 * $x)", "$y * ($x / $x) / 2"));
  // the indicator is not 1 where the atom may be 0: [x ≠ 0] at x = 0 is 0
  EXPECT_FALSE(same("$x / $x", "1"));
  EXPECT_FALSE(same("@c / @c", "1"));
  EXPECT_FALSE(same("$t / $t", "1"));
  EXPECT_FALSE(same("$x * $x / ($x * $x)", "1"));
}

// x/x = 1 where x ≠ 0 is proved at the quotient: an index ≥ 1 or ≤ −1 by range analysis under the scope, and exp, im,
// π, sqrt of an index ≥ 1, products and powers of them by their form.
TEST_F(Meadow, ProvedNonzeroCancels) {
  EXPECT_EQ(canon("($x + 1) / ($x + 1)"), "1");
  EXPECT_EQ(canon("(N - $x) / (N - $x)"), "1"); // x ≤ N − 1
  EXPECT_EQ(canon("($x - N) / ($x - N)"), "1"); // ≤ −1
  EXPECT_EQ(canon("($t + 2) / ($t + 2)"), "1");
  EXPECT_EQ(canon("exp($x * im) / exp($x * im)"), "1");
  EXPECT_EQ(canon("im / im"), "1");
  EXPECT_EQ(canon("pi / pi"), "1");
  EXPECT_EQ(canon("sqrt($x + 1) / sqrt($x + 1)"), "1");
  EXPECT_EQ(canon("phase($x, N) / phase($x, N)"), "1");
  EXPECT_TRUE(same("$y * ($x + 1) * N / N", "$y * ($x + 1)")); // N ≥ 1 on the domain: its atom cancels
  EXPECT_TRUE(same("$y * N * N / (2 * N * N)", "$y / 2"));
  EXPECT_TRUE(same("exp($y) * $x / exp($y)", "$x"));
  EXPECT_TRUE(same("1 / exp($x)", "exp(-$x)"));
  EXPECT_TRUE(same("1 / im", "-im"));
  // not proved: a sum that may be 0, a const, a table's entry, a log
  EXPECT_NE(canon("($x - $y) / ($x - $y)"), "1");
  EXPECT_NE(canon("@c / @c"), "1");
  EXPECT_NE(canon("log($x + 2) / log($x + 2)"), "1");
  EXPECT_NE(canon("($t - 1) / ($t - 1)"), "1");
}

// A function of the canonical divisor: divisors equal as formulas give equal quotients however they are
// written; and π and im are proved nonzero by their form under a product .
TEST_F(Meadow, EqualDivisorsGiveEqualQuotients) {
  EXPECT_TRUE(same("$x + 1", "$x + 1.0"));
  EXPECT_EQ(canon("($x + 1.0) / ($x + 1.0)"), canon("($x + 1) / ($x + 1)"));
  EXPECT_EQ(canon("($x + 1.0) / ($x + 1.0)"), "1");
  EXPECT_TRUE(same("2.0 * N", "N + N * 1.0"));
  EXPECT_EQ(canon("N / (2.0 * N)"), canon("N / (N + N * 1.0)"));
  EXPECT_EQ(canon("N / (N + N * 1.0)"), "1/2");
  EXPECT_EQ(canon("(N * pi) / (N * pi)"), "1");
  EXPECT_EQ(canon("(N * im) / (N * im)"), "1");
  EXPECT_EQ(canon("(N * exp($x)) / (N * exp($x))"), "1");
  EXPECT_TRUE(same("$y * (2.0 * N) / (N + N * 1.0)", "$y")); // a one-term divisor: its atoms cancel
}

// Whether a divisor is nonzero is asked once under a scope: each later quotient over an equal divisor, whatever its
// numerator and however the divisor is written, costs less than half the first one, whose work holds the question (the
// guard spellings of tests/test_guard_equivalence.py divide every restriction by one kernel). An answer under one scope
// says nothing under another: N - x ≠ 0 for x in Range N, not for x in Range (N + 1).
TEST_F(Meadow, AnEqualDivisorIsProvedNonzeroOnce) {
  const auto work_of = [&](std::string_view formula) {
    const std::uint64_t before = ctx.work_spent();
    EXPECT_NE(canon(formula), "0") << formula;
    return ctx.work_spent() - before;
  };
  const std::uint64_t first = work_of("[$x < $y] / (1 + ($x - $y) ^ 2)");
  ASSERT_GT(first, 0U);
  for (const std::string_view later : {"[$y < $x] / (1 + ($x - $y) ^ 2)", "(1 - [$x <= $y]) / (1 + ($x - $y) ^ 2)",
                                       "($x + 2) / (1 + ($x - $y) ^ 2)", "[$x == $y] / (1 + ($y - $x) ^ 2)"}) {
    EXPECT_LE(2 * work_of(later), first) << later;
  }
  EXPECT_EQ(canon("(N - $x) / (N - $x)"), "1");
  give_extents("x", {testing::read(ctx, "N + 1")});
  EXPECT_NE(ctx.text(value_or_fail(canonical(ctx, formulas, read("(N - $x) / (N - $x)"), scope))), "1");
}

// At points where an atom is 0, the canonical form and the formula agree (item 6: random evaluation with the atoms
// also set to 0): x/x and x²/x at x = 0 are 0, as s/0 = 0 makes them, where a cancellation would give 1 and 0 anyway.
TEST_F(Meadow, AtZeroTheFormsAgree) {
  for (const std::string formula : {"$x / $x", "$x * $x / $x", "($x / $x) * $y", "$y / ($y * $y)",
                                    "($x + $y) / ($x + $y) * 3", "$x * $y / ($x * $y * $y)"}) {
    for (const std::int64_t x : {0, 1, 2}) {
      for (const std::int64_t y : {0, 3}) {
        const std::map<std::string, std::int64_t> point{{"x", x}, {"y", y}, {"N", 5}};
        EXPECT_EQ(value_at(formula, point), canonical_value_at(formula, point))
            << formula << " at x=" << x << " y=" << y;
      }
    }
  }
}

// One-value parts: an index operation whose range on the scope is one value is that
// value, as a proved bracket is: v div N on Range N is 0, so it is no part of one value for index-map extraction.
TEST_F(Meadow, OneValueParts) {
  EXPECT_EQ(canon("$x div N"), "0");
  EXPECT_EQ(canon("$t div 3"), "0");
  EXPECT_EQ(canon("($x + 1) div (N + 1)"), "0");
  EXPECT_EQ(canon("$t >> 2"), "0");
  EXPECT_TRUE(same("[$x div N < $y]", "[0 < $y]"));
  // more than one value, or one the rules do not give (and's range is its operands', (x + N) div N's ends two
  // polynomials): the atom stays
  EXPECT_NE(canon("$x div 2"), "0");
  EXPECT_NE(canon("$t >> 1"), "0");
  EXPECT_NE(canon("$q div 2"), "0");
  EXPECT_NE(canon("$t & 4"), "0");
  EXPECT_NE(canon("($x + N) div N"), "1");
}

} // namespace
} // namespace marble::math
