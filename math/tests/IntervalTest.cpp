// Range analysis: each rule, and the widths.

#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "FormulaFixture.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
using Intervals = testing::FormulaFixture;

TEST_F(Intervals, TheRulesOfL62) {
  const std::vector<std::pair<std::string_view, std::string_view>> kRanges = {
      {"$x", "[0, N - 1]"},
      {"$x + 1", "[1, N]"},
      {"$x - $y", "[-N + 1, N - 1]"},
      {"-$t", "[-2, 0]"},
      {"2 * $x", "[0, 2 * N - 2]"},
      {"($t - 1) * ($t - 2)", "[-2, 2]"},
      {"$x mod 4", "[0, 3]"},
      {"$t mod 4", "[0, 2]"},
      {"$t mod ((2 * n) div 2)", "[0, n - 1]"}, // a divisor read as its canonical form, n (once unknown)
      {"$x div 2", "[0, div(N - 1, 2)]"},
      {"($t - 1) ^ 2", "[0, 1]"},
      {"($t - 1) * ($t - 1)", "[0, 1]"}, // a factor twice is its square: [-1, 1] by the product
      {"($x - $y) * ($x - $y)", "[0, N^2 - 2 * N + 1]"},
      {"($t - 1) * ($t - 1) * ($t - 2)", "[-2, 0]"},
      {"($t - 3) ^ 2", "[1, 9]"},
      {"($t - 1) ^ 3", "[-1, 1]"},
      {"2 ^ $t", "[1, 4]"},
      {"d ^ $t", "[1, d^2]"},
      {"(-1) ^ $x", "[-1, 1]"},
      {"parity($x)", "[0, 1]"},
      {"@vel[$t]", "[-1, 1]"},
      {"@vel[$x] + 2", "[1, 3]"},
      {"($x >> 2) & 1", "[0, 1]"},
      {"sum $k : Range n. ($q >> $k) & 1", "[0, n]"},
      {"$t xor 1", "[0, 3]"},
      {"$q xor 1", "[0, 2^n - 1]"},
      {"1 << $t", "[1, 4]"},
      {"$t >> 1", "[0, 1]"},
      {"$t >> (0 - 2)", "[0, 8]"}, // the other shift by -k (unknown)
      {"(1 << $t) << (0 - 1)", "[0, 2]"},
      {"$t >> (2 ^ n)", "[0, div(2, pow(2, 2^n))]"}, // an end not in parameters, the index power, not misuse
      {"2 ^ (n div 2)", "[pow(2, div(n, 2)), pow(2, div(n, 2))]"},
      {"$x xor $y", "[0, 2 * N - 2]"},      // bits(N) is symbolic: hi_x + hi_y
      {"$x xor $x", "[0, 0]"},              // 0: the formula folds it (Formula.h)
      {"($x xor $y) xor $x", "[0, N - 1]"}, // $y
      {"($x xor $y) xor $t", "[0, 2 * N]"}, // (2 N - 2) + 2
      {"$t xor $t", "[0, 0]"},
      {"$t xor 2", "[0, 3]"},         // widths known: 2^2 - 1 = 3 < 4
      {"$x xor 1", "[0, N]"},         // (N - 1) + 1
      {"($x - 1) xor $y", "unknown"}, // a negative end: not a nonnegative operand
      {"prod $k : Range 3. $k", "unknown"},
      {"$w + 1", "unknown"}, // not in the scope
  };
  for (const auto &[formula, expected] : kRanges) {
    EXPECT_EQ(range(formula), expected) << formula;
  }
}

TEST_F(Intervals, Widths) {
  const auto bits = [&](std::string_view lo, std::string_view hi) {
    const std::optional<PolyId> w = value_or_fail(width(ctx, Interval{.lo = *ctx.parse(lo), .hi = *ctx.parse(hi)}));
    return w.has_value() ? ctx.text(*w) : "unknown";
  };
  EXPECT_EQ(bits("0", "2^n - 1"), "n");
  EXPECT_EQ(bits("0", "2^n"), "n + 1");
  EXPECT_EQ(bits("0", "5"), "3");
  EXPECT_EQ(bits("-4", "3"), "3");
  EXPECT_EQ(bits("0", "2^n + 4"), "unknown"); // 2^a + c with c <= 2^a is not decided for every n >= 0
  EXPECT_EQ(bits("0", "N"), "unknown");
}

// A formula that is an integer by its form has a range whatever its sort (1 / (1 + [k < i]) must be proved
// nonzero, and 1.0 * i, a number power's base, must not hide i's guard); a number that is no integer by its form has
// none.
TEST_F(Intervals, AnIntegralFormulaHasARange) {
  const std::vector<std::pair<std::string_view, std::string_view>> kRanges = {
      {"[$x == 1]", "[0, 1]"},
      {"1 + [$x < 2]", "[1, 2]"},
      {"1.0 * $x", "[0, N - 1]"},
      {"2.0 * [$t < 1] - 1", "[-1, 1]"},
      {"if $x < 1 then 2 else $t", "[0, 2]"},
      {"($x / 2) div 1", "[0, div(N - 1, 2)]"}, // (X / L) div d is X div (L·d)
      {"($x * 3 / 2) div 2", "[0, div(3 * N - 3, 4)]"},
      {"($x / 2) div [$t < 1]", "unknown"}, // a divisor of numbers has no rule
      {"$x xor $t / 2", "[0, N]"},          // the operand's floor, $t / 2 div 1, in [0, 1]
      {"($x, $t).2", "[0, 2]"},             // a tuple's projection: its component's
      {"($x, [$t < 1]).2 + 1", "[1, 2]"},
  };
  for (const auto &[formula, expected] : kRanges) {
    EXPECT_EQ(range(formula), expected) << formula;
  }
  EXPECT_TRUE(integral(formulas, read("[$x == 1] * (2 - [$y < 1])")));
  EXPECT_FALSE(integral(formulas, read("$x / 2")));
  EXPECT_FALSE(integral(formulas, read("1.5 * $x")));
  EXPECT_FALSE(integral(formulas, read("sqrt($x)")));
  for (const std::string_view source : {"$x / 2", "sqrt($x)", "@c", "2.5", "conj(@c)", "conj($x / 2)"}) {
    const std::expected<std::optional<Interval>, Error> r = interval(ctx, formulas, read(source), scope);
    ASSERT_FALSE(r.has_value()) << source;
    EXPECT_EQ(r.error().code, ErrorCode::misuse) << source;
  }
}

// The conjugate of an integer by its form is that integer, a scalar: integral, and with the integer's
// range, alone, pushed through a sum or product, and as an operand of a ring operation of numbers.
TEST_F(Intervals, TheConjugateOfAnIntegralFormulaIsIntegralWithItsRange) {
  const std::vector<std::pair<std::string_view, std::string_view>> kRanges = {
      {"conj($x)", "[0, N - 1]"},
      {"conj($x) + 1", "[1, N]"},
      {"conj($x + 1)", "[1, N]"},
      {"conj($x) - conj($y)", "[-N + 1, N - 1]"},
      {"2 * conj($t) - 1", "[-1, 3]"},
      {"conj($x div 2)", "[0, div(N - 1, 2)]"},
      {"conj($t mod 2) * [$x < 1]", "[0, 1]"},
      {"conj(N)", "[N, N]"},
      {"conj(-3)", "[-3, -3]"},
      {"if $x < 1 then conj($t) else 0.0", "[0, 2]"},
  };
  for (const auto &[formula, expected] : kRanges) {
    EXPECT_TRUE(integral(formulas, read(formula))) << formula;
    EXPECT_EQ(range(formula), expected) << formula;
  }
  EXPECT_TRUE(integral(formulas, read("conj([$x == 1])")));
  for (const char *number : {"conj(@c)", "conj($x / 2)", "conj($x) / 2", "1.5 * conj($x)", "conj(sqrt($x))"}) {
    EXPECT_FALSE(integral(formulas, read(number))) << number;
  }
}

// An Index up to conj is what an Index formula is, an Index's conjugate being a scalar: conj of
// Index formulas under +, −, negation and ·, as conj pushes it (conj(x + 2·y) is conj(x) + 2·conj(y)). A bracket, a
// decimal and a conditional are integers by their forms (integral) but were scalars before, and are no Index up to
// conj.
TEST_F(Intervals, AnIndexUpToConjIsAnIndexWithItsConjugatesKept) {
  for (const char *index : {"$x", "N - 1", "conj($x)", "conj($x) - conj($y)", "3 * conj($x - 2 * $y) + 1",
                            "conj(N - 1 - $x)", "conj($x div 2) * conj($y)", "-conj($t mod 2)", "conj(conj($x) + 1)"}) {
    EXPECT_TRUE(index_up_to_conj(formulas, read(index))) << index;
  }
  for (const char *scalar : {"[$x < 1]", "conj($x) * [$x == 1]", "1.0 * $x", "conj($x) + 1.0",
                             "if $x < 1 then $x else 0", "conj($x) / 2", "conj(@c)", "2.5", "conj($x) ^ 2"}) {
    EXPECT_FALSE(index_up_to_conj(formulas, read(scalar))) << scalar;
  }
}

// A polynomial with whole coefficients in Index formulas is an Index up to conj whose numbers may be whole decimals: a
// decided bracket's value 1.0 in a certificate's entry, a scale written from a scalar's canonical form. A bracket, a
// conditional and a fraction are none.
TEST_F(Intervals, AnIntegerPolynomialHasWholeCoefficients) {
  for (const char *polynomial :
       {"$x", "conj($x) - conj($y)", "2.0 * $x - 1", "conj(N) - 1.0", "-1.0 + N", "(-2) ^ 3 * (2 ^ N - 5) * 1.0"}) {
    EXPECT_TRUE(integer_polynomial(formulas, read(polynomial))) << polynomial;
  }
  for (const char *other :
       {"[$x < 1]", "2.0 * [$x < 1]", "if $x < 1 then $x else 0", "1.5 * $x", "$x / 2", "conj(@c) - 1.0"}) {
    EXPECT_FALSE(integer_polynomial(formulas, read(other))) << other;
  }
}

// A subformula that reads a binder's variable means what that binder gives it, so nothing range analysis learns about
// it under one binder answers for it under another. Each divisor here reads $k only through a guard that Range 1
// decides and the other extent does not: under Range 1 it is a number, under the other it reads $k. The two sums have
// one range in either order, and their value lies in it.
TEST_F(Intervals, ASubformulaUnderTwoBindersIsReadUnderEach) {
  struct Sums {
    std::string_view body;
    std::string_view other;            // the second binder's extent
    std::optional<std::int64_t> value; // the two sums' value, by hand, where they have one
  };
  const std::vector<Sums> kSums = {
      // 2 div 2, then 2 div 2 + 2 div 1
      {.body = "2 div ((1 + [$k < 1]) div 1)", .other = "2", .value = 4},
      // 7 mod 1, then 7 mod 1 + 7 mod 2 + 7 mod 2
      {.body = "7 mod ((2 - [$k < 1]) div 1)", .other = "3", .value = 2},
      // the floor of a quotient: as div
      {.body = "(2 / ((1 + [$k < 1]) div 1)) div 1", .other = "2", .value = 4},
      // 8 div 2, then 8 div 2 twice + 8 div 1 twice
      {.body = "8 div ((1 + [2 * $k < 3]) div 1)", .other = "4", .value = 28},
      // reads $t and N
      {.body = "$t div ((1 + [$k == 0]) div 1)", .other = "N", .value = std::nullopt},
  };
  for (const Sums &each : kSums) {
    const std::string first = std::format("(sum $k : Range 1. {})", each.body);
    const std::string second = std::format("(sum $k : Range {}. {})", each.other, each.body);
    const std::optional<std::int64_t> value = each.value;
    const std::array either = {std::format("{} + {}", first, second), std::format("{} + {}", second, first)};
    EXPECT_EQ(range(either[0]), range(either[1])) << each.body;
    for (const std::string &sums : either) {
      const std::optional<Interval> r = value_or_fail(interval(ctx, formulas, read(sums), scope));
      if (!r.has_value() || !value.has_value()) {
        continue;
      }
      const Rational want(*value);
      const std::optional<Rational> lo = ctx.constant_value(r->lo);
      const std::optional<Rational> hi = ctx.constant_value(r->hi);
      ASSERT_TRUE(lo.has_value() && hi.has_value()) << sums;
      EXPECT_LE(*lo, want) << sums;
      EXPECT_GE(*hi, want) << sums;
    }
  }
}

// The same questions asked of fresh owners in each order, each a call of its own (the Context's memo of canonical
// forms is shared across calls, the range analysis' is a call's): the sum under one binder, then under the other, and
// the reverse; and one inner sum whose divisor reads the outer binder, under outer binders of two extents.
TEST(IntervalsInEitherOrder, FreshOwnersGetTheSameAnswers) {
  const std::vector<std::string_view> kSums = {
      "sum $k : Range 1. 2 div ((1 + [$k < 1]) div 1)",
      "sum $k : Range 2. 2 div ((1 + [$k < 1]) div 1)",
      "sum $j : Range 1. (sum $k : Range 2. 2 div ((1 + [$j < 1]) div 1))",
      "sum $j : Range 2. (sum $k : Range 2. 2 div ((1 + [$j < 1]) div 1))",
  };
  // each formula's range when asked first in a fresh owner
  std::vector<std::string> first;
  for (const std::string_view sum : kSums) {
    Context ctx;
    Formulas formulas;
    const std::optional<Interval> r =
        value_or_fail(interval(ctx, formulas, value_or_fail(parse_formula(formulas, sum))));
    first.push_back(r.has_value() ? ctx.text(r->lo) + ", " + ctx.text(r->hi) : "unknown");
  }
  // then each asked after every other, in both orders, in one owner
  for (std::size_t a = 0; a < kSums.size(); ++a) {
    for (std::size_t b = 0; b < kSums.size(); ++b) {
      Context ctx;
      Formulas formulas;
      for (const std::size_t k : {a, b}) {
        const std::optional<Interval> r =
            value_or_fail(interval(ctx, formulas, value_or_fail(parse_formula(formulas, kSums[k]))));
        EXPECT_EQ(r.has_value() ? ctx.text(r->lo) + ", " + ctx.text(r->hi) : "unknown", first[k])
            << kSums[k] << " after " << kSums[a];
      }
    }
  }
  EXPECT_EQ(first[0], "1, 1");
  EXPECT_EQ(first[2], "2, 2"); // 2 · (2 div 2)
}

} // namespace
} // namespace marble::math
