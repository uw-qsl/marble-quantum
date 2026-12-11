// A report's enclosure "[lo, hi]" (Certify/Facts.h, enclosureText), read as two decimals, holds the two doubles it
// prints, and so the value they enclose: each end is its double's exact value rounded outward (lo down, hi up) to the
// 17 significant digits that tell doubles apart. An end exact in those digits prints as itself, and an end that
// rounding to nearest would print on its safe side keeps that text.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "CertifyVerdictsFixture.h"
#include "Circuit/QasmAngle.h" // decimalValue: a decimal's own value, exactly

namespace marble::certify {
namespace {

using math::Rational;

struct PrintedEnds {
  std::string lower;
  std::string upper;
};

PrintedEnds printedEnds(const std::string &text) {
  const std::size_t comma = text.find(", ");
  EXPECT_TRUE(text.starts_with('[') && text.ends_with(']') && comma != std::string::npos) << text;
  return {.lower = text.substr(1, comma - 1), .upper = text.substr(comma + 2, text.size() - comma - 3)};
}

Rational exactly(double end) {
  const std::optional<Rational> value = Rational::of_double(end);
  EXPECT_TRUE(value.has_value()) << end; // every end here is finite
  return value.value_or(Rational(0));
}

// The ends of [lo, hi] as written: each on its safe side of its double, exactly; less than one unit of the 17th
// significant digit away from it (at most a relative 10^-16: the outward rounding, not merely an outward decimal); and
// the text that rounding to nearest gives wherever that text is on the safe side.
void expectOutwardEnds(double lo, double hi) {
  const std::string text = enclosureText({lo, hi});
  SCOPED_TRACE(std::format("[{:a}, {:a}] written {}", lo, hi, text));
  const PrintedEnds printed = printedEnds(text);
  const Rational lower = circuit::decimalValue(printed.lower);
  const Rational upper = circuit::decimalValue(printed.upper);
  EXPECT_LE(lower, exactly(lo));
  EXPECT_LE(exactly(hi), upper);
  const Rational unit = *Rational::fraction(math::Integer(1), math::Integer(10'000'000'000'000'000)); // 10^-16
  EXPECT_LE(exactly(lo) - lower, unit * math::abs(exactly(lo)));
  EXPECT_LE(upper - exactly(hi), unit * math::abs(exactly(hi)));
  const std::string nearestLower = std::format("{:.17g}", lo);
  if (circuit::decimalValue(nearestLower) <= exactly(lo)) {
    EXPECT_EQ(printed.lower, nearestLower);
  }
  const std::string nearestUpper = std::format("{:.17g}", hi);
  if (circuit::decimalValue(nearestUpper) >= exactly(hi)) {
    EXPECT_EQ(printed.upper, nearestUpper);
  }
}

// The audit's reproducer: 524287/1048576 = 0.49999904632568359375 is one double, and rounding both ends to nearest
// wrote [0.49999904632568359, 0.49999904632568359], below it.
TEST(EnclosureTextTest, AnExactDyadicIsHeldByItsPrintedEnds) {
  const double end = 524287.0 / 1048576.0;
  ASSERT_EQ(exactly(end), *Rational::fraction(math::Integer(524287), math::Integer(1048576)));
  EXPECT_EQ(enclosureText({end, end}), "[0.49999904632568359, 0.4999990463256836]");
  expectOutwardEnds(end, end);
}

// The certificate writes a bound's enclosure so (BoundValues::report), a lower bound's and an upper bound's alike.
TEST(EnclosureTextTest, ABoundsReportedEnclosureHoldsItsValue) {
  testing::Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  const Bound dyadic{
      .value = f.x.number(*Rational::fraction(math::Integer(524287), math::Integer(1048576))), .rule = "", .from = {}};
  for (const bool lower : {true, false}) {
    EXPECT_EQ(values.report(dyadic, false, lower, 10).ball, "[0.49999904632568359, 0.4999990463256836]") << lower;
  }
}

// An end exact in 17 significant digits prints as itself, the shortest way.
TEST(EnclosureTextTest, AnEndExactInTheDigitsPrintsAsItself) {
  EXPECT_EQ(enclosureText({4.0, 4.0}), "[4, 4]");
  EXPECT_EQ(enclosureText({0.5, 0.5}), "[0.5, 0.5]");
  EXPECT_EQ(enclosureText({0.0, 0.0}), "[0, 0]");
  EXPECT_EQ(enclosureText({-0.125, 1e16}), "[-0.125, 10000000000000000]");
  const double twoToTheMinus20 = std::ldexp(1.0, -20); // 9.5367431640625e-07, fourteen digits
  EXPECT_EQ(enclosureText({twoToTheMinus20, twoToTheMinus20}), "[9.5367431640625e-07, 9.5367431640625e-07]");
  EXPECT_EQ(enclosureText({1e17, 1e22}), "[1e+17, 1e+22]");
}

// Negative ends: the lower end's magnitude rounds up, the upper end's down.
TEST(EnclosureTextTest, ANegativeEndRoundsOutward) {
  EXPECT_EQ(enclosureText({-0.1, -0.1}), "[-0.10000000000000001, -0.1]");
  expectOutwardEnds(-0.1, -0.1);
  expectOutwardEnds(-524287.0 / 1048576.0, -1.0 / 3.0);
}

// Ends that differ, as an inexact value's enclosure has: 1/3 between its two neighbouring doubles. The upper double,
// 0.33333333333333337034…, was written to nearest as …37, below it (though above 1/3); its outward end is …38.
TEST(EnclosureTextTest, TwoEndsThatDifferEachRoundOutward) {
  const double below = 1.0 / 3.0; // rounded to nearest: 0.33333333333333331482…
  const double above = std::nextafter(below, 1.0);
  ASSERT_LT(exactly(below), *Rational::fraction(math::Integer(1), math::Integer(3)));
  ASSERT_GT(exactly(above), *Rational::fraction(math::Integer(1), math::Integer(3)));
  EXPECT_EQ(enclosureText({below, above}), "[0.33333333333333331, 0.33333333333333338]");
  expectOutwardEnds(below, above);
}

// The tiniest and the largest doubles, and a decimal written in exponent form that rounded to nearest lies above its
// double (1e23 is 99999999999999991611392).
TEST(EnclosureTextTest, TinyAndHugeEndsRoundOutward) {
  constexpr double tiniest = std::numeric_limits<double>::denorm_min();
  constexpr double largest = std::numeric_limits<double>::max();
  EXPECT_EQ(enclosureText({tiniest, tiniest}), "[4.9406564584124654e-324, 4.9406564584124655e-324]");
  EXPECT_EQ(enclosureText({largest, largest}), "[1.7976931348623157e+308, 1.7976931348623158e+308]");
  EXPECT_EQ(enclosureText({1e23, 1e23}), "[9.9999999999999991e+22, 9.9999999999999992e+22]");
  EXPECT_EQ(enclosureText({-largest, -tiniest}), "[-1.7976931348623158e+308, -4.9406564584124654e-324]");
  for (const double end : {tiniest, largest, 1e23, std::numeric_limits<double>::min(), 1e-300, 1e300}) {
    expectOutwardEnds(end, end);
    expectOutwardEnds(-end, -end);
  }
}

// The class: every normal double next to a power of ten (where the 17th digit's unit changes, and an outward end can
// carry into the next power), and doubles drawn from every bit pattern, subnormal ones too (a fixed engine, the same
// sequence on every platform).
TEST(EnclosureTextTest, EveryEndRoundsOutwardToItsSeventeenthDigit) {
  std::vector<double> ends;
  for (int exponent = std::numeric_limits<double>::min_exponent10;
       exponent <= std::numeric_limits<double>::max_exponent10; ++exponent) {
    const double power = std::stod(std::format("1e{}", exponent));
    ends.insert(ends.end(), {std::nextafter(power, 0.0), power, std::nextafter(power, 2 * power)});
  }
  std::mt19937_64 bits(20261129); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int drawn = 0; drawn < 20000; ++drawn) {
    if (const auto end = std::bit_cast<double>(bits()); std::isfinite(end)) {
      ends.push_back(end);
    }
  }
  for (const double end : ends) {
    expectOutwardEnds(end, end);
  }
}

} // namespace
} // namespace marble::certify
