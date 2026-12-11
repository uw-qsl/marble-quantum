// Bounds are ordered by their exact values at a size (Certify/Facts.h: strongerAt, pick, dominates), however close two
// values lie: their enclosures order them where those are apart, and the exact order decides where they overlap. No
// tolerance makes two different values alike, and no rounding to a double merges them: 4 − 2^−40 and 4 − 2^−80 are one
// double, 3^700 is past every double, and 3·2^−1100 is below the least one.

#include <gtest/gtest.h>

#include <cstdint>
#include <format>
#include <vector>

#include "CertifyVerdictsFixture.h"

namespace marble::certify {
namespace {

using math::Integer;
using math::Rational;
using math::XId;
using testing::Fixture;

// Positive values of every magnitude, rational and irrational.
std::vector<XId> baseValues(Fixture &f) {
  const XId sqrt2 = f.x.sqrt(f.number(2));
  return {f.number(4), f.x.add(sqrt2, f.number(1)), f.x.pow(f.number(3), f.number(700)),
          f.x.mul(f.number(3), f.x.number(*Rational::fraction(Integer(1), math::power2(1100)))),
          f.x.mul(sqrt2, f.x.number(*Rational::fraction(Integer(1), math::power2(1100))))};
}

// The class: for a base value v, v·(1 + s·2^−k·w) beside v, w = 1 or √3/2 (a difference no rational shows), s = ±1,
// from far apart (k = 4) to nearer than any double tells (k = 200): strongerAt is the exact order of the two values on
// both sides, and dominates says the first is at least the second exactly when it is; two numbers are ordered so
// however close (k = 400). Two values that agree past their 256-bit enclosures (k = 400, not both numbers) and equal
// values in two forms (√2 + √3 and √(5 + 2·√6)) are given no order: neither is stronger, neither stands in for the
// other, and the first is picked.
TEST(ExactOrderTest, TwoBoundsAreOrderedWhereProvedHoweverClose) {
  Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  const XId halfRoot3 = f.x.mul(f.x.number(*Rational::fraction(Integer(1), Integer(2))), f.x.sqrt(f.number(3)));
  const auto bound = [](XId value, const char *rule) { return Bound{.value = value, .rule = rule, .from = {}}; };
  std::size_t cases = 0;
  const std::vector<XId> bases = baseValues(f);
  for (std::size_t i = 0; i < bases.size(); ++i) {
    const XId v = bases[i];
    for (const std::uint64_t k : {4, 20, 34, 40, 53, 60, 100, 200, 400}) {
      for (const XId w : {f.number(1), halfRoot3}) {
        for (const std::int64_t s : {1, -1}) {
          SCOPED_TRACE(std::format("base {}, k = {}, w = {}, s = {}", i, k, w == halfRoot3 ? "√3/2" : "1", s));
          const XId step =
              f.x.mul(f.number(s), f.x.mul(w, f.x.number(*Rational::fraction(Integer(1), math::power2(k)))));
          const XId near = f.x.mul(v, f.x.add(f.number(1), step));
          const Bound a = bound(v, "a base");
          const Bound b = bound(near, "a value near it");
          const std::optional<BoundValue> atA = values.at(a);
          const std::optional<BoundValue> atB = values.at(b);
          ASSERT_TRUE(atA.has_value() && atB.has_value());
          // NOLINTNEXTLINE(bugprone-unchecked-optional-access): both checked by the ASSERT just above
          ASSERT_TRUE(atA->positive && atB->positive);
          const bool aBelow = f.x.less(v, near) == math::Truth::yes; // the exact order, the oracle
          const bool bBelow = f.x.less(near, v) == math::Truth::yes;
          ASSERT_NE(aBelow, bBelow) << "the two values must be decided apart: the test has lost its case";
          if (k == 400 && !(f.x.rational(v) && f.x.rational(near))) { // past the enclosures: no order claimed
            for (const Pick want : {Pick::greatest, Pick::least}) {
              EXPECT_FALSE(strongerAt(values, a, b, want));
              EXPECT_FALSE(strongerAt(values, b, a, want));
            }
            EXPECT_FALSE(dominates(values, a, b));
            EXPECT_FALSE(dominates(values, b, a));
            EXPECT_EQ(pick(values, {a, b}, Pick::greatest), 0U);
            ++cases;
            continue;
          }
          EXPECT_EQ(strongerAt(values, a, b, Pick::greatest), bBelow);
          EXPECT_EQ(strongerAt(values, b, a, Pick::greatest), aBelow);
          EXPECT_EQ(strongerAt(values, a, b, Pick::least), aBelow);
          EXPECT_EQ(strongerAt(values, b, a, Pick::least), bBelow);
          EXPECT_EQ(dominates(values, a, b), bBelow);
          EXPECT_EQ(dominates(values, b, a), aBelow);
          EXPECT_EQ(pick(values, {a, b}, Pick::greatest), aBelow ? 1U : 0U);
          ++cases;
        }
      }
    }
  }
  EXPECT_EQ(cases, 5U * 9U * 2U * 2U);
  const Bound sum = bound(f.x.add(f.x.sqrt(f.number(2)), f.x.sqrt(f.number(3))), "√2 + √3");
  const Bound nested =
      bound(f.x.sqrt(f.x.add(f.number(5), f.x.mul(f.number(2), f.x.sqrt(f.number(6))))), "√(5 + 2·√6)");
  ASSERT_NE(sum.value, nested.value) << "the two forms must be two expressions: the test has lost its case";
  for (const Pick want : {Pick::greatest, Pick::least}) {
    EXPECT_FALSE(strongerAt(values, sum, nested, want));
    EXPECT_FALSE(strongerAt(values, nested, sum, want));
  }
  EXPECT_FALSE(dominates(values, sum, nested));
  EXPECT_FALSE(dominates(values, nested, sum));
}

} // namespace
} // namespace marble::certify
