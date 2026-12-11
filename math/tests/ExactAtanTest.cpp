// arctan and the angle of a nearly real number (ExactExpr.h): arctan folds at 0, ±1/√3, ±1 and
// ±√3; arg z of a value whose angle is far below 1 is twice the arctan of im over |z| + |re|, with a value however
// small (arccos of a ball that holds 1 has none); and nearest() is the rule at the least doubles: the double
// nearest the value, which is 0 where the value lies below half the least subnormal.

#include <cmath>
#include <limits>
#include <numbers>

#include <gtest/gtest.h>

#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactAtanTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  // 2^k as a number
  XId pow2(std::int64_t k) {
    return x.number(k >= 0 ? Rational(power2(static_cast<std::uint64_t>(k)))
                           : *Rational::fraction(Integer(1), power2(static_cast<std::uint64_t>(-k))));
  }
  XId piTimes(std::int64_t p, std::int64_t r) { return x.mul(q(p, r), x.pi()); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactAtanTest, ItsExactValuesFold) {
  EXPECT_EQ(x.atan(n(0)), n(0));
  EXPECT_EQ(x.atan(n(1)), piTimes(1, 4));
  EXPECT_EQ(x.atan(n(-1)), x.neg(piTimes(1, 4)));
  EXPECT_EQ(x.atan(x.sqrt(n(3))), piTimes(1, 3));
  EXPECT_EQ(x.atan(x.quotient(n(1), x.sqrt(n(3)))), piTimes(1, 6));
  EXPECT_EQ(x.atan(x.neg(x.sqrt(n(3)))), x.neg(piTimes(1, 3)));
  const XId two = x.atan(n(2)); // not a rational multiple of π: kept
  EXPECT_NE(x.rotation(two).rotation, Rotation::t);
  const std::optional<double> d = x.nearest(two);
  ASSERT_TRUE(d.has_value());
  EXPECT_NEAR(*d, std::atan(2.0), 1e-15);
}

// arctan's sign is its argument's (a form taken nonnegative for any real argument): a negative
// argument decided by its form, 1 − √2 − √3, and the odd function at both signs.
TEST_F(ExactAtanTest, ItsSignIsItsArguments) {
  const XId negative = x.sub(n(1), x.add(x.sqrt(n(2)), x.sqrt(n(3))));
  EXPECT_EQ(x.less(x.atan(negative), n(0)), Truth::yes);
  EXPECT_EQ(x.less(n(0), x.atan(x.neg(negative))), Truth::yes);
  EXPECT_EQ(x.less(x.atan(q(-1, 7)), n(0)), Truth::yes);
  EXPECT_EQ(x.less(n(0), x.atan(q(1, 7))), Truth::yes);
}

TEST_F(ExactAtanTest, ItsValueIsKnownAtAnyMagnitude) {
  const XId tiny = x.atan(pow2(-3000)); // 2^−3000 less its cube over 3: a ball with a value at any precision
  EXPECT_TRUE(x.evaluable(tiny));
  EXPECT_EQ(x.less(n(0), tiny), Truth::yes);
  EXPECT_EQ(x.less(tiny, pow2(-2999)), Truth::yes);
  const std::optional<double> d = x.nearest(tiny);
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(*d, 0.0); // below half the least subnormal
}

// arg of 1 + i·s, however small s: well defined, positive, and the nearest double decided.
TEST_F(ExactAtanTest, TheAngleOfANearlyRealNumberHasAValue) {
  for (const std::int64_t k : {40, 600, 1000, 1070, 1073, 1074, 1076, 1100, 4000}) {
    const XId z = x.add(n(1), x.mul(x.imag(), pow2(-k)));
    const std::expected<XId, Error> angle = x.real_form(x.arg(z));
    ASSERT_TRUE(angle.has_value()) << k;
    EXPECT_TRUE(x.evaluable(*angle)) << k;
    EXPECT_EQ(x.less(n(0), *angle), Truth::yes) << k;
    const std::optional<double> d = x.nearest(*angle);
    ASSERT_TRUE(d.has_value()) << k << " " << x.text(*angle);
    // arg is s − s³/3 …, which rounds to s itself where s is a double, and to 0 below half the least subnormal
    EXPECT_EQ(*d, k <= 1074 ? std::ldexp(1.0, static_cast<int>(-k)) : 0.0) << k;
  }
}

// At the least doubles: √(2^−2149) = 2^−1074.5 is nearer the least subnormal (2^−1074) than 0; √(2^−2151) =
// 2^−1075.5 is below half of it. Neither is a rational.
TEST_F(ExactAtanTest, NearestIsZeroBelowHalfTheLeastSubnormal) {
  const std::optional<double> nearer = x.nearest(x.sqrt(pow2(-2149)));
  const std::optional<double> below = x.nearest(x.sqrt(pow2(-2151)));
  const std::optional<double> above = x.nearest(x.sqrt(pow2(-2147))); // 2^−1073.5 is 1.41 units: 1
  ASSERT_TRUE(nearer.has_value() && below.has_value() && above.has_value());
  EXPECT_EQ(*nearer, std::numeric_limits<double>::denorm_min());
  EXPECT_EQ(*below, 0.0);
  EXPECT_EQ(*above, std::numeric_limits<double>::denorm_min());
}

} // namespace
} // namespace marble::math
