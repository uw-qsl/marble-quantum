// The arithmetic ExactExprs does as it folds rationals is charged to the meter by the numbers' sizes (Cost.h):
// a sum, a product or a square root of long rationals is charged in steps, apart from the number's building.

#include <gtest/gtest.h>

#include "marble/math/ExactExpr.h"
#include "marble/math/OpenInteger.h"

namespace marble::math {
namespace {

// 2^bits − 1 times an odd number: `bits` bits, and not a perfect power.
Integer long_integer(std::uint64_t bits, std::int64_t salt) {
  Integer v(1);
  for (std::uint64_t i = 0; i < bits / 61; ++i) {
    v = v * Integer(2305843009213693951LL) + Integer(static_cast<std::int64_t>(i) * 7919 + salt);
  }
  return v;
}

class ExactChargeTest : public ::testing::Test {
protected:
  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  // The steps spent while `build` runs.
  template <class F> std::uint64_t spent(F build) {
    const std::uint64_t before = ctx.work_spent();
    build();
    return ctx.work_spent() - before;
  }
};

// Cost.h's model in steps (1,024 operations each): at this size a product of two L-limb numbers is its near-linear
// branch, 6·n·bit_width(n) operations for n = 2L, a sum of integers 2L operations, and splitting a square out of a
// root the trial divisions (1,000 passes over L limbs) and a product.
constexpr std::uint64_t kBits = 200'000;
constexpr std::uint64_t kLimbs = 1 + kBits / 64;
constexpr std::uint64_t kStepOps = 1'024;
constexpr std::uint64_t kProductSteps = 6 * (2 * kLimbs) * 13 / kStepOps; // bit_width(2L) = 13

TEST_F(ExactChargeTest, AProductOfLongRationalsIsCharged) {
  const XId a = x.number(Rational(long_integer(kBits, 1)));
  const XId b = x.number(Rational(long_integer(kBits, 2)));
  const std::uint64_t steps = spent([&] { static_cast<void>(x.mul(a, b)); });
  EXPECT_GE(steps, kProductSteps);
}

TEST_F(ExactChargeTest, ASumOfLongRationalsIsCharged) {
  const XId a = x.number(Rational(long_integer(kBits, 1)));
  const XId b = x.number(Rational(long_integer(kBits, 2)));
  const std::uint64_t steps = spent([&] { static_cast<void>(x.add(a, b)); });
  EXPECT_GE(steps, 2 * kLimbs / kStepOps);
}

TEST_F(ExactChargeTest, ARootOfALongRationalIsCharged) {
  const XId a = x.number(Rational(long_integer(kBits, 3)));
  const std::uint64_t steps = spent([&] { static_cast<void>(x.sqrt(a)); });
  EXPECT_GE(steps, 1000 * kLimbs / kStepOps); // the trial divisions
  // the same at twice the size costs more: the charge follows the numbers, not the operation
  const XId b = x.number(Rational(long_integer(2 * kBits, 4)));
  EXPECT_GT(spent([&] { static_cast<void>(x.sqrt(b)); }), steps);
}

// Small numbers cost what they did: a handful of steps.
TEST_F(ExactChargeTest, SmallNumbersCostLittle) {
  const XId a = x.number(Rational(12345));
  const XId b = x.number(Rational(678));
  EXPECT_LT(spent([&] { static_cast<void>(x.sqrt(x.add(x.mul(a, b), a))); }), 1000U);
}

// A long sum or product is carried out only where the meter takes its charge: once it refuses, the operation has no
// value (its caller reads the refusal), where it was done all the same and for nothing, again for each caller under a
// fresh allowance. An operation within a step is still done, and with room the same product is the number.
TEST_F(ExactChargeTest, ALongOperationTheMeterRefusesIsNotCarriedOut) {
  const Integer a = long_integer(kBits, 1);
  const Integer b = long_integer(kBits, 2);
  const std::optional<Rational> product = x.rational(x.mul(x.number(Rational(a)), x.number(Rational(b))));
  ASSERT_TRUE(product.has_value());
  EXPECT_EQ(product->numerator(), a * b);

  Context tight(Domain(), Budget{.compilation_steps = 1});
  Formulas f;
  ExactExprs y(tight, f);
  const XId left = y.number(Rational(a));
  const XId right = y.number(Rational(b));
  EXPECT_EQ(y.mul(left, right), XId{});
  ASSERT_TRUE(tight.meter_refusal().has_value());
  EXPECT_EQ(y.mul(left, right), XId{}); // and again: nothing is done under the refusal
  EXPECT_EQ(y.add(left, right), XId{});
  EXPECT_EQ(y.rational(y.mul(y.number(Rational(6)), y.number(Rational(7)))), std::optional(Rational(42)));
  EXPECT_EQ(y.rational(y.add(y.number(Rational(6)), y.number(Rational(7)))), std::optional(Rational(13)));
}

// A product of open counts whose long coefficients the meter refuses to fold is no zero: the failure is kept
// (ExactExprs::mul_open returns no expression, which is not the count 0).
TEST_F(ExactChargeTest, ARefusedProductOfOpenCountsIsNoZero) {
  const Integer a = long_integer(kBits, 1);
  const Integer b = long_integer(kBits, 2);
  Context tight(Domain(), Budget{.compilation_steps = 1});
  Formulas f;
  ExactExprs y(tight, f);
  OpenIntegers counts(y);
  // coefficient·base^5000: a multiple of a power kept open, made without folding anything long
  const auto multiple = [&](const Integer &coefficient, std::int64_t base) {
    return counts.of(
        y.mul(y.number(Rational(coefficient)), y.pow_open(y.number(Rational(base)), y.number(Rational(5000)))));
  };
  const std::vector<OpenInteger> factors{multiple(a, 2), multiple(b, 3)};
  ASSERT_FALSE(counts.failure().has_value());
  ASSERT_EQ(factors[0].written(), nullptr);
  ASSERT_EQ(factors[1].written(), nullptr);
  const OpenInteger product = counts.product(factors);
  EXPECT_TRUE(counts.failure().has_value()) << "a refused product read as " << counts.text(product).substr(0, 40);
}

} // namespace
} // namespace marble::math
