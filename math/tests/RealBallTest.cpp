// RealBall (marble/math/RealBall.h): each operation's ball holds the exact result of the exact operands (√2·√2 holds 2,
// 1/3 + 2/3 holds 1, a + b√δ holds its value), a ball that excludes 0 has the sign of its points, `within` bounds every
// point, and the operations that have no value decline: a division by a ball that holds 0, the root of a negative ball.

#include <array>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/ComplexBall.h"
#include "marble/math/RealBall.h"

namespace marble::math {
namespace {

constexpr long kBits = 128;

Rational frac(std::int64_t p, std::int64_t q) { return *Rational::fraction(Integer(p), Integer(q)); }

TEST(RealBallTest, ExactResultsLieInTheirBalls) {
  const RealBall two = RealBall::of(Rational(2), kBits);
  const std::optional<RealBall> sqrt2 = two.sqrt(kBits);
  ASSERT_TRUE(sqrt2.has_value());
  const RealBall &root = *sqrt2;
  EXPECT_TRUE(root.mul(root, kBits).sub(two, kBits).within(-100));
  EXPECT_TRUE(RealBall::of(frac(1, 3), kBits)
                  .add(RealBall::of(frac(2, 3), kBits), kBits)
                  .overlaps(RealBall::of(Rational(1), kBits)));
  // 1/3 + (2/3)·√2 against its own pieces
  const RealBall field = RealBall::of(frac(1, 3), frac(2, 3), Integer(2), kBits);
  EXPECT_TRUE(
      field.sub(RealBall::of(frac(1, 3), kBits).add(RealBall::of(frac(2, 3), kBits).mul(root, kBits), kBits), kBits)
          .within(-100));
  EXPECT_NEAR(field.mid(), (1.0 / 3) + ((2.0 / 3) * std::sqrt(2.0)), 1e-15);
}

TEST(RealBallTest, SignsAndBounds) {
  EXPECT_EQ(RealBall::of(frac(-1, 7), kBits).sign(), -1);
  EXPECT_EQ(RealBall::of(frac(1, 7), kBits).sign(), 1);
  EXPECT_FALSE(RealBall::of(Rational(0), kBits).sign().has_value());
  const RealBall tiny = RealBall::of(frac(1, 1048576), kBits);
  EXPECT_TRUE(tiny.within(-20));
  EXPECT_FALSE(tiny.within(-21));
  EXPECT_TRUE(tiny.neg().within(-20)); // |−x| bounded the same
  EXPECT_FALSE(tiny.overlaps(tiny.neg()));
}

TEST(RealBallTest, OperationsWithoutAValueDecline) {
  EXPECT_FALSE(RealBall::of(Rational(1), kBits).div(RealBall::of(Rational(0), kBits), kBits).has_value());
  EXPECT_FALSE(RealBall::of(Rational(-1), kBits).sqrt(kBits).has_value());
  EXPECT_TRUE(RealBall::of(Rational(0), kBits).sqrt(kBits).has_value()); // √0 = 0
  const std::optional<RealBall> q = RealBall::of(Rational(1), kBits).div(RealBall::of(Rational(4), kBits), kBits);
  ASSERT_TRUE(q.has_value());
  EXPECT_TRUE(q->overlaps(RealBall::of(frac(1, 4), kBits)));
}

// a − b·√2 for Pell's a² − 2b² = ±1 near 2^100: the value is ±1/(a + b·√2), about 2^−101, which a sum at 128 bits
// would leave about 0 (its radius relative to a); the ball is relative to the value, its sign the norm's.
TEST(RealBallTest, AQuadraticThatCancelsKeepsItsPrecision) {
  Rational a(1);
  Rational b(1);
  for (int i = 0; i < 78; ++i) { // (a, b) to (a + 2b, a + b): a² − 2b² changes sign
    const Rational next = a + (Rational(2) * b);
    b = a + b;
    a = next;
  }
  const Rational norm = (a * a) - (Rational(2) * b * b);
  ASSERT_TRUE(norm == Rational(1) || norm == Rational(-1));
  const RealBall value = RealBall::of(a, Rational(0) - b, Integer(2), kBits);
  ASSERT_TRUE(value.sign().has_value());
  EXPECT_EQ(*value.sign(), norm.sign());
  EXPECT_TRUE(value.within(-100));
  EXPECT_FALSE(value.within(-103));
  // against ±1/(a + b·√2), computed apart
  const std::optional<RealBall> sum = RealBall::of(Rational(2), kBits).sqrt(kBits);
  ASSERT_TRUE(sum.has_value());
  const std::optional<RealBall> want =
      RealBall::of(norm, kBits).div(RealBall::of(a, kBits).add(RealBall::of(b, kBits).mul(*sum, kBits), kBits), kBits);
  ASSERT_TRUE(want.has_value());
  EXPECT_TRUE(value.sub(*want, kBits).within(-200));
}

// The neighbours of the conjugate form: δ = 1 (Q itself) and δ = 4 (a square: √δ rational), a + b√δ = 0 exactly (the
// norm 0: the ball holds 0, not a decline), a or b 0 (the sum's path), and both signs.
TEST(RealBallTest, QuadraticsOfSquareRadicandsAndZeros) {
  const auto holds = [&](const Rational &a, const Rational &b, std::int64_t delta, const Rational &value) {
    const RealBall ball = RealBall::of(a, b, Integer(delta), kBits);
    EXPECT_TRUE(ball.sub(RealBall::of(value, kBits), kBits).within(-100))
        << a.to_double() << " + " << b.to_double() << "·√" << delta;
  };
  holds(Rational(3), Rational(-2), 1, Rational(1));
  holds(Rational(-3), Rational(2), 1, Rational(-1));
  holds(Rational(5), Rational(-2), 4, Rational(1));
  holds(Rational(2), Rational(-1), 4, Rational(0)); // 2 − √4 = 0 exactly
  holds(frac(1, 3), Rational(0), 7, frac(1, 3));
  const RealBall root = RealBall::of(Rational(0), Rational(-1), Integer(2), kBits); // −√2
  EXPECT_EQ(root.sign(), -1);
  EXPECT_NEAR(root.mid(), -std::sqrt(2.0), 1e-15);
}

// A ball that straddles 0 (1/3 − 1/3 rounded at 64 bits) has a root: the root of its nonnegative part, a ball from 0
// to about √(its radius), not a decline and not a negative point.
TEST(RealBallTest, TheRootOfABallAboutZeroIsOfItsNonnegativePart) {
  const RealBall third = RealBall::of(frac(1, 3), 64);
  const RealBall straddle = third.sub(third, 64);
  ASSERT_FALSE(straddle.sign().has_value());
  const std::optional<RealBall> root = straddle.sqrt(64);
  ASSERT_TRUE(root.has_value());
  EXPECT_TRUE(root->overlaps(RealBall::of(Rational(0), 64)));
  EXPECT_TRUE(root->within(-30));
  EXPECT_FALSE(root->sign().has_value());
  EXPECT_GE(root->mid(), 0.0);
}

// A ball's ends are exact fractions that enclose every point (no double between): of rationals at many scales, the
// ends hold the value and are its own where the ball is exact; |x|'s least and greatest are the ends' magnitudes, the
// least 0 where the ball holds 0; past `mostBits` an end declines.
TEST(RealBallTest, EndsAreExactAndEncloseTheValue) {
  for (const std::int64_t p : {1, -3, 7, 22, -355}) {
    for (const std::int64_t q : {1, 3, 7, 113, 1024}) {
      for (const long shift : {-2000L, -60L, 0L, 60L, 2000L}) {
        const Rational value =
            frac(p, q) * (shift < 0 ? *Rational::fraction(Integer(1), power2(-shift)) : Rational(power2(shift)));
        const RealBall ball = RealBall::of(value, kBits);
        const auto ends = ball.ends(1U << 16U);
        ASSERT_TRUE(ends.has_value()) << p << "/" << q << " 2^" << shift;
        EXPECT_LE(ends->first, value);
        EXPECT_LE(value, ends->second);
        const Rational magnitude = value.sign() < 0 ? -value : value;
        const auto least = ball.least_magnitude(1U << 16U);
        const auto greatest = ball.greatest_magnitude(1U << 16U);
        ASSERT_TRUE(least.has_value());
        ASSERT_TRUE(greatest.has_value());
        EXPECT_LE(*least, magnitude);
        EXPECT_LE(magnitude, *greatest);
        EXPECT_GT(*least, Rational(0)); // a ball of a nonzero rational has its sign
        if (q == 1 || q == 1024) {
          EXPECT_EQ(ends->first, value); // a dyadic value is held exactly
          EXPECT_EQ(ends->second, value);
        }
        if (shift == 2000 || shift == -2000) {
          EXPECT_FALSE(ball.ends(64).has_value()); // past the bits allowed
        }
      }
    }
  }
  const RealBall acrossZero = RealBall::of(frac(-1, 3), kBits).add(RealBall::of(frac(1, 3), kBits), kBits);
  const auto leastAcrossZero = acrossZero.least_magnitude(1U << 16U);
  ASSERT_TRUE(leastAcrossZero.has_value());
  EXPECT_EQ(*leastAcrossZero, Rational(0));
}

// The certified order, an integer inside, π and the half angle: what the double checks they replace read.
TEST(RealBallTest, OrdersIntegersAndAngles) {
  const RealBall third = RealBall::of(frac(1, 3), kBits);
  const RealBall half = RealBall::of(frac(1, 2), kBits);
  EXPECT_TRUE(third.below(half));
  EXPECT_TRUE(half.above(third));
  EXPECT_FALSE(third.below(third));
  EXPECT_FALSE(third.above(third));
  EXPECT_LT(third.compare_mids(half), 0);
  EXPECT_TRUE(RealBall::of(Rational(3), kBits).holds_an_integer());
  EXPECT_FALSE(third.holds_an_integer());
  // π/4 · 3 over π/4 holds 3; its place past an integer holds 0 or 1
  const RealBall quarter = RealBall::pi(kBits).mul_2exp(-2);
  const auto quotient = RealBall::of(Rational(3), kBits).mul(quarter, kBits).div(quarter, kBits);
  ASSERT_TRUE(quotient.has_value());
  const RealBall &threeQuarters = *quotient;
  EXPECT_TRUE(threeQuarters.holds_an_integer());
  EXPECT_TRUE(threeQuarters.past_floor_of_mid(kBits).within(-100) ||
              threeQuarters.past_floor_of_mid(kBits).sub(RealBall::of(Rational(1), kBits), kBits).within(-100));
  // sin and cos of π/6 hold 1/2 and √3/2
  const auto [sine, cosine] = RealBall::pi(kBits).mul(RealBall::of(frac(1, 6), kBits), kBits).sin_cos(kBits);
  EXPECT_TRUE(sine.overlaps(half));
  const auto root = RealBall::of(Rational(3), kBits).sqrt(kBits);
  ASSERT_TRUE(root.has_value());
  const auto halved = root->div(RealBall::of(Rational(2), kBits), kBits);
  ASSERT_TRUE(halved.has_value());
  EXPECT_TRUE(cosine.overlaps(*halved));
  EXPECT_FALSE(sine.overlaps(third));
}

// arccos of a cosine of a rational multiple rπ of π holds rπ, and is narrow: it excludes the neighbouring multiples
// (r ± 1/2^20), at the cosines 1, 1/2, 0, −1/2, −1, √2/2 and (√5 − 1)/4 = cos(2π/5); a ball that is not within
// [−1, 1] (3/2, or one about 1 with a radius) declines.
TEST(RealBallTest, AnArccosHoldsItsExactAngle) {
  const auto multiple = [](const Rational &r) { return RealBall::pi(kBits).mul(RealBall::of(r, kBits), kBits); };
  const std::vector<std::pair<RealBall, Rational>> cases{
      {RealBall::of(Rational(1), kBits), Rational(0)},
      {RealBall::of(frac(1, 2), kBits), frac(1, 3)},
      {RealBall::of(Rational(0), kBits), frac(1, 2)},
      {RealBall::of(frac(-1, 2), kBits), frac(2, 3)},
      {RealBall::of(Rational(-1), kBits), Rational(1)},
      {RealBall::of(Rational(0), frac(1, 2), Integer(2), kBits), frac(1, 4)},
      {RealBall::of(frac(-1, 4), frac(1, 4), Integer(5), kBits), frac(2, 5)}};
  const Rational step = frac(1, 1'048'576); // 2^-20
  for (const auto &[cosine, r] : cases) {
    const std::optional<RealBall> angle = cosine.acos(kBits);
    ASSERT_TRUE(angle.has_value());
    EXPECT_TRUE(angle->overlaps(multiple(r)));
    EXPECT_FALSE(angle->overlaps(multiple(r + step)));
    if (r.sign() > 0) {
      EXPECT_FALSE(angle->overlaps(multiple(r - step)));
    }
  }
  EXPECT_FALSE(RealBall::of(frac(3, 2), kBits).acos(kBits).has_value());
  const std::optional<RealBall> quotient =
      RealBall::of(Rational(1), kBits).add(RealBall::of(frac(1, 3), 8), kBits).div(RealBall::of(frac(4, 3), 8), kBits);
  ASSERT_TRUE(quotient.has_value());
  const RealBall &aboutOne = *quotient; // 1 with the radius of two 8-bit roundings
  ASSERT_TRUE(aboutOne.overlaps(RealBall::of(Rational(1), kBits)) && !aboutOne.within(0)); // it holds 1 and passes it
  EXPECT_FALSE(aboutOne.acos(kBits).has_value());
}

// A complex ball's sum, product, conjugate, quotient by a real ball and squared modulus hold the exact results of
// rational operands (compared part by part with the exact rationals); its centre is a point of it with no radius; an
// indeterminate ball holds everything and orders nothing.
TEST(RealBallTest, ComplexBallsHoldTheirExactResults) {
  const auto ball = [](const Rational &q) { return RealBall::of(q, kBits); };
  const auto holds = [&](const ComplexBall &z, const Rational &re, const Rational &im) {
    return z.real().overlaps(ball(re)) && z.imag().overlaps(ball(im)) && z.real().sub(ball(re), kBits).within(-100) &&
           z.imag().sub(ball(im), kBits).within(-100);
  };
  for (const auto &[a, b, c, d] :
       std::vector<std::array<Rational, 4>>{{frac(1, 3), frac(-2, 7), frac(5, 11), frac(3, 2)},
                                            {Rational(0), Rational(1), Rational(0), Rational(1)},
                                            {frac(-9, 4), Rational(0), frac(1, 1024), frac(-1, 3)}}) {
    const ComplexBall z(ball(a), ball(b));
    const ComplexBall w(ball(c), ball(d));
    EXPECT_TRUE(holds(z.add(w, kBits), a + c, b + d));
    EXPECT_TRUE(holds(z.mul(w, kBits), (a * c) - (b * d), (a * d) + (b * c)));
    EXPECT_TRUE(holds(z.conj(), a, -b));
    EXPECT_TRUE(z.norm_squared(kBits).overlaps(ball((a * a) + (b * b))));
    const std::optional<ComplexBall> third = z.div(ball(Rational(3)), kBits);
    ASSERT_TRUE(third.has_value());
    EXPECT_TRUE(holds(*third, a * frac(1, 3), b * frac(1, 3)));
    const ComplexBall centre = third->centre();
    EXPECT_TRUE(centre.real().overlaps(third->real()) && centre.imag().overlaps(third->imag()));
    EXPECT_TRUE(arb_is_exact(acb_realref(centre.raw())) != 0 && arb_is_exact(acb_imagref(centre.raw())) != 0);
  }
  EXPECT_FALSE(ComplexBall(ball(Rational(1)), ball(Rational(2))).div(ball(Rational(0)), kBits).has_value());
  EXPECT_TRUE(ComplexBall().is_exactly_zero());
  EXPECT_FALSE(ComplexBall(ball(frac(1, 3)), ball(Rational(0))).is_exactly_zero());
  const ComplexBall everything = ComplexBall::indeterminate();
  EXPECT_FALSE(everything.real().finite());
  EXPECT_FALSE(everything.norm_squared(kBits).above(ball(Rational(0))));
}

TEST(RealBallTest, CopiesAndMovesKeepTheirValues) {
  RealBall a = RealBall::of(frac(5, 3), kBits);
  const RealBall copy = a;
  const RealBall moved = std::move(a);
  EXPECT_TRUE(copy.overlaps(moved));
  RealBall assigned;
  assigned = copy;
  EXPECT_TRUE(assigned.overlaps(RealBall::of(frac(5, 3), kBits)));
}

} // namespace
} // namespace marble::math
