// Dyadic: exact dyadic values and infinities, each operation checked against exact rational arithmetic.

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/Dyadic.h"

namespace marble::math {
namespace {

constexpr std::uint64_t kMostBits = std::uint64_t{1} << 16U;

Rational frac(std::int64_t p, std::int64_t q) { return *Rational::fraction(Integer(p), Integer(q)); }

Rational scaled(const Rational &q, long shift) {
  return q * (shift < 0 ? *Rational::fraction(Integer(1), power2(static_cast<std::uint64_t>(-shift)))
                        : Rational(power2(static_cast<std::uint64_t>(shift))));
}

std::vector<Rational> samples() {
  std::vector<Rational> out;
  for (const std::int64_t p : {1, -3, 7, 22, -355, 0}) {
    for (const std::int64_t q : {1, 3, 113, 1024}) {
      for (const long shift : {-3000L, -70L, 0L, 70L, 3000L}) {
        out.push_back(scaled(frac(p, q), shift));
      }
    }
  }
  return out;
}

// A ball's ends are exact: they hold the value, are the value where it is dyadic, and are ∓∞ where the ball is not
// finite; ordering the ends orders as the rationals do.
TEST(DyadicTest, ABallsEndsAreExactAndOrderAsTheirValues) {
  for (const Rational &q : samples()) {
    const RealBall ball = RealBall::of(q, 64);
    const Dyadic lo = Dyadic::lower_end(ball);
    const Dyadic hi = Dyadic::upper_end(ball);
    ASSERT_TRUE(lo.rational(kMostBits).has_value());
    EXPECT_LE(*lo.rational(kMostBits), q);
    EXPECT_LE(q, *hi.rational(kMostBits));
    if (q.denominator() == Integer(1) || q.denominator() == power2(q.denominator().bits() - 1)) {
      EXPECT_EQ(lo, hi); // a dyadic value of few bits is held exactly
    }
    for (const Rational &r : samples()) {
      const Dyadic other = Dyadic::lower_end(RealBall::of(r, 64));
      EXPECT_EQ(lo < other, *lo.rational(kMostBits) < *other.rational(kMostBits));
      EXPECT_EQ(lo == other, *lo.rational(kMostBits) == *other.rational(kMostBits));
    }
    EXPECT_LT(Dyadic::negative_infinity(), lo);
    EXPECT_LT(hi, Dyadic::infinity());
  }
  RealBall everything;
  arb_indeterminate(everything.raw());
  EXPECT_EQ(Dyadic::lower_end(everything), Dyadic::negative_infinity());
  EXPECT_EQ(Dyadic::upper_end(everything), Dyadic::infinity());
  EXPECT_FALSE(Dyadic::infinity().rational(kMostBits).has_value());
  EXPECT_FALSE(Dyadic::of(power2(5000)).rational(64).has_value()); // past the bits allowed
}

// A ball whose radius lies far below its midpoint (2^(2^40) about a radius of 2^-10) has ends read at the midpoint's
// bits and 64 more, rounded outward: they hold the ball, and reading them takes no more than those bits (an exact
// midpoint less the radius would take 2^40 of them). RealBall's own ends decline past the bits allowed.
TEST(DyadicTest, EndsFarFromTheirRadiusAreReadInBoundedBits) {
  RealBall ball;
  arb_set_si(ball.raw(), 1);
  arb_mul_2exp_si(ball.raw(), ball.raw(), static_cast<long>(1UL << 40U));
  mag_set_ui_2exp_si(arb_radref(ball.raw()), 1, -10);
  const Dyadic lo = Dyadic::lower_end(ball);
  const Dyadic hi = Dyadic::upper_end(ball);
  EXPECT_LT(lo, hi);
  EXPECT_LT(Dyadic(1), lo);
  const auto hiExponent = hi.exponent();
  ASSERT_TRUE(hiExponent.has_value());
  EXPECT_EQ(*hiExponent, static_cast<long>(1UL << 40U) + 1);
  EXPECT_FALSE(ball.ends(kMostBits).has_value());
  EXPECT_FALSE(ball.greatest_magnitude(kMostBits).has_value());
}

// Sums and products: rounded down at most, rounded up at least the exact result, exact at kExact; integers exact.
TEST(DyadicTest, SumsAndProductsRoundTheWayAsked) {
  using Round = Dyadic::Round;
  for (const Rational &q : samples()) {
    for (const Rational &r : {frac(1, 3), scaled(frac(-5, 7), 90), scaled(frac(9, 11), -200)}) {
      const Dyadic a = Dyadic::upper_end(RealBall::of(q, 64));
      const Dyadic b = Dyadic::lower_end(RealBall::of(r, 64));
      const Rational x = *a.rational(kMostBits);
      const Rational y = *b.rational(kMostBits);
      for (const long bits : {8L, 53L, 128L}) {
        EXPECT_LE(*Dyadic::sum(a, b, bits, Round::down).rational(kMostBits), x + y);
        EXPECT_GE(*Dyadic::sum(a, b, bits, Round::up).rational(kMostBits), x + y);
        EXPECT_LE(*Dyadic::product(a, b, bits, Round::down).rational(kMostBits), x * y)
            << x.text() << " * " << y.text() << " at " << bits << ": "
            << Dyadic::product(a, b, bits, Round::down).rational(kMostBits)->text();
        EXPECT_GE(*Dyadic::product(a, b, bits, Round::up).rational(kMostBits), x * y);
      }
      EXPECT_EQ(*Dyadic::sum(a, b, Dyadic::kExact, Round::down).rational(kMostBits), x + y);
      EXPECT_EQ(*Dyadic::product(a, b, Dyadic::kExact, Round::up).rational(kMostBits), x * y);
      EXPECT_EQ(*(-a).rational(kMostBits), -x);
      EXPECT_LE(*a.rounded(8, Round::down).rational(kMostBits), x);
      EXPECT_GE(*a.rounded(8, Round::up).rational(kMostBits), x);
      EXPECT_EQ(a.rounded(200, Round::up), a); // a value of 64 bits fits
    }
  }
  const Integer big = power2(200) - Integer(1);
  EXPECT_EQ(*Dyadic::of(big).rational(kMostBits), Rational(big));
  EXPECT_EQ(Dyadic::sum(Dyadic::infinity(), Dyadic::negative_infinity(), 53, Round::down), Dyadic::negative_infinity());
  EXPECT_EQ(Dyadic::product(Dyadic(), Dyadic::infinity(), 53, Round::up), Dyadic::infinity());
  EXPECT_EQ(Dyadic::sum(Dyadic::infinity(), Dyadic(5), 53, Round::down), Dyadic::infinity());
}

// The exponent and the leading bits are frexp's and a double's significand's for every double, and an integer's
// bit length and top bits past the doubles (2^100 − 1 keeps its exponent 100, where a double rounds it to 2^100).
TEST(DyadicTest, ExponentAndLeadingBitsAreTheSignificandsOwn) {
  for (const double v : {1.0, 0.75, 3.0, 1e-300, 5e-324, 1.7976931348623157e308, 123456.789, 0.1}) {
    const auto exact = Rational::of_double(v);
    ASSERT_TRUE(exact.has_value());
    const Dyadic d = Dyadic::lower_end(RealBall::of(*exact, 64));
    int exponent = 0;
    const double fraction = std::frexp(v, &exponent);
    ASSERT_TRUE(d.exponent().has_value());
    EXPECT_EQ(*d.exponent(), exponent) << v;
    const auto significand = static_cast<std::uint64_t>(std::ldexp(fraction, 53));
    for (const unsigned bits : {0U, 1U, 7U, 30U, 53U}) {
      EXPECT_EQ(d.leading_bits(bits), bits == 0 ? 0 : significand >> (53 - bits)) << v << " " << bits;
    }
  }
  const Dyadic justBelow = Dyadic::of(power2(100) - Integer(1));
  const auto justBelowExponent = justBelow.exponent();
  ASSERT_TRUE(justBelowExponent.has_value());
  EXPECT_EQ(*justBelowExponent, 100);
  EXPECT_EQ(justBelow.leading_bits(10), (std::uint64_t{1} << 10U) - 1);
  EXPECT_EQ(justBelow.leading_bits(63), (std::uint64_t{1} << 63U) - 1);
  EXPECT_FALSE(Dyadic().exponent().has_value());
  EXPECT_FALSE(Dyadic::infinity().exponent().has_value());
  EXPECT_EQ(Dyadic(-6).sign(), -1);
  EXPECT_TRUE(Dyadic(3).finite());
  EXPECT_FALSE(Dyadic::negative_infinity().finite());
}

} // namespace
} // namespace marble::math
