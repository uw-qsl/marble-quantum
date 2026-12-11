// Decisions about closed exact expressions (ExactExpr.h, ExactDecide.cpp): yes and no only when proved, by the normal
// forms or by enclosures; unknown otherwise; the conventions kept by the expressions; the principal branches;
// the same answers in two arenas.

#include <array>
#include <cmath>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/ExactValueQueries.h"

namespace marble::math {
namespace {

class ExactDecideTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  XId sqrt(std::int64_t v) { return x.sqrt(n(v)); }
  XId sq(XId a) { return x.mul(a, a); }
  XId pi_times(std::int64_t p, std::int64_t r) { return x.mul(q(p, r), x.pi()); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactDecideTest, RationalsAreDecidedByValue) {
  EXPECT_EQ(x.is_zero(n(0)), Truth::yes);
  EXPECT_EQ(x.is_zero(q(1, 3)), Truth::no);
  EXPECT_EQ(x.less(q(1, 3), q(1, 2)), Truth::yes);
  EXPECT_EQ(x.less(q(1, 2), q(1, 2)), Truth::no);
}

TEST_F(ExactDecideTest, EnclosuresProveInequalities) {
  EXPECT_EQ(x.less(x.pi(), q(22, 7)), Truth::yes);
  EXPECT_EQ(x.equals(sqrt(2), q(141421, 100000)), Truth::no);
  // F1's rungs: σ₁ < the fused sum < the rank-one leaves < the baseline.
  const XId sigma = x.mul(q(1, 32), x.sqrt(x.add(n(17251), x.mul(n(81), sqrt(44457)))));
  const XId fused = x.add(n(1), x.mul(q(81, 32), sqrt(6)));
  const XId rankOne = x.add(x.mul(q(81, 32), sqrt(6)), q(259, 16));
  EXPECT_EQ(x.less(sigma, fused), Truth::yes);
  EXPECT_EQ(x.less(fused, rankOne), Truth::yes);
  EXPECT_EQ(x.less(rankOne, q(355, 4)), Truth::yes);
  EXPECT_EQ(x.less(fused, sigma), Truth::no);
  EXPECT_EQ(x.decimal(sigma, 10), "5.790087099");
  EXPECT_EQ(x.decimal(fused, 10), "7.200270911");
  // arccos(1/3) is no multiple of π/4: the ball separates it from every one near it.
  for (std::int64_t k = 0; k <= 4; ++k) {
    EXPECT_EQ(x.equals(x.acos(q(1, 3)), pi_times(k, 4)), Truth::no) << k;
  }
}

TEST_F(ExactDecideTest, ScaledBoundsRoundOnlyWhereBothEndpointsAgree) {
  const Integer word(1'000'000'000'000'000'000);
  const Integer large = word * word;
  for (const bool negative : {false, true}) {
    const MeterScope pricing(ctx, ScopeKind::pricing, 0);
    const auto rounded = scaled_decimal_from_bounds(ctx, {1.25, 1.25}, negative ? -large : large, 10);
    EXPECT_EQ(rounded, negative ? "-1.250000000e+36" : "1.250000000e+36");
    EXPECT_FALSE(pricing.refusal());
  }
  const MeterScope pricing(ctx, ScopeKind::pricing, 0);
  EXPECT_EQ(scaled_decimal_from_bounds(ctx, {1.23449, 1.23451}, Integer(1), 4), std::nullopt);
  EXPECT_FALSE(pricing.refusal());
}

TEST_F(ExactDecideTest, LargestRootComparisonIncludesRepeatedBoundaryRoots) {
  for (const std::int64_t leadingSign : {-1, 1}) {
    for (const std::int64_t otherRoot : {1, 4}) {
      const std::array coefficients{ctx.constant(Rational(4 * otherRoot * leadingSign)),
                                    ctx.constant(Rational(-(4 + otherRoot) * leadingSign)),
                                    ctx.constant(Rational(leadingSign))};
      const Names names;
      for (const RootBoundary boundary : {RootBoundary::exclusive, RootBoundary::inclusive}) {
        EXPECT_EQ(sqrt_largest_root_bounded_by(x, coefficients, names, n(1), boundary), Truth::no);
        EXPECT_EQ(sqrt_largest_root_bounded_by(x, coefficients, names, n(2), boundary),
                  boundary == RootBoundary::inclusive ? Truth::yes : Truth::no);
        EXPECT_EQ(sqrt_largest_root_bounded_by(x, coefficients, names, n(3), boundary), Truth::yes);
        EXPECT_EQ(sqrt_largest_root_bounded_by(x, coefficients, names, n(-3), boundary), Truth::unknown);
      }
    }
  }
}

// c = scale·√λ, λ the largest root of χ: where c's first enclosure holds a decimal boundary, the boundary over the
// scale is compared with √λ. Here λ = (boundary/scale)² ∓ 10^−40, so c lies 10^−40 or so below or above 1.234567891:
// read against the boundary itself, √λ (2.469 at a scale of 1/2, 0.4115 at 3) would give each the other side.
TEST_F(ExactDecideTest, AScaledRootIsRoundedAgainstItsBoundaryOverTheScale) {
  const Rational boundary = *Rational::fraction(Integer(1'234'567'891), Integer(1'000'000'000));
  Integer tenTo40(1);
  for (int k = 0; k < 40; ++k) {
    tenTo40 = tenTo40 * Integer(10);
  }
  const Rational tiny = *Rational::fraction(Integer(1), tenTo40);
  struct Case {
    Rational scale;
    bool above;
    const char *rounded;
  };
  const Rational half = *Rational::fraction(Integer(1), Integer(2));
  for (const Case &c : {Case{.scale = half, .above = false, .rounded = "1.234567890"},
                        Case{.scale = half, .above = true, .rounded = "1.234567891"},
                        Case{.scale = Rational(3), .above = false, .rounded = "1.234567890"},
                        Case{.scale = Rational(3), .above = true, .rounded = "1.234567891"},
                        Case{.scale = Rational(1), .above = false, .rounded = "1.234567890"}}) {
    const Rational root = boundary * *Rational::fraction(c.scale.denominator(), c.scale.numerator());
    const Rational lambda = c.above ? root * root + tiny : root * root - tiny;
    const std::array coefficients{ctx.constant(-lambda), ctx.constant(Rational(1))};
    const XId value = x.mul(x.number(c.scale), x.sqrt(x.number(lambda)));
    const std::optional<RoundedDecimal> rounded =
        x.rounded_decimal_sqrt_largest_root(value, coefficients, x.number(c.scale), Names{}, 10);
    ASSERT_TRUE(rounded.has_value()) << c.rounded;
    EXPECT_EQ(rounded->text(), c.rounded) << c.scale.text() << (c.above ? " above" : " below");
  }
}

TEST_F(ExactDecideTest, TheRealRootCanBeRoundedThroughAComplexEnclosure) {
  // sin(acos(7/25)) = 24/25. This spelling encloses the zero imaginary part without representing it as a point.
  const XId imaginaryZero = x.mul(x.imag(), x.sub(x.sin(x.acos(q(7, 25))), q(24, 25)));
  const Rational scale = *Rational::fraction(Integer(2), Integer(3));
  for (const Rational &root : {Rational(0), Rational(1), Rational(15), Rational(power2(100))}) {
    const XId direct = x.number(scale * root);
    const XId value = x.add(direct, imaginaryZero);
    const auto zero = ctx.constant(Rational(0));
    const std::array coefficients{zero, zero, ctx.constant(-(root * root)), ctx.constant(Rational(1))};
    const auto expected = x.rounded_decimal(direct, 10, ExactExprs::Round::down);
    const auto rounded = x.rounded_decimal_sqrt_largest_root(value, coefficients, x.number(scale), Names{}, 10);
    ASSERT_TRUE(expected && rounded) << root.text();
    EXPECT_EQ(rounded->text(), expected->text()) << root.text();
  }
}

TEST_F(ExactDecideTest, IdentitiesThatHoldByTheirForm) {
  // Square roots of rationals: c·√d, d free of squares, and √a·√b = √(ab).
  EXPECT_EQ(sqrt(8), x.mul(n(2), sqrt(2)));
  EXPECT_EQ(x.mul(sqrt(2), sqrt(3)), sqrt(6));
  EXPECT_EQ(sq(sqrt(2)), n(2));
  EXPECT_EQ(x.sqrt(q(3, 4)), x.mul(q(1, 2), sqrt(3)));
  EXPECT_EQ(x.quotient(sqrt(8), sqrt(2)), n(2));
  EXPECT_EQ(x.pow(sqrt(2), n(-2)), q(1, 2));
  // √(2^101)² = 2^101, at a size no table could hold.
  XId twoTo101 = n(1);
  for (int k = 0; k < 101; ++k) {
    twoTo101 = x.mul(twoTo101, n(2));
  }
  EXPECT_EQ(sq(x.sqrt(twoTo101)), twoTo101);
  // arccos at its exact values, and reflected: arccos(√t) + arccos(√(1 − t)) = π/2, arccos(a) + arccos(−a) = π.
  EXPECT_EQ(x.acos(q(1, 2)), pi_times(1, 3));
  EXPECT_EQ(x.acos(x.quotient(n(1), sqrt(2))), pi_times(1, 4));
  EXPECT_EQ(x.acos(x.mul(q(1, 2), sqrt(3))), pi_times(1, 6));
  EXPECT_EQ(x.add(x.acos(x.sqrt(q(2, 7))), x.acos(x.sqrt(q(5, 7)))), pi_times(1, 2));
  EXPECT_EQ(x.add(x.acos(q(1, 3)), x.acos(q(-1, 3))), x.pi());
  // Roots of unity: exp(2π·i·k/8), products add their turns, the eighth power is 1, |·| = 1.
  const auto eighth = [&](std::int64_t k) { return x.exp(x.mul(std::vector<XId>{q(2 * k, 8), x.pi(), x.imag()})); };
  EXPECT_EQ(x.mul(eighth(3), eighth(5)), n(1));
  EXPECT_EQ(x.pow(eighth(1), n(8)), n(1));
  EXPECT_EQ(x.pow(eighth(1), n(2)), x.imag());
  EXPECT_EQ(x.abs(eighth(3)), n(1));
  EXPECT_EQ(x.conj(eighth(1)), eighth(7));
  EXPECT_EQ(x.arg(eighth(7)), pi_times(-1, 4)); // in (−π, π]
  EXPECT_EQ(x.arg(n(-3)), x.pi());
  EXPECT_EQ(x.arg(x.mul(n(3), eighth(1))), pi_times(1, 4));
  EXPECT_EQ(x.less(x.arg(x.add(n(1), x.imag())), pi_times(1, 3)), Truth::yes); // π/4, by a ball
}

// Two values whose enclosures are apart are ordered and told apart by them, without their difference; the answers are
// kept, so that asking again builds nothing (selection compares candidates' α pairwise).
TEST_F(ExactDecideTest, ComparisonsByEnclosuresAndKept) {
  const XId a = x.sqrt(x.add(n(15), sqrt(221)));
  const XId b = x.sqrt(x.add(n(16), sqrt(221)));
  EXPECT_EQ(x.less(a, b), Truth::yes);
  EXPECT_EQ(x.less(b, a), Truth::no);
  EXPECT_EQ(x.equals(a, b), Truth::no);
  const std::size_t nodes = x.size();
  EXPECT_EQ(x.less(a, b), Truth::yes);
  EXPECT_EQ(x.equals(b, a), Truth::no);
  EXPECT_EQ(x.size(), nodes); // decided again from the memo: no node built
  // equal values: decided by their forms, and an order not proved where they are equal
  EXPECT_EQ(x.equals(x.mul(n(2), a), x.sqrt(x.add(n(60), x.mul(n(4), sqrt(221))))), Truth::yes);
  EXPECT_EQ(x.less(x.mul(n(2), a), x.sqrt(x.add(n(60), x.mul(n(4), sqrt(221))))), Truth::no);
  const std::optional<RealBall> ball = x.real_ball(a);
  ASSERT_TRUE(ball.has_value());
  const auto ends = ball->ends(std::uint64_t{1} << 20U);
  ASSERT_TRUE(ends.has_value());
  EXPECT_LE(ends->first, *Rational::fraction(Integer(546499), Integer(100000)));
  EXPECT_GE(ends->second, *Rational::fraction(Integer(546498), Integer(100000)));
  EXPECT_LT(ends->second - ends->first, *Rational::fraction(Integer(1), power2(40)));
  EXPECT_FALSE(x.real_ball(x.imag()).has_value()); // not real by its form
}

// A value's ball (real_ball) has exact ends that enclose it, decided exactly, at every magnitude: a value below the
// doubles' range (2^-1100 · √2) has a positive lower end, and one past it (10^400 + √2) has a ball and exact ends.
TEST_F(ExactDecideTest, AValuesBallHasExactEndsAtEveryMagnitude) {
  const auto check = [&](XId v) {
    const std::optional<RealBall> ball = x.real_ball(v);
    ASSERT_TRUE(ball.has_value());
    const auto ends = ball->ends(1U << 20U);
    ASSERT_TRUE(ends.has_value());
    EXPECT_EQ(x.less(x.number(ends->first), v), ends->first == ends->second ? Truth::no : Truth::yes);
    EXPECT_NE(x.less(v, x.number(ends->first)), Truth::yes);
    EXPECT_NE(x.less(x.number(ends->second), v), Truth::yes);
  };
  check(sqrt(2));
  check(x.add(n(1), sqrt(3)));
  check(x.mul(n(-7), sqrt(5)));
  check(x.number(*Rational::fraction(Integer(1), Integer(3))));
  const XId tiny = x.mul(x.number(*Rational::fraction(Integer(1), power2(1100))), sqrt(2));
  check(tiny);
  const auto tinyBall = x.real_ball(tiny);
  ASSERT_TRUE(tinyBall.has_value());
  const auto tinyEnds = tinyBall->ends(1U << 20U);
  ASSERT_TRUE(tinyEnds.has_value());
  EXPECT_GT(tinyEnds->first, Rational(0));
  check(x.add(x.number(Rational(*Integer::from_decimal("1" + std::string(400, '0')))), sqrt(2)));
  EXPECT_FALSE(x.real_ball(x.imag()).has_value()); // not real by its form
}

// A quotient's ball (ratio_ball) holds a / b, decided exactly at its exact ends, and exists for two values past the
// doubles' range (8^1024 + √2 over 8^1024); a complex ball's parts hold the value's real and imaginary parts, and
// approx reads their midpoints.
TEST_F(ExactDecideTest, AQuotientsAndAComplexValuesBallsHoldTheirValues) {
  const XId huge = x.pow_open(n(8), n(1024));
  const std::vector<std::pair<XId, XId>> pairs = {{sqrt(2), sqrt(3)},
                                                  {n(-5), x.add(n(1), sqrt(7))},
                                                  {x.number(*Rational::fraction(Integer(1), Integer(3))), n(7)},
                                                  {x.add(huge, sqrt(2)), huge}};
  for (const auto &[a, b] : pairs) {
    const std::optional<RealBall> ball = x.ratio_ball(a, b);
    ASSERT_TRUE(ball.has_value());
    const auto ends = ball->ends(1U << 20U);
    ASSERT_TRUE(ends.has_value());
    const XId ratio = x.quotient(a, b);
    EXPECT_NE(x.less(ratio, x.number(ends->first)), Truth::yes);
    EXPECT_NE(x.less(x.number(ends->second), ratio), Truth::yes);
  }
  EXPECT_FALSE(x.ratio_ball(x.imag(), n(2)).has_value()); // not real by its form
  const XId z = x.add(x.number(*Rational::fraction(Integer(1), Integer(3))), x.mul(sqrt(3), x.imag()));
  const auto parts = x.complex_ball(z);
  ASSERT_TRUE(parts.has_value());
  EXPECT_TRUE(parts->first.overlaps(RealBall::of(*Rational::fraction(Integer(1), Integer(3)), 256)));
  const auto root = RealBall::of(Rational(3), 256).sqrt(256);
  ASSERT_TRUE(root.has_value());
  EXPECT_TRUE(parts->second.overlaps(*root));
  EXPECT_FALSE(parts->second.overlaps(RealBall::of(Rational(0), 256)));
  EXPECT_EQ(x.approx(z), std::complex<double>(parts->first.mid(), parts->second.mid()));
}

// An ill-conditioned value's enclosure: √(10^60 + 1) − 10^30 ≈ 5·10^−31 cancels thirty digits, so at the first
// precision its ball holds 0 and its reciprocal's is not finite; the real ball is the first finite one.
TEST_F(ExactDecideTest, ARealBallRefinesAnIllConditionedValue) {
  const Integer tenTo30 = *math::Integer::from_decimal("1000000000000000000000000000000");
  const XId big = x.number(Rational(tenTo30));
  const XId gap = x.sub(x.sqrt(x.add(x.mul(big, big), n(1))), big);
  const XId reciprocal = x.quotient(n(1), gap); // √(10^60 + 1) + 10^30 ≈ 2·10^30
  const auto endsOf = [&](XId v) {
    const std::optional<RealBall> ball = x.real_ball(v);
    return ball ? ball->ends(std::uint64_t{1} << 20U) : std::nullopt;
  };
  const auto b = endsOf(reciprocal);
  ASSERT_TRUE(b.has_value());
  EXPECT_LE(b->first, Rational(Integer(2) * tenTo30));
  EXPECT_GE(b->second, Rational(Integer(2) * tenTo30));
  EXPECT_LT(b->second - b->first, Rational(*math::Integer::from_decimal("1000000000000000000"))); // relative 10^−12
  const auto g = endsOf(gap);
  ASSERT_TRUE(g.has_value());
  const Rational half = *Rational::fraction(Integer(1), Integer(2) * tenTo30); // 5·10^−31
  EXPECT_LE(g->first, half);
  EXPECT_GE(g->second, half);
  // a value that is 0 though no form proves it: every ball holds 0, and it has no sign
  const XId seventh = x.mul(q(1, 7), x.pi());
  const XId zero =
      x.sub(x.add(q(1, 2), x.cos(x.mul(n(2), seventh))), x.add(x.cos(x.mul(n(3), seventh)), x.cos(seventh)));
  const auto z = endsOf(zero);
  ASSERT_TRUE(z.has_value());
  EXPECT_LE(z->first, Rational(0));
  EXPECT_GE(z->second, Rational(0));
  EXPECT_LT(z->second - z->first, *Rational::fraction(Integer(1), power2(50)));
}

TEST_F(ExactDecideTest, TheConventionsAreTheExpressions) {
  const XId zero = x.sub(sq(sqrt(2)), n(2)); // 0 by the normal forms
  EXPECT_EQ(zero, n(0));
  const XId one = x.quotient(sqrt(3), sqrt(3));
  EXPECT_EQ(one, n(1));
  EXPECT_EQ(x.quotient(n(1), zero), n(0)); // 1 / 0 = 0
  EXPECT_EQ(x.log(zero), n(0));            // log 0 = 0
  EXPECT_EQ(x.pow(zero, n(-3)), n(0));     // 0^-3 = 1/0 = 0
  EXPECT_EQ(x.pow(zero, n(0)), n(1));      // 0^0 = 1
  // A divisor 0 by distribution only, which the zero question decides by its expansion: its quotient is a / 0 = 0.
  std::vector<XId> as;
  std::vector<XId> bs;
  for (std::int64_t k = 2; k < 12; ++k) {
    as.push_back(x.acos(q(1, 2 * k + 1)));
    bs.push_back(x.acos(q(1, 2 * k + 2)));
  }
  const XId a = x.add(as);
  const XId b = x.add(bs);
  const XId distributed = x.sub(x.mul(x.add(a, b), x.sub(a, b)), x.sub(sq(a), sq(b)));
  EXPECT_EQ(x.is_zero(distributed), Truth::yes);
  EXPECT_EQ(x.is_zero(x.quotient(n(1), distributed)), Truth::yes);
  // A divisor no form decides (2·arccos(3/5) = arccos(−7/25), true, and no procedure reads it: WhatNothingProvesStays-
  // Unknown): its quotient's value is left open, never taken as a / 0 or as a / b.
  const XId open = x.sub(x.mul(n(2), x.acos(q(3, 5))), x.acos(q(-7, 25)));
  EXPECT_EQ(x.is_zero(open), Truth::unknown);
  EXPECT_EQ(x.is_zero(x.quotient(n(1), open)), Truth::unknown);
}

TEST_F(ExactDecideTest, PrincipalBranchesAsTheDenotationTakesThem) {
  EXPECT_EQ(sqrt(-1), x.imag()); // sqrt(−1) = i
  EXPECT_EQ(sqrt(-4), x.mul(n(2), x.imag()));
  EXPECT_EQ(x.equals(x.log(n(-1)), x.mul(x.pi(), x.imag())), Truth::yes); // log(−1) = iπ, folded as it is built
  EXPECT_EQ(x.decimal(x.log(n(-1)), 6), "0 + 3.14159*I");
  EXPECT_EQ(x.is_real(sqrt(-1)), Truth::no);
  EXPECT_EQ(x.is_real(x.acos(q(1, 3))), Truth::yes);
}

// An angle of whole turns exactly, which no precision separates from its neighbours, decided by e^(iθ) = 1 in qqbar
// and its ball within half a turn. arccos(1/3) − π/4 − ½·arccos(4√2/9) is 0 (cos(arccos(1/3) − π/4) = (4 + √2)/6,
// whose square is (9 + 4√2)/18 = cos²(½·arccos(4√2/9)); an angle of the loader of i² − 7i + 3 on Range 8);
// 2·arctan(1/2) − arctan(4/3) is 0 (the double angle's tangent is 4/3); the first plus 2π is one turn; and its
// neighbours, a hair or another argument away, and π itself (half a turn) are none. This decides the angle a file
// writes, not is_zero, so selection's counts are decided by balls and forms alone.
TEST_F(ExactDecideTest, WholeTurnsAreDecidedByTheirTurn) {
  const XId third = x.acos(q(1, 3));
  const XId half = x.mul(q(1, 2), x.acos(x.mul(q(4, 9), x.sqrt(n(2)))));
  const XId zero = x.sub(x.sub(third, x.mul(q(1, 4), x.pi())), half);
  EXPECT_EQ(x.whole_turns(zero), std::optional(Integer(0)));
  EXPECT_EQ(x.whole_turns(x.sub(x.mul(n(2), x.atan(q(1, 2))), x.atan(q(4, 3)))), std::optional(Integer(0)));
  EXPECT_EQ(x.whole_turns(x.add(zero, x.mul(n(2), x.pi()))), std::optional(Integer(1)));
  EXPECT_EQ(x.whole_turns(x.add(zero, q(1, 1000000000000))), std::nullopt);
  EXPECT_EQ(x.whole_turns(x.sub(x.sub(third, x.mul(q(1, 4), x.pi())), x.mul(q(1, 2), x.acos(q(4, 9))))), std::nullopt);
  EXPECT_EQ(x.whole_turns(x.pi()), std::nullopt); // half a turn
  EXPECT_EQ(x.is_zero(zero), Truth::unknown);     // is_zero itself asks no such question
}

// Whether an angle of π and arccos, arctan and arg of algebraic values is a rational multiple of π, and which, is
// decided exactly (tests/test_exact_pi_multiples.py holds the class to mpmath): −5π/192 + ⅛·arctan(t) with t the nested
// radical tan(5π/24) a loader wrote is 0, which no ball shows, so the angle's sign and
// turn are decided and its rotation is a Clifford one; 4·arctan(1/5) − arctan(1/239) is π/4 (Machin); arg(1 + i√3)
// − π/3 + ½·arccos(1/2) is π/6; and arctan(1/2), arccos(1/3) and ½·arctan(2) − π/4 are proved none, by e^(i·Σnφ), a
// root of unity exactly when the angle is in πQ.
TEST_F(ExactDecideTest, AnAngleInPiQIsDecidedExactly) {
  const XId a = x.add(n(1), x.mul(q(1, 2), sqrt(3)));
  const XId b = x.add(q(1, 2), x.mul(q(1, 2), x.sqrt(x.add(n(1), x.mul(n(4), sq(a))))));
  const XId witness = x.add(pi_times(-5, 192), x.mul(q(1, 8), x.atan(x.quotient(a, b))));
  const ExactExprs::PiMultiple zero = x.pi_multiple_of(witness);
  EXPECT_EQ(zero.holds, Truth::yes);
  EXPECT_EQ(zero.multiple, Rational(0));
  EXPECT_EQ(x.rotation(witness).rotation, Rotation::clifford);
  const auto reduced = x.reduce_angle(witness, true);
  ASSERT_TRUE(reduced.has_value()) << reduced.error();
  EXPECT_EQ(reduced->pi_multiple, std::optional(Rational(0)));
  const ExactExprs::PiMultiple machin = x.pi_multiple_of(x.sub(x.mul(n(4), x.atan(q(1, 5))), x.atan(q(1, 239))));
  EXPECT_EQ(machin.holds, Truth::yes);
  EXPECT_EQ(machin.multiple, *Rational::fraction(Integer(1), Integer(4)));
  const XId argument = x.arg(x.add(n(1), x.mul(x.imag(), sqrt(3))));
  const ExactExprs::PiMultiple sixth =
      x.pi_multiple_of(x.add(x.sub(argument, pi_times(1, 3)), x.mul(q(1, 2), x.acos(q(1, 2)))));
  EXPECT_EQ(sixth.holds, Truth::yes);
  EXPECT_EQ(sixth.multiple, *Rational::fraction(Integer(1), Integer(6)));
  EXPECT_EQ(x.pi_multiple_of(x.atan(q(1, 2))).holds, Truth::no);
  EXPECT_EQ(x.pi_multiple_of(x.acos(q(1, 3))).holds, Truth::no);
  EXPECT_EQ(x.pi_multiple_of(x.sub(x.mul(q(1, 2), x.atan(n(2))), pi_times(1, 4))).holds, Truth::no);
}

// The integers an enclosure lies between cost its precision, never the distance between its midpoint's and its
// radius's exponents. Arb encloses 1/2 − arctan(e^(−2^k)) as [1/2 ± r] with its midpoint exactly 1/2 and r about
// 2^(−1.44·2^k), so its exact ends have about 1.44·2^k bits: at k = 67 FLINT ended the process asking for 2^60 bytes
// (in a circuit's angle). Its floor, a division and a modulus by an integer, its whole turns, its quarter
// turns and its ⌈log₂⌉ answer as 1/2's do, on both sides of 1/2, and their work is flat in k.
TEST_F(ExactDecideTest, TheIntegersAroundAnEnclosureCostItsPrecision) {
  const auto answers = [](ExactExprs &y, std::uint64_t k) {
    const XId half = y.number(*Rational::fraction(Integer(1), Integer(2)));
    const XId vanishing = y.atan(y.pow_open(y.exp(y.number(Rational(-1))), y.number(Rational(power2(k)))));
    const XId above = y.add(half, vanishing);
    const XId below = y.sub(half, vanishing);
    EXPECT_EQ(y.floor_of(above), std::optional(Integer(0))) << k;
    EXPECT_EQ(y.floor_of(below), std::optional(Integer(0))) << k;
    EXPECT_EQ(y.floor_of(y.add(y.number(Rational(3)), above)), std::optional(Integer(3))) << k;
    EXPECT_EQ(y.floor_of(y.neg(below)), std::optional(Integer(-1))) << k;
    EXPECT_EQ(testing::value_or_fail(floor_of_real(
                  y, y.quotient(y.add(y.number(Rational(4)), below), y.number(Rational(2))), Powers::open)),
              Integer(2))
        << k;
    EXPECT_EQ(y.floor_of(y.mod(above, y.number(Rational(1)))), std::optional(Integer(0))) << k;
    EXPECT_EQ(y.whole_turns(y.mul(y.pi(), below)), std::nullopt) << k; // a quarter of a turn, less a hair
    EXPECT_EQ(y.rotation(y.mul(y.pi(), below)).rotation, Rotation::r) << k;
    EXPECT_EQ(y.ceil_log2(y.add(y.number(Rational(3)), below)), std::optional(Integer(2))) << k;
  };
  const auto work = [&](std::uint64_t k) {
    return testing::work_of([&](Context &fresh) {
      Formulas f;
      ExactExprs y(fresh, f);
      answers(y, k);
    });
  };
  const std::uint64_t at20 = work(20);
  EXPECT_LE(work(67), 2 * at20) << at20;
  EXPECT_LE(work(100), 2 * at20) << at20;
}

TEST_F(ExactDecideTest, WhatNothingProvesStaysUnknown) {
  // 2·arccos(3/5) = arccos(−7/25): true, and no ball separates either side from the other, so it stays unknown (only
  // an angle a file writes is asked its turn: WholeTurnsAreDecidedByTheirTurn). (√2 + √3)² = 5 + 2√6: the square roots'
  // form decides it (ExactRadicals.cpp).
  EXPECT_EQ(x.equals(x.mul(n(2), x.acos(q(3, 5))), x.acos(q(-7, 25))), Truth::unknown);
  EXPECT_EQ(x.equals(sq(x.add(sqrt(2), sqrt(3))), x.add(n(5), x.mul(n(2), sqrt(6)))), Truth::yes);
  // A ball still decides what is not near: (√2 + √3)² < 10.
  EXPECT_EQ(x.less(sq(x.add(sqrt(2), sqrt(3))), n(10)), Truth::yes);
}

// (s²)^K − s^(2K), s the sum of eight square roots: 0, decided by the radicals' form at a small K; at K = 10^5 its
// squarings' products are large. They are charged to the
// radicals' account: past it, the form is no answer (unknown, or the procedures after it), never a wrong one.
TEST_F(ExactDecideTest, TheRadicalsFormIsCharged) {
  std::vector<XId> roots;
  for (const int p : {2, 3, 5, 7, 11, 13, 17, 19}) {
    roots.push_back(sqrt(p));
  }
  const XId s = x.add(roots);
  for (const std::int64_t k : {3, 100'000}) {
    const XId gap = x.sub(x.pow(sq(s), n(k)), x.pow(s, n(2 * k)));
    const Truth zero = x.is_zero(gap);
    EXPECT_NE(zero, Truth::no) << k;
    if (k == 3) {
      EXPECT_EQ(zero, Truth::yes);
    }
  }
}

TEST_F(ExactDecideTest, TheSameAnswersInTwoArenas) {
  Context other;
  Formulas otherFormulas;
  ExactExprs y{other, otherFormulas};
  const auto build = [](ExactExprs &e) {
    return e.mul(
        e.number(*Rational::fraction(Integer(1), Integer(32))),
        e.sqrt(e.add(e.number(Rational(17251)), e.mul(e.number(Rational(81)), e.sqrt(e.number(Rational(44457)))))));
  };
  EXPECT_EQ(x.decimal(build(x), 30), y.decimal(build(y), 30));
  EXPECT_EQ(x.text(build(x)), y.text(build(y)));
}

TEST_F(ExactDecideTest, DecimalRoundingIsCertifiedAtMidpointsAndDirectedBoundaries) {
  for (const int digits : {2, 10, 20}) {
    Integer scale(1);
    for (int place = 1; place < digits; ++place) {
      scale *= Integer(10);
    }
    const Rational unit = *Rational::fraction(Integer(1), scale);
    for (const int bits : {100, 2000, 10000}) {
      const XId tiny = x.pow(n(2), n(-bits));
      for (const int sign : {-1, 1}) {
        for (const int side : {-1, 0, 1}) {
          const XId magnitude =
              x.add(x.number(Rational(1) + unit * *Rational::fraction(Integer(1), Integer(2))), x.mul(n(side), tiny));
          const XId value = x.mul(n(sign), magnitude);
          for (const int direction : {-1, 0, 1}) {
            SCOPED_TRACE(
                std::format("digits={}, bits={}, sign={}, side={}, direction={}", digits, bits, sign, side, direction));
            const bool larger = direction == 0 ? side > 0 : direction == sign;
            const Rational expected = Rational(sign) * (Rational(1) + (larger ? unit : Rational(0)));
            const std::string text =
                direction == 0
                    ? x.decimal(value, digits)
                    : x.decimal(value, digits, direction < 0 ? ExactExprs::Round::down : ExactExprs::Round::up);
            EXPECT_NE(text, "unknown");
            if (text != "unknown") {
              // ExactExprs::parse reads expressions, not decimal literals. Read this fixed-point spelling as a
              // rational directly; the test's magnitudes are between 1 and 2.
              const std::size_t point = text.find('.');
              ASSERT_NE(point, std::string::npos) << text;
              std::string coefficient = text;
              coefficient.erase(point, 1);
              const auto numerator = Integer::from_decimal(coefficient);
              const auto denominator = pow(Integer(10), text.size() - point - 1, ctx.budget());
              ASSERT_TRUE(numerator.has_value() && denominator.has_value()) << text;
              EXPECT_EQ(*Rational::fraction(*numerator, *denominator), expected) << text;
            }
          }
        }
      }
    }
  }
  // Just below a power of ten: directed rounding must use the finer grid below the carry.
  EXPECT_EQ(x.decimal(q(99999, 10000), 3, ExactExprs::Round::down), "9.99");
  EXPECT_EQ(x.decimal(q(-99999, 10000), 3, ExactExprs::Round::up), "-9.99");
}

TEST_F(ExactDecideTest, DecimalCancellationNeverDiscardsItsUncertainty) {
  for (const int bits : {100, 1000, 2000, 10000}) {
    const XId large = x.pow(n(2), n(bits));
    const XId gap = x.sub(x.sqrt(x.add(x.mul(large, large), x.mul(n(100), large))), large);
    for (const int sign : {-1, 1}) {
      const std::string text = x.decimal(x.mul(n(sign), gap), 10);
      EXPECT_EQ(text, sign > 0 ? "50.00000000" : "-50.00000000") << bits;
    }
    const std::string complex = x.decimal(x.add(gap, x.mul(n(3), x.imag())), 10);
    EXPECT_EQ(complex, "50.00000000 + 3.000000000*I") << bits;
  }
}

TEST_F(ExactDecideTest, DecimalBoundariesAreComparedExactly) {
  // This is exactly 1, proved by the square-root tower, but its balls straddle 1 at every precision.
  const XId one = x.sub(x.sqrt(x.add(n(3), x.mul(n(2), sqrt(2)))), sqrt(2));
  ASSERT_FALSE(x.rational(one).has_value());
  for (const int bits : {100, 10000}) {
    const XId tiny = x.pow(n(2), n(-bits));
    for (const int sign : {-1, 1}) {
      for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
        for (const Rational &boundary : {*Rational::fraction(Integer(5), Integer(4)),
                                         *Rational::fraction(Integer(27), Integer(20)), Rational(10)}) {
          // Two midpoint parities and a power-of-ten carry, in both signs and all directions.
          for (const int side : {-1, 0, 1}) {
            SCOPED_TRACE(std::format("bits={}, sign={}, boundary={}, side={}, direction={}", bits, sign,
                                     boundary.text(), side, static_cast<int>(way)));
            const XId value = x.mul(n(sign), x.add(x.mul(x.number(boundary), one), x.mul(n(side), tiny)));
            const Rational offset = *Rational::fraction(Integer(side), *pow(Integer(2), bits, ctx.budget()));
            const std::string expected = x.decimal(x.number(Rational(sign) * (boundary + offset)), 2, way);
            EXPECT_NE(expected, "unknown");
            EXPECT_EQ(x.decimal(value, 2, way), expected);
          }
        }
      }
    }
  }
}

TEST_F(ExactDecideTest, DecimalBoundariesOfAlgebraicCosines) {
  // cos(arccos(-9/16)/3) = 3/4: 4(3/4)^3 - 3(3/4) = -9/16 and arccos(3/4) lies in [0, pi/3].
  const XId one = x.mul(q(4, 3), x.cos(x.mul(q(1, 3), x.acos(q(-9, 16)))));
  for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
    EXPECT_EQ(x.decimal(one, 10, way), "1.000000000");
    EXPECT_EQ(x.decimal(x.sub(one, n(1)), 10, way), "0");
  }
  RecordProperty("boundary_steps", std::to_string(ctx.work_spent()));
}

TEST_F(ExactDecideTest, DecimalBoundariesOfExponentials) {
  // exp(t)/sqrt(exp(2t)) is 1 for real t. Squaring its factors uses the existing product forms to prove it;
  // refining an enclosure cannot. A modest work scope makes an unavailable exact comparison fail promptly.
  for (const int numerator : {1, 3, 7}) {
    const XId one = x.quotient(x.exp(q(numerator, 10)), x.sqrt(x.exp(q(numerator, 5))));
    for (const Rational &coefficient : {Rational(1), *Rational::fraction(Integer(5), Integer(4)), Rational(10)}) {
      for (const int sign : {-1, 1}) {
        const XId factor = x.number(Rational(sign) * coefficient);
        const XId value = x.mul(factor, one);
        for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
          SCOPED_TRACE(std::format("numerator={}, coefficient={}, sign={}, direction={}", numerator, coefficient.text(),
                                   sign, static_cast<int>(way)));
          const std::string expected = x.decimal(factor, 2, way);
          const MeterScope scope(ctx, ScopeKind::pricing, 1000);
          EXPECT_EQ(x.decimal(value, 2, way), expected);
        }
      }
    }
  }
}

TEST_F(ExactDecideTest, DecimalZerosAreComparedExactly) {
  // Equality and the zero question expand products of formal values, transcendental ones included, which no ball
  // separates from 0.
  for (const int denominator : {3, 5, 7}) {
    const XId a = x.acos(q(1, denominator));
    const XId b = x.acos(q(1, denominator + 1));
    const XId zero = x.sub(x.mul(x.add(a, b), x.sub(a, b)), x.sub(x.mul(a, a), x.mul(b, b)));
    ASSERT_EQ(x.is_zero(zero), Truth::yes);
    for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
      const MeterScope scope(ctx, ScopeKind::pricing, 1000);
      EXPECT_EQ(x.decimal(zero, 10, way), "0");
    }
  }
}

TEST_F(ExactDecideTest, DecimalBoundariesOfRationalPowers) {
  // For a nonzero base, principal powers with exponents summing to 1 multiply to that base, including at negative
  // bases and negative exponents. These are algebraic values beyond square-root towers, not approximate identities.
  for (const int denominator : {3, 5}) {
    for (const int base : {-3, -2, 2, 3}) {
      for (const int numerator : {-1, 1}) {
        const XId one = x.mul(std::vector<XId>{q(1, base), x.pow(n(base), q(numerator, denominator)),
                                               x.pow(n(base), q(denominator - numerator, denominator))});
        for (const int sign : {-1, 1}) {
          for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
            SCOPED_TRACE(std::format("base={}, numerator={}, denominator={}, sign={}, direction={}", base, numerator,
                                     denominator, sign, static_cast<int>(way)));
            const MeterScope scope(ctx, ScopeKind::pricing, 100000);
            EXPECT_EQ(x.decimal(x.mul(n(sign), one), 10, way), sign < 0 ? "-1.000000000" : "1.000000000");
          }
        }
      }
    }
  }
  const XId rationalZero = x.sub(x.mul(std::vector<XId>{q(1, 3), x.pow(n(3), q(1, 3)), x.pow(n(3), q(2, 3))}), n(1));
  for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
    const MeterScope scope(ctx, ScopeKind::pricing, 100000);
    EXPECT_EQ(x.decimal(rationalZero, 10, way), "0");
  }
  // The principal cube root of -2 is 2^(1/3) * (1+i*sqrt(3))/2, not the negative real cube root.
  const XId zero =
      x.sub(x.pow(n(-2), q(1, 3)), x.mul(x.pow(n(2), q(1, 3)), x.mul(q(1, 2), x.add(n(1), x.mul(x.imag(), sqrt(3))))));
  for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
    const MeterScope scope(ctx, ScopeKind::pricing, 100000);
    EXPECT_EQ(x.decimal(zero, 10, way), "0");
  }
}

TEST_F(ExactDecideTest, DecimalBoundariesOfLogarithms) {
  // For positive a and b, log(a*b)-log(a)-log(b) is exactly zero, including irrational arguments. Its value
  // remains zero inside a square root and beside a rounding boundary; the selector need not decide that identity.
  for (const XId a : {x.pi(), x.sqrt(n(2)), x.exp(n(1))}) {
    for (const int factor : {2, 3, 5}) {
      const XId zero = x.sub(x.log(x.mul(n(factor), a)), x.add(x.log(n(factor)), x.log(a)));
      for (const XId value : {zero, x.sqrt(zero), x.add(n(1), x.sqrt(zero)), x.log(zero), x.quotient(n(1), zero),
                              x.pow(zero, q(-1, 2))}) {
        for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
          SCOPED_TRACE(std::format("a={}, factor={}, value={}, direction={}", x.text(a), factor, x.text(value),
                                   static_cast<int>(way)));
          const MeterScope scope(ctx, ScopeKind::pricing, 10000);
          EXPECT_EQ(x.decimal(value, 10, way), value == x.add(n(1), x.sqrt(zero)) ? "1.000000000" : "0");
        }
      }
    }
  }
  // Principal logarithms cannot be split across negative arguments: log(2*pi)-log(-2)-log(-pi) is -2*pi*i.
  const XId branch = x.sub(x.log(x.mul(n(2), x.pi())), x.add(x.log(n(-2)), x.log(x.neg(x.pi()))));
  const std::string expected = x.decimal(x.mul(n(-2), x.mul(x.pi(), x.imag())), 10);
  ASSERT_NE(expected, "unknown");
  const MeterScope scope(ctx, ScopeKind::pricing, 10000);
  EXPECT_EQ(x.decimal(branch, 10), expected);
}

TEST_F(ExactDecideTest, DecimalBoundariesOfAlgebraicMaxima) {
  for (const int base : {2, 3, 5}) {
    const XId root = x.pow(n(base), q(1, 3));
    const XId zero = x.sub(x.pow(x.add(n(1), root), n(3)),
                           x.add(std::vector<XId>{n(base + 1), x.mul(n(3), root), x.mul(n(3), x.mul(root, root))}));
    const XId radical = x.sqrt(zero);
    for (const int boundary : {-2, 0, 1, 10}) {
      const XId value = x.max(std::vector<XId>{x.add(n(boundary), x.abs(radical)), n(boundary - 1), n(boundary)});
      for (const auto way : {ExactExprs::Round::nearest, ExactExprs::Round::down, ExactExprs::Round::up}) {
        const std::string expected = x.decimal(n(boundary), 10, way);
        const MeterScope scope(ctx, ScopeKind::pricing, 10000);
        EXPECT_EQ(x.decimal(value, 10, way), expected);
      }
    }
  }
}

// A scalar and its bound may spell the same magnitude as one power, a product, or the root of its
// squared magnitude. Their ratio is exactly on a directed rounding boundary even beyond binary64.
TEST(DecimalWorkTest, EquivalentPowersRoundAtTheWorkOfTheirFactors) {
  const std::array exponents = {-30, -300, -3000, -30000};
  // From a 160-bit interval for |1 + exp(2πi/3) + exp(6πi/5)| raised to k or 2k.
  const std::array atK = {"2.708524833e+11", "2.124849707e+114", "1.876213137e+1143", "5.405323922e+11432"};
  const std::array atTwiceK = {"7.336106770e+22", "4.514986275e+228", "3.520175735e+2286", "2.921752671e+22865"};
  for (const int divisor : {1, 2}) {
    std::array<std::uint64_t, 5> first{};
    std::uint64_t firstSigned = 0;
    for (std::size_t i = 0; i < exponents.size(); ++i) {
      Context ctx;
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const auto number = [&](int v) { return x.number(Rational(v)); };
      const XId z = x.add(std::array{number(1), x.root(*Rational::fraction(Integer(1), Integer(3))),
                                     x.root(*Rational::fraction(Integer(3), Integer(5)))});
      const int h = exponents[i] / divisor;
      const XId factor = x.pow(z, number(h));
      const XId product = x.abs(x.mul(factor, factor));
      const XId single = x.pow(x.abs(z), number(2 * h));
      const XId norm = x.sqrt(x.mul(single, single));
      const char *magnitude = divisor == 1 ? atTwiceK[i] : atK[i];
      const std::array requests = {single, product, x.quotient(product, single), x.quotient(single, product),
                                   x.quotient(product, norm)};
      for (std::size_t j = 0; j < requests.size(); ++j) {
        SCOPED_TRACE(std::format("k={}, divisor={}, request={}", exponents[i], divisor, j));
        const auto way = j < 2 ? ExactExprs::Round::nearest : j == 2 ? ExactExprs::Round::down : ExactExprs::Round::up;
        const MeterScope scope(ctx, ScopeKind::pricing, 1000);
        EXPECT_EQ(x.decimal(requests[j], 10, way), j < 2 ? magnitude : "1.000000000");
        if (i == 0) {
          first[j] = scope.spent();
        } else {
          EXPECT_LE(scope.spent(), 2 * first[j] + 1);
        }
      }
      // Here the expression itself is complex by form. Its angle is 2h * 23π/30, an even or odd
      // multiple of π; deciding its imaginary part must need only the base's turn.
      const MeterScope scope(ctx, ScopeKind::pricing, 150000);
      const std::string signedMagnitude = divisor == 2 && i == 0 ? std::string("-") + magnitude : magnitude;
      EXPECT_EQ(x.decimal(x.mul(factor, factor), 10), signedMagnitude);
      if (i == 0) {
        firstSigned = scope.spent();
      } else {
        EXPECT_LE(scope.spent(), 2 * firstSigned + 1);
      }
    }
  }
}

TEST(DecimalWorkTest, ADecimalProvesWhichComponentOfAPowerIsZero) {
  for (const int sign : {-1, 1}) {
    std::uint64_t first = 0;
    for (const int magnitude : {15, 75, 315, 3015}) {
      Context ctx;
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const XId z = x.add(std::array{x.number(Rational(1)), x.root(*Rational::fraction(Integer(1), Integer(3))),
                                     x.root(*Rational::fraction(Integer(3), Integer(5)))});
      const int k = sign * magnitude;
      const XId value = x.pow(z, x.number(Rational(k)));
      const std::string modulus = x.decimal(x.abs(value), 10);
      ASSERT_NE(modulus, "unknown");
      const MeterScope scope(ctx, ScopeKind::pricing, 150000);
      EXPECT_EQ(x.decimal(value, 10), std::format("0 + {}{}*I", sign > 0 ? "-" : "", modulus));
      if (magnitude == 15) {
        first = scope.spent();
      } else {
        EXPECT_LE(scope.spent(), 2 * first + 1);
      }
    }
  }
}

TEST(DecimalWorkTest, RationalPowersCloseToOneUseTheSideOfTheirBase) {
  // For 0 < k ≤ 30000 both (1 ± 2^-4000)^(±k) lie within 10^-10 of 1. Each side of 1 uses
  // its own decimal grid, and reciprocating reverses the side.
  for (const int side : {-1, 1}) {
    for (const int sign : {-1, 1}) {
      std::uint64_t first = 0;
      for (const std::int64_t k : {30, 300, 3000, 30000}) {
        Context ctx;
        Formulas formulas;
        ExactExprs x(ctx, formulas);
        const XId base = x.number(Rational(1) + *Rational::fraction(Integer(side), power2(4000)));
        const XId value = x.pow_open(base, x.number(Rational(sign * k)));
        const MeterScope scope(ctx, ScopeKind::pricing, 1000);
        const bool above = sign == side;
        EXPECT_EQ(x.decimal(value, 10, ExactExprs::Round::up), above ? "1.000000001" : "1.000000000");
        EXPECT_EQ(x.decimal(value, 10, ExactExprs::Round::down), above ? "1.000000000" : "0.9999999999");
        if (k == 30) {
          first = scope.spent();
        } else {
          EXPECT_LE(scope.spent(), 2 * first + 1);
        }
      }
    }
  }
}

TEST(DecimalWorkTest, RoundingAnOpenPowerOfTenKeepsTheDecimalScaleSymbolic) {
  for (const int sign : {-1, 1}) {
    std::uint64_t first = 0;
    // 10^300 still folds to a rational in pow_open; 10^310 is the nearby open power.
    for (const int magnitude : {1000, 310, 10000, 100000}) {
      Context ctx;
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const int exponent = sign * magnitude;
      const XId value = x.pow_open(x.number(Rational(10)), x.number(Rational(exponent)));
      const MeterScope scope(ctx, ScopeKind::pricing, 1000);
      for (const auto way : {ExactExprs::Round::down, ExactExprs::Round::up}) {
        EXPECT_EQ(x.decimal(value, 10, way), std::format("1.000000000e{:+}", exponent));
      }
      if (magnitude == 1000) {
        first = scope.spent();
      } else {
        EXPECT_LE(scope.spent(), 2 * first + 1);
      }
    }
  }
}

// A value past every range its enclosures reach at the digits' precision is placed by its logarithm's form: Arb
// encloses (1/2)^(2^(2^60)) as [0 ± 2^−E] at every precision (E of twice the precision's bits) and √3^(2^(2^60)) as an
// infinite ball, while their logarithms are −2^(2^60)·log 2 and 2^(2^60)·½·log 3 at 64 bits. From k = 2^60 the
// decimal's exponent of ten has more bits than the budget, so it is refused at once, naming number_bits, with the same
// work at k = 2^60 and 2^100. Otherwise each would refine its precision for minutes, converting balls whose exponents
// have millions of bits.
TEST(DecimalWorkTest, ADecimalPastTheBitsBudgetIsRefusedAtOnce) {
  enum class Base : std::uint8_t { half, rootOfThree, exponentialOfMinusOne };
  for (const Base base : {Base::half, Base::rootOfThree, Base::exponentialOfMinusOne}) {
    std::uint64_t first = 0;
    for (const std::uint64_t k : {60U, 100U}) {
      Context ctx;
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const XId exponent = x.pow_open(x.number(Rational(2)), x.number(Rational(power2(k))));
      const XId bottom = base == Base::half          ? x.number(*Rational::fraction(Integer(1), Integer(2)))
                         : base == Base::rootOfThree ? x.sqrt(x.number(Rational(3)))
                                                     : x.exp(x.number(Rational(-1)));
      const XId value = x.pow_open(bottom, exponent);
      const MeterScope scope(ctx, ScopeKind::pricing, Budget{}.compilation_steps); // a compilation's whole budget
      EXPECT_EQ(x.decimal(value, 10), "unknown") << x.text(value);
      ASSERT_TRUE(ctx.meter_refusal().has_value()) << x.text(value);
      ASSERT_TRUE(ctx.meter_refusal()->resource().has_value()) << ctx.meter_refusal()->message;
      EXPECT_EQ(ctx.meter_refusal()->resource()->name, "number_bits") << ctx.meter_refusal()->message;
      if (k == 60) {
        first = scope.spent();
      } else {
        EXPECT_LE(scope.spent(), 2 * first + 1) << x.text(value);
      }
    }
  }
}

// The remedy of that refusal asks for the bits the decimal's exponent of ten has, read from the least |log₁₀ |c||:
// (1/2)^(2^(2^25)) has 2^(2^25)·log₁₀ 2, in [2^(2^25 − 2), 2^(2^25 − 1)), so 2^25 − 1 bits; e^(−2^(2^25)) has
// 2^(2^25)·log₁₀ e, 2^25 − 1 bits too; √3^(2^(2^25)) has 2^(2^25)·log₁₀ √3, in [2^(2^25 − 3), 2^(2^25 − 2)), 2^25 − 2.
// At that setting the midpoint's check passes, so the remedy is enough. Taking the bits from log₂ |c|'s
// exponent less 2 is one too few for (1/2)^(2^(2^25)) (33554430), and the setting it named is refused again.
TEST(DecimalWorkTest, ADecimalPastTheBitsBudgetAsksForTheBitsItsPlaceHas) {
  enum class Base : std::uint8_t { half, rootOfThree, exponentialOfMinusOne };
  for (const auto &[base, bits] :
       {std::pair(Base::half, "33554431"), std::pair(Base::exponentialOfMinusOne, "33554431"),
        std::pair(Base::rootOfThree, "33554430")}) {
    Context ctx;
    Formulas formulas;
    ExactExprs x(ctx, formulas);
    const XId exponent = x.pow_open(x.number(Rational(2)), x.number(Rational(power2(25))));
    const XId bottom = base == Base::half          ? x.number(*Rational::fraction(Integer(1), Integer(2)))
                       : base == Base::rootOfThree ? x.sqrt(x.number(Rational(3)))
                                                   : x.exp(x.number(Rational(-1)));
    const XId value = x.pow_open(bottom, exponent);
    const MeterScope scope(ctx, ScopeKind::pricing, Budget{}.compilation_steps);
    EXPECT_EQ(x.decimal(value, 10), "unknown") << x.text(value);
    ASSERT_TRUE(ctx.meter_refusal().has_value()) << x.text(value);
    ASSERT_TRUE(ctx.meter_refusal()->resource().has_value()) << ctx.meter_refusal()->message;
    EXPECT_EQ(ctx.meter_refusal()->resource()->name, "number_bits") << ctx.meter_refusal()->message;
    EXPECT_EQ(ctx.meter_refusal()->resource()->remedy.need, bits) << ctx.meter_refusal()->message;
  }
}

// A value whose first ball holds 0 is placed by its logarithm and its precision set at once to the one that places it
// (no doubling up to it): (1/2)^(2^k) for k = 2^10 .. 2^14, whose decimal's exponent of ten has 308 .. 4932 digits, is
// its known decimal (Python's decimal module: the 10 digits, and the place's count of digits and its last 12), and its
// work grows as the precision does, linearly in k, by the slope over the upper half of the ladder (a polylog of the
// value's exponent 2^k).
TEST(DecimalWorkTest, AValuePlacedByItsLogarithmIsItsDecimalAtTheWorkOfItsPlace) {
  struct Known {
    std::uint64_t k;
    std::string_view digits;
    std::size_t placeDigits;
    std::string_view placeEnd;
  };
  const std::array<Known, 5> ladder = {
      {{.k = 1024, .digits = "4.217557540", .placeDigits = 308, .placeEnd = "099527296598"},
       {.k = 2048, .digits = "1.167050542", .placeDigits = 616, .placeEnd = "559768202647"},
       {.k = 4096, .digits = "3.914703939", .placeDigits = 1233, .placeEnd = "442923255990"},
       {.k = 8192, .digits = "1.277548191", .placeDigits = 2466, .placeEnd = "502692376578"},
       {.k = 16384, .digits = "1.407740669", .placeDigits = 4932, .placeEnd = "674868117396"}}};
  std::vector<double> work;
  for (const Known &known : ladder) {
    Context ctx;
    Formulas formulas;
    ExactExprs x(ctx, formulas);
    const XId exponent = x.pow_open(x.number(Rational(2)), x.number(Rational(static_cast<std::int64_t>(known.k))));
    const XId value = x.pow_open(x.number(*Rational::fraction(Integer(1), Integer(2))), exponent);
    const MeterScope scope(ctx, ScopeKind::pricing, Budget{}.compilation_steps);
    const std::string decimal = x.decimal(value, 10);
    SCOPED_TRACE(std::format("k = {}: {}...", known.k, decimal.substr(0, 40)));
    const std::size_t e = decimal.find("e-");
    ASSERT_NE(e, std::string::npos);
    EXPECT_EQ(decimal.substr(0, e), known.digits);
    EXPECT_EQ(decimal.size() - (e + 2), known.placeDigits);
    EXPECT_TRUE(decimal.ends_with(known.placeEnd));
    work.push_back(static_cast<double>(scope.spent()));
  }
  // the upper half, k = 2^12 .. 2^14: linear with slack (a slope of 1.5 where linear is 1)
  EXPECT_LE(std::log(work[4] / work[2]) / std::log(4.0), 1.5) << work[2] << " " << work[3] << " " << work[4];
}

// A finite ball that excludes 0 earns its digits from its midpoint, whose binary exponent sets the decimal's place:
// with number_bits = 64, (10^6)^(2^62) = 10^(6·2^62) has a midpoint of exponent about 6·2^62·log₂ 10 (67 bits), and
// its place 6·2^62 has 65 bits, past the budget: refused at once, naming number_bits and the bits it needs, before
// any conversion of the ball to decimal.
TEST(DecimalWorkTest, AMidpointPastTheBitsBudgetIsRefusedAtOnce) {
  Context ctx(Domain(), Budget{.number_bits = 64});
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const XId value = x.pow_open(x.number(Rational(1000000)), x.number(Rational(power2(62))));
  const MeterScope scope(ctx, ScopeKind::pricing, Budget{}.compilation_steps);
  EXPECT_EQ(x.decimal(value, 10), "unknown") << x.text(value);
  ASSERT_TRUE(ctx.meter_refusal().has_value()) << x.text(value);
  ASSERT_TRUE(ctx.meter_refusal()->resource().has_value()) << ctx.meter_refusal()->message;
  EXPECT_EQ(ctx.meter_refusal()->resource()->name, "number_bits") << ctx.meter_refusal()->message;
  EXPECT_EQ(ctx.meter_refusal()->site(), "math.value-bits") << ctx.meter_refusal()->message;
  EXPECT_EQ(ctx.meter_refusal()->resource()->remedy.need, "65") << ctx.meter_refusal()->message;
}

// Each spelling has a known short coefficient times 10^place, place = placesPerPower * k + placeOffset. Measure only
// the cold decimal request: pow_open may already have folded the smallest powers to literals.
TEST(DecimalWorkTest, EquivalentDecimalScalesCostTheWorkOfTheirFactors) {
  const auto check = [](std::string_view spelling, const auto &build, std::string_view coefficient, int placesPerPower,
                        int placeOffset = 0) {
    for (const int sign : {-1, 1}) {
      for (const auto way : {DecimalRounding::down, DecimalRounding::up, DecimalRounding::nearest}) {
        std::uint64_t first = 0;
        for (const int magnitude : {30, 300, 3000, 30000, 300000}) {
          Context ctx;
          Formulas formulas;
          ExactExprs x(ctx, formulas);
          const int k = sign * magnitude;
          const auto power = [&](int numerator, int denominator, int exponent) {
            return x.pow_open(x.number(*Rational::fraction(Integer(numerator), Integer(denominator))),
                              x.number(Rational(exponent)));
          };
          const XId value = build(x, power, k);
          const int place = (placesPerPower * k) + placeOffset;
          const std::string expected =
              place == 0 ? std::string(coefficient) : std::format("{}e{:+}", coefficient, place);
          SCOPED_TRACE(std::format("{}, k={}, direction={}", spelling, k, static_cast<int>(way)));
          const MeterScope scope(ctx, ScopeKind::pricing, 200);
          EXPECT_EQ(x.decimal(value, 10, way), expected);
          if (magnitude == 30) {
            first = scope.spent();
          } else {
            // Going from a folded literal to a symbolic product adds one factor traversal.
            EXPECT_LE(scope.spent(), 4 * first + 32);
          }
        }
      }
    }
  };
  check("100^k", [](auto &, auto power, int k) { return power(100, 1, k); }, "1.000000000", 2);
  check("1000^k", [](auto &, auto power, int k) { return power(1000, 1, k); }, "1.000000000", 3);
  check("(1/100)^k", [](auto &, auto power, int k) { return power(1, 100, k); }, "1.000000000", -2);
  check(
      "25^k * 4^k", [](auto &x, auto power, int k) { return x.mul(power(25, 1, k), power(4, 1, k)); }, "1.000000000",
      2);
  check(
      "-1.75 * 0.01^k", [](auto &x, auto power, int k) { return x.mul(power(-7, 4, 1), power(1, 100, k)); },
      "-1.750000000", -2);
  check(
      "(10^3)^k / 10^k",
      [](auto &x, auto power, int k) {
        return x.quotient(x.pow_open(power(10, 1, 3), x.number(Rational(k))), power(10, 1, k));
      },
      "1.000000000", 2);
  check(
      "(100/101)^k * (10201/10000)^(k/2)",
      [](auto &x, auto power, int k) { return x.mul(power(100, 101, k), power(10201, 10000, k / 2)); }, "1.000000000",
      0);
  // A negative base: its even power is positive, and one more factor of it makes the product negative.
  check(
      "(-100)^k * (-100)", [](auto &x, auto power, int k) { return x.mul(power(-100, 1, k), power(-100, 1, 1)); },
      "-1.000000000", 2, 2);
  // A factor besides 2 and 5 that cancels: (3/100)^k / 3^k is (1/100)^k.
  check(
      "(3/100)^k / 3^k", [](auto &x, auto power, int k) { return x.quotient(power(3, 100, k), power(3, 1, k)); },
      "1.000000000", -2);
}

// Removing a common scale must leave the original coefficient precise, including digits far
// beyond enclosure precision. The two neighbours of 1.25 round to opposite sides of the tie; once
// the scale cancels, their quotient by it is a ratio of numbers of about 10,000 bits, far past what
// an open power builds.
TEST(DecimalWorkTest, ADecimalScalePreservesTheLastBitOfItsCoefficient) {
  for (const int exponentSign : {-1, 1}) {
    for (const int sign : {-1, 1}) {
      for (const int side : {-1, 0, 1}) {
        std::uint64_t first = 0;
        for (const int magnitude : {300, 3000, 30000}) {
          Context ctx;
          Formulas formulas;
          ExactExprs x(ctx, formulas);
          const Rational coefficient =
              *Rational::fraction(Integer(5), Integer(4)) + *Rational::fraction(Integer(side), power2(10000));
          const int k = exponentSign * magnitude;
          const XId value =
              x.mul(x.number(Rational(sign) * coefficient), x.pow_open(x.number(Rational(100)), x.number(Rational(k))));
          const MeterScope scope(ctx, ScopeKind::pricing, 1000);
          EXPECT_EQ(x.decimal(value, 2), std::format("{}1.{}e{:+}", sign < 0 ? "-" : "", side > 0 ? 3 : 2, 2 * k));
          if (magnitude == 300) {
            first = scope.spent();
          } else {
            EXPECT_LE(scope.spent(), 2 * first + 1);
          }
        }
      }
    }
  }
}

TEST(DecimalWorkTest, BothDirectedDecimalsOfAScaleFitThePreviouslySufficientBudget) {
  for (const int exponent : {-50000, 50000}) {
    for (const auto way : {DecimalRounding::down, DecimalRounding::up}) {
      Budget budget;
      budget.compilation_steps = 8000;
      Context ctx(Domain{}, budget);
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const XId value = x.pow_open(x.number(Rational(100)), x.number(Rational(exponent)));
      EXPECT_EQ(x.decimal(value, 10, way), std::format("1.000000000e{:+}", 2 * exponent));
      EXPECT_FALSE(ctx.meter_refused());
    }
  }
}

// The same midpoint may use different coefficients and decimal scales. With 2 significant digits,
// 1.25 is tied between 1.2 and 1.3; its neighbours lie on opposite sides even at a huge scale.
TEST(DecimalWorkTest, PowersOfTenScaleBothSidesOfARoundingBoundary) {
  for (const int scaleSign : {-1, 1}) {
    for (const int sign : {-1, 1}) {
      for (const int side : {-1, 0, 1}) {
        std::uint64_t first = 0;
        for (const int magnitude : {1000, 10000, 100000}) {
          const int exponent = scaleSign * magnitude;
          Context ctx;
          Formulas formulas;
          ExactExprs x(ctx, formulas);
          const Rational midpoint = *Rational::fraction(Integer(5), Integer(4));
          const Rational offset = *Rational::fraction(Integer(side), power2(500));
          const XId scale = x.pow_open(x.number(Rational(10)), x.number(Rational(exponent)));
          const XId value = x.mul(x.number(Rational(sign) * (midpoint + offset)), scale);
          const MeterScope scope(ctx, ScopeKind::pricing, 1000);
          EXPECT_EQ(x.decimal(value, 2), std::format("{}1.{}e{:+}", sign < 0 ? "-" : "", side > 0 ? 3 : 2, exponent));
          if (magnitude == 1000) {
            first = scope.spent();
          } else {
            EXPECT_LE(scope.spent(), 2 * first + 1);
          }
        }
      }
    }
  }
}

TEST(DecimalWorkTest, AnInterruptedBoundaryComparisonIsRetried) {
  Context referenceContext;
  Formulas referenceFormulas;
  ExactExprs reference(referenceContext, referenceFormulas);
  const XId referenceValue = *reference.parse("4/3*cos(arccos(-9/16)/3)");
  ASSERT_EQ(reference.decimal(referenceValue, 10, ExactExprs::Round::down), "1.000000000");
  const std::uint64_t needed = referenceContext.work_spent();
  for (const std::uint64_t steps : {std::uint64_t{1}, needed / 4, needed / 2, needed - 1}) {
    Context ctx;
    Formulas formulas;
    ExactExprs x(ctx, formulas);
    const XId one = *x.parse("4/3*cos(arccos(-9/16)/3)");
    SCOPED_TRACE(steps);
    {
      const MeterScope scope(ctx, ScopeKind::pricing, steps);
      const std::string text = x.decimal(one, 10, ExactExprs::Round::down);
      if (text == "unknown") {
        EXPECT_TRUE(scope.stopped());
      } else {
        EXPECT_EQ(text, "1.000000000");
      }
    }
    const MeterScope retry(ctx, ScopeKind::pricing, 2 * needed);
    EXPECT_EQ(x.decimal(one, 10, ExactExprs::Round::down), "1.000000000");
  }
}

TEST(DecimalWorkTest, CancellationRefinesWithLinearWorkAndRetriesAfterACut) {
  std::uint64_t previous = 0;
  for (const int bits : {100, 1000, 10000}) {
    Context ctx;
    Formulas formulas;
    ExactExprs x(ctx, formulas);
    const XId large = x.pow(x.number(Rational(2)), x.number(Rational(bits)));
    const XId gap = x.sub(x.sqrt(x.add(x.mul(large, large), x.mul(x.number(Rational(100)), large))), large);
    const std::uint64_t before = ctx.work_spent();
    EXPECT_EQ(x.decimal(gap, 10), "50.00000000");
    const std::uint64_t spent = ctx.work_spent() - before;
    RecordProperty(std::format("depth_{}_steps", bits), std::to_string(spent));
    EXPECT_GT(spent, previous);
    if (previous != 0) {
      // Ten times the cancellation depth; doubling precision may spend up to twice the proportional work.
      EXPECT_LE(spent, 20 * previous);
    }
    previous = spent;
    {
      const MeterScope scope(ctx, ScopeKind::pricing, 1);
      EXPECT_EQ(x.decimal(gap, 11), "unknown");
      EXPECT_TRUE(scope.stopped());
      EXPECT_EQ(x.decimal(gap, 10), "50.00000000");
    }
    EXPECT_EQ(x.decimal(gap, 11), "50.000000000");
  }
}

TEST_F(ExactDecideTest, CertifiedDecimalsSurviveCutsAndUnavailableDecimalsAreRetried) {
  for (const XId value : {q(1, 3), sqrt(2)}) {
    for (const int digits : {2, 10, 20}) {
      const std::string ready = x.decimal(value, digits);
      ASSERT_NE(ready, "unknown");
      for (const auto way : {ExactExprs::Round::down, ExactExprs::Round::up}) {
        {
          const MeterScope scope(ctx, ScopeKind::pricing, 0);
          ASSERT_FALSE(ctx.spend_ops(SaturatingCount::pastAnyBudget(), "a stopped decimal request"));
          EXPECT_EQ(x.decimal(value, digits, way), "unknown");
          const std::uint64_t before = ctx.work_spent();
          EXPECT_EQ(x.decimal(value, digits), ready);
          EXPECT_EQ(ctx.work_spent(), before);
        }
        EXPECT_NE(x.decimal(value, digits, way), "unknown");
      }
    }
  }
}

TEST_F(ExactDecideTest, DecimalPrecisionDoesNotDependOnTheExactValueBitLimit) {
  for (const std::uint64_t bits : {8, 16, 32}) {
    Context smallContext(Domain(), Budget{.number_bits = bits});
    Formulas smallFormulas;
    ExactExprs small{smallContext, smallFormulas};
    for (const std::string text : {"2", "1/3", "sqrt(2)"}) {
      const XId reference = *x.parse(text);
      const XId value = *small.parse(text);
      for (const int digits : {2, 10, 20}) {
        for (const auto way : {ExactExprs::Round::down, ExactExprs::Round::up}) {
          SCOPED_TRACE(std::format("bits={}, value={}, digits={}", bits, text, digits));
          const std::string expected = x.decimal(reference, digits, way);
          ASSERT_NE(expected, "unknown");
          EXPECT_EQ(small.decimal(value, digits, way), expected);
        }
        EXPECT_EQ(small.decimal(value, digits), x.decimal(reference, digits));
      }
    }
  }
}

} // namespace
} // namespace marble::math

namespace marble::math {
namespace {

using testing::read;

class ExactSignsTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  XId parse(const std::string &text) { return *x.parse(text); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// A power is real by its form only to an integer power, or from a base at least 0 ((−2)^(1/2) is i·√2, not real,
// never a real whose decimal is nan).
TEST_F(ExactSignsTest, RealPowers) {
  EXPECT_NE(x.is_real(x.pow(n(-2), q(1, 2))), Truth::yes);
  EXPECT_NE(x.is_real(x.pow(x.sqrt(n(3)), x.mul(q(-1, 2), x.pi()))), Truth::no); // √3 to a real power: real
  EXPECT_EQ(x.is_real(x.pow(x.sqrt(n(3)), x.pi())), Truth::yes);
  EXPECT_EQ(x.is_real(x.pow(x.add(n(-2), x.pi()), n(3))), Truth::yes);
  EXPECT_NE(x.is_real(x.pow(x.sub(n(2), x.pi()), q(1, 3))), Truth::yes); // a negative base to a fraction
}

// |x| = x and arg x = 0 for x at least 0 by its form: e to a real power, π, √d, sizes' counts, and their products, sums
// and quotients; a value of unknown sign keeps its |·| and arg.
TEST_F(ExactSignsTest, AbsAndArgOfNonnegatives) {
  for (const XId v :
       {x.exp(q(3, 10)), x.exp(n(-5)), x.pi(), x.sqrt(n(2)), x.mul(x.exp(n(1)), x.pi()),
        x.add(x.exp(n(1)), x.sqrt(n(7))), x.quotient(x.pi(), x.exp(n(2))), x.acos(q(1, 3)), x.max(x.pi(), n(4))}) {
    EXPECT_EQ(x.abs(v), v) << x.text(v);
    EXPECT_EQ(x.arg(v), n(0)) << x.text(v);
  }
  const XId mixed = x.sub(x.exp(n(1)), x.pi()); // e − π < 0, not by form
  EXPECT_NE(x.abs(mixed), mixed);
  EXPECT_EQ(x.abs(x.mul(n(-2), x.exp(n(1)))), x.mul(n(2), x.exp(n(1))));
  EXPECT_NE(x.arg(x.exp(x.imag())), n(0)); // e^i is not real
  // |e^(3/10)| and e^|3/10| are one value, one form
  EXPECT_EQ(x.abs(x.exp(q(3, 10))), x.exp(x.abs(q(3, 10))));
}

// A size is a polynomial in the parameters, at least 0 only where the domain's decider proves it: |N| = N, while
// |2 − N|, a range's lower end, keeps its |·| (else the pipeline's α of [i = j]·(1 − i) would be 1 for 2).
TEST_F(ExactSignsTest, SizesBySign) {
  const XId big = x.size(read(ctx, "N", Sort::index));
  const XId low = x.size(read(ctx, "2 - N", Sort::index));
  EXPECT_EQ(x.abs(big), big);
  EXPECT_EQ(x.arg(big), n(0));
  EXPECT_NE(x.abs(low), low);
  EXPECT_NE(x.abs(x.size(read(ctx, "N - 1", Sort::index))), x.size(read(ctx, "N - 1", Sort::index))); // N >= 0 only
  Names names;
  names.params = {{"N", Integer(5)}};
  EXPECT_EQ(x.at(x.abs(low), names), n(3));
  EXPECT_EQ(x.at(x.max(x.abs(low), x.abs(big)), names), n(5));
}

} // namespace
} // namespace marble::math

namespace marble::math {
namespace {

class RotationTest : public ::testing::Test {
protected:
  XId quarters(const Integer &k) { return x.mul(x.number(*Rational::fraction(k, Integer(4))), x.pi()); }
  RotationClass of(XId angle) { return x.rotation(angle); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// A rotation's class by an exact candidate: k·π/4 with k even Clifford, odd T, any other angle R, decided where it is
// proved no multiple. The candidate is exact, never taken from a double: (2^60 + 1)·π/4 is T, not R.
TEST_F(RotationTest, MultiplesOfAQuarterOfPi) {
  for (const std::int64_t k : {0, 1, 2, 3, 4, 5, -1, -2, -7, 8}) {
    const RotationClass c = of(quarters(Integer(k)));
    EXPECT_TRUE(c.decided) << k;
    EXPECT_EQ(c.rotation, k % 2 == 0 ? Rotation::clifford : Rotation::t) << k;
  }
  const Integer big = Integer(static_cast<std::int64_t>(std::uint64_t{1} << 60U));
  EXPECT_EQ(of(quarters(big + Integer(1))).rotation, Rotation::t);
  EXPECT_TRUE(of(quarters(big + Integer(1))).decided);
  EXPECT_EQ(of(quarters(big)).rotation, Rotation::clifford);
  Integer huge(1);
  for (int k = 0; k < 200; ++k) {
    huge *= Integer(3);
  }
  EXPECT_EQ(of(quarters(huge)).rotation, Rotation::t); // 3^200 quarters, odd: past any double
}

TEST_F(RotationTest, OtherAngles) {
  const RotationClass third = of(x.mul(x.number(*Rational::fraction(Integer(1), Integer(3))), x.pi()));
  EXPECT_EQ(third.rotation, Rotation::r);
  EXPECT_TRUE(third.decided);
  const RotationClass arccos =
      of(x.mul(x.number(Rational(2)), x.acos(x.number(*Rational::fraction(Integer(1), Integer(3))))));
  EXPECT_EQ(arccos.rotation, Rotation::r);
  EXPECT_TRUE(arccos.decided);
  // π/4 + 10^−400 is decided by its form (the difference is the rational 10^−400); π/4 + (e^(10^−400) − 1) is not,
  // and no ball of 1,024 bits tells e^(10^−400) from 1: R is then the safe branch's, undecided
  Rational tiny(1);
  for (int k = 0; k < 400; ++k) {
    tiny = tiny * *Rational::fraction(Integer(1), Integer(10));
  }
  const RotationClass rational = of(x.add(quarters(Integer(1)), x.number(tiny)));
  EXPECT_EQ(rational.rotation, Rotation::r);
  EXPECT_TRUE(rational.decided);
  const RotationClass near = of(x.add(quarters(Integer(1)), x.sub(x.exp(x.number(tiny)), x.number(Rational(1)))));
  EXPECT_EQ(near.rotation, Rotation::r);
  EXPECT_FALSE(near.decided);
  EXPECT_EQ(x.tcount(quarters(Integer(3))), x.number(Rational(1)));
  EXPECT_EQ(x.rcount(quarters(Integer(3))), x.number(Rational(0)));
}

// An angle that reads a bound found by lowering (XOp::found) and no parameter is R before the bound is given, the
// safe branch, at every size. One that reads a size too stays open and is decided at each size, where the size may
// leave the bound out: an LCU's branch 2·arccos(√(a/(a + S))) with a = N − 1 is π at N = 1 whatever S is (a Clifford),
// 2π/3 at N = 2 with S = 3 (an R), so the costs as expressions agree with the values from the parts at every size.
TEST_F(RotationTest, AnAngleThatReadsAFoundBoundIsDecidedAtTheSizeWhereItReadsASize) {
  const XId bound = x.found(0);
  const auto branch = [&](XId a) {
    return x.mul(x.number(Rational(2)), x.acos(x.sqrt(x.quotient(a, x.add(a, bound)))));
  };
  const XId fixed = branch(x.number(Rational(1)));
  EXPECT_FALSE(x.reads_parameter(fixed));
  EXPECT_EQ(x.tcount(fixed), x.number(Rational(0)));
  EXPECT_EQ(x.rcount(fixed), x.number(Rational(1)));
  const XId sized = branch(x.size(testing::read(ctx, "N - 1", Sort::index)));
  EXPECT_TRUE(x.reads_parameter(sized));
  EXPECT_FALSE(x.reads_parameter(bound));
  EXPECT_FALSE(x.reads_parameter(x.pi()));
  const XId t = x.tcount(sized);
  const XId r = x.rcount(sized);
  EXPECT_FALSE(x.rational(r).has_value()); // open: decided at a size
  for (const std::int64_t n : {1, 2, 3}) {
    Names names;
    names.params = {{"N", Integer(n)}};
    names.found = {{0, x.number(Rational(3))}};
    EXPECT_EQ(x.count(t, names), Integer(0)) << "N = " << n;
    EXPECT_EQ(x.count(r, names), Integer(n == 1 ? 0 : 1)) << "N = " << n;
  }
}

// An angle a hair off a multiple of π/4 is R, decided, however small the hair: a tolerance (fault `angle-by-tolerance`)
// would call π/4 + 10^−30 a T: 10^−13 to 10^−60 are inside a double's reach, and the arccos of
// a decimal that is √2/2 to 13 places is not π/4.
TEST_F(RotationTest, AnglesWithinADoublesReachOfAQuarterAreNotThose) {
  for (const std::int64_t exponent : {13, 16, 30, 60}) {
    Rational tiny(1);
    for (std::int64_t k = 0; k < exponent; ++k) {
      tiny = tiny * *Rational::fraction(Integer(1), Integer(10));
    }
    for (const std::int64_t quarter : {1, 2, 3, 4}) {
      for (const bool above : {true, false}) {
        const RotationClass c = of(x.add(quarters(Integer(quarter)), x.number(above ? tiny : -tiny)));
        EXPECT_EQ(c.rotation, Rotation::r) << quarter << " quarters, 10^-" << exponent << (above ? " above" : " below");
        EXPECT_TRUE(c.decided) << quarter << " quarters, 10^-" << exponent;
      }
    }
  }
  // arccos(0.7071067811865), √2/2 to 13 places: about 7·10^−14 from π/4
  const Rational almost = *Rational::fraction(Integer(7071067811865), Integer(10'000'000'000'000));
  const RotationClass arccos = of(x.acos(x.number(almost)));
  EXPECT_EQ(arccos.rotation, Rotation::r);
  EXPECT_TRUE(arccos.decided);
  // and the exact ones stay: arccos(√(1/2)) = π/4, a T
  const RotationClass exact = of(x.acos(x.sqrt(x.number(*Rational::fraction(Integer(1), Integer(2))))));
  EXPECT_EQ(exact.rotation, Rotation::t);
}

} // namespace
} // namespace marble::math
