// The arg of an algebraic value whose angle is a rational multiple of π, exactly (ExactExprs::arg, Algebraic::turn):
// ζ = z/z̄ a root of unity, and arg(z^k) = k·arg z, so that no power of z is built and the work does not move with k.
// Each turn derived by hand: z = 1 + ω₃ + ω₅³ is at 138° = 23π/30.

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include <gtest/gtest.h>

#include "Metered.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactArg : public ::testing::Test {
protected:
  XId root(std::int64_t p, std::int64_t q) { return x.root(*Rational::fraction(Integer(p), Integer(q))); }
  XId z() { return x.add(std::vector<XId>{x.number(Rational(1)), root(1, 3), root(3, 5)}); }
  // arg(z^k) / π, where it is a number times π
  std::optional<Rational> turn(XId value) {
    const XId angle = x.arg(value);
    if (const std::optional<Rational> zero = x.rational(angle); zero && zero->is_zero()) {
      return Rational(0);
    }
    const std::optional<Rational> r = x.rational(x.quotient(angle, x.pi()));
    return r;
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactArg, ARealPowerOfRootsOfUnityIsAtZeroOrPi) {
  const auto at = [&](const Integer &k) { return turn(x.pow(z(), x.number(Rational(k)))); };
  EXPECT_EQ(at(Integer(-30)), Rational(1)); // 23π mod 2π: −|z|^(−30)
  EXPECT_EQ(at(Integer(30)), Rational(1));
  EXPECT_EQ(at(Integer(-60)), Rational(0));
  EXPECT_EQ(at(Integer(-30) * power2(60)), Rational(0));                // an even multiple of 30
  EXPECT_EQ(at(Integer(-30) * (power2(60) + Integer(1))), Rational(1)); // an odd one
}

TEST_F(ExactArg, TheWorkDoesNotMoveWithTheExponent) {
  const auto work = [&](const Integer &k) {
    Context c;
    Formulas f;
    ExactExprs e(c, f);
    const XId base = e.add(std::vector<XId>{e.number(Rational(1)), e.root(*Rational::fraction(Integer(1), Integer(3))),
                                            e.root(*Rational::fraction(Integer(3), Integer(5)))});
    const std::uint64_t before = detail::meter_of(c).spent();
    (void)e.arg(e.pow(base, e.number(Rational(k))));
    return detail::meter_of(c).spent() - before;
  };
  const std::uint64_t small = work(Integer(-30));
  for (const Integer &k : {Integer(30) * power2(40), Integer(-30) * power2(60), Integer(-30) * power2(100),
                           Integer(10000000000) + Integer(1), power2(60)}) {
    EXPECT_LE(work(k), 2 * small + 1000) << k.text(); // z's degree's work, never k's
  }
}

TEST_F(ExactArg, AnyRationalTurnOfAPowerIsExactNearTheAxis) {
  // a power past every number: its ball no longer keeps it off the axis, and its turn is k·23/30 mod 2, by hand
  const auto at = [&](const Integer &k) { return turn(x.pow(z(), x.number(Rational(k)))); };
  EXPECT_EQ(at(power2(60)), *Rational::fraction(Integer(4), Integer(15)));
  // ±√2 cubed and squared: real, of either sign
  const XId plus = x.add(root(1, 8), root(7, 8));  // √2
  const XId minus = x.add(root(3, 8), root(5, 8)); // −√2
  EXPECT_EQ(turn(x.pow(plus, x.number(Rational(3)))), Rational(0));
  EXPECT_EQ(turn(x.pow(minus, x.number(Rational(3)))), Rational(1));
  EXPECT_EQ(turn(x.pow(minus, x.number(Rational(2)))), Rational(0));
}

// arg is additive over a product (ExactExprs::arg, angle_of): each factor's angle by its form, the sum reduced. By
// hand, z at 23π/30: (−1)·z^k turns 1 + 23k/30, √2·z^k and (ω₈ + ω₈⁷)·z^k as z^k, z^a·z^b as z^(a + b); at k = −3000
// (refused: z^k's turn in qqbar, linear in k) as at −30. An algebraic factor's turn is asked only near the real axis
TEST_F(ExactArg, AProductsArgIsItsFactorsSum) {
  const auto zk = [&](const Integer &k) { return x.pow(z(), x.number(Rational(k))); };
  const auto mod2 = [](const Rational &t) {
    return t + Rational(Integer(2) * floor(*divide(Rational(1) - t, Rational(2))));
  };
  for (const Integer &k : {Integer(-30), Integer(-300), Integer(-3000), Integer(-30) * power2(60), Integer(-29)}) {
    const Rational zt = Rational(23) * Rational(k) * *Rational::fraction(Integer(1), Integer(30));
    if (!zt.is_integer()) { // z^k off the axis: its turn is no business of the rule's beyond z's, which no factor gives
      continue;
    }
    EXPECT_EQ(turn(x.neg(zk(k))), mod2(Rational(1) + zt)) << k.text();
    EXPECT_EQ(turn(x.mul(x.sqrt(x.number(Rational(2))), zk(k))), mod2(zt)) << k.text();
    EXPECT_EQ(turn(x.mul(x.add(root(1, 8), root(7, 8)), zk(k))), mod2(zt)) << k.text(); // ω₈ + ω₈⁷ = √2, by its turn
  }
  const XId half = x.pow(z(), x.number(Rational(-15)));
  EXPECT_EQ(turn(x.mul(half, half)), Rational(1)); // z^(−30), its two halves
  EXPECT_EQ(turn(x.mul(x.pow(z(), x.number(Rational(-45))), x.pow(z(), x.number(Rational(15))))), Rational(1));
}

TEST_F(ExactArg, AProductsWorkDoesNotMoveWithTheExponent) {
  const auto work = [&](const Integer &k) {
    Context c;
    Formulas f;
    ExactExprs e(c, f);
    const XId base = e.add(std::vector<XId>{e.number(Rational(1)), e.root(*Rational::fraction(Integer(1), Integer(3))),
                                            e.root(*Rational::fraction(Integer(3), Integer(5)))});
    const std::uint64_t before = detail::meter_of(c).spent();
    (void)e.arg(e.neg(e.pow(base, e.number(Rational(k)))));
    (void)e.arg(e.mul(e.sqrt(e.number(Rational(2))), e.pow(base, e.number(Rational(k)))));
    return detail::meter_of(c).spent() - before;
  };
  const std::uint64_t small = work(Integer(-30));
  for (const Integer &k : {Integer(-300), Integer(-3000), Integer(-30) * power2(60), Integer(30) * power2(100)}) {
    EXPECT_LE(work(k), 2 * small + 1000) << k.text();
  }
}

// b^(ik) for a real b of decided sign: the principal exp(ik·(log|b| + iθ)), its angle k·log|b| reduced into (−π, π]:
// arg 2^(ik) is k·log 2 (5·log 2 = 3.466 > π: 5·log 2 − 2π), arg (1/2)^(ik) and (−1/2)^(ik) are −k·log 2; e^(5i) is 5 −
// 2π
TEST_F(ExactArg, AnImaginaryPowersArgIsItsExponentTimesItsLog) {
  const XId log2 = x.log(x.number(Rational(2)));
  const auto power = [&](XId b, std::int64_t k) { return x.pow(b, x.mul(x.number(Rational(k)), x.imag())); };
  const XId two = x.number(Rational(2));
  const XId half = x.number(*Rational::fraction(Integer(1), Integer(2)));
  const XId minusHalf = x.number(*Rational::fraction(Integer(-1), Integer(2)));
  for (const std::int64_t k : {1, 2, 3, -2}) {
    EXPECT_EQ(x.arg(power(two, k)), x.mul(x.number(Rational(k)), log2)) << k;
    EXPECT_EQ(x.arg(power(half, k)), x.mul(x.number(Rational(-k)), log2)) << k;
    EXPECT_EQ(x.arg(power(minusHalf, k)), x.mul(x.number(Rational(-k)), log2)) << k;
  }
  EXPECT_EQ(x.arg(power(two, 5)), x.add(x.mul(x.number(Rational(-2)), x.pi()), x.mul(x.number(Rational(5)), log2)));
  EXPECT_EQ(x.arg(x.exp(x.mul(x.number(Rational(5)), x.imag()))),
            x.add(x.mul(x.number(Rational(-2)), x.pi()), x.number(Rational(5))));
  // a loader's sum of half angles of 2^(ik), k = 1, 2, 3, cancels by its form: (a + 2a)/2 + (π − 3a)/2 − π/2 = 0
  const auto halfOf = [&](XId v) { return x.mul(x.number(*Rational::fraction(Integer(1), Integer(2))), v); };
  const XId sum = x.add(std::vector<XId>{halfOf(x.arg(power(two, 1))), halfOf(x.arg(power(two, 2))),
                                         halfOf(x.sub(x.pi(), x.arg(power(two, 3)))), x.neg(halfOf(x.pi()))});
  EXPECT_EQ(x.rational(sum), Rational(0));
}

// arccos(−x) = π − arccos(x) by its form, for any x (the principal branch's): a loader's angles of log((i + 1)/(j +
// 1)), arccos(−L) + arccos(L) for L = log 3/(2·log 2), are π by their form
TEST_F(ExactArg, ArccosOfANegationIsItsReflection) {
  const XId L = x.quotient(x.log(x.number(Rational(3))), x.mul(x.number(Rational(2)), x.log(x.number(Rational(2)))));
  EXPECT_EQ(x.acos(x.neg(L)), x.sub(x.pi(), x.acos(L)));
  const XId written =
      x.quotient(x.neg(x.log(x.number(Rational(3)))), x.mul(x.number(Rational(2)), x.log(x.number(Rational(2)))));
  EXPECT_EQ(x.add(x.acos(written), x.acos(L)), x.pi());
  EXPECT_EQ(x.node(x.acos(L)).op, XOp::acos); // no negation: kept
}

// log q^e is e·log q for the largest e: one form, so that a quotient of two logs of one base is a number (log 2 / log 4
// is 1/2, its arccos π/3), an angle a program can write
TEST_F(ExactArg, ALogOfAPerfectPowerIsItsRootsMultiple) {
  const auto log = [&](std::int64_t p, std::int64_t q) {
    return x.log(x.number(*Rational::fraction(Integer(p), Integer(q))));
  };
  EXPECT_EQ(x.rational(x.quotient(log(2, 1), log(4, 1))), *Rational::fraction(Integer(1), Integer(2)));
  EXPECT_EQ(x.rational(x.quotient(log(8, 1), log(4, 1))), *Rational::fraction(Integer(3), Integer(2)));
  EXPECT_EQ(x.rational(x.quotient(log(8, 27), log(4, 9))), *Rational::fraction(Integer(3), Integer(2)));
  EXPECT_EQ(x.rational(x.quotient(log(1, 4), log(2, 1))), Rational(-2));   // log(1/4) is −log 4
  EXPECT_FALSE(x.rational(x.quotient(log(2, 1), log(3, 1))).has_value());  // no common base
  EXPECT_FALSE(x.rational(x.quotient(log(12, 1), log(2, 1))).has_value()); // 12 is no power
  const XId angle =
      x.add(x.mul(x.number(*Rational::fraction(Integer(-1), Integer(32))), x.pi()),
            x.mul(x.number(*Rational::fraction(Integer(3), Integer(32))), x.acos(x.quotient(log(2, 1), log(4, 1)))));
  EXPECT_EQ(x.is_zero(angle), Truth::yes);
}

// The rewrite keeps the value: log q's nearest double is std::log's for every q, a power or not. Hand values: 3/8 is no
// power (3 is none, 8 = 2^3), so log(3/8) stays log(8/3) negated and is never 3·log(1/2); 64 = 2^6 whichever exponent
// FLINT returns first
TEST_F(ExactArg, ALogOfARationalIsItsValueWhetherOrNotAPower) {
  const auto q = [&](std::int64_t p, std::int64_t d) { return *Rational::fraction(Integer(p), Integer(d)); };
  const auto log = [&](std::int64_t p, std::int64_t d) { return x.log(x.number(q(p, d))); };
  const auto values = std::to_array<std::pair<std::int64_t, std::int64_t>>(
      {{3, 8}, {5, 8}, {7, 8}, {5, 4}, {9, 8}, {27, 8}, {8, 27}, {4, 9}, {64, 27}, {8, 1}, {64, 1}, {12, 1}, {2, 3}});
  for (const auto &[p, d] : values) {
    const std::optional<double> near = x.nearest(log(p, d));
    ASSERT_TRUE(near.has_value()) << p << "/" << d;
    EXPECT_NEAR(*near, std::log(double(p) / double(d)), 1e-15) << p << "/" << d;
  }
  const auto ratio = [&](XId a, XId b) { return x.rational(x.quotient(a, b)); };
  EXPECT_FALSE(ratio(log(3, 8), log(2, 1)).has_value()); // 3/8 is no power of 2
  EXPECT_FALSE(ratio(log(9, 8), log(3, 2)).has_value()); // 9 = 3^2 and 8 = 2^3: no common exponent
  EXPECT_FALSE(ratio(log(5, 4), log(2, 1)).has_value());
  EXPECT_EQ(ratio(log(8, 1), log(2, 1)), Rational(3)); // b = 1: log 8 = 3 log 2
  EXPECT_EQ(ratio(log(64, 1), log(2, 1)), Rational(6));
  EXPECT_EQ(ratio(log(64, 27), log(4, 3)), Rational(3)); // 64/27 = (4/3)^3, though 64 is 2^6
  EXPECT_EQ(ratio(log(27, 8), log(3, 2)), Rational(3));
  EXPECT_EQ(ratio(log(8, 27), log(2, 3)), Rational(3)); // q < 1: log(8/27) = 3 log(2/3)
  EXPECT_EQ(ratio(log(4, 9), log(3, 2)), Rational(-2));
  const XId big = x.log(x.number(Rational(power2(60))));
  EXPECT_EQ(ratio(big, log(2, 1)), Rational(60));
  EXPECT_EQ(ratio(x.log(x.number(Rational(power2(60) * Integer(3)))), log(2, 1)), std::nullopt); // 3·2^60 is no power
  EXPECT_EQ(x.rational(log(1, 1)), Rational(0));
  const XId pi = x.log(x.pi()); // no rational: the log node itself, log π ≈ 1.1447298858494002
  EXPECT_FALSE(x.rational(pi).has_value());
  const std::optional<double> nearPi = x.nearest(pi);
  ASSERT_TRUE(nearPi.has_value());
  EXPECT_NEAR(*nearPi, std::log(3.141592653589793), 1e-15);
}

} // namespace
} // namespace marble::math
