// The sign of a value of open powers of one rational by its expansion in that rational's small power (ExactSmall.cpp,
// ExactExprs::small_sign): what no enclosure separates from 0 (ε = (1/2)^K, K past the enclosures' bits, cancelling
// in 1 + ε − 1) decided by the leading cluster of its series, with work polylog in K; exact cancellation is 0; a value
// of two bases is left to the others.

#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactSmallTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  // (p/r)^K, open past the enclosures' bits
  XId open(std::int64_t p, std::int64_t r, const Integer &k) { return x.pow_open(q(p, r), x.number(Rational(k))); }
  // ε = (1/2)^(2^k)
  XId eps(std::uint64_t k) { return open(1, 2, power2(k)); }
  XId one() { return n(1); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// A geometric family's free bit: cos²(φ/2) = 1/(1 + ε), so √(1/(1 + ε)) − 1, below 0 by −ε/2 + …, which the
// enclosures read as 0 past their bits; the tower of square roots built ε's number, 2^k bits, to decide it.
TEST_F(ExactSmallTest, AFreeBitsShareIsBelowOne) {
  for (const std::uint64_t k : {11U, 20U, 40U, 100U, 200U}) {
    const XId share = x.sqrt(x.quotient(one(), x.add(one(), eps(k))));
    EXPECT_EQ(x.is_zero(x.sub(share, one())), Truth::no) << k;
    EXPECT_EQ(x.less(share, one()), Truth::yes) << k;
    EXPECT_EQ(x.less(one(), share), Truth::no) << k;
  }
}

// halfTurn's arctan form at a free bit: 2·arctan(2√ε/(1 − ε + √((1 − ε)² + 4ε))) is 2·arctan √ε, below 2√ε by
// 2ε^(3/2)/3: the leading terms cancel exactly against 2√ε, a number or an open power, and the next order decides.
TEST_F(ExactSmallTest, AHalfTurnIsBelowItsLeadingTerm) {
  for (const std::uint64_t k : {10U, 11U, 20U, 100U}) {
    const XId e = eps(k);
    const XId root = x.sqrt(e);
    const XId den = x.add(
        std::vector<XId>{one(), x.neg(e), x.sqrt(x.add(x.mul(x.sub(one(), e), x.sub(one(), e)), x.mul(n(4), e)))});
    const XId angle = x.mul(n(2), x.atan(x.quotient(x.mul(n(2), root), den)));
    const XId lead = x.mul(n(2), open(1, 2, power2(k - 1))); // 2√ε as a power of 1/2
    EXPECT_EQ(x.less(angle, lead), Truth::yes) << k;
    EXPECT_EQ(x.less(lead, angle), Truth::no) << k;
    EXPECT_EQ(x.is_zero(x.sub(angle, lead)), Truth::no) << k;
  }
}

// A square's cancellation: (1 + ε)² − 1 − 2ε is ε², positive; (1 + ε)(1 − ε) − (1 − ε²) cancels exactly: 0.
TEST_F(ExactSmallTest, ExactCancellationIsZeroAndTheNextTermDecides) {
  const XId e = eps(30);
  const XId square = x.add(std::vector<XId>{x.mul(x.add(one(), e), x.add(one(), e)), x.neg(one()), x.mul(n(-2), e)});
  EXPECT_EQ(x.is_zero(square), Truth::no);
  EXPECT_EQ(x.less(n(0), square), Truth::yes);
  const XId product = x.sub(x.mul(x.add(one(), e), x.sub(one(), e)), x.sub(one(), x.mul(e, e)));
  EXPECT_EQ(x.is_zero(product), Truth::yes);
}

// arccos near 1: arccos(1/(1 + ε)) is √(2ε)·(1 − 5ε/12 + …), below √(2ε) and above 0.
TEST_F(ExactSmallTest, AnArccosNearOneIsBelowItsLeadingTerm) {
  const XId e = eps(25);
  const XId angle = x.acos(x.quotient(one(), x.add(one(), e)));
  EXPECT_EQ(x.less(n(0), angle), Truth::yes);
  EXPECT_EQ(x.less(angle, x.sqrt(x.mul(n(2), e))), Truth::yes);
}

// A base above 1: (2)^K is (1/2)^(−K), huge, so 1/(2^K + 1) − 1/2^K is −1/(2^K(2^K + 1)) < 0.
TEST_F(ExactSmallTest, AHugePowerIsTheSmallPowersInverse) {
  const XId big = open(2, 1, power2(30));
  const XId gap = x.sub(x.quotient(one(), x.add(big, one())), x.quotient(one(), big));
  EXPECT_EQ(x.less(gap, n(0)), Truth::yes);
}

// Two bases are no one series: the value is left to the other procedures (it is not 0, and nothing says it is).
TEST_F(ExactSmallTest, TwoBasesAreLeftToTheOthers) {
  const Integer k = power2(30);
  const XId two = x.sqrt(x.add(one(), open(1, 2, k)));
  const XId three = x.sqrt(x.add(one(), open(1, 3, k)));
  EXPECT_NE(x.is_zero(x.sub(two, three)), Truth::yes);
}

// A complex value of open powers is decided through its real and imaginary parts (ExactParts.cpp), each a real value
// small_sign decides, as the radicals and the tower are reached: (√(1/(1 + ε)) − 1)·(1 + i) and i·(√(1/(1 + ε)) − 1)
// are not 0, which no enclosure separates from 0 past its bits.
TEST_F(ExactSmallTest, AComplexValueIsDecidedThroughItsParts) {
  for (const std::uint64_t k : {11U, 100U}) {
    const XId gap = x.sub(x.sqrt(x.quotient(one(), x.add(one(), eps(k)))), one());
    EXPECT_EQ(x.is_zero(x.mul(gap, x.add(one(), x.imag()))), Truth::no) << k;
    EXPECT_EQ(x.is_zero(x.mul(x.imag(), gap)), Truth::no) << k;
    EXPECT_EQ(x.equals(x.mul(x.imag(), x.add(gap, one())), x.imag()), Truth::no) << k;
  }
}

// The work is polylog in the exponent: the free bit's question at K = 2^20 and at K = 2^200 costs about the same, a few
// thousand steps.
TEST_F(ExactSmallTest, TheWorkIsPolylogInTheExponent) {
  const auto cost = [&](std::uint64_t k) {
    Context fresh;
    Formulas f;
    ExactExprs y(fresh, f);
    const XId e = y.pow_open(y.number(*Rational::fraction(Integer(1), Integer(2))), y.number(Rational(power2(k))));
    const XId share = y.sqrt(y.quotient(y.number(Rational(1)), y.add(y.number(Rational(1)), e)));
    const std::uint64_t before = fresh.work_spent();
    EXPECT_EQ(y.less(share, y.number(Rational(1))), Truth::yes) << k;
    return fresh.work_spent() - before;
  };
  const std::uint64_t at20 = cost(20);
  const std::uint64_t at200 = cost(200);
  EXPECT_LE(at200, 2 * at20 + 1'000);
  EXPECT_LE(at200, 100'000U);
}

// The sign of a polynomial in a tiny ε is its least nonzero coefficient's: random cubics with small coefficients,
// some leading ones 0, as P(ε) and as √(1 + P(ε)) − 1, against that answer.
TEST_F(ExactSmallTest, APolynomialInATinyPowerHasItsLeastCoefficientsSign) {
  std::mt19937 random(24'10'2026); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uniform_int_distribution<int> coefficient(-3, 3);
  const Integer k = power2(12);
  for (int round = 0; round < 60; ++round) {
    std::vector<int> a(4);
    for (int &c : a) {
      c = coefficient(random);
    }
    a[0] = 0; // P(0) = 0: the cancellation the enclosures cannot see
    std::vector<XId> terms;
    int expected = 0;
    for (std::size_t j = 1; j < a.size(); ++j) {
      terms.push_back(x.mul(n(a[j]), open(1, 2, k * Integer(static_cast<std::int64_t>(j)))));
      if (expected == 0 && a[j] != 0) {
        expected = a[j] > 0 ? 1 : -1;
      }
    }
    const XId p = x.add(terms);
    const XId shifted = x.sub(x.sqrt(x.add(one(), p)), one());
    for (const XId v : {p, shifted}) {
      if (expected == 0) {
        EXPECT_EQ(x.is_zero(v), Truth::yes) << round;
      } else {
        EXPECT_EQ(x.less(n(0), v), expected > 0 ? Truth::yes : Truth::no) << round;
        EXPECT_EQ(x.less(v, n(0)), expected < 0 ? Truth::yes : Truth::no) << round;
      }
    }
  }
}

} // namespace
} // namespace marble::math
