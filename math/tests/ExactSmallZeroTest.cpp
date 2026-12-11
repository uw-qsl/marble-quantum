// A value of open powers whose series cancels to its rest (ExactSmallZero.cpp): an algebraic one is 0 once its rest is
// below its separation bound, a rational combination of angles plus an algebraic part is 0 where both are, at any
// exponent and within a recipe's limit; a value neither proves is left undecided at once, not expanded until its
// limit ((1/(1 + ε))·(1 + ε) − 1 is not to spend the whole recipe, nor a tie in less() twice that).

#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactSmallZeroTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  // ε = (1/2)^(2^k), open past the enclosures' bits
  XId eps(std::uint64_t k) { return x.pow_open(q(1, 2), x.number(Rational(power2(k)))); }
  XId one() { return n(1); }
  // the work of `decide`, and no decision stopped at its limit on the way
  template <class F> std::uint64_t work(F decide) {
    const std::uint64_t before = ctx.work_spent();
    decide();
    EXPECT_EQ(ctx.undecided(), 0U);
    return ctx.work_spent() - before;
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// Ties: 1/(1 + ε) and √ of it are infinite series, so their products with (1 + ε) and √(1 + ε) cancel to
// a rest that never vanishes; each is proved 0, and a tie in less() is no, at ε = 2^(−2^11) as at 2^(−2^100), where
// the tower cannot build ε, within a recipe's limit.
TEST_F(ExactSmallZeroTest, AnAlgebraicTieIsProvedZero) {
  for (const std::uint64_t k : {11U, 100U}) {
    const XId e = eps(k);
    const XId inverse = x.sub(x.mul(x.quotient(one(), x.add(one(), e)), x.add(one(), e)), one());
    const XId product = x.mul(x.sqrt(x.quotient(one(), x.add(one(), e))), x.sqrt(x.add(one(), e)));
    const std::uint64_t spent = work([&] {
      EXPECT_EQ(x.is_zero(inverse), Truth::yes) << k;
      EXPECT_EQ(x.is_zero(x.sub(product, one())), Truth::yes) << k;
      EXPECT_EQ(x.less(product, one()), Truth::no) << k;
      EXPECT_EQ(x.less(one(), product), Truth::no) << k;
    });
    EXPECT_LT(spent, ctx.budget().decision_steps) << k;
  }
}

// The proof's work is the form's, not the exponent's: the same tie at 2^(−2^20) and at 2^(−2^200) costs about the same.
TEST_F(ExactSmallZeroTest, TheProofsWorkIsPolylogInTheExponent) {
  const auto cost = [](std::uint64_t k) {
    Context fresh;
    Formulas f;
    ExactExprs y(fresh, f);
    const XId e = y.pow_open(y.number(*Rational::fraction(Integer(1), Integer(2))), y.number(Rational(power2(k))));
    const XId one = y.number(Rational(1));
    const XId tie = y.sub(y.mul(y.sqrt(y.quotient(one, y.add(one, e))), y.sqrt(y.add(one, e))), one);
    EXPECT_EQ(y.is_zero(tie), Truth::yes) << k;
    return fresh.work_spent();
  };
  EXPECT_LE(cost(200), 2 * cost(20));
}

// The bound proves no value 0 that is not: √(1 + ε) and 1/(1 + ε) less their series to degree d are not 0, their leads
// binom(1/2, d + 1)·ε^(d + 1) and (−ε)^(d + 1) past every order below, each cancelling to a rest first.
TEST_F(ExactSmallZeroTest, ALeadPastTheCancellationIsNoZero) {
  const XId e = eps(20);
  const XId root = x.sqrt(x.add(one(), e));
  const XId inverse = x.quotient(one(), x.add(one(), e));
  std::vector<XId> binomials{one()};
  std::vector<XId> geometric{one()};
  Rational binomial(1);
  XId power = one();
  for (std::int64_t d = 1; d <= 6; ++d) {
    binomial = binomial * *Rational::fraction(Integer(3 - (2 * d)), Integer(2 * d));
    power = x.mul(power, e);
    binomials.push_back(x.mul(x.number(binomial), power));
    geometric.push_back(x.mul(n(d % 2 == 0 ? 1 : -1), power));
    const int next = binomial * *Rational::fraction(Integer(1 - (2 * d)), Integer(2 * (d + 1))) > Rational(0) ? 1 : -1;
    work([&] {
      EXPECT_EQ(x.less(n(0), x.sub(root, x.add(binomials))), next > 0 ? Truth::yes : Truth::no) << d;
      EXPECT_EQ(x.less(n(0), x.sub(inverse, x.add(geometric))), d % 2 == 1 ? Truth::yes : Truth::no) << d;
    });
  }
}

// a / 0 = 0 where the 0 is a cancellation: the quotient by it is 0, and adding ε to it is above 0.
TEST_F(ExactSmallZeroTest, AQuotientByACancellationIsZero) {
  const XId e = eps(40);
  const XId zero = x.sub(x.mul(x.quotient(one(), x.add(one(), e)), x.add(one(), e)), one());
  const XId v = x.quotient(e, zero);
  work([&] {
    EXPECT_EQ(x.is_zero(v), Truth::yes);
    EXPECT_EQ(x.less(n(0), x.add(v, e)), Truth::yes);
  });
}

// Angles: arctan ε + arctan(1/ε) = π/2, and 2·arctan √ε = arctan(2√ε/(1 − ε)) (the double angle), each 0 by its
// angles' product (a positive real) at a rest below π; arctan ε against ε is not 0 (Baker), and its lead −ε³/3 lies
// past the first order, which the expansion reaches.
TEST_F(ExactSmallZeroTest, AnAngleIdentityIsProvedZero) {
  for (const std::uint64_t k : {11U, 100U}) {
    const XId e = eps(k);
    const XId quarter = x.mul(q(1, 2), x.pi());
    const XId reflection = x.sub(x.add(x.atan(e), x.atan(x.quotient(one(), e))), quarter);
    const XId root = x.sqrt(e);
    const XId twice = x.sub(x.mul(n(2), x.atan(root)), x.atan(x.quotient(x.mul(n(2), root), x.sub(one(), e))));
    work([&] {
      EXPECT_EQ(x.is_zero(reflection), Truth::yes) << k;
      EXPECT_EQ(x.is_zero(twice), Truth::yes) << k;
      EXPECT_EQ(x.less(x.atan(e), e), Truth::yes) << k;
      EXPECT_EQ(x.less(e, x.atan(e)), Truth::no) << k;
    });
  }
}

// A value whose angles are not a rational combination (a product of two) has no proof of 0: a tie is left undecided
// at once, with no decision stopped at its limit.
TEST_F(ExactSmallZeroTest, AProductOfAnglesIsLeftUndecidedAtOnce) {
  const XId e = eps(30);
  const XId root = x.sqrt(e);
  const XId a = x.mul(n(2), x.atan(root));
  const XId b = x.atan(x.quotient(x.mul(n(2), root), x.sub(one(), e)));
  const std::uint64_t spent = work([&] { EXPECT_NE(x.is_zero(x.sub(x.mul(a, a), x.mul(b, b))), Truth::no); });
  EXPECT_LT(spent, ctx.budget().decision_steps);
}

// A zero question of a value that reads open powers is answered by their small power before any procedure builds
// their numbers: the expansion of the formal identities would build (1/2)^b as a number of b bits where b is within the
// expansion's terms, so it is asked after small_sign, and the work does not grow with b (it did, 2,048 to 65,536).
TEST_F(ExactSmallZeroTest, OpenPowersAreDecidedBeforeTheirNumbersAreBuilt) {
  const auto spent = [&](std::uint64_t bits) {
    Context fresh;
    Formulas arena;
    ExactExprs y(fresh, arena);
    const XId one = y.number(Rational(1));
    const XId e = y.pow_open(y.number(*Rational::fraction(Integer(1), Integer(2))),
                             y.number(Rational(Integer::from_natural(bits))));
    const XId inverse = y.sub(y.mul(y.quotient(one, y.add(one, e)), y.add(one, e)), one);
    const std::uint64_t before = fresh.work_spent();
    EXPECT_EQ(y.is_zero(inverse), Truth::yes) << bits;
    return fresh.work_spent() - before;
  };
  const std::uint64_t least = spent(2048);
  EXPECT_LE(spent(65536), 2 * least);
}

// A gap asked of less() and then of is_zero() is expanded once (small_sign's answers kept by node).
TEST_F(ExactSmallZeroTest, AGapIsExpandedOnce) {
  const XId e = eps(50);
  const XId product = x.mul(x.sqrt(x.quotient(one(), x.add(one(), e))), x.sqrt(x.add(one(), e)));
  const std::uint64_t first = work([&] { EXPECT_EQ(x.is_zero(x.sub(one(), product)), Truth::yes); });
  const std::uint64_t again = work([&] { EXPECT_EQ(x.less(product, one()), Truth::no); });
  EXPECT_LT(again, first);
}

// Random identities in a tiny ε: P·(1/P) − 1 and √(P²) − |P| are 0 for any P with a nonzero constant term, and
// P·(1/P) − 1 + c·ε^j is c's sign; each within a recipe's limit, no decision stopped.
TEST_F(ExactSmallZeroTest, RandomIdentitiesAreProvedZero) {
  std::mt19937 random(25'10'2026); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uniform_int_distribution<int> coefficient(-3, 3);
  const Integer k = power2(12);
  for (int round = 0; round < 12; ++round) {
    std::vector<XId> terms;
    for (int j = 0; j < 4; ++j) {
      const int c = j == 0 ? 1 + std::abs(coefficient(random)) : coefficient(random);
      terms.push_back(x.mul(n(c), x.pow_open(q(1, 2), x.number(Rational(k * Integer(j))))));
    }
    const XId p = x.add(terms);
    const XId inverse = x.sub(x.mul(p, x.quotient(one(), p)), one());
    const int c = coefficient(random);
    const XId shifted = x.add(inverse, x.mul(n(c), x.pow_open(q(1, 2), x.number(Rational(k * Integer(2))))));
    const std::uint64_t spent = work([&] {
      EXPECT_EQ(x.is_zero(inverse), Truth::yes) << round;
      EXPECT_EQ(x.is_zero(x.sub(x.sqrt(x.mul(p, p)), x.abs(p))), Truth::yes) << round;
      EXPECT_EQ(x.less(n(0), shifted), c > 0 ? Truth::yes : Truth::no) << round;
    });
    EXPECT_LT(spent, ctx.budget().decision_steps) << round;
  }
}

} // namespace
} // namespace marble::math
