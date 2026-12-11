// The meter and the cost of the ordinals: the work is charged as it is done, so a comparison never reads
// far past its limit; the cost is near-linear in the nodes of the values (a sum or a product nested n deep costs n, not
// n²); a difference at the first term costs the first term; and what is expanded is expanded within the allowance.
// Every bound is steps or nodes, never time.

#include <compare>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "Ordinal.h"

namespace marble::normalize {
namespace {

using math::Integer;

class Meter : public ::testing::Test {
protected:
  Ordinal n(std::int64_t k) { return *p.naturalIfNonnegative(Integer(k)); }
  Ordinal w(std::int64_t k) { return p.omegaTo(n(k)); }
  Ordinal plus(const Ordinal &a, const Ordinal &b) { return p.plus(a, b); }
  Ordinal times(const Ordinal &a, const Ordinal &b) { return p.times(a, b); }
  // a less k, which the test knows is possible: w(9) (and a failure) where it is not
  Ordinal cut(const Ordinal &a, std::int64_t k) {
    const std::optional<Ordinal> out = p.minus(a, Integer(k));
    EXPECT_TRUE(out.has_value());
    return out.value_or(w(9));
  }
  Ordinals p;
};

TEST_F(Meter, TheWorkIsChargedAsItIsDoneAndNeverFarPastTheLimit) {
  // S = 1 + w + … + wⁿ, w = ω^5 (a power per term): S·S·s against (S + 1)·s·a. The expansion of S² has 2n + 1 monomials
  // from (n + 1)² pairs, each charged as it is made.
  for (const int count : {300, 1000, 6000}) {
    Ordinals q;
    const Ordinal wq = q.omegaTo(q.natural(5U));
    std::vector<Ordinal> parts{q.natural(1U)};
    Ordinal power = wq;
    for (int k = 1; k <= count; ++k) {
      parts.push_back(power);
      power = q.times(power, wq);
    }
    const Ordinal sum = q.sum(parts);
    const Ordinal s = q.plus(q.omegaTo(q.omegaTo(q.natural(1U))), q.natural(1U));
    const Ordinal a = q.plus(q.omegaTo(q.natural(1U)), q.natural(1U));
    const Ordinal x = q.times(q.times(sum, sum), s);
    const Ordinal y = q.times(q.times(q.plus(sum, q.natural(1U)), s), a);
    const Ordinals::Compared c = q.compare(x, y, 100'000);
    // one more unit of work than the limit at most: a pair of monomials, a node, a term
    EXPECT_LE(c.steps, 100'000U + 4U * static_cast<std::uint64_t>(count)) << count;
  }
}

TEST_F(Meter, AFirstTermDifferenceCostsTheFirstTermWhateverIsShared) {
  // c·c·s against e·e·s·t, c's top term ω^1000 against e's ω^n: the shared s is factored and D₁ expanded before any
  // term is read, so the steps are linear in the parts
  std::uint64_t last = 0;
  for (const int count : {10, 50, 100, 200, 400}) {
    Ordinals q;
    std::vector<Ordinal> cs;
    std::vector<Ordinal> es;
    for (int k = 1; k <= count; ++k) {
      cs.push_back(q.omegaTo(*q.naturalIfNonnegative(Integer(k))));
      es.push_back(q.omegaTo(*q.naturalIfNonnegative(Integer(k))));
    }
    cs.push_back(q.omegaTo(q.natural(1000U)));
    const Ordinal c = q.sum(cs);
    const Ordinal e = q.sum(es);
    const Ordinal s = q.plus(q.omegaTo(q.omegaTo(q.natural(1U))), q.natural(1U));
    const Ordinal t = q.plus(q.omegaTo(q.natural(1U)), q.natural(1U));
    const Ordinals::Compared r = q.compare(q.times(q.times(c, c), s), q.times(q.times(q.times(e, e), s), t));
    ASSERT_TRUE(r.order.has_value()) << count;
    EXPECT_EQ(r.order, std::strong_ordering::greater) << count;
    EXPECT_LT(r.steps, 40U * static_cast<std::uint64_t>(count) + 400U) << count; // linear in the parts, never n²
    last = r.steps;
  }
  EXPECT_GT(last, 0U);
}

TEST_F(Meter, ADistributionOfASharedFactorCostsASmallNumberOfStepsASummand) {
  // F·(a₁ + … + a_m + 2) against F·a₁ + … + F·a_m + 1, F = (ω³ + 1) squared ten times (2^10 binomials in a DAG of ten
  // nodes). The reduction is linear in m: it is given what the difference needs, and the base decides it at 9 steps a
  // summand.
  for (const int count : {100, 1000, 3000, 10000, 12000, 20000}) {
    Ordinals q;
    Ordinal f = q.plus(q.omegaTo(q.natural(3U)), q.natural(1U));
    for (int k = 0; k < 10; ++k) {
      f = q.times(f, f);
    }
    std::vector<Ordinal> as;
    std::vector<Ordinal> fs;
    for (int k = 0; k < count; ++k) {
      as.push_back(q.omegaTo(*q.naturalIfNonnegative(Integer(k + 1))));
      fs.push_back(q.times(f, as.back()));
    }
    as.push_back(q.natural(2U));
    fs.push_back(q.natural(1U));
    const Ordinal left = q.times(f, q.sum(as));
    const Ordinal right = q.sum(fs);
    // The allowance of a check (Queries::checkAllowance): the normalization of `count` summands past the default limit
    // by a term each, 8 steps of the 9 a summand costs; the default limit alone runs out from 12,000 summands.
    const std::uint64_t allowance = kDevelopmentCheckTerms + 8U * static_cast<std::uint64_t>(count);
    // (first, in a pool that has compared nothing: a second comparison reads what the first kept)
    EXPECT_EQ(q.compare(left, right).order.has_value(), count < 12000) << count;
    const Ordinals::Compared c = q.compare(left, right, allowance);
    ASSERT_TRUE(c.order.has_value()) << count;
    EXPECT_EQ(c.order, std::strong_ordering::greater) << count;
    EXPECT_LE(c.steps, 9U * static_cast<std::uint64_t>(count) + 200U) << count; // linear, and the base's 9 a summand
    const Ordinals::Compared back = q.compare(right, left, allowance);
    ASSERT_TRUE(back.order.has_value()) << count;
    EXPECT_EQ(back.order, std::strong_ordering::less) << count;
  }
}

TEST_F(Meter, ASumNestedDeepCostsItsNodes) {
  // x(k+1) = x(k) + ω^(k+1)·y: n levels, a new leaf at each. A level that copied the polynomial below would hold n²
  // monomials; the cost stays linear in the nodes.
  for (const int count : {100, 400}) {
    Ordinals q;
    const Ordinal yq = q.omegaTo(q.omegaTo(q.natural(1U)));
    Ordinal x = q.natural(1U);
    for (int k = 0; k < count; ++k) {
      x = q.plus(x, q.times(q.omegaTo(*q.naturalIfNonnegative(Integer(k + 1))), yq));
    }
    const Ordinal wq = q.omegaTo(q.natural(7U));
    const Ordinals::Compared c = q.compare(x, q.plus(x, q.natural(1U)));
    const Ordinals::Compared d = q.compare(q.times(x, wq), q.plus(q.times(x, wq), wq));
    ASSERT_TRUE(c.order.has_value() && d.order.has_value()) << count;
    EXPECT_EQ(c.order, std::strong_ordering::less);
    EXPECT_EQ(d.order, std::strong_ordering::less);
    const std::uint64_t nodes = q.stats().nodes;
    EXPECT_LT(c.steps, 40U * nodes) << count; // a constant a node (the phases double: 5 times the reduction)
    EXPECT_LT(d.steps, 80U * nodes) << count;
  }
}

TEST_F(Meter, AProductFoldedFromDistinctFactorsCostsItsNodes) {
  // n distinct binomials, folded to the left; the cost is linear in the nodes
  for (const int count : {100, 200, 400, 1600}) {
    Ordinals q;
    std::vector<Ordinal> f;
    std::vector<Ordinal> g;
    for (int k = 0; k < count; ++k) {
      f.push_back(q.plus(q.omegaTo(*q.naturalIfNonnegative(Integer(k + 1))), q.natural(1U)));
      g.push_back(k == count / 2 ? q.plus(q.omegaTo(*q.naturalIfNonnegative(Integer(k + 1))), q.natural(2U))
                                 : f.back());
    }
    const Ordinal x = q.product(f);
    const Ordinals::Compared changed = q.compare(x, q.product(g));
    const Ordinals::Compared one = q.compare(x, q.plus(x, q.natural(1U)));
    ASSERT_TRUE(changed.order.has_value() && one.order.has_value()) << count;
    EXPECT_EQ(changed.order, std::strong_ordering::less);
    EXPECT_EQ(one.order, std::strong_ordering::less);
    const std::uint64_t nodes = q.stats().nodes;
    EXPECT_LT(changed.steps, 8U * nodes) << count;
    EXPECT_LT(one.steps, 8U * nodes) << count;
  }
}

TEST_F(Meter, AMinusReadsItsFinitePartOncePerNode) {
  // x(i+1) = (x(i) + 5) less 1, 3,000 deep: each minus asks the finite part of the node below, which is cached
  Ordinal x = plus(w(1), n(10));
  for (int i = 0; i < 3000; ++i) {
    x = p.minus(plus(x, n(5)), Integer(1)).value_or(Ordinal());
  }
  EXPECT_LT(p.stats().finiteVisits, 8U * 3000U); // a few nodes each, never the subDAG of each
}

TEST_F(Meter, AMinusOnAFinitePartThatWasClampedIsNoSmallerForIt) {
  // x = 3^(2^64): its finite part is clamped when y = x less 5 asks for it (at 6, giving 1); a cached 1 taken for y's
  // finite part would make y less 3 impossible, and y less 1 zero
  Ordinal x = n(3);
  for (int i = 0; i < 64; ++i) {
    x = times(x, x);
  }
  const Ordinal y = cut(x, 5);
  EXPECT_TRUE(p.minus(y, Integer(3)).has_value());
  EXPECT_FALSE(cut(y, 1).isZero());
  EXPECT_TRUE(p.minus(cut(y, 3), Integer(7)).has_value());
  // and a small one is exact: 2·3 less 5 is 1, less 1 more is 0, less 2 more is impossible
  const Ordinal six = times(n(2), n(3));
  const Ordinal one = cut(six, 5);
  EXPECT_FALSE(p.minus(one, Integer(2)).has_value());
  EXPECT_TRUE(cut(one, 1).isZero());
}

TEST_F(Meter, AWholeDifferenceIsExpandedWhereNothingIsShared) {
  // (x + 1)² against x² + 1, x = 3^(2^64): no leaf is shared, the difference (x + 1)² − x² − 1 = 2x is found by
  // expanding it, and nothing is read as a number (dropped, the program is refused)
  Ordinal x = n(3);
  for (int i = 0; i < 64; ++i) {
    x = times(x, x);
  }
  const Ordinal x1 = plus(x, n(1));
  const Ordinals::Compared c = p.compare(times(x1, x1), plus(times(x, x), n(1)));
  ASSERT_TRUE(c.order.has_value());
  EXPECT_EQ(c.order, std::strong_ordering::greater);
  EXPECT_LT(c.steps, 40U * 64U); // a few dozen a squaring
  // and the sum of squares: (a + b)² against a² + b² + 2ab with a, b sums of ω-powers, expanded whole
  const Ordinal a = plus(w(3), n(1));
  const Ordinal b = plus(w(2), n(2));
  const Ordinal sq = times(plus(a, b), plus(a, b));
  const Ordinal expanded = plus(plus(times(a, a), times(b, b)), times(n(2), times(a, b)));
  const Ordinals::Compared e = p.compare(sq, expanded);
  ASSERT_TRUE(e.order.has_value());
  EXPECT_EQ(e.order, std::strong_ordering::equal);
  EXPECT_LT(e.steps, 400U);
}

TEST_F(Meter, ANodeOfValueZeroIsNeverBuilt) {
  // minus(2·2, 4) is a node of value 0, which must be the null handle, whatever it is made of: a stream (a null
  // exponent is the finite part) and a product (a zero factor) need it to know the 0 they know. Otherwise z·ω against
  // z·ω² compares less, ω^(z·ω) against ω^(z·ω²) compares less, and (2^127 + 1)·ω^(z·x) + y less 1 is one too many.
  const Ordinal z = p.minus(times(n(2), n(2)), Integer(4)).value_or(w(1));
  EXPECT_TRUE(z.isZero());
  EXPECT_TRUE(cut(plus(times(n(2), n(3)), n(1)), 7).isZero());      // a sum of numbers, less its value
  EXPECT_FALSE(cut(plus(w(1), n(3)), 3).isZero());                  // an ω is left
  EXPECT_FALSE(cut(times(n(2), n(3)), 5).isZero());                 // 1 is left
  EXPECT_FALSE(p.minus(times(n(2), n(3)), Integer(7)).has_value()); // more than there is
  EXPECT_EQ(p.compare(times(z, w(1)), times(z, w(2))).order, std::strong_ordering::equal);
  EXPECT_EQ(p.compare(p.omegaTo(times(z, w(1))), n(1)).order, std::strong_ordering::equal);
  EXPECT_TRUE(p.omegaTo(z).identical(n(1)));
  // a case of that kind: ((2^127 + 1)·ω^(z·x) + 2^256) less 1, which is 2^127 + 2^256, as a number and as terms
  Ordinal big = n(2);
  for (int i = 0; i < 8; ++i) {
    big = times(big, big);
  }
  const Integer half = *Integer::from_decimal("170141183460469231731687303715884105729"); // 2^127 + 1
  const Ordinal v = cut(plus(times(*p.naturalIfNonnegative(half), p.omegaTo(times(z, w(3)))), big), 1);
  const Ordinal expected = plus(*p.naturalIfNonnegative(half - Integer(1)), big);
  EXPECT_EQ(p.compare(v, expected).order, std::strong_ordering::equal);
  EXPECT_EQ(p.compare(expected, v).order, std::strong_ordering::equal);
  EXPECT_EQ(p.text(v, 5), p.text(expected, 5));
}

TEST_F(Meter, EqualSumsAreOneNodeWhateverTheOrder) {
  const Ordinal a = plus(w(1), w(2));
  const Ordinal b = plus(w(2), w(1));
  EXPECT_TRUE(a.identical(b));
  EXPECT_TRUE(times(w(1), w(2)).identical(times(w(2), w(1))));
}

} // namespace
} // namespace marble::normalize
