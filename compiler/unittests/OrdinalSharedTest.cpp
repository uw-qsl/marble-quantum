// The ordinals of shared values: a value used twice is one node, a natural is a leaf with a
// multiplicity (never a number the size of the program), and a comparison costs the nodes of the values, not the terms
// of their expansion. Every bound is work (steps, nodes interned), never time.

#include <compare>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "Ordinal.h"

namespace marble::normalize {
namespace {

using math::Integer;

TEST(OrdinalsShared, EqualExpressionsAreOneNode) {
  Ordinals p;
  const Ordinal a = p.plus(p.omegaTo(p.natural(2U)), p.natural(1U));
  const std::size_t before = p.stats().nodes;
  const Ordinal b = p.plus(p.omegaTo(p.natural(2U)), p.natural(1U));
  EXPECT_TRUE(a.identical(b));
  EXPECT_EQ(p.stats().nodes, before);
  const Ordinal c = p.plus(p.natural(1U), p.omegaTo(p.natural(2U))); // the order of a sum is none
  EXPECT_TRUE(a.identical(c));
}

TEST(OrdinalsShared, ANaturalPowerIsNeverMultipliedOut) {
  // X(k+1) = X(k)·X(k) from 2·U: a power is a node, not a number the size of its value. Here it is k + 2 nodes.
  Ordinals p;
  const Ordinal u = p.omegaTo(p.natural(1U));
  Ordinal x = p.times(p.natural(2U), u);
  for (int k = 0; k < 64; ++k) {
    x = p.times(x, x);
  }
  EXPECT_LT(p.stats().nodes, 200U);
  const Ordinal x1 = p.plus(x, p.natural(1U));
  const Ordinals::Compared c = p.compare(x, x1);
  EXPECT_TRUE(c.order.has_value());
  EXPECT_EQ(c.order, std::strong_ordering::less);
  EXPECT_LT(c.steps, 40U * 64U); // a few dozen a squaring (the limbs of the coefficients are steps too)
  Ordinal pure = p.natural(3U);  // 3^(2^64): a leaf, not a number
  for (int k = 0; k < 64; ++k) {
    pure = p.times(pure, pure);
  }
  const Ordinals::Compared d = p.compare(pure, p.plus(pure, p.natural(1U)));
  EXPECT_TRUE(d.order.has_value());
  EXPECT_EQ(d.order, std::strong_ordering::less);
  EXPECT_LT(d.steps, 40U * 64U);
  // small powers are read as numbers, exactly: 3^8 against 3^7·3
  Ordinal q = p.natural(3U);
  for (int k = 0; k < 3; ++k) {
    q = p.times(q, q);
  }
  const Ordinal r = p.times(p.times(p.natural(3U), p.natural(3U)), p.natural(3U));
  EXPECT_EQ(p.compare(q, r).order, std::strong_ordering::greater);
  EXPECT_EQ(p.compare(r, q).order, std::strong_ordering::less);
}

TEST(OrdinalsShared, ASharedDagIsComparedAtTheCostOfItsNodes) {
  // X(k+1) = X(k) ⊗ X(k) over binomials, compare(X, X + 1)
  for (const int k : {8, 16, 18, 30, 64}) {
    Ordinals p;
    Ordinal x = p.plus(p.omegaTo(p.natural(1U)), p.natural(1U));
    for (int i = 0; i < k; ++i) {
      x = p.times(p.plus(x, p.natural(1U)), p.plus(x, p.natural(2U)));
    }
    EXPECT_LT(p.stats().nodes, 10U * static_cast<std::size_t>(k) + 20U) << k;
    const Ordinals::Compared c = p.compare(x, p.plus(x, p.natural(1U)));
    EXPECT_TRUE(c.order.has_value()) << k;
    EXPECT_EQ(c.order, std::strong_ordering::less) << k;
    EXPECT_LT(c.steps, 100U * static_cast<std::uint64_t>(k) + 100U) << k;
    EXPECT_EQ(p.compare(x, x).steps, 0U); // identical: nothing is read
  }
}

TEST(OrdinalsShared, RandomDagsOfSmallExpansionAreNeverExhausted) {
  // No comparison of these random DAGs runs out at the limit used here (100,000 steps).
  for (const unsigned seed : {36U, 37U, 38U, 39U}) {
    std::mt19937 gen(seed);
    Ordinals p;
    std::vector<Ordinal> pool{p.natural(0U), p.natural(1U), p.natural(2U), p.omegaTo(p.natural(1U))};
    for (int i = 0; i < 40; ++i) {
      const Ordinal a = pool[gen() % pool.size()];
      const Ordinal b = pool[gen() % pool.size()];
      switch (gen() % 3) {
      case 0:
        pool.push_back(p.plus(a, b));
        break;
      case 1:
        pool.push_back(p.times(a, b));
        break;
      default:
        pool.push_back(p.omegaTo(p.plus(a, p.natural(1U))));
        break;
      }
    }
    int exhausted = 0;
    for (const Ordinal &a : pool) {
      for (const Ordinal &b : pool) {
        const Ordinals::Compared ab = p.compare(a, b, 100'000);
        const Ordinals::Compared ba = p.compare(b, a, 100'000);
        exhausted += ab.order.has_value() ? 0 : 1;
        if (ab.order.has_value() && ba.order.has_value()) {
          EXPECT_EQ(*ab.order, 0 <=> (*ba.order <=> 0)); // antisymmetric
        }
      }
    }
    EXPECT_EQ(exhausted, 0) << seed;
  }
}

TEST(OrdinalsShared, TheFinitePartOfSharedNestedDifferencesIsReadOncePerNode) {
  // x(i+1) = (x(i) − 1) + (x(i) − 2) shares x(i) between two minus nodes. A memo per minus node
  // (and per cap) would walk the DAG once per path, 2^60 here; one clamp for the whole walk visits each node once.
  Ordinals p;
  Ordinal x = p.plus(p.omegaTo(p.natural(1U)), p.natural(1000000U));
  for (int i = 0; i < 60; ++i) {
    x = p.plus(p.minus(x, Integer(1)).value_or(Ordinal()), p.minus(x, Integer(2)).value_or(Ordinal()));
  }
  EXPECT_LT(p.stats().finiteVisits,
            120U * p.stats().nodes); // 120 walks of the DAG so far, each node once (not 2^60 paths)
  const std::uint64_t built = p.stats().finiteVisits;
  EXPECT_TRUE(p.minus(x, Integer(1000000)).has_value()); // the finite part is about 10^6 · 2^60
  const Integer huge = *Integer::from_decimal("1000000000000000000000000000000"); // 10^30
  EXPECT_FALSE(p.minus(x, huge).has_value());
  EXPECT_LE(p.stats().finiteVisits - built, 2U * p.stats().nodes);
}

TEST(OrdinalsShared, WhatDependsOnANodeAloneIsMadeOncePerPool) {
  // Each comparison is a run, and the term sources, numbers and orders of the nodes it reads belong to the pool: a
  // second comparison of the same values makes none, and costs nothing.
  Ordinals p;
  const auto wide = [&](int k, std::int64_t last) {
    std::vector<Ordinal> f;
    for (int i = 1; i <= k; ++i) {
      f.push_back(p.plus(p.omegaTo(p.omegaTo(*p.naturalIfNonnegative(Integer(i)))),
                         *p.naturalIfNonnegative(Integer(i == k ? last : 1))));
    }
    return p.product(f);
  };
  const Ordinal a = wide(20, 1);
  const Ordinal b = wide(20, 2);
  const Ordinals::Compared first = p.compare(a, b);
  ASSERT_TRUE(first.order.has_value());
  const Ordinals::Stats made = p.stats();
  EXPECT_GT(made.orders, 0U);
  const Ordinals::Compared again = p.compare(a, b); // the same pair: the order found, nothing read
  EXPECT_EQ(again.order, first.order);
  EXPECT_EQ(again.steps, 0U);
  EXPECT_EQ(p.stats().orders, made.orders);
  // another pair of the same shared factors: their terms are not read again
  const Ordinal c = wide(20, 3);
  const Ordinals::Compared other = p.compare(a, c);
  ASSERT_TRUE(other.order.has_value());
  EXPECT_LT(other.steps, 20U * 20U * 20U); // a few terms of each, never the 2^20
  // numbers: built once, read from the cache after
  const Ordinal big = p.times(p.natural(1000000007U), p.natural(998244353U));
  const Ordinal bigger = p.plus(big, p.natural(1U));
  EXPECT_EQ(p.compare(bigger, big).order, std::strong_ordering::greater);
  const std::size_t numbers = p.stats().numbers;
  EXPECT_GT(numbers, 0U);
  EXPECT_EQ(p.compare(big, bigger).order, std::strong_ordering::less);
  EXPECT_EQ(p.stats().numbers, numbers);
}

TEST(OrdinalsShared, AZeroThatIsNotWrittenAsZeroIsZero) {
  // ((2·3 − 1) + 2) − 3 − 4 is 0, a product of naturals kept as a product; it is not above 0
  Ordinals p;
  const Ordinal six = p.times(p.natural(2U), p.natural(3U));
  const auto less = [&](const Ordinal &a, std::int64_t n) { return p.minus(a, Integer(n)).value_or(Ordinal()); };
  const Ordinal seven = p.plus(less(six, 1), p.natural(2U));
  const Ordinal zero = less(less(seven, 3), 4);
  EXPECT_EQ(p.compare(Ordinal(), zero).order, std::strong_ordering::equal) << p.text(zero, 10);
  EXPECT_EQ(p.compare(zero, Ordinal()).order, std::strong_ordering::equal);
  EXPECT_EQ(p.compare(zero, p.natural(1U)).order, std::strong_ordering::less);
  EXPECT_EQ(p.compare(p.natural(1U), zero).order, std::strong_ordering::greater);
  EXPECT_EQ(p.compare(Ordinal(), p.natural(1U)).order, std::strong_ordering::less);
}

// Two values with no ω are read as numbers, a step a limb, and the limit may end the run inside one: a sum's later
// parts then have no number, and neither has the sum. At every limit the
// comparison is the right order or none.
TEST(OrdinalsShared, ANumberCutShortByTheLimitIsNoOrder) {
  for (std::uint64_t limit = 0; limit < 64; ++limit) {
    Ordinals p; // a fresh pool: a number made once is the pool's, free in a later run
    std::vector<Ordinal> parts;
    for (int i = 2; i < 12; ++i) {
      parts.push_back(p.times(*p.naturalIfNonnegative(Integer(i)), *p.naturalIfNonnegative(Integer(i + 1))));
    }
    const Ordinal a = p.sum(parts);
    const Ordinal b = p.plus(p.times(a, *p.naturalIfNonnegative(Integer(1) + Integer(1))), p.natural(1U));
    const Ordinals::Compared c = p.compare(a, b, limit);
    if (c.order.has_value()) {
      EXPECT_EQ(*c.order, std::strong_ordering::less) << limit;
    }
    EXPECT_LE(c.steps, limit + 64) << limit; // stopped near its limit, not run on
  }
}

} // namespace
} // namespace marble::normalize
