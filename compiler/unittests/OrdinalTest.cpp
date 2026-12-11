// The termination order's ordinals (compiler/lib/Normalize/Ordinal.h): the lazy
// comparison against a brute-force model on random expressions, the exact coefficients, what a comparison costs in work
// (steps, nodes interned; never time), and the reductions that make it the cost of the first difference.

#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Ordinal.h"
#include "OrdinalModel.h"

namespace marble::normalize {
namespace {

// A pool with the shorthand the tests build values with.
class Pool {
public:
  Ordinals p;
  Ordinal n(std::int64_t k) { return *p.naturalIfNonnegative(Integer(k)); }
  Ordinal w(const Ordinal &e) { return p.omegaTo(e); }
  Ordinal add(const Ordinal &a, const Ordinal &b) { return p.plus(a, b); }
  Ordinal mul(const Ordinal &a, const Ordinal &b) { return p.times(a, b); }
  // a less k, which the test knows is allowed.
  Ordinal less(const Ordinal &a, std::int64_t k) {
    const std::optional<Ordinal> out = p.minus(a, Integer(k));
    EXPECT_TRUE(out.has_value());
    return out.value_or(Ordinal());
  }
  // Π(ω^(ω^i) + 1) over i = 1..k: 2^k terms in normal form; factor `skip` is `instead`.
  Ordinal wide(int k, int skip = -1, const Ordinal &instead = Ordinal()) {
    std::vector<Ordinal> factors;
    for (int i = 1; i <= k; ++i) {
      factors.push_back(i == skip ? instead : add(w(w(n(i))), n(1)));
    }
    return p.product(factors);
  }
};

struct Both {
  Ordinal value;
  Model model;
};

class Random {
public:
  Random(Pool &pool, unsigned seed) : pool_(pool), gen_(seed) {}
  std::size_t below(std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(gen_); }

  // NOLINTNEXTLINE(misc-no-recursion): `depth` counts down from the test's own constant
  Both make(int depth) {
    Pool &q = pool_;
    if (depth == 0 || below(4) == 0) {
      const auto n = static_cast<std::int64_t>(below(4));
      return Both{.value = q.n(n), .model = Model::natural(n)};
    }
    const Both a = make(depth - 1);
    const Both b = make(depth - 1);
    switch (below(5)) {
    case 0:
      return Both{.value = q.add(a.value, b.value), .model = a.model + b.model};
    case 1:
      return Both{.value = q.mul(a.value, b.value), .model = a.model * b.model};
    case 2:
      return Both{.value = q.w(a.value), .model = Model::omega(a.model)};
    case 3: { // (a + 1) times (b + 1), less 1: a kron's value
      const Ordinal x = q.add(a.value, q.n(1));
      const Ordinal y = q.add(b.value, q.n(1));
      return Both{.value = q.less(q.mul(x, y), 1),
                  .model = ((a.model + Model::natural(1)) * (b.model + Model::natural(1))).minus(Integer(1))};
    }
    default: { // a sum less what its finite part holds
      const Ordinal s = q.add(q.add(a.value, b.value), q.n(2));
      return Both{.value = q.less(s, 1), .model = (a.model + b.model + Model::natural(2)).minus(Integer(1))};
    }
    }
  }

private:
  Pool &pool_;
  std::mt19937 gen_;
};

TEST(Ordinals, TheLazyComparisonIsTheExpandedOne) {
  Pool q;
  Random random(q, 33);
  std::vector<Both> values;
  values.reserve(110);
  for (int i = 0; i < 110; ++i) {
    values.push_back(random.make(1 + static_cast<int>(random.below(4))));
  }
  int less = 0;
  int equal = 0;
  for (const Both &a : values) {
    for (const Both &b : values) { // 12,100 pairs, with the reductions that cancel what the two share
      const std::strong_ordering want = a.model <=> b.model;
      const Ordinals::Compared c = q.p.compare(a.value, b.value);
      EXPECT_TRUE(c.order.has_value()) << q.p.text(a.value, 8) << " vs " << q.p.text(b.value, 8);
      EXPECT_EQ(c.order, want) << q.p.text(a.value, 8) << " vs " << q.p.text(b.value, 8);
      less += want == std::strong_ordering::less ? 1 : 0;
      equal += want == std::strong_ordering::equal ? 1 : 0;
    }
  }
  EXPECT_GT(less, 2000);
  EXPECT_GT(equal, 110); // the diagonal and more: values equal as values, not as expressions
}

TEST(Ordinals, SharedPartsOfTwoValuesAreTakenAwayBeforeAnyTermIsRead) {
  Pool q;
  Random random(q, 7);
  int checked = 0;
  for (int i = 0; i < 400; ++i) { // F·a against F·b and F + a against F + b, F with expressions that repeat
    const Both f = random.make(3);
    const Both a = random.make(2);
    const Both b = random.make(2);
    if (f.model.terms.empty()) {
      continue;
    }
    EXPECT_EQ(q.p.compare(q.mul(f.value, a.value), q.mul(f.value, b.value)).order,
              (f.model * a.model) <=> (f.model * b.model));
    EXPECT_EQ(q.p.compare(q.add(f.value, a.value), q.add(f.value, b.value)).order,
              (f.model + a.model) <=> (f.model + b.model));
    ++checked;
  }
  EXPECT_GT(checked, 300);
}

TEST(Ordinals, ACostIsTheFirstDifferenceNotTheWholeValue) {
  Pool q;
  // a product of k binomials has 2^k terms; two such differing in the first term cost a handful of steps
  for (const int k : {12, 16, 20, 24}) {
    const Ordinals::Compared c = q.p.compare(q.wide(k), q.wide(k + 1));
    EXPECT_EQ(c.order, std::strong_ordering::less);
    EXPECT_LT(c.steps, 200U * static_cast<std::uint64_t>(k)) << k; // linear in k, where the value has 2^k terms
  }
  // the factors one side changes in the middle: the shared ones cancel, the rest is the first difference
  const Ordinals::Compared mid = q.p.compare(q.wide(30), q.wide(30, 15, q.add(q.w(q.n(15)), q.n(1))));
  EXPECT_EQ(mid.order, std::strong_ordering::greater);
  EXPECT_LT(mid.steps, 3U * 30U * 30U); // quadratic in the factors, where F has 2^30 terms
}

TEST(Ordinals, DistributionIsSeenThroughWithoutExpandingTheSharedFactor) {
  Pool q;
  // F·(x + y + 1) against F·(x − 1) + F·y + 2, which differ by 2F − 2: the comparison of the order check (to1.mb)
  const Ordinal f = q.wide(26);
  const Ordinal x = q.add(q.w(q.n(5)), q.n(1));
  const Ordinal y = q.add(q.w(q.n(3)), q.n(1));
  const Ordinal left = q.mul(f, q.add(q.add(x, y), q.n(1)));
  const Ordinal right = q.add(q.add(q.mul(f, q.less(x, 1)), q.mul(f, y)), q.n(2));
  const Ordinals::Compared c = q.p.compare(left, right);
  EXPECT_EQ(c.order, std::strong_ordering::greater);
  EXPECT_LT(c.steps, 200U * 26U); // not the 2^26 terms of F: a few hundred a factor (the phases double)
  EXPECT_EQ(q.p.compare(right, left).order, std::strong_ordering::less);
}

TEST(Ordinals, TheReadingStopsAtItsLimitAndSaysSo) {
  Pool q;
  // equal as values, different as expressions (ω^(w + w) and ω^(w·2)): nothing to cancel, 2^4 terms to read
  std::vector<Ordinal> a;
  std::vector<Ordinal> b;
  for (int i = 1; i <= 4; ++i) {
    const Ordinal w = q.w(q.n(i));
    a.push_back(q.add(q.w(q.add(w, w)), q.n(1)));
    b.push_back(q.add(q.w(q.mul(w, q.n(2))), q.n(1)));
  }
  const Ordinal pa = q.p.product(a);
  const Ordinal pb = q.p.product(b);
  const Ordinals::Compared stopped = q.p.compare(pa, pb, 100);
  EXPECT_FALSE(stopped.order.has_value());
  EXPECT_LE(stopped.steps, 100U + 1000U); // (the work is charged as it is done: past the limit by one unit at most)
  const Ordinals::Compared whole = q.p.compare(pa, pb, 1'000'000);
  ASSERT_TRUE(whole.order.has_value());
  EXPECT_EQ(whole.order, std::strong_ordering::equal);
  EXPECT_GT(whole.steps, 16U); // all 2^4 terms
}

TEST(Ordinals, CoefficientsAreExactPastSixtyFourBits) {
  Pool q;
  // 2^64 − 1 is exact, not −1 as an int64
  const Integer big = *Integer::from_decimal("18446744073709551615"); // 2^64 − 1
  const Ordinal omega = q.w(q.n(1));
  const Ordinal one = q.mul(omega, *q.p.naturalIfNonnegative(big));
  const Ordinal two = q.mul(omega, *q.p.naturalIfNonnegative(big + Integer(1)));
  EXPECT_EQ(q.p.compare(one, two).order, std::strong_ordering::less);
  EXPECT_EQ(q.p.compare(one, omega).order, std::strong_ordering::greater);
  EXPECT_NE(q.p.text(one, 10).find("18446744073709551615"), std::string::npos);
}

TEST(Ordinals, NegativeIntegersCannotBecomeOrdinals) {
  Ordinals pool;
  for (std::int64_t i = -5; i < 0; ++i) {
    const auto before = pool.stats().nodes;
    const std::expected<Ordinal, math::Error> bad = pool.naturalIfNonnegative(Integer(i));
    ASSERT_FALSE(bad.has_value());
    EXPECT_EQ(bad.error().code, math::ErrorCode::internal);
    EXPECT_EQ(pool.stats().nodes, before);
    const std::expected<Ordinal, math::Error> good = pool.naturalIfNonnegative(Integer(-i));
    ASSERT_TRUE(good.has_value());
    EXPECT_FALSE(good->isZero());
  }
}

TEST(Ordinals, SubtractionHasItsPrecondition) {
  Pool q;
  const Ordinal v = q.add(q.w(q.n(2)), q.n(3));
  EXPECT_FALSE(q.p.minus(v, Integer(4)).has_value());
  ASSERT_TRUE(q.p.minus(v, Integer(3)).has_value());
  EXPECT_EQ(q.p.compare(q.less(v, 3), q.w(q.n(2))).order, std::strong_ordering::equal);
  EXPECT_FALSE(q.p.minus(Ordinal(), Integer(1)).has_value()); // no finite part at all
  EXPECT_TRUE(q.p.minus(Ordinal(), Integer(0)).has_value());
  // (a − n) + m with m ≥ n is a + (m − n): the product inside stays a product
  const Ordinal p = q.wide(5);
  EXPECT_EQ(q.p.compare(q.add(q.less(p, 1), q.n(1)), p).order, std::strong_ordering::equal);
}

TEST(Ordinals, TheTextIsBoundedWhateverTheValue) {
  Pool q;
  const std::string text = q.p.text(q.wide(24), 40); // 2^24 terms
  EXPECT_LT(text.size(), 4000U);
  EXPECT_NE(text.find("…"), std::string::npos);
  EXPECT_EQ(q.p.text(Ordinal(), 10), "0");
  EXPECT_EQ(q.p.text(q.add(q.mul(q.w(q.n(2)), q.n(3)), q.n(1)), 10), "ω^(2)·3 + 1");
}

} // namespace
} // namespace marble::normalize
