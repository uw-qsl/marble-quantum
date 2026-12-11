// A count at a size as its digits or as the expression that keeps its long powers open (OpenInteger.h): the
// arithmetic and the order of the integers, whichever way each count is held, checked against the integers
// themselves at sizes where both exist (powers of 2,000 bits, which pow_open keeps open and an Integer still builds);
// one form for one value where the arithmetic can give it; and the work flat in an exponent's value, to 2^100.

#include <gtest/gtest.h>

#include <limits>

#include "TestUtil.h"
#include "marble/math/Denotation.h"
#include "marble/math/OpenInteger.h"

namespace marble::math {
namespace {

class OpenIntegerTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  // b^k kept open (pow_open keeps a power open past the enclosures' precision)
  OpenInteger open(std::int64_t b, const Integer &k) { return counts.of(x.pow_open(n(b), x.number(Rational(k)))); }
  static Integer power(std::int64_t b, std::uint64_t k) {
    Integer out(1);
    for (std::uint64_t i = 0; i < k; ++i) {
      out = out * Integer(b);
    }
    return out;
  }
  static Integer integer(std::int64_t v) { return Integer(v); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  OpenIntegers counts{x};
};

// Written counts are the integers: their sum, difference, product, order and larger, and no expression is made.
TEST_F(OpenIntegerTest, WrittenCountsAreTheIntegers) {
  const OpenInteger a(integer(41));
  const OpenInteger b(integer(-7));
  const std::size_t before = x.size();
  ASSERT_NE(counts.sum(a, b).written(), nullptr);
  EXPECT_EQ(*counts.sum(a, b).written(), integer(34));
  EXPECT_EQ(*counts.difference(a, b).written(), integer(48));
  EXPECT_EQ(*counts.product(a, b).written(), integer(-287));
  EXPECT_EQ(counts.less(b, a), Truth::yes);
  EXPECT_EQ(counts.less(a, b), Truth::no);
  EXPECT_EQ(counts.less(a, a), Truth::no);
  EXPECT_EQ(counts.larger(a, b), a);
  EXPECT_EQ(counts.larger(b, a), a);
  EXPECT_EQ(*OpenInteger().written(), integer(0));
  EXPECT_EQ(x.size(), before);
  EXPECT_FALSE(counts.failure().has_value());
  // a number longer than the precision at which a power is kept open is still its digits
  const OpenInteger wide(power(3, 2000));
  EXPECT_EQ(*counts.product(wide, wide).written(), power(3, 4000));
}

// A closed expression's count: its digits where it folded to an integer, else the expression.
TEST_F(OpenIntegerTest, AnExpressionThatFoldedIsWrittenAndALongPowerIsKeptOpen) {
  EXPECT_EQ(*counts.of(x.add(n(3), n(4))).written(), integer(7));
  const OpenInteger kept = open(27, integer(384));
  EXPECT_EQ(kept.written(), nullptr);
  // a power the enclosures' precision holds is its digits (pow_open's rule, not a second one)
  EXPECT_EQ(*open(2, integer(10)).written(), integer(1024));
  // what cancels is written again
  EXPECT_EQ(*counts.difference(counts.sum(kept, OpenInteger(integer(5))), kept).written(), integer(5));
  EXPECT_FALSE(counts.failure().has_value());
}

// The arithmetic and the order of counts kept open, against the integers they are: every pair and triple of a set of
// values built both ways from 2^K, 3^K and small numbers, at exponents whose powers are kept open yet still built.
TEST_F(OpenIntegerTest, OpenCountsAddMultiplyAndCompareAsTheIntegersTheyAre) {
  for (const std::uint64_t k : {1100U, 2000U}) {
    const Integer K(static_cast<std::int64_t>(k));
    const Integer p2 = power(2, k);
    const Integer p3 = power(3, k);
    const OpenInteger two = open(2, K);
    const OpenInteger three = open(3, K);
    const auto num = [](std::int64_t v) { return OpenInteger(Integer(v)); };
    const std::vector<std::pair<OpenInteger, Integer>> values{
        {num(0), integer(0)},
        {num(5), integer(5)},
        {num(-3), integer(-3)},
        {two, p2},
        {three, p3},
        {counts.sum(two, num(1)), p2 + integer(1)},
        {counts.difference(two, num(1)), p2 - integer(1)},
        {counts.product(num(3), two), integer(3) * p2},
        {counts.sum(counts.product(num(4), two), three), integer(4) * p2 + p3},
        {counts.product(two, two), p2 * p2},
        {counts.product(two, three), p2 * p3},
        {counts.difference(three, two), p3 - p2},
        {counts.difference(two, three), p2 - p3},
    };
    for (const auto &[a, va] : values) {
      EXPECT_EQ(a.written() != nullptr, va.bits() <= x.open_power_bits()) << k << ": " << counts.text(a);
      for (const auto &[b, vb] : values) {
        EXPECT_EQ(counts.less(a, b), va < vb ? Truth::yes : Truth::no) << counts.text(a) << " < " << counts.text(b);
        const OpenInteger largest = counts.larger(a, b);
        EXPECT_EQ(counts.less(largest, a), Truth::no);
        EXPECT_EQ(counts.less(largest, b), Truth::no);
        EXPECT_TRUE(largest == a || largest == b) << counts.text(a) << ", " << counts.text(b);
        for (const auto &[c, vc] : values) {
          EXPECT_EQ(counts.less(counts.sum(a, b), c), va + vb < vc ? Truth::yes : Truth::no)
              << counts.text(a) << " + " << counts.text(b) << " < " << counts.text(c);
          EXPECT_EQ(counts.less(c, counts.difference(a, b)), vc < va - vb ? Truth::yes : Truth::no)
              << counts.text(c) << " < " << counts.text(a) << " - " << counts.text(b);
        }
        EXPECT_EQ(counts.less(counts.product(a, b), counts.product(b, a)), Truth::no);
      }
    }
  }
  EXPECT_FALSE(counts.failure().has_value());
}

// One value reached two ways is one form, so that two candidates with the same count tie without a decision: a
// number times a sum is the sum of the multiples, a power times itself is one power, and the order of the operands
// does not matter.
TEST_F(OpenIntegerTest, OneValueReachedTwoWaysIsOneForm) {
  const Integer K(2000);
  const OpenInteger two = open(2, K);
  const OpenInteger three = open(3, K);
  const auto num = [](std::int64_t v) { return OpenInteger(Integer(v)); };
  EXPECT_EQ(counts.sum(two, three), counts.sum(three, two));
  EXPECT_EQ(counts.sum(counts.sum(two, num(1)), three), counts.sum(two, counts.sum(three, num(1))));
  EXPECT_EQ(counts.product(num(3), counts.sum(two, num(1))), counts.sum(counts.product(num(3), two), num(3)));
  EXPECT_EQ(counts.sum(two, two), counts.product(num(2), two));
  EXPECT_EQ(counts.product(two, two), open(2, Integer(4000)));
  EXPECT_EQ(counts.product(num(1), two), two);
  EXPECT_EQ(*counts.product(num(0), two).written(), Integer(0));
  // and where two forms of one value remain, the order still says neither is less
  const OpenInteger factored = counts.product(counts.sum(two, num(1)), counts.sum(three, num(1)));
  const OpenInteger expanded = counts.sum(counts.sum(counts.product(two, three), two), counts.sum(three, num(1)));
  EXPECT_EQ(counts.less(factored, expanded), Truth::no);
  EXPECT_EQ(counts.less(expanded, factored), Truth::no);
  EXPECT_FALSE(counts.failure().has_value());
}

// The double that an index orders counts by: a written count's own; infinity for a count kept open that is past
// every double; none for an open count that is not proved so.
// A count is composed part by part, in whatever order selection meets the parts: the laws of the integers hold between
// the forms (a product over a sum against the sum of the products, either grouping of three), so that equal counts are
// proved equal and one candidate's is proved at most another's.
TEST_F(OpenIntegerTest, EqualCountsComposedInDifferentOrdersAreProvedEqual) {
  const Integer K(1100);
  const OpenInteger two = open(2, K);
  const OpenInteger three = open(3, K);
  const auto num = [](std::int64_t v) { return OpenInteger(Integer(v)); };
  const std::vector<OpenInteger> values{num(7),
                                        two,
                                        three,
                                        counts.sum(two, num(5)),
                                        counts.sum(counts.product(num(4), two), three),
                                        counts.product(two, three),
                                        counts.difference(counts.product(two, two), num(1))};
  const auto same = [&](const OpenInteger &a, const OpenInteger &b, const std::string &what) {
    EXPECT_EQ(counts.less(a, b), Truth::no) << what << ": " << counts.text(a) << " against " << counts.text(b);
    EXPECT_EQ(counts.less(b, a), Truth::no) << what << ": " << counts.text(b) << " against " << counts.text(a);
  };
  for (const OpenInteger &a : values) {
    for (const OpenInteger &b : values) {
      for (const OpenInteger &c : values) {
        same(counts.product(counts.sum(a, b), c), counts.sum(counts.product(a, c), counts.product(b, c)),
             "a product over a sum");
        same(counts.sum(counts.sum(a, b), c), counts.sum(a, counts.sum(b, c)), "a sum of three");
        same(counts.product(counts.product(a, b), c), counts.product(a, counts.product(b, c)), "a product of three");
        same(counts.sum(counts.larger(a, b), c), counts.larger(counts.sum(a, c), counts.sum(b, c)),
             "the larger of two, plus a third");
      }
    }
  }
  EXPECT_FALSE(counts.failure().has_value());
}

// The work of a sum, a product and a comparison of open counts does not grow with the exponent's value: the same
// steps, within a factor, at an exponent of 2^11 and of 2^100.
TEST_F(OpenIntegerTest, TheWorkDoesNotGrowWithAnExponentsValue) {
  const auto work = [](std::uint64_t exponentBits) {
    return testing::work_of([&](Context &context) {
      Formulas f;
      ExactExprs y(context, f);
      OpenIntegers c(y);
      const XId K = y.number(Rational(power2(exponentBits)));
      const OpenInteger a = c.of(y.pow_open(y.number(Rational(27)), K));
      const OpenInteger b = c.of(y.pow_open(y.number(Rational(8)), K));
      OpenInteger total;
      for (std::int64_t i = 1; i <= 64; ++i) {
        total = c.sum(total, c.product(OpenInteger(Integer(i)), i % 2 == 0 ? a : b));
        EXPECT_EQ(c.less(total, c.sum(total, OpenInteger(Integer(1)))), Truth::yes);
        EXPECT_EQ(c.less(c.product(a, total), c.product(b, total)), Truth::no);
      }
      EXPECT_FALSE(c.failure().has_value());
    });
  };
  const std::uint64_t small = work(11);
  const std::uint64_t large = work(100);
  EXPECT_GT(small, 0U);
  EXPECT_LE(large, 4 * small) << small << " steps at 2^11, " << large << " at 2^100";
}

// The sum and the product of many are the integers', written and open mixed, in any order.
TEST_F(OpenIntegerTest, SumsAndProductsOfManyAreTheIntegers) {
  const Integer K(1100);
  const std::vector<std::pair<OpenInteger, Integer>> values{
      {OpenInteger(Integer(7)), integer(7)},
      {open(2, K), power(2, 1100)},
      {OpenInteger(Integer(-3)), integer(-3)},
      {open(3, K), power(3, 1100)},
      {counts.sum(open(2, K), OpenInteger(Integer(5))), power(2, 1100) + integer(5)},
      {OpenInteger(Integer(1)), integer(1)},
  };
  for (std::size_t from = 0; from < values.size(); ++from) {
    std::vector<OpenInteger> some;
    Integer sum(0);
    Integer product(1);
    for (std::size_t k = from; k < values.size(); ++k) {
      some.push_back(values[k].first);
      sum = sum + values[k].second;
      product = product * values[k].second;
      EXPECT_EQ(counts.equal(counts.sum(some), counts.of(x.number(Rational(sum)))), Truth::yes) << from << ", " << k;
      EXPECT_EQ(counts.less(counts.product(some), OpenInteger(product)), Truth::no) << from << ", " << k;
      EXPECT_EQ(counts.less(OpenInteger(product), counts.product(some)), Truth::no) << from << ", " << k;
    }
  }
  EXPECT_FALSE(counts.failure().has_value());
}

// A count that could not be made is the placeholder 0 with its cause kept, the first: a number that is no integer;
// and an expression the meter refused to make.
TEST_F(OpenIntegerTest, ACountThatCouldNotBeMadeKeepsItsCause) {
  EXPECT_EQ(*counts.of(x.number(*Rational::fraction(Integer(1), Integer(2)))).written(), Integer(0));
  ASSERT_TRUE(counts.failure().has_value());
  EXPECT_EQ(counts.failure()->code, ErrorCode::internal);
  counts.fail(Error{.code = ErrorCode::budget_exceeded, .message = "a later one"});
  ASSERT_TRUE(counts.failure().has_value());
  EXPECT_EQ(counts.failure()->code, ErrorCode::internal);

  Context tight(Domain(), Budget{.compilation_steps = 1});
  Formulas f;
  ExactExprs y(tight, f);
  OpenIntegers refused(y);
  // numbers of 2^20 bits folded in a sum beside an open power: more than the one step allowed
  const OpenInteger kept = refused.of(y.pow_open(y.number(Rational(27)), y.number(Rational(384))));
  const OpenInteger longNumber(power2(1U << 20U) + Integer(1));
  OpenInteger total = kept;
  for (int i = 0; i < 8 && !refused.failure().has_value(); ++i) {
    total = refused.sum(total, longNumber);
  }
  ASSERT_TRUE(refused.failure().has_value());
  EXPECT_EQ(refused.failure()->code, ErrorCode::budget_exceeded);
  ASSERT_NE(total.written(), nullptr); // the placeholder
  EXPECT_EQ(*total.written(), Integer(0));
}

} // namespace
} // namespace marble::math
