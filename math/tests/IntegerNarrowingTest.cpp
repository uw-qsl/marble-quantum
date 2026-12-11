// An Integer narrowed to a machine integer only where that is safe for what follows, at the limits of 64 bits
// (2^62, 2^63 - 1, -2^63, 2^63, 2^64, -2^64 and their neighbours): as_int64_safe_to_add admits exactly the values below
// 2^62 in magnitude, and the negation, absolute value, sum and difference of any two it admits are the exact ones (an
// overflow would be undefined, which the sanitizer build stops at); as_natural_at_most admits exactly 0 to its most;
// and SaturatingCount's products and sums are exact below 2^128 and past every limit beyond, never a wrapped one, so
// that a charge built of growing counts never decreases (the cost model's charges at those limits: CostSaturationTest).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Denotation.h"
#include "marble/math/Integer.h"

namespace marble::math {
namespace {

constexpr std::uint64_t kLargest = std::numeric_limits<std::uint64_t>::max();

Integer of(std::uint64_t v) { return *Integer::from_decimal(std::to_string(v)); }

// The values at and around each limit of 64 bits, both signs, and a few small ones.
std::vector<Integer> limits() {
  std::vector<Integer> out;
  for (const std::uint64_t k : {62U, 63U, 64U}) {
    for (const std::int64_t near : {-1, 0, 1}) {
      out.push_back(power2(k) + Integer(near));
      out.push_back(-(power2(k) + Integer(near)));
    }
  }
  for (const std::int64_t small : {0, 1, -1, 2, -2}) {
    out.emplace_back(small);
  }
  return out;
}

TEST(IntegerNarrowing, Binary64ConversionRoundsIntegersToNearestEven) {
  constexpr auto precision = std::numeric_limits<double>::digits;
  constexpr auto maximumExponent = std::numeric_limits<double>::max_exponent;
  const auto check = [](const Integer &value, double expected) {
    EXPECT_EQ(value.to_double(), expected) << value.text();
    EXPECT_EQ((-value).to_double(), -expected) << value.text();
  };
  check(Integer(0), 0.0);
  for (const int exponent : {0, 1, 2, 4, 8, 16, 32, precision - 1, precision, precision + 1, 62, 63, 64, 100, 256, 512,
                             maximumExponent - 1, maximumExponent, 2 * maximumExponent}) {
    SCOPED_TRACE(exponent);
    const Integer value = power2(static_cast<std::uint64_t>(exponent));
    const double expected = std::ldexp(1.0, exponent);
    check(value, expected);
    if (exponent < precision) {
      check(value - Integer(1), expected - 1.0);
      check(value + Integer(1), expected + 1.0);
    } else if (exponent < maximumExponent) {
      const auto halfway = power2(static_cast<std::uint64_t>(exponent - precision));
      const double spacing = std::ldexp(2.0, exponent - precision);
      check(value + halfway - Integer(1), expected);
      check(value + halfway, expected);
      check(value + halfway + Integer(1), expected + spacing);
      check(value + Integer(3) * halfway, expected + 2.0 * spacing);
    }
  }
  const auto overflow = power2(maximumExponent);
  const auto spacing = power2(maximumExponent - precision);
  const auto last = overflow - spacing;
  check(last, std::numeric_limits<double>::max());
  check(last + power2(maximumExponent - precision - 1), std::numeric_limits<double>::infinity());
}

TEST(IntegerNarrowing, SafeToAddAdmitsExactlyTheValuesBelowTwoToThe62) {
  for (const Integer &v : limits()) {
    const std::optional<std::int64_t> narrowed = v.as_int64_safe_to_add();
    EXPECT_EQ(narrowed.has_value(), abs(v) < power2(62)) << v.text();
    if (narrowed) {
      EXPECT_EQ(Integer(*narrowed), v);
    }
  }
}

TEST(IntegerNarrowing, SafeToAddKeepsNegationAbsoluteValueSumsAndDifferencesExact) {
  std::vector<std::int64_t> admitted;
  for (const Integer &v : limits()) {
    if (const std::optional<std::int64_t> narrowed = v.as_int64_safe_to_add()) {
      admitted.push_back(*narrowed);
    }
  }
  ASSERT_EQ(admitted.size(), 7U); // ±(2^62 - 1) and the five small ones
  for (const std::int64_t a : admitted) {
    EXPECT_EQ(Integer(-a), -Integer(a));
    EXPECT_EQ(Integer(a < 0 ? -a : a), abs(Integer(a)));
    for (const std::int64_t b : admitted) {
      EXPECT_EQ(Integer(a + b), Integer(a) + Integer(b)) << a << " + " << b;
      EXPECT_EQ(Integer(a - b), Integer(a) - Integer(b)) << a << " - " << b;
    }
  }
}

TEST(IntegerNarrowing, NaturalAtMostAdmitsExactlyZeroToTheMost) {
  for (const std::uint64_t most : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{1} << 62U,
                                   static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()), kLargest}) {
    std::vector<Integer> values = limits();
    values.push_back(of(most));
    values.push_back(of(most) + Integer(1));
    for (const Integer &v : values) {
      const std::optional<std::uint64_t> narrowed = v.as_natural_at_most(most);
      EXPECT_EQ(narrowed.has_value(), v.sign() >= 0 && v <= of(most)) << v.text() << " at most " << most;
      if (narrowed) {
        EXPECT_EQ(of(*narrowed), v);
      }
    }
  }
}

// A count past 64 bits keeps its value, more than the largest limit, so that a scaling brings it back exactly (2^64
// operations are 2^54 steps); past 2^128 it saturates: past every limit, divided or not, with no number to read.
TEST(SaturatingCount, ExactBelowTwoToThe128AndPastEveryLimitBeyond) {
  const auto exact = [](SaturatingCount c) { return c.atMost(kLargest); };
  EXPECT_EQ(exact(SaturatingCount(std::uint64_t{1} << 31U) * (std::uint64_t{1} << 32U)), std::uint64_t{1} << 63U);
  EXPECT_EQ(exact(SaturatingCount(kLargest) * 1), kLargest); // the largest count, held exactly
  EXPECT_EQ(exact(SaturatingCount(kLargest) * 0), 0U);
  EXPECT_EQ(exact(SaturatingCount(std::uint64_t{1} << 63U) + ((std::uint64_t{1} << 63U) - 1)), kLargest);
  EXPECT_EQ(exact(SaturatingCount(3) * SaturatingCount(5) + SaturatingCount(7)), 22U);
  EXPECT_EQ(exact(SaturatingCount(10).dividedBy(3)), 3U);
  for (const SaturatingCount wide : {SaturatingCount(std::uint64_t{1} << 32U) * (std::uint64_t{1} << 32U),
                                     SaturatingCount(std::uint64_t{1} << 63U) + (std::uint64_t{1} << 63U),
                                     SaturatingCount(kLargest) + 1}) { // 2^64 three ways
    EXPECT_FALSE(wide.atMost(kLargest).has_value());                   // past 64 bits
    EXPECT_TRUE(wide.exceeds(kLargest));                               // more than the largest limit
    EXPECT_EQ(exact(wide.dividedBy(2)), std::uint64_t{1} << 63U);      // and still 2^64
    EXPECT_EQ(exact(wide.dividedBy(kStepOps)), std::uint64_t{1} << 54U);
  }
  EXPECT_EQ(exact((SaturatingCount(kLargest) * kLargest).dividedBy(kLargest)), kLargest);     // (2^64 - 1)^2 < 2^128
  const SaturatingCount largest = SaturatingCount(kLargest) * kLargest + kLargest + kLargest; // 2^128 - 1, exact
  EXPECT_EQ(exact(largest.dividedBy(kLargest).dividedBy(2)), std::uint64_t{1} << 63U);        // ⌊(2^64 + 1) / 2⌋
  for (const SaturatingCount saturated :
       {largest + 1, SaturatingCount(kLargest) * kLargest * 2, SaturatingCount::pastAnyBudget()}) {
    EXPECT_FALSE(saturated.atMost(kLargest).has_value()); // no number to read as a real count
    EXPECT_TRUE(saturated.exceeds(kLargest));             // more than every limit, the largest included
    EXPECT_TRUE((saturated * 1).exceeds(kLargest));
    EXPECT_TRUE((saturated + 0).exceeds(kLargest));
    EXPECT_TRUE(saturated.dividedBy(kStepOps).exceeds(kLargest));
    EXPECT_TRUE(saturated.dividedBy(kLargest).exceeds(kLargest)); // past 2^128, so past 2^64 over any 64-bit divisor
    EXPECT_EQ((saturated * 0).atMost(kLargest), 0U);
  }
}

// An Integer's count (count_of) is exact below 2^128 and saturated from it, either sign; the counts' minimum, maximum,
// comparison, remainder, bit width and decimal agree with the exact numbers, and give none for a saturated count.
TEST(SaturatingCount, AnIntegerIsCountedExactlyBelowTwoToThe128) {
  const auto decimal = [](const Integer &v) { return count_of(v).decimal(); };
  for (const Integer &v : {power2(64) - Integer(1), power2(64), power2(64) + Integer(1), power2(127),
                           power2(128) - Integer(1), -(power2(128) - Integer(1))}) {
    EXPECT_EQ(decimal(v), abs(v).text()) << v.text();
  }
  for (const Integer &v : {power2(128), power2(128) + Integer(1), -power2(128), power2(1000)}) {
    EXPECT_FALSE(decimal(v).has_value()) << v.text();
    EXPECT_TRUE(count_of(v).exceeds(kLargest)) << v.text();
  }
  const SaturatingCount wide = count_of(power2(100) + Integer(5));
  const SaturatingCount past = count_of(power2(200));
  EXPECT_EQ(wide.remainder(1'024), 5U);
  EXPECT_EQ(wide.bitWidth(), 101U);
  EXPECT_EQ(count_of(Integer(0)).bitWidth(), 0U);
  EXPECT_FALSE(past.remainder(1'024).has_value());
  EXPECT_FALSE(past.bitWidth().has_value());
  EXPECT_EQ(lesser(wide, past).decimal(), wide.decimal());
  EXPECT_FALSE(greater(wide, past).decimal().has_value());
  EXPECT_EQ(lesser(wide, SaturatingCount(7)).decimal(), "7");
  EXPECT_EQ(greater(wide, SaturatingCount(7)).decimal(), wide.decimal());
  EXPECT_TRUE(past.exceeds(wide));
  EXPECT_FALSE(wide.exceeds(past));
  EXPECT_FALSE(past.exceeds(SaturatingCount::pastAnyBudget())); // of two saturated counts, neither is known to be more
  EXPECT_TRUE(wide.exceeds(SaturatingCount(kLargest)));
  EXPECT_FALSE(SaturatingCount(kLargest).exceeds(wide));
}

// The multiplier's charge (compiler/lib/Construct/Arithmetic.cpp): w adders on numbers of w + 193 bits, w·limbs(w +
// 193), at the widths where its uint64 product wrapped to 0 (2^62, 2^63) and below: exact and growing while it fits,
// past every limit beyond, never less than a smaller width's.
TEST(SaturatingCount, AChargeOfGrowingCountsNeverDecreases) {
  const std::uint64_t unitBits = 193;
  std::uint64_t last = 0;
  for (const std::uint64_t k : {20U, 60U, 61U, 62U, 63U}) {
    const std::uint64_t w = std::uint64_t{1} << k;
    const SaturatingCount charge = SaturatingCount(w) * (1 + ((w + unitBits) / 64));
    const Integer byHand = of(w) * (Integer(1) + of((w + unitBits) / 64));
    if (const std::optional<std::uint64_t> exact = charge.atMost(kLargest)) {
      EXPECT_EQ(of(*exact), byHand) << "w = 2^" << k;
      EXPECT_GE(*exact, last) << "w = 2^" << k;
      last = *exact;
    } else {
      EXPECT_GT(byHand, of(kLargest)) << "w = 2^" << k;
      EXPECT_TRUE(charge.exceeds(kLargest)) << "w = 2^" << k;
      last = kLargest;
    }
  }
}

TEST(IntegerNarrowing, AShiftPastARaisedBitsBudgetIsRefusedBeforeItIsMade) {
  Budget raised;
  raised.number_bits = kLargest;
  EXPECT_FALSE(denotation::shl(Integer(1), of(kLargest), raised).has_value());
  EXPECT_FALSE(denotation::shl(Integer(3), of(kLargest - 1), raised).has_value());
  EXPECT_FALSE(denotation::shl(Integer(1), power2(64), raised).has_value());
  EXPECT_EQ(*denotation::shl(Integer(3), Integer(100), raised), Integer(3) * power2(100));
}

// The meter keeps the operations below a step between charges: a remainder of 2 and a charge of 2^64 - 2 are 2^64
// operations, 2^54 steps exactly (adding them first saturated at 2^64 - 1 and lost a step).
TEST(SaturatingCount, TheMetersCarryIsKeptPastTwoToThe64) {
  const Context ctx(Domain(), Budget{.compilation_steps = kLargest, .decision_steps = kLargest});
  ASSERT_TRUE(ctx.spend_ops(SaturatingCount(2), "a carry").has_value());
  ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kLargest - 1), "a large charge").has_value());
  EXPECT_EQ(ctx.work_spent(), std::uint64_t{1} << 54U);
}

} // namespace
} // namespace marble::math
