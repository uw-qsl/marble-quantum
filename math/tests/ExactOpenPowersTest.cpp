// The register functions and the integer operations of a value whose powers are kept open past the bits budget
// (ExactExpr.h: ones, two_power, residue, ceil_log2; width, popcount, tz and mod through them): the answer a built
// number gives, at sizes where both exist (N = 100, 2000, 5000), and the closed values at N = 2^32 and 2^100, where no
// number is built; and the work flat in N's value. A value's representation never changes an answer: w and popcount
// of 2^N fold past 2^24 bits too, so the counts at n = 2^32 are values.

#include <gtest/gtest.h>

#include "marble/math/Denotation.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactOpenPowersTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId big(const Integer &v) { return x.number(Rational(v)); }
  // b^k kept open past the enclosures' precision (pow_open), and as the number b^k
  XId open(std::int64_t b, const Integer &k) { return x.pow_open(n(b), big(k)); }
  static Integer power(std::int64_t b, std::uint64_t k) {
    Integer out(1);
    for (std::uint64_t i = 0; i < k; ++i) {
      out = out * Integer(b);
    }
    return out;
  }
  static Integer integer(std::int64_t v) { return Integer(v); }
  std::optional<Integer> value(XId e) {
    const std::optional<Rational> r = x.rational(e);
    return r && r->is_integer() ? std::optional(r->numerator()) : std::nullopt;
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// Each form as an open expression and as the number it is: w, popcount and tz the same.
TEST_F(ExactOpenPowersTest, TheRegisterFunctionsOfAnOpenValueAreTheNumbers) {
  for (const std::uint64_t k : {100U, 2000U, 5000U}) {
    const Integer K(static_cast<std::int64_t>(k));
    const Integer p = power2(k);
    const std::vector<std::pair<XId, Integer>> forms{
        {open(2, K), p},
        {x.sub(open(2, K), n(1)), p - integer(1)},
        {x.add(open(2, K), n(1)), p + integer(1)},
        {x.mul(n(3), open(2, K)), integer(3) * p},
        {x.sub(open(2, K + integer(2)), x.mul(n(3), open(2, K))), p}, // 2^(N+2) − 3·2^N
        {open(8, K), power2(3 * k)},
        {x.sub(open(4, K), open(2, K)), power2(2 * k) - p},
        {x.mul(x.add(open(2, K), n(1)), x.sub(open(2, K), n(1))), power2(2 * k) - integer(1)},
    };
    for (const auto &[e, v] : forms) {
      if (k > 1024) { // past the enclosures' precision: kept open, never built
        ASSERT_FALSE(value(e).has_value()) << k << ": " << x.text(e);
      }
      EXPECT_EQ(value(x.width(e)), std::optional(Integer(static_cast<std::int64_t>(register_width(v))))) << x.text(e);
      EXPECT_EQ(value(x.popcount(e)), std::optional(Integer(static_cast<std::int64_t>(popcount(v))))) << x.text(e);
      EXPECT_EQ(value(x.tz(e)), std::optional(Integer(static_cast<std::int64_t>(trailing_zeros(v))))) << x.text(e);
    }
    // 3^N: no power of 2's ones, its width by its ball
    EXPECT_EQ(value(x.width(open(3, K))),
              std::optional(Integer(static_cast<std::int64_t>(register_width(power(3, k))))))
        << k;
  }
}

TEST_F(ExactOpenPowersTest, AtAnExponentOfAnySizeTheyAreClosedValues) {
  for (const Integer &N : {power2(32), power2(100)}) {
    EXPECT_EQ(value(x.width(open(2, N))), std::optional(N));
    EXPECT_EQ(value(x.width(x.sub(open(2, N), n(1)))), std::optional(N));
    EXPECT_EQ(value(x.width(x.add(open(2, N), n(1)))), std::optional(N + integer(1)));
    EXPECT_EQ(value(x.width(open(8, N))), std::optional(integer(3) * N));
    EXPECT_EQ(value(x.popcount(x.sub(open(2, N), n(1)))), std::optional(N));
    EXPECT_EQ(value(x.popcount(x.sub(open(4, N), open(2, N)))), std::optional(N));
    EXPECT_EQ(value(x.popcount(open(2, N))), std::optional(integer(1)));
    using Exponent = std::optional<std::optional<Integer>>;
    EXPECT_EQ(x.two_power(open(8, N)), Exponent(integer(3) * N));
    EXPECT_EQ(x.two_power(x.mul(n(3), open(2, N))), Exponent(std::optional<Integer>())); // known: no power of 2
    EXPECT_FALSE(x.two_power(open(3, N)).has_value()); // not read: unknown, never "no"
  }
}

// a mod m as the denotation reads it (floor modulus, a mod 0 = a): by a's residue modulo a number, by the quotient's
// floor modulo an open power.
TEST_F(ExactOpenPowersTest, ModOfAnOpenValueIsTheNumbers) {
  for (const std::uint64_t k : {100U, 2000U}) {
    const Integer K(static_cast<std::int64_t>(k));
    const std::vector<std::tuple<XId, XId, Integer, Integer>> cases{
        {x.add(open(4, K), n(5)), n(3), power2(2 * k) + integer(5), integer(3)},
        {open(2, K), n(7), power2(k), integer(7)},
        {x.sub(open(3, K), n(1)), n(10), power(3, k) - integer(1), integer(10)},
        {n(-1), open(2, K), integer(-1), power2(k)},
        {n(1), open(2, K), integer(1), power2(k)},
        {x.add(open(2, K), n(3)), open(2, K), power2(k) + integer(3), power2(k)},
        {n(-5), x.neg(open(2, K)), integer(-5), integer(0) - power2(k)},
    };
    for (const auto &[a, m, av, mv] : cases) {
      const XId r = x.mod(a, m);
      EXPECT_EQ(x.equals(r, big(denotation::mod(av, mv))), Truth::yes) << x.text(a) << " mod " << x.text(m);
    }
  }
  for (const Integer &N : {power2(32), power2(100)}) {
    EXPECT_EQ(value(x.mod(open(4, N), n(3))), std::optional(integer(1)));
    EXPECT_EQ(value(x.mod(open(2, N), n(7))), std::optional(integer(2))); // 2^k mod 7 has period 3, N ≡ 1 mod 3
    const XId minusOne = x.mod(n(-1), open(2, N));
    EXPECT_EQ(value(x.popcount(minusOne)), std::optional(N)) << x.text(minusOne); // 2^N − 1
  }
}

// The work of each question is flat in N's value: N = 2^20 and N = 2^100 cost about the same.
TEST_F(ExactOpenPowersTest, TheWorkIsFlatInTheExponentsValue) {
  const auto cost = [&](std::uint64_t k) {
    Context fresh;
    Formulas f;
    ExactExprs y(fresh, f);
    const XId N = y.number(Rational(power2(k)));
    const XId p = y.pow_open(y.number(Rational(2)), N);
    const XId q = y.pow_open(y.number(Rational(4)), N);
    const std::uint64_t before = fresh.work_spent();
    EXPECT_TRUE(y.rational(y.width(y.sub(p, y.number(Rational(1))))).has_value()) << k;
    EXPECT_TRUE(y.rational(y.popcount(y.sub(q, p))).has_value()) << k;
    EXPECT_TRUE(y.rational(y.mod(y.add(q, y.number(Rational(5))), y.number(Rational(3)))).has_value()) << k;
    EXPECT_TRUE(y.rational(y.popcount(y.mod(y.number(Rational(-1)), p))).has_value()) << k;
    return fresh.work_spent() - before;
  };
  const std::uint64_t at20 = cost(20);
  const std::uint64_t at100 = cost(100);
  EXPECT_LE(at100, 2 * at20 + 1'000);
}

// A number multiplied by itself again and again (what the alpha of a matrix power built by squaring is): at every
// level it is the power pow_open makes of its least base, a number while that is short and one open power after, whose
// exponent has a bit more a squaring where the number's digits would double.
TEST_F(ExactOpenPowersTest, ANumberSquaredAgainAndAgainIsOneOpenPowerOfItsLeastBase) {
  XId squared = n(2);
  for (std::uint64_t level = 1; level <= 100; ++level) { // 2^(2^level)
    squared = x.mul_open(squared, squared);
    EXPECT_EQ(squared, open(2, power2(level))) << level << ": " << x.text(squared);
    if (!value(squared).has_value()) {
      EXPECT_EQ(value(x.tz(squared)), std::optional(power2(level))) << level;
    }
  }
  ASSERT_FALSE(value(squared).has_value());
  EXPECT_LT(x.text(squared).size(), x.text(big(power2(2 * x.open_power_bits()))).size())
      << "an exponent of 101 bits, shorter than a number twice as long as pow_open writes out";
}

// Every kind of repeated number, against pow_open of its least base (written out while short, kept open past that), so
// that no assertion depends on where the bits end; and what does not open.
TEST_F(ExactOpenPowersTest, EveryKindOfRepeatedNumberIsPowOpenOfItsLeastBase) {
  for (const std::int64_t copies : {2, 1'000, 1'023, 1'024, 1'025, 3'000}) { // many copies of a short number
    EXPECT_EQ(x.mul_open(std::vector<XId>(static_cast<std::size_t>(copies), n(2))), open(2, Integer(copies))) << copies;
    EXPECT_EQ(x.mul_open(std::vector<XId>(static_cast<std::size_t>(copies), n(3))), open(3, Integer(copies))) << copies;
  }
  EXPECT_EQ(x.mul_open(std::vector<XId>(3'001, n(-1))), n(-1)); // 1 and −1: no power to keep
  EXPECT_EQ(x.mul_open(std::vector<XId>(3'000, n(1))), n(1));
  EXPECT_EQ(x.mul_open(big(power(8, 200)), big(power(8, 200))), open(2, Integer(1'200))); // through a larger base
  EXPECT_EQ(x.mul_open(big(power(36, 150)), big(power(36, 150))), open(6, Integer(600)));
  // a number already longer than pow_open writes out was written by pow: its copies fold while their product is
  // within number_bits, the one number a table of its powers holds
  const XId longNumber = big(power(3, 1'000));
  EXPECT_EQ(value(x.mul_open(longNumber, longNumber)), std::optional(power(3, 2'000)));
  const XId half =
      x.number(*Rational::fraction(Integer(1), Integer(2))); // fractions, negative ones, even and odd counts
  const XId tiny = x.number(*Rational::fraction(Integer(1), power2(600)));
  const XId minusTiny = x.number(*Rational::fraction(Integer(-1), power2(600)));
  EXPECT_EQ(x.mul_open(tiny, tiny), x.pow_open(half, big(Integer(1'200))));
  EXPECT_EQ(x.mul_open(minusTiny, minusTiny), x.pow_open(half, big(Integer(1'200))));
  EXPECT_EQ(x.mul_open(std::vector<XId>{minusTiny, minusTiny, minusTiny}),
            x.neg(x.pow_open(half, big(Integer(1'800)))));
  const Rational minusFraction = *Rational::fraction(Integer(-3), power2(600));
  const XId repeated = x.number(minusFraction);
  EXPECT_EQ(x.mul_open(std::vector<XId>{repeated, repeated, repeated}),
            x.neg(x.pow_open(x.number(-minusFraction), n(3))));
  EXPECT_EQ(x.mul_open(repeated, repeated), x.pow_open(x.number(-minusFraction), n(2)));
  const XId minusLong = big(integer(0) - power2(400));
  EXPECT_EQ(x.mul_open(std::vector<XId>{minusLong, minusLong, minusLong}), x.neg(open(2, Integer(1'200))));
  EXPECT_EQ(x.mul_open(std::vector<XId>{minusLong, minusLong, minusLong, minusLong}), open(2, Integer(1'600)));
  const XId odd = big(power(3, 400) * integer(5)); // no power of a smaller integer: its own power
  EXPECT_EQ(x.mul_open(odd, odd), x.pow_open(odd, n(2)));
  const XId twoTo600 = big(power2(600)); // two repeated numbers; a product of products; a number beside them
  const XId threeTo400 = big(power(3, 400));
  EXPECT_EQ(x.mul_open(std::vector<XId>{twoTo600, threeTo400, twoTo600, threeTo400, threeTo400}),
            x.mul_open(open(2, Integer(1'200)), open(3, Integer(1'200))));
  EXPECT_EQ(x.mul_open(x.mul_open(twoTo600, x.pi()), x.mul_open(twoTo600, x.sqrt(n(2)))),
            x.mul_open(std::vector<XId>{open(2, Integer(1'200)), x.pi(), x.sqrt(n(2))}));
  EXPECT_EQ(x.mul_open(std::vector<XId>{twoTo600, n(5), twoTo600}), x.mul_open(n(5), open(2, Integer(1'200))));
  // different numbers fold whatever their size: their bits add, where a square's double
  EXPECT_EQ(value(x.mul_open(twoTo600, threeTo400)), std::optional(power2(600) * power(3, 400)));
  EXPECT_EQ(value(x.mul_open(n(7), n(7))), std::optional(integer(49)));
}

// The open powers of one integer in an open product are one power, with the powers of it in the product's other
// numbers: the number left holds no power of an open base, and one value has one form however it was grouped.
TEST_F(ExactOpenPowersTest, TheOpenPowersOfOneIntegerAreOnePowerInAnOpenProduct) {
  const XId half = x.number(*Rational::fraction(Integer(1), Integer(2)));
  const XId threeEighths = x.number(*Rational::fraction(Integer(3), Integer(8)));
  for (const Integer &K : {power2(64), power2(100)}) {
    EXPECT_EQ(x.mul_open(big(power2(600)), open(2, K)), open(2, K + integer(600)));
    EXPECT_EQ(x.mul_open(std::vector<XId>{big(power2(600)), open(2, K), big(power2(600))}),
              open(2, K + integer(1'200)));
    EXPECT_EQ(x.mul_open(n(24), open(2, K)), x.mul(n(3), open(2, K + integer(3))));
    EXPECT_EQ(x.mul_open(n(-24), open(2, K)), x.mul(n(-3), open(2, K + integer(3))));
    EXPECT_EQ(x.mul_open(threeEighths, open(2, K)), x.mul(n(3), open(2, K - integer(3))));
    EXPECT_EQ(x.mul_open(n(72), open(6, K)), x.mul(n(2), open(6, K + integer(2)))); // 72 = 2·6²
    EXPECT_EQ(x.mul_open(n(3), open(2, K)), x.mul(n(3), open(2, K)));               // nothing to take
    // a reciprocal's powers: (1/2)^K beside 8 is (1/2)^(K − 3); beside 2^K it is 1; beside 2^(K + 5) it is 32
    EXPECT_EQ(x.mul_open(n(8), x.pow_open(half, big(K))), x.pow_open(half, big(K - integer(3))));
    EXPECT_EQ(x.mul_open(threeEighths, x.pow_open(half, big(K))), x.mul(n(3), x.pow_open(half, big(K + integer(3)))));
    EXPECT_EQ(x.mul_open(open(2, K), x.pow_open(half, big(K))), n(1));
    EXPECT_EQ(x.mul_open(open(2, K + integer(5)), x.pow_open(half, big(K))), n(32));
  }
  // grouping: (c·c)·c and c·c·c, and c·c·(1/c)·(1/c)
  const XId c = big(power(3, 400));
  const XId reciprocal = x.number(*Rational::fraction(Integer(1), power(3, 400)));
  EXPECT_EQ(x.mul_open(x.mul_open(c, c), c), x.mul_open(std::vector<XId>{c, c, c}));
  EXPECT_EQ(x.mul_open(std::vector<XId>{c, c, c}), open(3, Integer(1'200)));
  EXPECT_EQ(x.mul_open(x.mul_open(c, c), x.mul_open(reciprocal, reciprocal)), n(1));
}

// mul itself folds its numbers whatever their length: what reads a product as a number, or cancels a value against the
// same value written out, has the number. (An open power in their place lost a headline, three circuits and a floor.)
TEST_F(ExactOpenPowersTest, APlainProductOfLongNumbersIsStillTheNumber) {
  for (const Integer &c : {power(3, 400), power2(600), power(3, 400) * integer(5), integer(0) - power(7, 300)}) {
    const XId product = x.mul(big(c), big(c));
    EXPECT_EQ(value(product), std::optional(c * c));
    EXPECT_EQ(value(x.sub(product, big(c * c))), std::optional(integer(0)));      // t·t − t² is 0 by its form
    EXPECT_EQ(value(x.quotient(product, big(c * c))), std::optional(integer(1))); // and t·t / t² is 1
    EXPECT_EQ(value(x.mul(std::vector<XId>{big(c), big(c), big(c)})), std::optional(c * c * c));
  }
}

// A long number's copies are a power once their product would pass number_bits: at a budget of 4,096 bits, a number of
// 1,586 bits squared is a number (3,170 bits) and that number squared is an open power of 3.
TEST_F(ExactOpenPowersTest, ALongNumbersCopiesOpenPastTheBitsANumberMayHave) {
  Context tight(Domain(), Budget{.number_bits = 4'096});
  Formulas f;
  ExactExprs y(tight, f);
  const XId longNumber = y.number(Rational(power(3, 1'000)));
  const XId squared = y.mul_open(longNumber, longNumber);
  const std::optional<Rational> written = y.rational(squared);
  ASSERT_TRUE(written.has_value());
  EXPECT_EQ(written.value_or(Rational(0)).numerator(), power(3, 2'000));
  const XId fourth = y.mul_open(squared, squared);
  EXPECT_FALSE(y.rational(fourth).has_value()) << y.text(fourth);
  EXPECT_EQ(fourth, y.pow_open(y.number(Rational(3)), y.number(Rational(4'000))));
}

// The opened power is the value the folded number was: the same decimal, to more digits than a report shows.
TEST_F(ExactOpenPowersTest, AnOpenedPowerHasTheDecimalOfTheNumber) {
  for (const Integer &c : {power2(600), power(3, 400), power(3, 400) * integer(5), integer(0) - power(7, 300)}) {
    const XId opened = x.mul_open(big(c), big(c));
    ASSERT_FALSE(value(opened).has_value()) << x.text(opened);
    EXPECT_EQ(x.decimal(opened, 40), x.decimal(big(c * c), 40)) << x.text(opened);
  }
}

// A squaring's work does not grow with the value squared: levels 91 to 100 cost what levels 21 to 30 do.
TEST_F(ExactOpenPowersTest, ASquaringsWorkIsFlatInTheValue) {
  XId squared = n(2);
  std::vector<std::uint64_t> spent;
  for (std::uint64_t level = 1; level <= 100; ++level) {
    const std::uint64_t before = ctx.work_spent();
    squared = x.mul_open(squared, squared);
    spent.push_back(ctx.work_spent() - before);
  }
  const auto over = [&](std::size_t from, std::size_t to) {
    std::uint64_t sum = 0;
    for (std::size_t level = from; level <= to; ++level) {
      sum += spent[level - 1];
    }
    return sum;
  };
  EXPECT_LE(over(91, 100), 2 * over(21, 30) + 1'000);
}

// Two products of numbers and open powers that are one value are equal by the sums of their exponents over a coprime
// basis of their bases, and two that are not are told apart where no enclosure tells them apart: bases that share
// factors pairwise (6, 10, 15), sums that cancel only after several splits (12 and 18 against 6), powers of fractions
// and of a reciprocal, negative numbers, a long number beside a power, at an exponent of any size.
TEST_F(ExactOpenPowersTest, PowerProductsAreComparedByTheirExponents) {
  const XId threeQuarters = x.number(*Rational::fraction(Integer(3), Integer(4)));
  const XId minusThreeQuarters = x.number(*Rational::fraction(Integer(-3), Integer(4)));
  const XId twoThirds = x.number(*Rational::fraction(Integer(2), Integer(3)));
  const XId oneEighteenth = x.number(*Rational::fraction(Integer(1), Integer(18)));
  const XId nearlyTwoTo600 = big(power2(600) + integer(1)); // no enclosure tells it from 2^600
  for (const Integer &K : {power2(20), power2(64), power2(100)}) {
    EXPECT_EQ(x.equals(open(4, K), open(2, K + K)), Truth::yes);
    EXPECT_EQ(x.equals(open(8, K), open(2, K + K + K)), Truth::yes);
    EXPECT_EQ(x.equals(open(6, K), x.mul(open(2, K), open(3, K))), Truth::yes);
    EXPECT_EQ(x.equals(open(12, K), x.mul(open(2, K + K), open(3, K))), Truth::yes);
    EXPECT_EQ(x.equals(x.mul(x.pow_open(threeQuarters, big(K)), open(4, K)), open(3, K)), Truth::yes);
    const XId sharedFactors = x.mul(std::vector<XId>{open(6, K), open(10, K), open(15, K)});
    EXPECT_EQ(x.equals(sharedFactors, open(30, K + K)), Truth::yes) << x.text(sharedFactors);
    EXPECT_EQ(x.equals(x.mul(open(12, K), open(18, K)), open(6, K + K + K)), Truth::yes);
    EXPECT_EQ(x.equals(x.mul(open(12, K), x.pow_open(oneEighteenth, big(K))), x.pow_open(twoThirds, big(K))),
              Truth::yes);
    const XId negative = x.mul(minusThreeQuarters, x.pow_open(threeQuarters, big(K)));
    EXPECT_EQ(x.equals(negative, x.neg(x.pow_open(threeQuarters, big(K + integer(1))))), Truth::yes);
    EXPECT_EQ(x.equals(negative, x.pow_open(threeQuarters, big(K + integer(1)))), Truth::no);
    // 1 over a power: 6^K / 2^K is 3^K, and (2^2000 + 1)^K / 2^(2000 K) is not 1
    EXPECT_EQ(x.equals(x.quotient(open(6, K), open(2, K)), open(3, K)), Truth::yes);
    EXPECT_EQ(
        x.equals(x.quotient(x.pow_open(big(power2(2'000) + integer(1)), big(K)), open(2, K * integer(2'000))), n(1)),
        Truth::no);
    // not equal, by an exponent, a factor or a sign
    EXPECT_EQ(x.equals(open(6, K), x.mul(open(2, K), open(3, K + integer(1)))), Truth::no);
    EXPECT_EQ(x.equals(x.mul(n(-1), open(2, K)), open(2, K)), Truth::no);
    EXPECT_NE(x.equals(n(0), open(2, K)), Truth::yes); // 0 is no product of powers: the other deciders' answer
    // closer than any enclosure tells apart: 30^(2K)·(2^600 + 1) against 30^(2K)·2^600, and 3^K·(2^600 + 1) against
    // 3^K·2^600 as one open power beside another
    EXPECT_EQ(x.equals(x.mul(nearlyTwoTo600, sharedFactors), x.mul(big(power2(600)), open(30, K + K))), Truth::no);
    EXPECT_EQ(x.equals(x.mul(nearlyTwoTo600, open(3, K)), x.mul(big(power2(600)), open(3, K))), Truth::no);
  }
}

// Deciding two open power products equal costs the same at an exponent of 2^20 and of 2^100, and a long number
// against a small base is one split, not one a bit: the work for 3·2^B against a power of 2 grows no faster than B.
TEST_F(ExactOpenPowersTest, ComparingPowerProductsIsFlatInTheExponentAndLinearInANumbersLength) {
  const auto cost = [&](const Integer &K, std::uint64_t bits) {
    Context fresh;
    Formulas f;
    ExactExprs y(fresh, f);
    const XId six = y.pow_open(y.number(Rational(6)), y.number(Rational(K)));
    const XId two = y.pow_open(y.number(Rational(2)), y.number(Rational(K)));
    const XId three = y.pow_open(y.number(Rational(3)), y.number(Rational(K)));
    // 6^K·(5·2^bits) against 2^K·3^K·(5·2^bits) written as 10·2^(bits − 1)
    const XId left = y.mul(y.number(Rational(power2(bits) * Integer(5))), six);
    const XId right = y.mul(std::vector<XId>{y.number(Rational(10)), y.number(Rational(power2(bits - 1))), two, three});
    const std::uint64_t before = fresh.work_spent();
    EXPECT_EQ(y.equals(left, right), Truth::yes) << bits;
    return fresh.work_spent() - before;
  };
  EXPECT_LE(cost(power2(100), 64), 2 * cost(power2(20), 64) + 1'000);
  EXPECT_LE(cost(power2(64), 400'000), 6 * cost(power2(64), 100'000) + 1'000); // 4 times the bits
}

// A value kept open beside the same value written out is one number: in a sum, in a quotient either way up, and in
// the decisions that read them (a loader's value 3^n·3^n + 1, a number, over its bound 1 + 3^(2n), kept open, is 1).
// The expected values are the integers' own arithmetic.
TEST_F(ExactOpenPowersTest, ALongNumberBesideItsLikeInOpenPowersIsOneNumber) {
  for (const std::int64_t b : {2, 3, 10, -3}) {
    for (const std::uint64_t k : {1100U, 1101U, 2000U}) {
      const Integer K(static_cast<std::int64_t>(k));
      const Integer p = power(b, k);
      const XId kept = open(b, K);
      ASSERT_FALSE(value(kept).has_value()) << b << "^" << k;
      for (const std::int64_t shift : {0, 1, -7}) {
        const XId written = big(p + integer(shift));
        EXPECT_EQ(value(x.sub(written, kept)), std::optional(integer(shift))) << b << "^" << k;
        EXPECT_EQ(value(x.sub(kept, written)), std::optional(integer(-shift))) << b << "^" << k;
        EXPECT_EQ(value(x.add(written, x.mul(n(5), kept))), std::optional(integer(6) * p + integer(shift)));
        const XId sum = x.add(kept, n(shift)); // holds the power open: its number is short
        ASSERT_FALSE(value(sum).has_value());
        EXPECT_EQ(x.rational(x.quotient(written, sum)), std::optional(Rational(1))) << x.text(sum);
        EXPECT_EQ(x.rational(x.quotient(sum, written)), std::optional(Rational(1))) << x.text(sum);
        EXPECT_EQ(x.rational(x.quotient(big(p), sum)), Rational::fraction(p, p + integer(shift))) << x.text(sum);
        EXPECT_EQ(x.equals(written, sum), Truth::yes);
        EXPECT_EQ(x.equals(big(p + integer(shift + 1)), sum), Truth::no);
        EXPECT_EQ(x.less(sum, big(p + integer(shift + 1))), Truth::yes);
        EXPECT_EQ(x.less(big(p + integer(shift + 1)), sum), Truth::no);
      }
    }
  }
  // a power of a fraction beside the fraction it is
  const Integer K(2000);
  const XId third = x.pow_open(x.number(*Rational::fraction(Integer(1), Integer(3))), big(K));
  ASSERT_FALSE(x.rational(third).has_value());
  const Rational written = *Rational::fraction(Integer(1), power(3, 2000));
  EXPECT_EQ(x.rational(x.sub(third, x.number(written))), std::optional(Rational(0)));
  EXPECT_EQ(x.rational(x.quotient(x.number(written), third)), std::optional(Rational(1)));
}

// What is not beside a number of its length stays open: a short number, and a power surely two bits longer or more.
TEST_F(ExactOpenPowersTest, APowerStaysOpenBesideAShortNumberAndBesideAShorterOne) {
  const XId kept = open(3, Integer(2000)); // 2,001 bits or more by its base
  EXPECT_FALSE(value(x.add(kept, n(1))).has_value());
  EXPECT_FALSE(value(x.add(kept, big(power2(1000)))).has_value());
  EXPECT_FALSE(value(x.add(kept, big(power2(1998)))).has_value()); // 1,999 bits: two or more short of the power
  EXPECT_FALSE(x.rational(x.quotient(big(power2(1998)), kept)).has_value());
  EXPECT_EQ(value(x.add(kept, big(power2(1999)))), std::optional(power(3, 2000) + power2(1999))); // 2,000 bits
}

// Beside a long number a power of any exponent costs what the number's digits cost: a longer power is never built.
TEST_F(ExactOpenPowersTest, BesideALongNumberTheWorkIsFlatInAnExponentsValue) {
  const auto cost = [&](std::uint64_t k) {
    Context fresh;
    Formulas f;
    ExactExprs y(fresh, f);
    const XId long_number = y.number(Rational(power2(3000) + Integer(1)));
    const XId p = y.pow_open(y.number(Rational(3)), y.number(Rational(power2(k))));
    const std::uint64_t before = fresh.work_spent();
    EXPECT_FALSE(y.rational(y.add(long_number, p)).has_value()) << k;
    EXPECT_FALSE(y.rational(y.quotient(long_number, y.add(p, y.number(Rational(1))))).has_value()) << k;
    return fresh.work_spent() - before;
  };
  EXPECT_LE(cost(100), 2 * cost(20) + 1'000);
}

} // namespace
} // namespace marble::math
