// Numbers and the denotation's Index operations.

#include <cmath>
#include <format>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Denotation.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {
namespace {

Integer big(const char *decimal) { return *Integer::from_decimal(decimal); }

TEST(Integer, Arithmetic) {
  const Integer a = big("123456789012345678901234567890");
  const Integer b = big("-987654321098765432109876543210");
  EXPECT_EQ((a + b).text(), "-864197532086419753208641975320");
  EXPECT_EQ((a * b).text(), "-121932631137021795226185032733622923332237463801111263526900");
  EXPECT_EQ((a - a).text(), "0");
  EXPECT_LT(b, a);
  EXPECT_EQ(gcd(Integer(12), Integer(-18)), Integer(6));
  EXPECT_EQ(Integer(7).as_int64_safe_to_add(), 7);
  EXPECT_FALSE(a.as_int64_safe_to_add().has_value());
  EXPECT_FALSE(Integer::from_decimal("1.5").has_value());
  EXPECT_FALSE(Integer::from_decimal("-").has_value());
  EXPECT_FALSE(Integer::from_decimal("").has_value());
}

TEST(Integer, ToDoubleRoundsCorrectly) {
  // 2^53 + 1 is halfway between two doubles: round to even, 2^53.
  EXPECT_EQ((big("9007199254740993")).to_double(), 9007199254740992.0);
  // 2^53 + 3 rounds up to 2^53 + 4 (truncation would give 2^53 + 2).
  EXPECT_EQ((big("9007199254740995")).to_double(), 9007199254740996.0);
  EXPECT_EQ((*Rational::fraction(Integer(1), Integer(3))).to_double(), 1.0 / 3.0);
  EXPECT_EQ((*Rational::fraction(Integer(-2), Integer(3))).to_double(), -2.0 / 3.0);
}

// Below the normal range a double is a multiple of 2^−1074: one rounding there, ties to even.
TEST(Rational, ToDoubleBelowTheNormalRange) {
  const double tiny = std::numeric_limits<double>::denorm_min();        // 2^−1074
  const auto at = [](std::int64_t p, std::int64_t q, std::uint64_t k) { // p/q · 2^−k
    return *Rational::fraction(Integer(p), Integer(q) * power2(k));
  };
  EXPECT_EQ(at(5, 2, 1074).to_double(), 2 * tiny);                                  // a tie: 2 is even
  EXPECT_EQ(at(7, 2, 1074).to_double(), 4 * tiny);                                  // a tie: 4 is even
  EXPECT_EQ((at(5, 2, 1074) * (Rational(1) + at(1, 1, 60))).to_double(), 3 * tiny); // past the tie
  EXPECT_EQ((-at(5, 2, 1074) * (Rational(1) + at(1, 1, 60))).to_double(), -3 * tiny);
  EXPECT_EQ(at(1, 2, 1074).to_double(), 0.0);  // half the least: a tie to 0
  EXPECT_EQ(at(3, 4, 1074).to_double(), tiny); // past half
  // the last subnormal and the least normal: (2^52 + 1/2)·2^−1074 is a tie, to 2^52·2^−1074 = 2^−1022
  EXPECT_EQ((Rational(power2(52)) * at(1, 1, 1074) + at(1, 2, 1074)).to_double(), std::numeric_limits<double>::min());
  EXPECT_EQ(at(1, 1, 1022).to_double(), std::numeric_limits<double>::min()); // the normal range, as before
}

TEST(Integer, PowRespectsTheBudget) {
  EXPECT_EQ(*pow(Integer(3), 4, Budget{}), Integer(81));
  EXPECT_EQ(*pow(Integer(-1), 1'000'000'001, Budget{}), Integer(-1));
  EXPECT_EQ(*pow(Integer(0), 0, Budget{}), Integer(1));
  const std::expected<Integer, Error> huge = pow(Integer(10), 100'000'000, Budget{});
  ASSERT_FALSE(huge.has_value());
  EXPECT_EQ(huge.error().code, ErrorCode::budget_exceeded);
}

std::string factorization(const std::vector<PrimePower> &primes) {
  std::string out;
  for (const PrimePower &part : primes) {
    out += std::format("{}{}^{}", out.empty() ? "" : " * ", part.prime.text(), part.exponent);
  }
  return out;
}

TEST(Integer, PrimeFactorsWithinABoundedEffort) {
  EXPECT_EQ(factorization(*prime_factors(Integer(12), Budget{})), "2^2 * 3^1");
  EXPECT_EQ(factorization(*prime_factors(Integer(65537), Budget{})), "65537^1");
  // Trial division takes the primes below 2^16 until what remains fits 64 bits; FLINT factors that.
  EXPECT_EQ(factorization(*prime_factors(big("249234052161472410857668313912180736"), Budget{})),
            "2^100 * 3^1 * 65537^1");
  EXPECT_EQ(factorization(*prime_factors(big("21778071482940061592001069253305898631168"), Budget{})),
            "2^70 * 18446744073709551557^1");
  EXPECT_EQ(factorization(*prime_factors(big("18446743979220271189"), Budget{})), "4294967279^1 * 4294967291^1");
  // Refused, not factored: no prime below 2^16 and over 64 bits ((2^61 - 1) * (2^89 - 1), and a 129-digit
  // base, whose remainder has 413 bits), the method's limit; and over budget.compilation_steps, the budget's.
  for (const std::string &text :
       {std::string("1427247692705959880439315947500961989719490561"), std::string(129, '2')}) {
    const std::expected<std::vector<PrimePower>, Error> refused = prime_factors(big(text.c_str()), Budget{});
    ASSERT_FALSE(refused.has_value()) << text;
    EXPECT_EQ(refused.error().code, ErrorCode::domain);
  }
  const std::expected<std::vector<PrimePower>, Error> over =
      prime_factors(big("21778071482940061592001069253305898631168"), Budget{.compilation_steps = 1});
  ASSERT_FALSE(over.has_value());
  EXPECT_EQ(over.error().code, ErrorCode::budget_exceeded);
  EXPECT_EQ(prime_factors(Integer(1), Budget{}).error().code, ErrorCode::misuse);
}

// The denotation's conventions, against values computed by hand (Python's // and %, two's complement).
TEST(Denotation, Division) {
  EXPECT_EQ(denotation::div(Integer(7), Integer(2)), Integer(3));
  EXPECT_EQ(denotation::div(Integer(-7), Integer(2)), Integer(-4));
  EXPECT_EQ(denotation::div(Integer(7), Integer(-2)), Integer(-4));
  EXPECT_EQ(denotation::div(Integer(-7), Integer(-2)), Integer(3));
  EXPECT_EQ(denotation::div(Integer(5), Integer(0)), Integer(0));
  EXPECT_EQ(denotation::mod(Integer(-7), Integer(3)), Integer(2));
  EXPECT_EQ(denotation::mod(Integer(7), Integer(-3)), Integer(-2));
  EXPECT_EQ(denotation::mod(Integer(-7), Integer(-3)), Integer(-1));
  EXPECT_EQ(denotation::mod(Integer(-7), Integer(0)), Integer(-7));
  for (int a = -9; a <= 9; ++a) {
    for (int b = -4; b <= 4; ++b) {
      if (b != 0) { // a = (a div b) * b + a mod b
        EXPECT_EQ(denotation::div(Integer(a), Integer(b)) * Integer(b) + denotation::mod(Integer(a), Integer(b)),
                  Integer(a));
      }
    }
  }
}

TEST(Denotation, Bitwise) {
  EXPECT_EQ(denotation::bit_xor(Integer(-1), Integer(5)), Integer(-6));
  EXPECT_EQ(denotation::bit_and(Integer(-4), Integer(7)), Integer(4));
  EXPECT_EQ(denotation::bit_and(Integer(-4), Integer(-6)), Integer(-8));
  EXPECT_EQ(denotation::parity(Integer(-7)), Integer(1));
  EXPECT_EQ(denotation::parity(Integer(6)), Integer(0));
  EXPECT_EQ(denotation::parity(Integer(0)), Integer(0));
}

TEST(Denotation, Shifts) {
  const Budget budget;
  EXPECT_EQ(*denotation::shr(Integer(-5), Integer(1), budget), Integer(-3));
  EXPECT_EQ(*denotation::shr(Integer(5), Integer(-2), budget), Integer(20));
  EXPECT_EQ(*denotation::shl(Integer(3), Integer(-1), budget), Integer(1));
  EXPECT_EQ(*denotation::shl(Integer(-3), Integer(-1), budget), Integer(-2));
  EXPECT_EQ(*denotation::shr(Integer(-1), big("100000000000000000000"), budget), Integer(-1));
  EXPECT_EQ(*denotation::shr(Integer(12345), big("100000000000000000000"), budget), Integer(0));
  EXPECT_FALSE(denotation::shl(Integer(1), big("100000000000000000000"), budget).has_value());
}

TEST(Denotation, Powers) {
  const Budget budget;
  EXPECT_EQ(*denotation::pow(Integer(0), Integer(0), budget), Integer(1));
  EXPECT_EQ(*denotation::pow(Integer(-2), Integer(3), budget), Integer(-8));
  for (const auto &[base, exponent] : {std::pair{2, -1}, std::pair{-2, -1}, std::pair{3, -4}, std::pair{2, -100}}) {
    // an Index power's convention
    EXPECT_EQ(*denotation::pow(Integer(base), Integer(exponent), budget), Integer(0)) << base << "^" << exponent;
  }
  EXPECT_EQ(*denotation::pow(Integer(0), Integer(-1), budget), Integer(0)); // 1/0 = 0
  EXPECT_EQ(*denotation::pow(Integer(1), Integer(-7), budget), Integer(1));
  EXPECT_EQ(*denotation::pow(Integer(-1), Integer(-7), budget), Integer(-1));
  EXPECT_EQ(*denotation::pow(Integer(-1), Integer(-8), budget), Integer(1));
  EXPECT_EQ(*denotation::pow(Integer(-1), big("100000000000000000001"), budget), Integer(-1));
}

TEST(Rational, Arithmetic) {
  const Rational half = *Rational::fraction(Integer(1), Integer(2));
  const Rational third = *Rational::fraction(Integer(-1), Integer(-3));
  EXPECT_EQ((half + third).text(), "5/6");
  EXPECT_EQ((half * third).text(), "1/6");
  EXPECT_EQ((*divide(half, third)).text(), "3/2");
  EXPECT_FALSE(divide(half, Rational(0)).has_value());
  EXPECT_FALSE(Rational::fraction(Integer(1), Integer(0)).has_value());
  EXPECT_EQ(floor(*Rational::fraction(Integer(-7), Integer(2))), Integer(-4));
  EXPECT_EQ(valuation(*Rational::fraction(Integer(12), Integer(5)), Integer(2)), 2);
  EXPECT_EQ(valuation(*Rational::fraction(Integer(3), Integer(8)), Integer(2)), -3);
}

// The sign of a sum of c * 2^e, exactly: against the sum built as a number where the exponents are small, and with
// exponents of 2^100 and more, where no number 2^e could be built, as easily.
TEST(Rational, SignOfPowersOfTwo) {
  using Terms = std::vector<std::pair<Rational, Integer>>;
  const auto sign = [](const Terms &terms) { return sign_of_powers_of_two(terms); };
  std::mt19937_64 random(20261018); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int example = 0; example < 2000; ++example) {
    Terms terms;
    Rational value(0);
    const std::size_t count = 1 + (random() % 6);
    for (std::size_t i = 0; i < count; ++i) {
      const auto numerator = static_cast<std::int64_t>(random() % 41) - 20;
      const auto denominator = static_cast<std::int64_t>(1 + (random() % 6));
      const auto e = static_cast<std::int64_t>(random() % 25) - 12;
      const Rational c = *Rational::fraction(Integer(numerator), Integer(denominator));
      terms.emplace_back(c, Integer(e));
      value += times_prime_power(c, Integer(2), e);
    }
    EXPECT_EQ(sign(terms), value.sign()) << example;
  }
  const Integer huge = big("1267650600228229401496703205376"); // 2^100
  const auto at = [&](std::int64_t k) { return huge + Integer(k); };
  EXPECT_EQ(sign({}), 0);
  EXPECT_EQ(sign({{Rational(3), huge}, {Rational(-1), at(1)}, {Rational(-5), Integer(0)}}), 1); // 3·2^E − 2^(E+1) − 5
  EXPECT_EQ(sign({{Rational(1), huge}, {Rational(-1), huge}}), 0);
  EXPECT_EQ(sign({{Rational(1), at(1)}, {Rational(-2), huge}, {Rational(1), Integer(0)}}), 1);
  EXPECT_EQ(sign({{Rational(1), at(1)}, {Rational(-2), huge}, {Rational(-1), -huge}}), -1); // the tail decides
  // 2^E − 2^(E−1) − ... − 2^(E−40) − 2^(E−40) = 0, the cancellation found term by term
  Terms telescope = {{Rational(1), huge}};
  for (std::int64_t k = 1; k <= 40; ++k) {
    telescope.emplace_back(Rational(-1), at(-k));
  }
  telescope.emplace_back(Rational(-1), at(-40));
  EXPECT_EQ(sign(telescope), 0);
  telescope.emplace_back(*Rational::fraction(Integer(1), Integer(3)), -huge);
  EXPECT_EQ(sign(telescope), 1);
  // a far term past the coefficients' bits decides alone, whatever comes after it
  EXPECT_EQ(sign({{Rational(-1), huge}, {big("1000000000000000000000000000000"), Integer(0)}}), -1);
}

} // namespace
} // namespace marble::math
