// RationalPolynomial.h: a product of polynomials is its coefficients' convolution, and a polynomial's sum over a range
// is its values', added; each checked against the sum written out, on random polynomials with fractions and ranges
// that begin below zero; the sum's work at a doubled degree is a product of polynomials', not a table's of Faulhaber
// rows; and a sum the meter cannot afford is refused before its work.

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "Metered.h"
#include "OpenPoly.h"
#include "RationalPolynomial.h"
#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

std::vector<Rational> random_polynomial(std::mt19937_64 &random, std::size_t terms) {
  std::uniform_int_distribution<std::int64_t> numerator(-40, 40);
  std::uniform_int_distribution<std::int64_t> denominator(1, 9);
  std::vector<Rational> out;
  out.reserve(terms);
  for (std::size_t i = 0; i < terms; ++i) {
    out.push_back(*Rational::fraction(Integer(numerator(random)), Integer(denominator(random))));
  }
  return out;
}

Rational at(const std::vector<Rational> &p, std::int64_t x) {
  Rational out(0);
  for (std::size_t j = p.size(); j-- > 0;) {
    out = out * Rational(Integer(x)) + p[j];
  }
  return out;
}

TEST(RationalPolynomialTest, AProductIsTheConvolutionOfItsCoefficients) {
  const Context ctx;
  std::mt19937_64 random(7); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int round = 0; round < 200; ++round) {
    const std::vector<Rational> a = random_polynomial(random, 1 + random() % 9);
    const std::vector<Rational> b = random_polynomial(random, 1 + random() % 9);
    const std::vector<Rational> product = value_or_fail(detail::polynomial_product(a, b, detail::meter_of(ctx)));
    ASSERT_EQ(product.size(), a.size() + b.size() - 1);
    std::vector<Rational> want(product.size(), Rational(0));
    for (std::size_t i = 0; i < a.size(); ++i) {
      for (std::size_t j = 0; j < b.size(); ++j) {
        want[i + j] = want[i + j] + a[i] * b[j];
      }
    }
    EXPECT_EQ(product, want) << "round " << round;
  }
  EXPECT_TRUE(
      value_or_fail(detail::polynomial_product({}, random_polynomial(random, 3), detail::meter_of(ctx))).empty());
}

TEST(RationalPolynomialTest, ASumOverARangeIsItsValuesAdded) {
  const Context ctx;
  std::mt19937_64 random(11); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uniform_int_distribution<std::int64_t> end(-30, 30);
  for (int round = 0; round < 400; ++round) {
    std::vector<Rational> p = random_polynomial(random, 1 + random() % 12);
    if (round % 5 == 0) {
      p.back() = Rational(0); // a leading zero, and the zero polynomial at one term
    }
    std::int64_t lower = end(random);
    std::int64_t upper = end(random);
    if (upper < lower) {
      std::swap(lower, upper);
    }
    Rational want(0);
    for (std::int64_t x = lower; x < upper; ++x) {
      want = want + at(p, x);
    }
    const Rational sum =
        value_or_fail(detail::polynomial_sum(p, Integer(lower), Integer(upper), detail::meter_of(ctx)));
    EXPECT_EQ(sum, want) << "round " << round << ": " << p.size() << " terms over [" << lower << ", " << upper << ")";
    const std::uint64_t bits = sum.numerator_bits();
    EXPECT_FALSE(SaturatingCount(bits).exceeds(detail::polynomial_sum_bits(p, Integer(lower), Integer(upper))))
        << "round " << round << ": the numerator has " << bits << " bits";
  }
}

// Σ_{x < X} (x + 1)^d at X = 2^40: the work at 2d over the work at d stays a product's (near 4, log factors beside),
// where a row of Faulhaber's coefficients for each degree makes it near 8 and more.
TEST(RationalPolynomialTest, ASumsWorkIsAProductsOfPolynomials) {
  const auto work = [](std::size_t degree) {
    std::vector<Rational> p(degree + 1, Rational(0)); // (x + 1)^degree: its binomial coefficients
    Integer choose(1);
    for (std::size_t j = 0; j <= degree; ++j) {
      p[j] = Rational(choose);
      choose =
          divexact(choose * Integer(static_cast<std::int64_t>(degree - j)), Integer(static_cast<std::int64_t>(j + 1)));
    }
    return testing::work_of([&](Context &ctx) {
      ASSERT_TRUE(detail::polynomial_sum(p, Integer(0), power2(40), detail::meter_of(ctx)).has_value());
    });
  };
  const std::uint64_t small = work(256);
  const std::uint64_t large = work(512);
  ASSERT_GT(small, 0U);
  EXPECT_LE(static_cast<double>(large), testing::kQuadratic * static_cast<double>(small))
      << small << " steps at the degree 256, " << large << " at 512";
}

// The sum's own charge refuses it: under an allowance that the Bernoulli numbers' charge fits and the whole sum's
// does not (both found here, on this build), the sum is refused, within the allowance.
TEST(RationalPolynomialTest, ASumPastTheWorkAllowedIsRefusedBeforeItsWork) {
  const std::vector<Rational> p(2'000, Rational(1));
  const std::uint64_t numbers = testing::work_of(
      [&](Context &ctx) { ASSERT_TRUE(detail::bernoulli(p.size(), detail::meter_of(ctx)).has_value()); });
  const std::uint64_t whole = testing::work_of([&](Context &ctx) {
    ASSERT_TRUE(detail::polynomial_sum(p, Integer(0), power2(40), detail::meter_of(ctx)).has_value());
  });
  ASSERT_LT(numbers, whole) << "the sum charges nothing of its own";
  const std::uint64_t allowed = numbers + ((whole - numbers) / 2);
  const Context ctx(Domain(), Budget{.compilation_steps = allowed});
  ASSERT_TRUE(detail::bernoulli(p.size(), detail::meter_of(ctx)).has_value()) << "the numbers alone fit";
  const Context again(Domain(), Budget{.compilation_steps = allowed});
  const std::expected<Rational, Error> sum = detail::polynomial_sum(p, Integer(0), power2(40), detail::meter_of(again));
  ASSERT_FALSE(sum.has_value());
  EXPECT_LE(again.work_spent(), allowed);
}

} // namespace
} // namespace marble::math
