// Powers: of primes and of parameters, their merges, and pow's expansion.

#include <array>
#include <format>
#include <random>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "Powers.h"
#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::canonical;
using testing::read;
using testing::value_or_fail;

TEST(Powers, CoefficientBitCountsDoNotWrap) {
  const auto maximum = knob(Knob::number_bits).maximum;
  for (const auto limit : {maximum - 1, maximum, std::uint64_t{1} << 63U, UINT64_MAX}) {
    SCOPED_TRACE(limit);
    const Budget budget{.number_bits = limit};
    detail::Meter at_limit(budget);
    EXPECT_TRUE(detail::power_bits_within(1, limit - 1, 1, at_limit).has_value());

    for (const auto &[exponent, widest] :
         {std::pair{1U, limit}, std::pair{UINT32_MAX, (std::uint64_t{1} << 32U) + 2}}) {
      detail::Meter over_limit(budget);
      const auto result = detail::power_bits_within(exponent, widest, 1, over_limit);
      ASSERT_FALSE(result.has_value()) << widest;
      EXPECT_EQ(result.error().site(), "math.value-bits");
      const Integer width = value_or_fail(Integer::from_decimal(std::to_string(widest)));
      const Integer needed = Integer(exponent) * (width + Integer(1));
      EXPECT_NE(result.error().message.find(needed.text()), std::string::npos) << result.error().message;
    }
  }
}

TEST(Powers, PrimeSplit) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "12^n"), "2^(2 * n) * 3^n");
  EXPECT_EQ(read(ctx, "12^n"), read(ctx, "4^n * 3^n"));
  EXPECT_EQ(read(ctx, "4^n"), read(ctx, "2^n * 2^n"));
  EXPECT_EQ(canonical(ctx, "1^n"), "1");
  EXPECT_EQ(canonical(ctx, "2^3"), "8");
}

// A prime's power keeps its exponent's constant and takes its coefficient's part in that prime.
// 2 * 2^n is 2^(n + 1), and like terms merge where
// their constants are near; it prints as it is, 2^(n + 1), the text an index value reads back as. A parameter's power
// keeps its constant (d may be 0).
TEST(Powers, SameBaseMergesAndCoefficientsJoin) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "2 * 2^n"), "2^(n + 1)");
  EXPECT_EQ(read(ctx, "2 * 2^n"), read(ctx, "2^(n + 1)"));
  EXPECT_EQ(canonical(ctx, "2^(n + 1) + 3 * 2^n"), "5 * 2^n");
  EXPECT_EQ(canonical(ctx, "6 * 2^n"), "3 * 2^(n + 1)");
  EXPECT_EQ(canonical(ctx, "d * d^L"), "d^(L + 1)");
  EXPECT_EQ(canonical(ctx, "d^2 * d^L * d^M"), "d^(L + M + 2)");
  EXPECT_EQ(canonical(ctx, "1/2 * 2^(n + 1)"), "2^n");
  EXPECT_EQ(canonical(ctx, "1/2 * 2^n"), "2^(n - 1)"); // a Laurent power, on every domain
  EXPECT_EQ(canonical(ctx, "(2^n + 1)^2"), "2^(n + 1) + 2^(2 * n) + 1");
}

// A prime's power keeps its exponent's constant: 2^(n + K) holds K, never
// the number 2^K, so the work does not grow with K's value (as the coefficient, the
// constant would be built up to the bits budget, a size linear in a literal's value, and refused past it). A term's
// coefficient gives its part in 2 to the power, so a term has one form however it was built, and like powers whose
// constants are within kMergeShift merge; past it, a value equal through a far constant may have two forms (ids equal
// is sound, not complete).
TEST(Powers, FarShiftsStayInTheExponent) {
  const auto shifted = [](Context &ctx, std::uint64_t k) {
    const std::expected<PolyId, Error> p = ctx.parse(std::format("2^(n + {}) + 2^n", k));
    ASSERT_TRUE(p.has_value()) << k << ": " << p.error().message;
    EXPECT_EQ(ctx.terms(*p).size(), 2U) << k;
  };
  for (const std::uint64_t k : {std::uint64_t{1} << 61U, std::uint64_t{100'000'000}}) {
    EXPECT_LE(testing::growth(shifted, k), 1.1) << k; // the literal's bits only
  }
  // The work at offsets 2^20, 2^60 and 2^100 below a minimum of that size: within a factor of the literal's bits.
  std::array<std::uint64_t, 3> work{};
  const std::array<std::string_view, 3> offsets = {"1048576", "1152921504606846976", "1267650600228229401496703205376"};
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    const Integer less = *Integer::from_decimal(offsets[i]) - Integer(1);
    work[i] = testing::work_of(
        [&](Context &ctx) {
          const PolyId p = value_or_fail(ctx.parse(std::format("2^(N - {0}) + 2^N - 2^(N - {0}) * 3", offsets[i])));
          EXPECT_EQ(ctx.text(p), std::format("2^N - 2^(N - {})", less.text())); // -2 given to the power
          EXPECT_EQ(read(ctx, ctx.text(p)), p);                                 // the text reads back
        },
        testing::domain_of(std::format("N >= {}", offsets[i])));
  }
  EXPECT_LE(work[2], 2 * work[0]) << work[0] << " " << work[1] << " " << work[2];
  Context ctx;
  // One term, one form: 8 * 2^n and 2^(n + 3) are one value; so are 2 * 2^(n + 16383) and 2^(n + 16384).
  EXPECT_EQ(read(ctx, "8 * 2^n"), read(ctx, "2^(n + 3)"));
  EXPECT_EQ(canonical(ctx, "2^(n + 16383) + 2^(n + 16383)"), "2^(n + 16384)");
  EXPECT_EQ(read(ctx, "2 * 2^(n + 16383)"), read(ctx, "2^(n + 16384)"));
  EXPECT_EQ(read(ctx, "2^n / 2^5000"), read(ctx, "2^(n - 5000)"));
  // Near constants merge, as numbers times one power: (2^40 + 1) 2^n is 2^(n + 40) + 2^n.
  EXPECT_EQ(read(ctx, "2^(n + 4095) + 2^(n + 4095)"), read(ctx, "2^(n + 4096)"));
  EXPECT_EQ(canonical(ctx, "3^(n + 5) - 3 * 3^(n + 4)"), "0");
  EXPECT_EQ(read(ctx, "(2^40 + 1) * 2^n"), read(ctx, "2^(n + 40) + 2^n"));
  EXPECT_EQ(ctx.terms(read(ctx, "2^(n + 40) - 2^n")).size(), 1U);
  EXPECT_EQ(canonical(ctx, "2^(n + 1) + 2^n"), "3 * 2^n");
  // Far ones stay apart: 2^(n + 100) + 2^n is two terms, and (2^100 + 1) 2^n its other form.
  EXPECT_EQ(ctx.terms(read(ctx, "2^(n + 100) + 2^n")).size(), 2U);
  EXPECT_NE(read(ctx, "(2^100 + 1) * 2^n"), read(ctx, "2^(n + 100) + 2^n"));
  for (const char *text : {"2^(n + 4097)", "4 * 2^(n + 16383)", "2^(n + 16384) - 2^n", "3^(n - 20000) * 2^(m + 5000)",
                           "3 * 2^(n + 64) + 2^n", "(2^100 + 1) * 2^n"}) {
    const PolyId p = read(ctx, text);
    EXPECT_EQ(read(ctx, ctx.text(p)), p) << text << " printed " << ctx.text(p);
  }
  // A constant exponent alone is still the number, and so is a product whose constants cancel; past kMostNumberBits,
  // the power itself (no exponent refused for its size).
  EXPECT_EQ(canonical(ctx, "2^(n + 5000) * 2^(-n)"), canonical(ctx, "2^5000"));
  EXPECT_EQ(canonical(ctx, "2^(n + 100000000) * 2^(-n)"), "2^100000000");
}

// A power equals its repeated product. Each base's terms are c * u^a * v^b for two factors u and v, a, b <= 2: four or
// more terms have dependent exponent vectors (Miller's recurrence), two or three mostly not (the multinomial
// theorem). The factors are those whose vectors are easy to get wrong: prime powers with constants in the exponent, 4^n
// against 2^(2 * n), a parameter d against d^L, and opaque symbols. Equal as values, and as ids (a term's coefficient
// gives its part in a prime to its power, and near constants merge).
TEST(Powers, ExpandLikeProducts) {
  Context ctx(testing::domain_of("n >= 1"));
  const std::array<std::string_view, 12> factors = {"N",   "x", "2^n",       "2^(n + 1)", "4^n", "6^n",
                                                    "d^L", "d", "mod(N, 3)", "x * y",     "N^2", "2^(n - 1)"};
  const std::array<std::string_view, 5> coefficients = {"1", "-1", "2", "1/2", "-5/3"};
  std::mt19937_64 random(20261010); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int example = 0; example < 200; ++example) {
    const std::string_view u = factors[random() % factors.size()];
    const std::string_view v = factors[random() % factors.size()];
    std::string base;
    for (std::uint64_t t = 0, m = 2 + random() % 4; t < m; ++t) {
      base += std::format("{}{} * ({})^{} * ({})^{}", t == 0 ? "" : " + ", coefficients[random() % coefficients.size()],
                          u, random() % 3, v, random() % 3);
    }
    const std::uint64_t k = 2 + random() % 5;
    std::string product = std::format("({})", base);
    for (std::uint64_t i = 1; i < k; ++i) {
      product += std::format(" * ({})", base);
    }
    EXPECT_TRUE(ctx.terms(read(ctx, std::format("({})^{} - {}", base, k, product))).empty()) << base << ", " << k;
  }
}

// Powers of a prime are Laurent powers, on every domain: 2^(n - 1) is 1/2 at n = 0.
// A parameter's base may be 0, so d^m needs m >= 0 decided on the domain.
TEST(Powers, OfPrimesAreLaurentAndOfParametersNeedTheDomain) {
  Context ctx;
  const PolyId p = read(ctx, "2^(n - 1)");
  EXPECT_EQ(ctx.text(p), "2^(n - 1)");
  EXPECT_EQ(canonical(ctx, "2^n + 2^(n - 1)"), "3 * 2^(n - 1)");
  EXPECT_EQ(canonical(ctx, "2^n - 2^(n - 1)"), "2^(n - 1)");
  Assignment at;
  at.set(*ctx.param("n"), Integer(0));
  EXPECT_EQ(value_or_fail(ctx.evaluate(p, at)), *Rational::fraction(Integer(1), Integer(2)));
  EXPECT_EQ(ctx.parse("d^(L - 1)").error().code, ErrorCode::domain);
  Context positive(testing::domain_of("L >= 1"));
  EXPECT_EQ(positive.text(read(positive, "d^(L - 1) * d")), "d^L");
}

TEST(Powers, OpaquePowFoldsToPowerWhenExact) {
  Context ctx;
  EXPECT_EQ(ctx.to_scalar(read(ctx, "pow(2, n)")), read(ctx, "2^n")); // the index power, and the scalar one
  EXPECT_EQ(canonical(ctx, "pow(2, n - 1)"), "pow(2, n - 1)"); // its exponent's sign undecided: opaque, an integer
                                                               // power wherever it is evaluated
  EXPECT_EQ(canonical(ctx, "pow(N + 1, 2)"), "N^2 + 2 * N + 1");
  EXPECT_EQ(canonical(ctx, "pow(-1, -3)"), "-1");
  EXPECT_EQ(canonical(ctx, "pow(0, -3)"), "0");                            // 1/0 = 0
  for (const char *text : {"pow(3, -1)", "pow(-2, -5)", "pow(2, -100)"}) { // an Index power's convention
    EXPECT_EQ(canonical(ctx, text), "0") << text;
  }
  // A base that cannot be split into primes within the budget stays opaque; its power cannot be created.
  const std::string base = "1427247692705959880439315947500961989719490561"; // (2^61 - 1) * (2^89 - 1)
  EXPECT_EQ(canonical(ctx, "pow(" + base + ", n)"), "pow(" + base + ", n)");
  EXPECT_EQ(ctx.parse(base + "^n").error().code, ErrorCode::domain);
}

} // namespace
} // namespace marble::math
