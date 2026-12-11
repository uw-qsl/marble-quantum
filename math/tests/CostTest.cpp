// Costs that must stay polynomial in the size of the input, never in the values it names (each
// test here guards one such cost).

#include <format>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

using testing::growth;
using testing::kLinear;
using testing::kQuadratic;
using testing::read;
using testing::refused;
using testing::work_of;

// A sum of many terms is canonicalized once: reading its text summand by summand would rebuild every partial sum,
// quadratic in the text.
TEST(Cost, ManySummandsAreSummedOnce) {
  Context ctx;
  constexpr int kParts = 300;
  std::vector<PolyId> parts;
  parts.reserve(kParts);
  for (int i = 0; i < kParts; ++i) {
    parts.push_back(read(ctx, std::format("{} * 2^({} * n) * N^{}", i + 1, i % 7 + 1, i)));
  }
  auto folded = PolyId(0); // the reference: one add at a time is linear in the sum, so this is quadratic
  for (const PolyId part : parts) {
    folded = value_or_fail(ctx.add(folded, part));
  }
  EXPECT_EQ(value_or_fail(ctx.sum(parts)), folded);
  const auto summed = [](Context &c, std::uint64_t n) {
    std::vector<PolyId> terms;
    std::string text;
    for (std::uint64_t i = 0; i < n; ++i) {
      const std::string term = std::format("{} * 2^({} * n) * N^{}", i + 1, i % 7 + 1, i);
      terms.push_back(read(c, term));
      text += (i == 0 ? "" : " + ") + term;
    }
    const PolyId all = value_or_fail(c.sum(terms));
    EXPECT_EQ(c.terms(all).size(), n);
    EXPECT_EQ(read(c, text), all);
    EXPECT_EQ(read(c, c.text(all)), all);
  };
  EXPECT_LT(growth(summed, 1500), kLinear); // read summand by summand, it would be quadratic
}

// A power of a sum costs about its output (Powers.cpp): the multinomial theorem when the terms' exponent vectors are
// affinely independent, the derivative recurrence when they are not. Square-and-multiply would cost about the output
// squared, and would refuse (1 + x + y + x * y)^100 over the work budget.
TEST(Cost, PowersCostTheirOutput) {
  Context ctx;
  const PolyId p = read(ctx, "(2^n + 1)^4096");
  EXPECT_EQ(ctx.terms(p).size(), 4097U);
  EXPECT_EQ(ctx.terms(read(ctx, "(N + 2^n * 3^m * 5^k * 7^j * 11^i * 13^h * 17^g + 1)^60")).size(), 1891U);
  const PolyId dense = read(ctx, "(1 + N + N^2)^2444");
  EXPECT_EQ(ctx.terms(dense).size(), 4889U);
  EXPECT_EQ(ctx.terms(read(ctx, "(1 + x + y + x * y)^100")).size(), 10201U);
  // Each costs about its output: twice the exponent, twice the terms, about twice the work.
  for (const char *base : {"(2^n + 1)", "(N + 1)", "(1 + N + N^2)"}) {
    EXPECT_LT(growth([&](Context &c, std::uint64_t k) { read(c, std::format("{}^{}", base, k)); }, 2048), kLinear)
        << base;
  }
  // Independent exponent vectors and C(2446, 2) terms: refused by the terms counted before any is built, not by the
  // work spent building them.
  Context independent; // a refusal ends its Context's compilation
  EXPECT_TRUE(refused(independent.parse("(t - r * 781^x * 71800679^y * 192995299500^L * d^L * d - u)^2444"), "terms"));
  Assignment at;
  at.set(*ctx.param("n"), Integer(1));
  EXPECT_EQ(value_or_fail(ctx.evaluate(p, at)), Rational(*pow(Integer(3), 4096, Budget{})));
  at.set(*ctx.param("N"), Integer(1));
  EXPECT_EQ(value_or_fail(ctx.evaluate(dense, at)), Rational(*pow(Integer(3), 2444, Budget{})));
  EXPECT_EQ(read(ctx, "(3 * N - 1/2)^3"), read(ctx, "(3 * N - 1/2) * (3 * N - 1/2) * (3 * N - 1/2)"));
  EXPECT_EQ(read(ctx, "(1 + N - N^2)^3"), read(ctx, "-N^6 + 3 * N^5 - 5 * N^3 + 3 * N + 1")); // N^2 and N^4 cancel
}

// A power of independent terms refused for its C(k + m - 1, m - 1) terms names that count: past the nodes setting's
// maximum, "beyond the maximum setting" at every budget (the default and the largest), never "Raise value_size.";
// within it, the count to raise to.
TEST(Cost, APowerRefusedForItsTermsNamesTheirCount) {
  const std::uint64_t most = budget_maximum("value_size").value_or(0);
  for (const std::uint64_t nodes : {Budget{}.value_size, most}) {
    Context ctx(Domain(), Budget{.value_size = nodes}); // a refusal ends its Context's compilation
    const std::expected<PolyId, Error> power = ctx.parse("(a + b + c + d + f + g + h + p + q + u)^1000000");
    ASSERT_TRUE(refused(power, "terms")) << nodes;
    ASSERT_TRUE(power.error().resource().has_value());
    EXPECT_EQ(power.error().resource()->remedy.kind, BudgetRemedy::Kind::beyondMaximum) << power.error().message;
    EXPECT_FALSE(power.error().message.contains("Raise ")) << power.error().message;
  }
  Context small(Domain(), Budget{.value_size = 100});
  const std::expected<PolyId, Error> power = small.parse("(a + b + c)^20"); // C(22, 2) = 231 terms
  ASSERT_TRUE(refused(power, "terms"));
  ASSERT_TRUE(power.error().resource().has_value());
  EXPECT_EQ(power.error().resource()->remedy.kind, BudgetRemedy::Kind::setting);
  EXPECT_EQ(power.error().resource()->remedy.need, "231") << power.error().message;
}

// Powers whose terms collide, with coefficients of thousands of bits: the recurrence works on integers (in rationals,
// each step would be reduced by a gcd), and with coefficients of one sign the
// output has at least k (m - 1) + 1 terms, so a power past the budget is refused before it is built, not after the
// work of building it.
TEST(Cost, DensePowersAreLinearInTheirOutput) {
  Context ctx;
  const PolyId p = read(ctx, "(1 + x + x^2 + x^3 + x^4 + x^5 + x^6 + x^7 + x^8 + x^9 + x^10)^5000");
  EXPECT_EQ(ctx.terms(p).size(), 50001U);
  Assignment at;
  at.set(*ctx.param("x"), Integer(1));
  EXPECT_EQ(value_or_fail(ctx.evaluate(p, at)), Rational(*pow(Integer(11), 5000, Budget{})));
  // Twice the exponent, twice the terms; their coefficients' bits grow with it, so the output's size is quadratic.
  const auto power = [](Context &c, std::uint64_t k) {
    read(c, std::format("(1 + x + x^2 + x^3 + x^4 + x^5 + x^6 + x^7 + x^8 + x^9 + x^10)^{}", k));
  };
  EXPECT_LT(growth(power, 2500), kQuadratic);
  // Past the budget, refused by the terms counted before it is built, not by the work.
  EXPECT_TRUE(
      refused(ctx.parse("(1 + x + x^2 + x^3 + x^4 + x^5 + x^6 + x^7 + x^8 + x^9 + x^10 + x^11 + x^12 + x^13 + x^14 + "
                        "x^15 + x^16 + x^17 + x^18 + x^19 + x^20)^10000"),
              "terms")); // 200,001 terms
  Context other;
  EXPECT_TRUE(refused(other.parse("((1 + x + x^2)^5000 + (1 + y + y^2)^5000 + (1 + z + z^2)^5000)^10"), "terms"));
}

// Powers whose cost could fall out of line with their output: a wide base, where the derivative
// recurrence would pay m steps a term and products pay one; big numbers, whose products are near-linear; a common
// denominator, whose reduction is a gcd with 7 per term, not with 7^1000; and many denominators, which a common one
// would multiply.
TEST(Cost, PowersOfWideBasesAndBigNumbersCostTheirOutput) {
  // A wide base: its square's terms grow as the base's squared, 283 variables to 400 twice them (the monomials of
  // degree at most 2, and x0 x1 times each variable and itself).
  const auto wide = [](Context &c, std::uint64_t n) {
    std::string base = "(1";
    for (std::uint64_t i = 0; i < n; ++i) {
      base += std::format(" + x{}", i);
    }
    EXPECT_EQ(c.terms(read(c, base + " + x0*x1)^2")).size(), (n + 1) * (n + 2) / 2 + n + 1);
  };
  const std::uint64_t narrow = work_of([&](Context &c) { wide(c, 283); });
  EXPECT_LT(work_of([&](Context &c) { wide(c, 400); }), kLinear * narrow);
  // Fractions with distinct denominators, likewise.
  const auto fractions = [](Context &c, std::uint64_t n) {
    std::string base = "(0";
    for (std::uint64_t i = 0; i < n; ++i) {
      base += std::format(" + x{}/{}", i, 1000003 + 2 * i);
    }
    EXPECT_EQ(c.terms(read(c, base + ")^2")).size(), n * (n + 1) / 2);
  };
  const std::uint64_t few = work_of([&](Context &c) { fractions(c, 283); });
  EXPECT_LT(work_of([&](Context &c) { fractions(c, 400); }), kLinear * few);
  // Big numbers, whose products are near-linear in their bits.
  const auto big = [](Context &c, std::uint64_t bits) {
    EXPECT_EQ(c.terms(read(c, std::format("((2^{} + 1)*x + (2^{} + 3)*y)^2", bits, bits))).size(), 3U);
  };
  EXPECT_LT(growth(big, 2097150), kLinear);
  // A common denominator, reduced by a gcd with 7 per term, not with 7^1000.
  Context ctx;
  const PolyId sevenths =
      read(ctx, "(1/7 + x/7 + x^2/7 + x^3/7 + x^4/7 + x^5/7 + x^6/7 + x^7/7 + x^8/7 + x^9/7 + x^10/7)^1000");
  Assignment at;
  at.set(*ctx.param("x"), Integer(1));
  EXPECT_EQ(value_or_fail(ctx.evaluate(sevenths, at)), *pow(*Rational::fraction(11, 7), 1000, Budget{}));
}

// Big exponent coordinates (one pivot's values are multiples of 10^300000), denominators that
// share primes with c_0^k (each term reduced by valuations at D's primes, not gcds with D), a power of two (whose gcds
// GMP takes in a pass), and one fraction among big integer coefficients (charged per pair, not for every pair).
TEST(Cost, FractionsAndBigExponentsCostTheirArithmetic) {
  Context ctx;
  std::string ys = "(1";
  std::string xs = "(0";
  std::string zs = "(0";
  for (int i = 1; i < 300; ++i) {
    ys += std::format(" + y^{}", i);
  }
  const PolyId big = read(ctx, "2^1000");
  for (int i = 0; i < 100; ++i) {
    xs += std::format(" + ({} - {})*x^{}", ctx.text(big), i, i);
  }
  for (int i = 0; i < 999; ++i) {
    zs += std::format(" + ({} + {})*z^{}", ctx.text(big), i, i);
  }
  EXPECT_EQ(ctx.terms(read(ctx, ys + " + y*2^(10^300000*n))^3")).size(), 1798U);
  EXPECT_EQ(ctx.terms(read(ctx, "(1/1000003 + x/1000033 + x^2/1000037)^1100")).size(), 2201U);
  EXPECT_EQ(ctx.terms(read(ctx, "(1 + x/1073741824 + x^2/1073741824)^2500")).size(), 5001U);
  EXPECT_EQ(ctx.terms(read(ctx, xs + ") * " + zs + " + z^999/2)")).size(), 100000U);
  // Its arithmetic, not more: twice the coefficients' bits, about twice the work.
  const auto denominators = [](Context &c, std::uint64_t k) {
    EXPECT_EQ(c.terms(read(c, std::format("(1 + x/1073741824 + x^2/1073741824)^{}", k))).size(), 2 * k + 1);
  };
  EXPECT_LT(growth(denominators, 1250), kQuadratic);
}

// A product's like terms with distinct denominators grow to theirs combined, so a product of two
// sums of 1,500 fractions is many additions of growing size. Each addition is charged as it is done
// (sum_terms), so the product is refused once they have spent the budget.
TEST(Cost, LikeTermsOfFractionsAreChargedAsTheyAreSummed) {
  Context ctx(Domain(),
              Budget{.compilation_steps = 100'000}); // a small budget, met sooner: charged as it sums, it is refused
  std::string xs = "(0";
  std::string ys = "(0";
  for (int i = 0; i < 1500; ++i) {
    xs += std::format(" + x^{}/{}", i, 4611686018427388039LL + 2LL * i);
    ys += std::format(" + x^{}/{}", i, 4611686018427400000LL + 2LL * i);
  }
  EXPECT_TRUE(
      refused(ctx.parse(xs + ") * " + ys + ")"), "compilation_steps")); // refused by the work it charged, as it summed
}

// A canonical text reads back within twice the budget that computed it: reading is charged by the text's tokens
// (kTextTokenOps; these 630 terms, 45 kB, are charged about 6,600 steps), not each power a whole digit
// (p^W, about 150 steps), which would be 21 times the computation. Its text, 630 terms with their
// coefficients' limbs, is within the text budget given it: 3,460 nodes, since each term's power of 2 keeps its
// own constant (2^(2 * k * N + c), the coefficient's part in 2 given to it).
TEST(Cost, ACanonicalTextReadsWithinTwiceTheBudgetThatMadeIt) {
  const Budget budget{.compilation_steps = 6'000, .value_size = 2'000, .number_bits = 1U << 12U, .text_size = 4'000};
  Context ctx(Domain(), budget);
  const PolyId p = value_or_fail(ctx.parse("(N + 92^N + 73)^34 / 2^31"));
  Context fresh(Domain(), Budget{.compilation_steps = 2 * budget.compilation_steps,
                                 .value_size = budget.value_size,
                                 .number_bits = budget.number_bits,
                                 .text_size = budget.text_size}); // no memo
  const std::expected<PolyId, Error> again = fresh.parse(ctx.text(p));
  ASSERT_TRUE(again.has_value()) << again.error().message;
  EXPECT_EQ(fresh.text(*again), ctx.text(p));
}

// The decider at high degree. Step 5 searches the integers, not the roots: it stops at unit width, evaluates before it
// pays for a Descartes test, and works in coordinates centered on the roots' centroid; it never isolates every root.
TEST(Cost, HighDegreeSignsAreFast) {
  Context ctx;
  const auto witness = [&](const char *text) -> std::optional<Integer> {
    const Sign answer = value_or_fail(sign(ctx, read(ctx, text)));
    EXPECT_EQ(answer.kind, SignKind::mixed) << text;
    return answer.witness.has_value() ? std::optional(*answer.witness->find(*ctx.param("N"))) : std::nullopt;
  };
  EXPECT_EQ(witness("(N - 3)^4096 - 1"), Integer(3));
  EXPECT_EQ(witness("(N - 1000)^4096 - 1"), Integer(1000));
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "-(N - 1000)^2048 - 1"))).kind, SignKind::neg);
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "(N - 1000)^2048 + 1"))).kind, SignKind::nonneg);
  // Twice the degree, about eight times the work: the search prices its Taylor shifts as classical ones, a square of
  // the degree in additions of coefficients whose bits grow with the degree (taylor_shift_steps).
  const auto decided = [](Context &c, std::uint64_t degree) {
    const PolyId p = read(c, std::format("(N - 1000)^{} - 1", degree));
    return testing::work_in(c, [&] { EXPECT_EQ(value_or_fail(sign(c, p)).kind, SignKind::mixed); });
  };
  EXPECT_LT(growth(decided, 2048), testing::kCubic);
}

} // namespace
} // namespace marble::math
