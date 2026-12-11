// Sorts: an index value is an integer at every point, by construction; the one
// place a value is decided an integer is the index reader (Integrality.cpp).

#include <array>
#include <format>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Context.h"

namespace marble::math {
namespace {

using testing::canonical;
using testing::domain_of;
using testing::read;
using testing::value_or_fail;

// The denotation of an index operation is on integers: an argument that is a fraction or holds a scalar atom is
// refused, inside a sum's body too (div(inv($x), 1) - inv($x) must not be decided nonnegative through the floor of a
// non-integer); one with a fractional coefficient, or a power that may be a fraction, as the domain's (2^(n - 1) on n
// >= 0), is undecided there.
TEST(Sorts, IndexOperationsTakeIntegers) {
  Context ctx;
  const std::array<std::pair<const char *, const char *>, 5> refused = {{
      {"mod(1/2, 1)", "1/2 is not an integer"},
      {"mod($x / 2, 1)", "is not an integer at $x = 1"},
      {"and(n / 2, n)", "is not an integer at n = 1"},
      {"div(inv($x), 1)", "a type error"},
      {"lookup[vel](eq($x))", "a type error"},
  }};
  for (const auto &[text, message] : refused) {
    const std::expected<PolyId, Error> p = ctx.parse(text);
    ASSERT_FALSE(p.has_value()) << text;
    EXPECT_EQ(p.error().code, ErrorCode::parse) << text << ": " << p.error().message;
    EXPECT_NE(p.error().message.find(message), std::string::npos) << text << ": " << p.error().message;
  }
  // n(n + 1)/2 is an integer at every n: the binomial-basis test proves it. In index text 2^(n - 1) is the index
  // power, 0 below 0, so its multiple is an integer too.
  EXPECT_EQ(canonical(ctx, "div(n^2/2 + n/2, 2)"), "div(1/2 * n^2 + 1/2 * n, 2)");
  EXPECT_EQ(canonical(ctx, "div(3 * 2^(n - 1), 3)"), "pow(2, n - 1)");
  // A sum's body read as an index value: $1 / 2 is no integer, and no point says so without its binder.
  const std::expected<PolyId, Error> undecided = ctx.parse("div(2 * isum[N]($1 / 2), 2)");
  ASSERT_FALSE(undecided.has_value());
  EXPECT_EQ(undecided.error().code, ErrorCode::domain) << undecided.error().message;
}

// A prime's power keeps no constant in its exponent, so 2^(n - 1) is 1/2 * 2^n: an integer where the power takes its
// coefficient's valuation, n - 1 >= 0 decided. In index text, on the domain where it is one, and refused
// with the point where it is not.
TEST(Sorts, APowerTakesItsCoefficientsValuation) {
  Context positive(testing::domain_of("n >= 1"));
  EXPECT_EQ(positive.sort(value_or_fail(positive.parse("2^n / 2 + 3^m / 9 * 3^2", Sort::index))), Sort::index);
  Context natural;
  const std::expected<PolyId, Error> half = natural.parse("2^n / 2", Sort::index);
  ASSERT_FALSE(half.has_value());
  EXPECT_NE(half.error().message.find("is not an integer at n = 0"), std::string::npos) << half.error().message;
  // The valuation the power can take, and the rest left to the coefficients: n (n + 1) / 2 * 2^n on n >= 0, with
  // n - 1 >= 0 not decided, and n (n + 1) / 4 * 2^n on n >= 1, half of it. Index text shifts the exponent as far as the
  // reader takes the power, so each reads back (refused, and printed as pow).
  for (Context *ctx : {&natural, &positive}) {
    const PolyId built =
        value_or_fail(ctx->mul(read(*ctx, "n * (n + 1) / 2", Sort::index), read(*ctx, "2^n", Sort::index)));
    const PolyId p = value_or_fail(ctx->mul(built, read(*ctx, ctx == &natural ? "1" : "2^n / 2", Sort::index)));
    EXPECT_EQ(ctx->sort(p), Sort::index);
    EXPECT_EQ(read(*ctx, ctx->text(p), Sort::index), p) << ctx->text(p);
  }
  EXPECT_EQ(natural.text(value_or_fail(natural.parse("n * (n + 1) / 2 * 2^n", Sort::index))),
            "1/2 * n^2 * 2^n + 1/2 * n * 2^n");
  // An exponent with a negative term past the valuation's room: 2^((n - 1)^2 - 1) must read back
  // at every n >= 2.
  Context two(testing::domain_of("n >= 2"));
  const PolyId wide =
      value_or_fail(two.mul(read(two, "n * (n + 1) / 2", Sort::index), read(two, "2^((n - 1)^2 - 1)", Sort::index)));
  EXPECT_EQ(read(two, two.text(wide), Sort::index), wide) << two.text(wide);
}

// An index value's power prints as it is, its exponent decided >= 0 as the index reader decides it (PowerTerms.cpp),
// so its text is the value at every point (n (n + 1) / 2 * 2^(n - K + 1) on n >= K - 1 must print as its value,
// and 2^(n^2 - n - K) must print without a 1/2^K).
TEST(Sorts, AnIndexValuesTextIsItsValue) {
  for (const char *k :
       {"1099511627776", "9223372036854775808", "18446744073709551616", "1267650600228229401496703205376"}) {
    const Integer big = *Integer::from_decimal(k);
    Context ctx(testing::domain_of(std::format("n >= {}", (big - Integer(1)).text())));
    const PolyId p = read(ctx, std::format("n * (n + 1) / 2 * 2^(n - {} + 1)", k), Sort::index);
    EXPECT_EQ(read(ctx, ctx.text(p), Sort::index), p) << k << ": " << ctx.text(p);
    Assignment at;
    at.set(*ctx.param("n"), big - Integer(1));
    EXPECT_EQ(value_or_fail(ctx.evaluate(p, at)), *Rational::fraction((big - Integer(1)) * big, Integer(2))) << k;
    Context steep(testing::domain_of(std::format("n >= {}", k))); // n^2 - n - K >= 0 decided there
    const PolyId q = read(steep, std::format("2^(n^2 - n - {})", k), Sort::index);
    EXPECT_EQ(steep.text(q), std::format("2^(n^2 - n - {})", k)); // as it is: no number of K bits
    EXPECT_EQ(read(steep, steep.text(q), Sort::index), q);
  }
}

// A constant past kMaxSplitDegree stays in a prime's exponent, and the
// sorts are as for any power: 2^(n - 5000) is the index monomial with coefficient 1 where n >= 5000 is decided, no
// fraction 1/2^5000 in it; the opaque power where it is not; and the Laurent power, whole, in scalar position.
TEST(Sorts, AFarConstantStaysInTheExponent) {
  Context far(testing::domain_of("n >= 5000"));
  const PolyId p = read(far, "2^(n - 5000)", Sort::index);
  EXPECT_EQ(far.sort(p), Sort::index);
  EXPECT_EQ(far.text(p), "2^(n - 5000)");
  ASSERT_EQ(far.terms(p).size(), 1U);
  EXPECT_EQ(far.terms(p).front().coefficient, Rational(1));
  for (const char *text :
       {"4 * 2^(n - 5000) + n", "2^(n - 5000) * 2^(n - 4500)", "2^(n - 5000) * 2^(n - 6000)", "2^n / 2^5000"}) {
    const PolyId q = read(far, text, Sort::index);
    EXPECT_EQ(far.sort(q), Sort::index) << text;
    EXPECT_EQ(read(far, far.text(q), Sort::index), q) << text << " printed " << far.text(q);
  }
  EXPECT_EQ(far.text(read(far, "2^(n - 5000) * 2^(n - 4500)", Sort::index)), "2^(2 * n - 9500)");
  // n - 6000 >= 0 is not decided on n >= 5000: that index power is the opaque one, 0 below 0
  EXPECT_EQ(far.text(read(far, "2^(n - 6000)", Sort::index)), "pow(2, n - 6000)");
  Context natural;
  EXPECT_EQ(natural.text(read(natural, "2^(n - 5000)", Sort::index)), "pow(2, n - 5000)");
  const PolyId scalar = read(natural, "2^(n - 5000)");
  EXPECT_EQ(natural.sort(scalar), Sort::scalar);
  EXPECT_EQ(natural.text(scalar), "2^(n - 5000)");
}

// Integrality is decided exactly by the cheaper of two tests: D p(x) mod D over the D^k residues, or the binomial
// basis. Fourteen atoms make 2^14 residues,
// and a basis of a few terms each.
TEST(Sorts, IntegralityIsDecidedByTheCheaperTest) {
  // Two residues whatever the degree: the work grows with the exponent's digits, not with the exponent.
  const auto halves = [](Context &ctx, std::uint64_t degree) {
    EXPECT_EQ(ctx.sort(value_or_fail(ctx.parse(std::format("n^{} / 2 + n / 2", degree), Sort::index))), Sort::index);
  };
  EXPECT_LT(testing::growth(halves, 8'000), testing::kLinear);
  Context ctx;
  std::string many;
  for (int i = 0; i < 14; ++i) {
    many += std::format("{}(p{}^2 + p{}) / 2", i == 0 ? "" : " + ", i, i);
  }
  EXPECT_EQ(ctx.sort(value_or_fail(ctx.parse(many, Sort::index))), Sort::index);
  const std::expected<PolyId, Error> half = ctx.parse(many + " + p0 / 2", Sort::index);
  ASSERT_FALSE(half.has_value());
  EXPECT_NE(half.error().message.find("is not an integer at"), std::string::npos) << half.error().message;
}

// D p is an integer exactly when it is mod each prime power of D: mod a prime p, an exponent reduced below p by
// Fermat's little theorem, each coefficient 0; mod p^a, below a + λ(p^a). The work is the exponents' digits, not their
// values.
TEST(Sorts, AQuotientIsDecidedModEachPrimePower) {
  for (const auto &[text, exact] : std::initializer_list<std::pair<const char *, bool>>{
           {"div(N^999983 - N, 999983)", true}, // Fermat
           {"div(N^7 - N, 7)", true},
           {"div(N^7 - N, 49)", false},
           {"div(N^1048576 - N^2, 4)", true}, // mod 4, x^e is x^2 for every even e >= 2
           {"div(N^1048577 - N^3, 8)", true}, // mod 8, λ = 2
           {"div(N^1048577 - N, 8)", false},
           {"div(N^3 + N, 2)", true},
           {"div(N^20000 * M^20000 + N, 999983)", false},
           {"div(N^20000 * M^20000 - N * M, 999983)", false},
           {"div(N^999984 * M - N^2 * M, 999983)", true}, // N^999984 is N^2 mod the prime
       }) {
    Context ctx(domain_of("N >= 1, M >= 1"));
    EXPECT_EQ(ctx.text(read(ctx, text)).starts_with("div("), !exact) << text;
  }
  // Mod a large prime's square, both tests cost the prime's square: refused, never guessed.
  Context square(domain_of("N >= 1"));
  const std::expected<PolyId, Error> refused = square.parse("div(N^999983 - N, 999983^2)");
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().code, ErrorCode::budget_exceeded) << refused.error().message;
  const auto quotient = [](Context &ctx, std::uint64_t e) {
    EXPECT_TRUE(ctx.text(read(ctx, std::format("div(N^{} * M^{} + N, 999983)", e, e))).starts_with("div("));
  };
  EXPECT_LT(testing::growth(quotient, 4'400, domain_of("N >= 1, M >= 1")), testing::kLinear);
}

// D p(x) mod D at every residue of its atoms, by brute force, against the decision, over polynomials in two atoms
// with exponents to 40 and denominators with prime powers of each kind.
TEST(Sorts, EveryIntegralityDecisionIsTheResidues) {
  std::mt19937 random(20261013); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const std::array<std::uint64_t, 12> denominators = {2, 3, 4, 6, 8, 9, 12, 16, 18, 25, 27, 36};
  for (int q = 0; q < 300; ++q) {
    Context ctx(domain_of("N >= 0, M >= 0"));
    const std::uint64_t d = denominators[random() % denominators.size()];
    std::string text;
    std::vector<std::array<std::uint64_t, 3>> terms; // coefficient mod d, N's exponent, M's
    for (std::uint64_t t = 0; t < 1 + random() % 4; ++t) {
      const std::array<std::uint64_t, 3> term = {random() % d, random() % 41, random() % 41};
      terms.push_back(term);
      text += std::format("{}{} * N^{} * M^{}", text.empty() ? "" : " + ", term[0], term[1], term[2]);
    }
    bool integral = true;
    for (std::uint64_t x = 0; x < d && integral; ++x) {
      for (std::uint64_t y = 0; y < d && integral; ++y) {
        const auto power = [&](std::uint64_t b, std::uint64_t e) {
          std::uint64_t out = 1;
          for (std::uint64_t k = 0; k < e; ++k) {
            out = out * b % d;
          }
          return out;
        };
        std::uint64_t sum = 0;
        for (const auto &[c, e, f] : terms) {
          sum = (sum + c * power(x, e) % d * power(y, f)) % d;
        }
        integral = sum == 0;
      }
    }
    EXPECT_EQ(!ctx.text(read(ctx, std::format("div({}, {})", text, d))).starts_with("div("), integral)
        << text << " over " << d;
  }
}

// A binder's extents and a table's shape are index values, a size one value whichever sort it was read in, and a
// fraction refused (isum[1/2] must be refused, as its text would not read back); and an index value
// embedded by a division reads back as index, its binders' embedding undone.
TEST(Sorts, ExtentsAreIndexValues) {
  Context ctx;
  const PolyId n = read(ctx, "n");
  const PolyId body = read(ctx, "mod($x, 3)");
  const std::array scalar = {ctx.to_scalar(n)};
  const std::array index = {n};
  EXPECT_EQ(value_or_fail(ctx.bind(OpaqueOp::isum, "x", scalar, body)),
            value_or_fail(ctx.bind(OpaqueOp::isum, "x", index, body)));
  const std::array half = {ctx.constant(*Rational::fraction(Integer(1), Integer(2)))};
  EXPECT_EQ(ctx.bind(OpaqueOp::isum, "x", half, body).error().code, ErrorCode::misuse);
  const PolyId j = value_or_fail(ctx.bind(OpaqueOp::isum, "x", index, body));
  const std::array to_scalar = {std::pair(*ctx.param("n"), ctx.to_scalar(n))};
  EXPECT_EQ(value_or_fail(ctx.substitute(j, to_scalar)), j);
  EXPECT_EQ(read(ctx, ctx.text(j) + " * 3 / 3", Sort::index), j);
  const std::array to_half = {std::pair(*ctx.param("n"), half[0])};
  EXPECT_EQ(ctx.substitute(j, to_half).error().code, ErrorCode::misuse);
}

// A substitution rebuilds a power as a Laurent power where it is one: d^(-n) on d >= 1 is 1/d^m with n := m, not the
// index power pow(d, -m), 0 below 0.
TEST(Sorts, ASubstitutionKeepsALaurentPower) {
  Context ctx(domain_of("d >= 1"));
  const std::array map = {std::pair(*ctx.param("n"), read(ctx, "m"))};
  EXPECT_EQ(value_or_fail(ctx.substitute(read(ctx, "d^(-n)"), map)), read(ctx, "d^(-m)"));
}

} // namespace
} // namespace marble::math
