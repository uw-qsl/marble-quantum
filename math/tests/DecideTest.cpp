// The decider.

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::read;
using testing::value_or_fail;

struct Row {
  int number;
  const char *e;
  const char *domain;
  std::vector<SignKind> allowed;
  std::vector<std::int64_t> witnesses; // for mixed: the values of N that are accepted
};

// The univariate corpus: the decider returns exactly the stated answer.
const std::vector<Row> &corpus() {
  static const std::vector<Row> rows = {
      {.number = 1, .e = "N^2 - 2*N + 1", .domain = "", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 2, .e = "N^2 - 3*N + 2", .domain = "", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 3, .e = "4*N^2 - 4*N", .domain = "", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 4, .e = "4*N^2 - 4*N - 1", .domain = "", .allowed = {SignKind::mixed}, .witnesses = {0, 1}},
      {.number = 5, .e = "-N^2 - 1", .domain = "", .allowed = {SignKind::neg}, .witnesses = {}},
      {.number = 6, .e = "N^3 - 6*N^2 + 11*N - 6", .domain = "", .allowed = {SignKind::mixed}, .witnesses = {0}},
      {.number = 7, .e = "N^3 - 6*N^2 + 11*N - 6", .domain = "N >= 1", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 8, .e = "(N + 1)^200 + N", .domain = "", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 9, .e = "-(N + 1)^200 - 1", .domain = "", .allowed = {SignKind::neg}, .witnesses = {}},
      {.number = 10, .e = "N^2 - 10*N + 26", .domain = "", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 11, .e = "N^2 - 10*N + 24", .domain = "", .allowed = {SignKind::mixed}, .witnesses = {5}},
      {.number = 12, .e = "2*N - 3", .domain = "N >= 2", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 13, .e = "2*N - 3", .domain = "N >= 1", .allowed = {SignKind::mixed}, .witnesses = {1}},
      {.number = 14, .e = "2^n - n - 1", .domain = "", .allowed = {SignKind::nonneg}, .witnesses = {}},
      {.number = 15, .e = "2^n - 2*n", .domain = "", .allowed = {SignKind::nonneg, SignKind::unknown}, .witnesses = {}},
      {.number = 16, .e = "3^n - 2^n", .domain = "", .allowed = {SignKind::nonneg, SignKind::unknown}, .witnesses = {}},
      {.number = 17,
       .e = "N*M - N - M + 1",
       .domain = "N >= 1, M >= 1",
       .allowed = {SignKind::nonneg},
       .witnesses = {}},
      {.number = 18, .e = "N - M", .domain = "", .allowed = {SignKind::mixed, SignKind::unknown}, .witnesses = {}},
  };
  return rows;
}

class Corpus : public ::testing::TestWithParam<Row> {};

TEST_P(Corpus, ExactAnswer) {
  const Row &row = GetParam();
  Context ctx(domain_of(row.domain));
  const PolyId e = read(ctx, row.e);
  const Sign answer = value_or_fail(sign(ctx, e)); // within the default budget, or refused and failed here
  EXPECT_NE(std::ranges::find(row.allowed, answer.kind), row.allowed.end())
      << "row " << row.number << ": " << row.e << " answered " << name(answer.kind);
  if (answer.kind == SignKind::mixed) {
    ASSERT_TRUE(answer.witness.has_value());
    EXPECT_LT(ctx.evaluate(e, *answer.witness)->sign(), 0) << "row " << row.number;
    if (!row.witnesses.empty()) {
      const Integer *n = answer.witness->find(*ctx.param("N"));
      ASSERT_NE(n, nullptr);
      ASSERT_TRUE(n->as_int64_safe_to_add().has_value());
      EXPECT_NE(std::ranges::find(row.witnesses, n->as_int64_safe_to_add().value_or(-1)), row.witnesses.end())
          << "row " << row.number << ": witness N = " << n->text();
    }
  }
  // nonneg agrees with sign.
  const Tri expected = answer.kind == SignKind::nonneg ? Tri::true_
                       : answer.kind == SignKind::neg  ? Tri::false_
                                                       : Tri::unknown;
  EXPECT_EQ(value_or_fail(nonneg(ctx, e)), expected) << "row " << row.number;
}

INSTANTIATE_TEST_SUITE_P(Univariate, Corpus, ::testing::ValuesIn(corpus()),
                         [](const ::testing::TestParamInfo<Row> &info) {
                           return "row" + std::to_string(info.param.number);
                         });

// High degree costs its polynomial's size: twice the degree, about twice the work, building the polynomial included.
TEST(Decide, HighDegreeCostsItsSize) {
  for (const char *text : {"(N + 1)^{} + N", "-(N + 1)^{} - 1"}) {
    const auto decided = [&](Context &ctx, std::uint64_t degree) {
      (void)value_or_fail(sign(ctx, read(ctx, std::vformat(text, std::make_format_args(degree)))));
    };
    EXPECT_LT(testing::growth(decided, 200), testing::kQuadratic) << text;
  }
}

// -(-(N + 1)^20 + 1)^20 is 0 at N = 0, so it is not neg; step 5 stays within Budget::compilation_steps
// and does not isolate every root to decide neg.
TEST(Decide, StepFiveIsFastAndWithinItsBudget) {
  Context ctx; // within the default budget, or refused and failed here
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "-(-(N + 1)^20 + 1)^20"))), Tri::unknown);
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "-(-(N + 1)^20 + 1)^20"))).kind, SignKind::mixed);
  // Over the budget, the decision is refused: never unknown for want of work, never a wrong answer.
  const std::unique_ptr<Context> small = testing::budgeted(Budget{.compilation_steps = 1}, {"N^2 - 3*N + 2"});
  EXPECT_TRUE(testing::refused(nonneg(*small, read(*small, "N^2 - 3*N + 2")), "steps of work"));
}

// Step 5's first shift is by the roots' centroid, about 2^2000 / 2000 here: its coefficients grow to 2,000 times its
// bits. Priced by its size, it is refused before it starts.
TEST(Decide, StepFiveChargesAShiftByItsSize) {
  Context ctx(domain_of("n >= 0"));
  const PolyId e = read(ctx, "n^2000 - 2^2000 * n^1999 + 1");
  const std::uint64_t before = ctx.work_spent();
  EXPECT_TRUE(testing::refused(nonneg(ctx, e), "step 5's search"));
  EXPECT_LT(ctx.work_spent() - before,
            ctx.budget().compilation_steps); // priced before it starts, not run until the budget is spent
}

// The shift by the minima builds 13^3 terms from 2: past the budget, refused, never a wrong answer. (- 5, not - 1:
// a^12 * b^12 * c^12 - 1 is nonneg by the order of powers, step 1b, before the shift.)
TEST(Decide, StepTwoRefusesOverTheTermBudget) {
  Context ctx(domain_of("a >= 5, b >= 5, c >= 5"), Budget{.value_size = 1000});
  const PolyId e = read(ctx, "a^12 * b^12 * c^12 - 5");
  EXPECT_TRUE(testing::refused(sign(ctx, e), "value_size"));
}

// Step 3 takes an exponent's constant out after the shift: c^(k + m') = c^k * c^(m'), so powers that differ by a
// constant share one bound. Questions the front end's decider answers (sympy writes 2^(n + 2) as 4 * 2^n), each left
// unknown by bounding every power on its own; and a large cut, where c^k is past the degree budget and the bound of
// c^m itself still decides.
TEST(Decide, PowersShareTheirConstantFreePart) {
  const auto kind = [](const char *e, const char *domain) {
    Context ctx(domain_of(domain));
    return value_or_fail(sign(ctx, read(ctx, e))).kind;
  };
  EXPECT_EQ(kind("1/4 * 2^n - 1", "n >= 2"), SignKind::nonneg);
  EXPECT_EQ(kind("1/2 * 2^n - 4", "n >= 3"), SignKind::nonneg);
  EXPECT_EQ(kind("1/2 * 2^n - 2", "n >= 2"), SignKind::nonneg);
  EXPECT_EQ(kind("d - d^L", "L >= 2, d >= 2"), SignKind::neg);
  // A negative constant comes out too, from a prime's Laurent power: 2^(n - 3) = 2^n / 8 >= 1/8 on n >= 0.
  EXPECT_EQ(kind("1/2 * 2^n - 1/4", ""), SignKind::nonneg); // written 2^(n - 1) - 1/4
  EXPECT_EQ(kind("2^(n - 3) - 1/8", ""), SignKind::nonneg);
  EXPECT_EQ(kind("2^(n - 3) - 1/4", ""), SignKind::mixed);
  EXPECT_EQ(kind("d - d^(L - 2) - d^(L - 1)", "L >= 2, d >= 2"), SignKind::neg);
  EXPECT_EQ(kind("d - 2 * d^(L - 2) - d^(L - 1) + 1", "L >= 2, d >= 2"), SignKind::neg);
  EXPECT_EQ(kind("d - d^(L - 2) - 2 * d^(L - 1) + 1", "L >= 2, d >= 2"), SignKind::neg);
  // c^k of a parameter base expands, within the term budget or refused: the decision does not fall back to another
  // method that could answer otherwise. (- 2: with - 1 the order of powers, step 1b, answers before any expansion, at
  // every budget alike.)
  Context ab(domain_of("a >= 2, b >= 2"));
  EXPECT_EQ(value_or_fail(sign(ab, read(ab, "a^(L + 30) * b^(M + 30) - 1"))).kind, SignKind::nonneg);
  EXPECT_EQ(value_or_fail(sign(ab, read(ab, "a^(L + 30) * b^(M + 30) - 2"))).kind, SignKind::nonneg);
  Context small(domain_of("a >= 2, b >= 2"), Budget{.value_size = 1000});
  EXPECT_EQ(value_or_fail(sign(small, read(small, "a^(L + 30) * b^(M + 30) - 1"))).kind, SignKind::nonneg);
  EXPECT_TRUE(testing::refused(sign(small, read(small, "a^(L + 30) * b^(M + 30) - 2")), "value_size"));
  EXPECT_EQ(kind("d^L - 9", "L >= 1048577, d >= 2"), SignKind::nonneg);
  // Dense in FLINT, N^4000000000 would take 32 GB: steps 2 and 5 price the degree before they build it, and refuse.
  // (N^4000000000 - 1 on N >= 1 is nonneg by the order of powers, step 1b, before either: DecidePowersOrderTest.cpp.)
  for (const auto &[domain, text] : {std::pair{"", "N^4000000000 - 1"}, std::pair{"N >= 1", "N^4000000000 - 2"}}) {
    Context huge(domain_of(domain));
    EXPECT_TRUE(testing::refused(sign(huge, read(huge, text)))) << domain;
    EXPECT_LT(huge.work_spent(), huge.budget().compilation_steps) << domain;
  }
}

TEST(Decide, OpaqueSymbolsAreDecidedByTheirEndsOrAWitness) {
  Context ctx;
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "xor(N, 3)"))).kind, SignKind::nonneg); // the atom table: 0 <= xor
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "mod(N, 3)"))).kind,
            SignKind::nonneg); // 0 <= mod(N, 3) <= 2: floors
  const Sign answer = value_or_fail(sign(ctx, read(ctx, "mod(N, 3) - 1")));
  EXPECT_EQ(answer.kind, SignKind::mixed);
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "mod(N, 3) - 1"))), Tri::unknown);
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "$i - 1"))).kind, SignKind::unknown);
}

// Step 6 at a point whose value is past the bits budget (2^(2^25) at N = 1) skips the point, and does not refuse the
// compilation: the witness is N = 5, 2^2 - 5, and the context goes on.
TEST(Decide, AWitnessPointPastTheBitsIsSkipped) {
  Context ctx(domain_of("N >= 1"));
  const Sign answer = value_or_fail(sign(ctx, read(ctx, "pow(2, pow(2, 31 - 6 * N)) - 5")));
  EXPECT_EQ(answer.kind, SignKind::mixed);
  ASSERT_TRUE(answer.witness.has_value());
  EXPECT_EQ(answer.witness->find(*ctx.param("N"))->text(), "5");
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "N + 1"))).kind, SignKind::nonneg);
}

// mixed means both signs happen: a negative value alone is not mixed. -(N - M)^2 - 1 is negative everywhere,
// and in two parameters step 5 does not apply.
TEST(Decide, MixedNeedsBothSigns) {
  Context ctx;
  for (const char *text : {"-(N - M)^2 - 1", "-(N - M)^4 - N^2 * M^2 - 3"}) {
    const Sign answer = value_or_fail(sign(ctx, read(ctx, text)));
    EXPECT_TRUE(answer.kind == SignKind::neg || answer.kind == SignKind::unknown) << text << ": " << name(answer.kind);
  }
  const Sign both = value_or_fail(sign(ctx, read(ctx, "N - M")));
  ASSERT_EQ(both.kind, SignKind::mixed);
  ASSERT_TRUE(both.witness.has_value());
  EXPECT_LT(ctx.evaluate(read(ctx, "N - M"), *both.witness)->sign(), 0);
}

// Step 5 against evaluation: polynomials built from known real roots (integers, half-integers, clustered, repeated)
// and complex pairs, so that every real root is below 50 and the sign is constant past it. The answer, and the smallest
// witness, must be exactly what evaluating the integers 0..60 shows.
TEST(Decide, UnivariateAgreesWithEvaluation) {
  std::mt19937_64 random(20261010); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int example = 0; example < 500; ++example) {
    Context ctx;
    std::string text = random() % 2 == 0 ? "1" : "-1";
    const int factors = 1 + static_cast<int>(random() % 6);
    for (int i = 0; i < factors; ++i) {
      const auto root = static_cast<std::int64_t>(random() % 45);
      switch (random() % 4) {
      case 0:
        text += std::format(" * (N - {})^{}", root, 1 + random() % 3);
        break;
      case 1:
        text += std::format(" * (2 * N - {})", 2 * root + 1); // a root at a half-integer
        break;
      case 2:
        text += std::format(" * ((N - {})^2 + {})", root, 1 + random() % 5); // a complex pair
        break;
      default:
        text += std::format(" * ((N - {})^{} - 1)", root, 2 * (1 + random() % 8)); // a cluster around root
        break;
      }
    }
    const PolyId e = read(ctx, text);
    std::optional<std::int64_t> first_negative;
    bool nonnegative = false;
    for (std::int64_t x = 0; x <= 60; ++x) {
      Assignment at;
      at.set(*ctx.param("N"), Integer(x));
      const bool negative = ctx.evaluate(e, at)->sign() < 0;
      nonnegative = nonnegative || !negative;
      if (negative && !first_negative.has_value()) {
        first_negative = x;
      }
    }
    const Sign answer = value_or_fail(sign(ctx, e));
    const SignKind expected = !first_negative.has_value() ? SignKind::nonneg
                              : nonnegative               ? SignKind::mixed
                                                          : SignKind::neg;
    ASSERT_EQ(answer.kind, expected) << text;
    if (expected == SignKind::mixed && first_negative.has_value()) {
      ASSERT_TRUE(answer.witness.has_value()) << text;
      const Integer *at = answer.witness->find(*ctx.param("N"));
      ASSERT_NE(at, nullptr) << text;
      EXPECT_EQ(*at, Integer(*first_negative)) << text;
    }
  }
}

// Decider soundness: never wrong. Random polynomials in up to 3 parameters with random minima;
// every nonneg or neg answer is checked exactly on {k, ..., k + 6}^P, and every mixed witness is evaluated.
TEST(Decide, SoundOnTheGrid) {
  std::mt19937_64 random(20261009); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const std::array<const char *, 3> kParams = {"N", "M", "L"};
  int decided = 0;
  constexpr int kExamples = 3000;
  for (int example = 0; example < kExamples; ++example) {
    const int params = 1 + static_cast<int>(random() % 3);
    std::string text;
    std::string domain;
    for (int p = 0; p < params; ++p) {
      domain += std::string(p > 0 ? ", " : "") + kParams[p] + " >= " + std::to_string(random() % 4);
    }
    const int terms = 1 + static_cast<int>(random() % 5);
    for (int t = 0; t < terms; ++t) {
      text += std::to_string(static_cast<std::int64_t>(random() % 21) - 10);
      for (int p = 0; p < params; ++p) {
        text += " * " + std::string(kParams[p]) + "^" + std::to_string(random() % 4);
      }
      if (random() % 6 == 0) {
        text += std::string(" * ") + (random() % 2 == 0 ? "2" : "3") + "^" + kParams[random() % params];
      }
      text += " + ";
    }
    text += std::to_string(static_cast<std::int64_t>(random() % 21) - 10);
    Context ctx(domain_of(domain));
    const Domain &dom = ctx.domain();
    const PolyId e = read(ctx, text);
    const Sign answer = value_or_fail(sign(ctx, e));
    if (answer.kind == SignKind::unknown) {
      continue;
    }
    ++decided;
    if (answer.kind == SignKind::mixed) {
      ASSERT_TRUE(answer.witness.has_value()) << text;
      EXPECT_LT(ctx.evaluate(e, *answer.witness)->sign(), 0) << text << " on " << domain;
      continue;
    }
    std::vector<std::int64_t> offset(static_cast<std::size_t>(params), 0);
    int points = 1;
    for (int p = 0; p < params; ++p) {
      points *= 7;
    }
    for (int point = 0; point < points; ++point) {
      Assignment at;
      for (int p = 0; p < params; ++p) {
        at.set(*ctx.param(kParams[p]), dom.minimum(kParams[p]) + Integer(offset[static_cast<std::size_t>(p)]));
      }
      const int s = ctx.evaluate(e, at)->sign();
      ASSERT_TRUE(answer.kind == SignKind::nonneg ? s >= 0 : s < 0)
          << text << " on " << domain << " answered " << name(answer.kind) << " but is " << s;
      for (std::size_t p = offset.size(); p-- > 0;) {
        if (++offset[p] < 7) {
          break;
        }
        offset[p] = 0;
      }
    }
  }
  std::cout << "[ decider  ] " << kExamples << " random polynomials, " << decided << " decided\n";
}

} // namespace
} // namespace marble::math
