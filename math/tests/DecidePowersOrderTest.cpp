// The decider's powers by their order (step 1b, MonotonePowers.h): a power of a base at least 1 to an exponent at
// least 0 is at least 1, and x^a <= x^b for a <= b. Read off the terms before any expansion, so a decision costs what
// its terms are, whatever its exponents' values (polylog in a value); the per-value loader's magnitude
// bound max(N, N^(k + 1)) asked N^(k + 1) >= 0 and -N^(k + 1) >= 0, each a degree-(k + 1) shift before.

#include <cstdint>
#include <format>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::read;
using testing::value_or_fail;

struct Ordered {
  const char *text; // {0} is the exponent k
  const char *domain;
  SignKind expected;
};

// Every row's sign at every k >= 6, by the two facts alone.
const std::vector<Ordered> &ordered() {
  static const std::vector<Ordered> rows = {
      {.text = "N^{0}", .domain = "N >= 2", .expected = SignKind::nonneg},
      {.text = "-N^{0}", .domain = "N >= 2", .expected = SignKind::neg},
      {.text = "-N^{0}", .domain = "N >= 1", .expected = SignKind::neg},
      {.text = "N^{0} - N", .domain = "N >= 2", .expected = SignKind::nonneg},
      {.text = "N^{0} - N", .domain = "N >= 1", .expected = SignKind::nonneg},
      {.text = "N - N^{0}", .domain = "N >= 2", .expected = SignKind::neg}, // N^k >= N^2 = N·N >= 2N on N >= 2
      {.text = "N^{0} - 1", .domain = "N >= 1", .expected = SignKind::nonneg},
      {.text = "1 - N^{0}", .domain = "N >= 2", .expected = SignKind::neg},
      {.text = "3*N^{0} - 2*N^5 - N", .domain = "N >= 1", .expected = SignKind::nonneg},
      {.text = "N^{0} - N^5 + N^3 - N", .domain = "N >= 1", .expected = SignKind::nonneg},
      {.text = "-N^{0} + N^5 - N^3 + N - 1", .domain = "N >= 1", .expected = SignKind::neg},
      // several parameters: one term at least every negative one
      {.text = "N^{0} * M^{0} - N * M", .domain = "N >= 1, M >= 1", .expected = SignKind::nonneg},
      {.text = "2*N^{0} * M - N^3 * M - N * M", .domain = "N >= 1", .expected = SignKind::nonneg},
      {.text = "2*N^{0} * M^2 + N^{0} * M - 2 * M - 1", .domain = "N >= 1, M >= 1", .expected = SignKind::nonneg},
  };
  return rows;
}

std::string at(const char *text, std::uint64_t k) { return std::vformat(text, std::make_format_args(k)); }

// Each row is decided at every exponent, to 2^30 (step 2's shift would build k + 1 terms, past the term budget
// from k = 100,000), and its work does not grow with k: at most twice the work at k = 16, with one step of slack.
TEST(DecidePowersOrder, EveryExponentIsDecidedInWorkThatDoesNotGrowWithIt) {
  for (const Ordered &row : ordered()) {
    std::uint64_t least = 0;
    for (const std::uint64_t k :
         {std::uint64_t{16}, std::uint64_t{4096}, std::uint64_t{1} << 20U, std::uint64_t{1} << 30U}) {
      Context ctx(domain_of(row.domain));
      const PolyId e = read(ctx, at(row.text, k));
      const std::uint64_t before = ctx.work_spent();
      const Sign answer = value_or_fail(sign(ctx, e));
      const std::uint64_t work = ctx.work_spent() - before;
      EXPECT_EQ(answer.kind, row.expected) << at(row.text, k) << " on " << row.domain << ": " << name(answer.kind);
      if (k == 16) {
        least = work;
      }
      EXPECT_LE(work, (2 * least) + 1) << at(row.text, k) << " on " << row.domain << ": " << work << " steps, " << least
                                       << " at k = 16";
    }
  }
}

// The neighbours the facts do not decide are left to the later steps, never answered by them: a constant past the
// leading coefficient (N^k - 2 is -1 at N = 1), a zero at the minimum (N^8 - N^9 at N = 1), a base of minimum 0 (N^k
// - 1 at N = 0), two parameters no term bounds (N^2 - M), and a variable, at least 0 and no more.
TEST(DecidePowersOrder, WhatTheFactsDoNotProveIsLeftToTheLaterSteps) {
  const auto answer = [](const char *text, const char *domain) {
    Context ctx(domain_of(domain));
    return value_or_fail(sign(ctx, read(ctx, text))).kind;
  };
  EXPECT_EQ(answer("N^8 - 2", "N >= 1"), SignKind::mixed);
  EXPECT_EQ(answer("N^8 - N^9", "N >= 1"), SignKind::mixed);
  EXPECT_EQ(answer("N^8 - 1", ""), SignKind::mixed);
  EXPECT_EQ(answer("N^2 - M", "N >= 1, M >= 1"), SignKind::mixed);
  EXPECT_EQ(answer("N^9 - 2 * N^8", "N >= 2"), SignKind::nonneg); // N^9 >= 2·N^8 needs N >= 2 itself: step 2
  EXPECT_EQ(answer("$i + 1", ""), SignKind::nonneg);
  EXPECT_NE(answer("-$i", ""), SignKind::neg);
  // powers of a prime: at least 1 where the exponent is at least 0 by its form
  EXPECT_EQ(answer("2^n - 1", ""), SignKind::nonneg);
  EXPECT_NE(answer("1 - 2^n", ""), SignKind::neg); // 0 at n = 0
  EXPECT_EQ(answer("2^n * 3^m - 2^n", ""), SignKind::nonneg);
}

// Sound on sparse polynomials of high degree: every nonneg or neg answer holds at each point of {k, ..., k + 5}^P,
// every mixed witness is negative. Exponents to 40, so that the facts answer often and the grid's values stay exact.
TEST(DecidePowersOrder, SoundOnTheGridAtHighDegrees) {
  std::mt19937_64 random(20261122); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const std::vector<const char *> params = {"N", "M"};
  int decided = 0;
  constexpr int kExamples = 2000;
  for (int example = 0; example < kExamples; ++example) {
    const std::size_t used = 1 + (random() % 2);
    std::string domain;
    for (std::size_t p = 0; p < used; ++p) {
      domain += std::format("{}{} >= {}", p > 0 ? ", " : "", params[p], random() % 3);
    }
    std::string text;
    const std::uint64_t terms = 1 + (random() % 4);
    for (std::uint64_t t = 0; t < terms; ++t) {
      text += std::format("{}", static_cast<std::int64_t>(random() % 9) - 4);
      for (std::size_t p = 0; p < used; ++p) {
        text += std::format(" * {}^{}", params[p], random() % 3 == 0 ? random() % 3 : random() % 41);
      }
      text += " + ";
    }
    text += std::format("{}", static_cast<std::int64_t>(random() % 9) - 4);
    Context ctx(domain_of(domain));
    const PolyId e = read(ctx, text);
    const std::expected<Sign, Error> answer = sign(ctx, e);
    if (!answer.has_value() || answer->kind == SignKind::unknown) { // refused at a high degree, or undecided
      continue;
    }
    ++decided;
    if (answer->kind == SignKind::mixed) {
      ASSERT_TRUE(answer->witness.has_value()) << text;
      EXPECT_LT(ctx.evaluate(e, *answer->witness)->sign(), 0) << text << " on " << domain;
      continue;
    }
    for (std::uint64_t point = 0; point < (used == 1 ? 6U : 36U); ++point) {
      Assignment values;
      for (std::size_t p = 0; p < used; ++p) {
        const auto offset = static_cast<std::int64_t>(p == 0 ? point % 6 : point / 6);
        values.set(*ctx.param(params[p]), ctx.domain().minimum(params[p]) + Integer(offset));
      }
      const int s = ctx.evaluate(e, values)->sign();
      ASSERT_TRUE(answer->kind == SignKind::nonneg ? s >= 0 : s < 0)
          << text << " on " << domain << " answered " << name(answer->kind) << " but is " << s;
    }
  }
  EXPECT_GT(decided, kExamples / 2) << "too few decided for the property to say much";
}

} // namespace
} // namespace marble::math
