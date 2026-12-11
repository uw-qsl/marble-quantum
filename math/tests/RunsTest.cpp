// Negative runs (Runs.h): where a polynomial in one parameter is negative on the naturals.

#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Runs.h"

namespace marble::math {
namespace {

using testing::read;
using testing::value_or_fail;

// {first, last} for each run, with last -1 for one that never ends.
using Pairs = std::vector<std::pair<std::int64_t, std::int64_t>>;

std::optional<std::vector<NegativeRun>> runs_in(Context &ctx, std::string_view text) {
  return value_or_fail(negative_runs(ctx, read(ctx, text)));
}

std::optional<Pairs> runs_of(std::string_view text) {
  Context ctx;
  const std::optional<std::vector<NegativeRun>> runs = runs_in(ctx, text);
  if (!runs.has_value()) {
    return std::nullopt;
  }
  Pairs out;
  for (const NegativeRun &run : *runs) {
    out.emplace_back(run.first.as_int64_safe_to_add().value_or(-2),
                     run.last.has_value() ? run.last->as_int64_safe_to_add().value_or(-2) : -1);
  }
  return out;
}

TEST(Runs, ConstantsAndPolynomialsWithNothingBelowZero) {
  EXPECT_EQ(runs_of("3"), Pairs{});
  EXPECT_EQ(runs_of("0"), Pairs{});
  EXPECT_EQ(runs_of("-1"), (Pairs{{0, -1}}));
  EXPECT_EQ(runs_of("n"), Pairs{});
  EXPECT_EQ(runs_of("n^2 + 1"), Pairs{});
}

TEST(Runs, AnAffineSizeGivesItsLeastValue) {
  EXPECT_EQ(runs_of("n - 1"), (Pairs{{0, 0}}));
  EXPECT_EQ(runs_of("n - 4"), (Pairs{{0, 3}}));
  EXPECT_EQ(runs_of("2 * n - 7"), (Pairs{{0, 3}}));
  EXPECT_EQ(runs_of("n - 1000000"), (Pairs{{0, 999999}}));
}

TEST(Runs, ALimitPast64BitsIsFoundWithoutCountingToIt) {
  Context ctx;
  const std::optional<std::vector<NegativeRun>> runs = runs_in(ctx, "n - 1267650600228229401496703205376");
  ASSERT_TRUE(runs.has_value());
  ASSERT_EQ(runs->size(), 1U);
  EXPECT_EQ(runs->front().first, Integer(0));
  ASSERT_TRUE(runs->front().last.has_value());
  EXPECT_EQ(runs->front().last->text(), "1267650600228229401496703205375"); // 2^100 - 1
}

TEST(Runs, PolynomialsOfHigherDegree) {
  EXPECT_EQ(runs_of("n * n - 3"), (Pairs{{0, 1}}));
  EXPECT_EQ(runs_of("(n - 1)^3"), (Pairs{{0, 0}}));
  EXPECT_EQ(runs_of("4 * n * n - 4 * n - 1"), (Pairs{{0, 1}})); // the root between 1 and 2
  EXPECT_EQ(runs_of("(n - 1000)^200 - 1"), (Pairs{{1000, 1000}}));
}

TEST(Runs, ASimpleRootFarOutIsExact) {
  // x^2 - 2^60000 is negative below 2^30000, and 0 at it
  Context exact;
  const auto square = runs_in(exact, std::format("n^2 - {}", power2(60000).text()));
  ASSERT_TRUE(square.has_value() && square->size() == 1);
  EXPECT_EQ(square->front().first, Integer(0));
  EXPECT_EQ(square->front().last, power2(30000) - Integer(1));
  // an irrational root: the run ends at its floor
  Context irrational;
  const Integer two_odd = power2(60001);
  const auto floor = runs_in(irrational, std::format("n^2 - {}", two_odd.text()));
  ASSERT_TRUE(floor.has_value() && floor->size() == 1);
  const std::optional<Integer> &end = floor->front().last;
  ASSERT_TRUE(end.has_value());
  const Integer last = *end;
  EXPECT_LT(last * last, two_odd);
  EXPECT_GE((last + Integer(1)) * (last + Integer(1)), two_odd);
  // the sign turns from above: nonnegative up to 1000003, negative from the next
  EXPECT_EQ(runs_of("(1000003 - n) * (n^2 + 7)"), (Pairs{{1000004, -1}}));
  EXPECT_EQ(runs_of("(n - 3) * (n - 5) * (n - 1000003)"), (Pairs{{0, 2}, {6, 1000002}}));
  EXPECT_EQ(runs_of("(n - 1) * (n - 2) * (n - 3) * (n - 1000003) * (n - 1000005)"),
            (Pairs{{0, 0}, {1000004, 1000004}}));
}

TEST(Runs, ASimpleRootCostsItsEvaluationsAndNotALevelEach) {
  const auto work = [](std::uint64_t bits) {
    return testing::steps_of([&](Context &ctx) {
      EXPECT_TRUE(negative_runs(ctx, read(ctx, std::format("n^2 - {}", power2(bits).text()))).has_value());
    });
  };
  EXPECT_LT(work(60000), Budget{}.compilation_steps / 10)
      << "a Descartes test for each of 30,000 levels spent all of it";
}

TEST(Runs, FailuresThatAreNotAPrefix) {
  EXPECT_EQ(runs_of("(n - 3)^2 - 1"), (Pairs{{3, 3}}));
  EXPECT_EQ(runs_of("n * n - 3 * n + 1"), (Pairs{{1, 2}}));
  EXPECT_EQ(runs_of("n^2 - 2 * n"), (Pairs{{1, 1}}));
  EXPECT_EQ(runs_of("(n - 2) * (n - 5) * (n - 9) + 1"), (Pairs{{0, 1}, {6, 8}}));
  EXPECT_EQ(runs_of("1 - (n - 3)^2"), (Pairs{{0, 1}, {5, -1}}));
  EXPECT_EQ(runs_of("-n - 1"), (Pairs{{0, -1}}));
}

TEST(Runs, TheOtherSideOfTheDomainIsNotAskedFor) {
  Context ctx(testing::domain_of("n >= 2"));
  const auto runs = negative_runs(ctx, read(ctx, "n - 3"));
  ASSERT_FALSE(runs.has_value());
  EXPECT_EQ(runs.error().code, ErrorCode::misuse);
}

TEST(Runs, MoreThanOneParameterOrAnOpaqueSymbolIsNotDecided) {
  EXPECT_EQ(runs_of("a - b"), std::nullopt);
  EXPECT_EQ(runs_of("2^n - L"), std::nullopt);
  EXPECT_EQ(runs_of("d^L - 1"), std::nullopt);
  EXPECT_EQ(runs_of("div(n, 2) - 1"), std::nullopt);
}

TEST(Runs, PowersAreEvaluatedBelowTheLeastValueTheDeciderProves) {
  EXPECT_EQ(runs_of("2^n - 1"), Pairs{});
  EXPECT_EQ(runs_of("2^n - 2"), (Pairs{{0, 0}}));
  EXPECT_EQ(runs_of("2^(n - 3) - 1"), (Pairs{{0, 2}})); // a Laurent power: 2^-3 - 1 < 0
  EXPECT_EQ(runs_of("2^(n - 10) - 1"), (Pairs{{0, 9}}));
  EXPECT_EQ(runs_of("2^n - 1000000000000000000000000000000"), (Pairs{{0, 99}}));
  EXPECT_EQ(runs_of("2^((n - 3)^2) - 1"), Pairs{}); // an exponent that is a square is never negative
  EXPECT_EQ(runs_of("6^n - n * n"), Pairs{});
}

// An integer power below 0 is a fraction, no integer (docs/NUMBERS.md): where the opaque pow(c, m)'s exponent is
// negative, a size that reads it is no natural, in a run, not a zero by convention; the number
// power 2^(n - 3), a Laurent power, is that fraction, and its runs are found by its values.
TEST(Runs, AnIntegerPowerBelowZeroHasNoValueAndANumberPowerIsItsFraction) {
  // an integer power below 0 is a fraction, no integer: a size there is no natural, in a run (not zeros)
  EXPECT_EQ(runs_of("pow(2, n - 3) - 5"), (Pairs{{0, 5}}));
  EXPECT_EQ(runs_of("pow(2, 2 * n - 1) - 7"), (Pairs{{0, 1}}));
  EXPECT_EQ(runs_of("pow(4, n - 2) - 3"), (Pairs{{0, 2}}));
  EXPECT_EQ(runs_of("pow(2, n * n - 3 * n) - 3"), (Pairs{{0, 3}}));
  // proved >= 0 by the decider, an integer power being at least 0: no run; its exponent's own constraint, n >= 3, is
  // the size rule's, not this search's
  EXPECT_EQ(runs_of("pow(2, n - 3) + 5"), Pairs{});
  EXPECT_EQ(runs_of("2^(n - 3) - 5"), (Pairs{{0, 5}}));     // 2^(n - 3) >= 5 from n = 6
  EXPECT_EQ(runs_of("2^(2 * n - 1) - 7"), (Pairs{{0, 1}})); // 2^(2n - 1) >= 7 from n = 2
  EXPECT_EQ(runs_of("4^(n - 2) - 3"), (Pairs{{0, 2}}));     // 4^(n - 2) >= 3 from n = 3
  EXPECT_EQ(runs_of("2^(n * n - 3 * n) - 3"), (Pairs{{0, 3}}));
}

// The steps of work a call charges (Cost.h's units): the tests assert work, never time.
std::uint64_t steps_of(std::string_view text) {
  Context ctx;
  const PolyId e = read(ctx, text);
  const std::uint64_t before = ctx.work_spent();
  EXPECT_TRUE(negative_runs(ctx, e).has_value()) << text;
  return ctx.work_spent() - before;
}

TEST(Runs, TheWorkDoesNotGrowWithTheValues) {
  // Every size below has its constants at 2^20, 2^60 and 2^100: the work at the three is within a constant factor of
  // each other (it grows with the bits of the constants, here a factor 5 and an additive step or two, never with the
  // values).
  const std::vector<std::string> templates = {"n - K",   "(n - K)^3 - 5", "pow(2, n - K) - 5", "pow(2, n - K) - 1",
                                              "n^n - K", "2^n - K",       "(n - K)^3 + 1"};
  for (const std::string &pattern : templates) {
    std::vector<std::uint64_t> work;
    for (const char *k : {"1048576", "1152921504606846976", "1267650600228229401496703205376"}) {
      std::string text = pattern;
      text.replace(text.find('K'), 1, k);
      work.push_back(steps_of(text));
    }
    EXPECT_LE(work[2], 5 * work[0] + 64) << pattern << ": " << work[0] << ", " << work[1] << ", " << work[2];
    EXPECT_LE(work[1], 5 * work[0] + 64) << pattern << ": " << work[0] << ", " << work[1] << ", " << work[2];
  }
}

TEST(Runs, AnOffsetPastKappaIsUndecidedWithoutCountingToIt) {
  EXPECT_EQ(runs_of("pow(2, n - 1000000) - 1"), std::nullopt);
  EXPECT_EQ(runs_of("pow(2, n - 1267650600228229401496703205376) - 5"), std::nullopt);
  EXPECT_EQ(runs_of("2^(n - 10) - 5"), (Pairs{{0, 12}})); // within kappa: 2^(n - 10) >= 5 from n = 13
  EXPECT_EQ(runs_of("pow(2, n - 10) - 5"), (Pairs{{0, 12}}));
}

TEST(Runs, ASearchThatMeetsABudgetIsUndecidedAndTheContextGoesOn) {
  Context ctx;
  // 3^n - 2^n is among the decider's unknowns, so the search doubles toward 2^kappa, and the shifts make 3^k a
  // coefficient
  const auto runs = negative_runs(ctx, read(ctx, "3^n - 2^n - 1000"));
  ASSERT_TRUE(runs.has_value());
  EXPECT_FALSE(runs->has_value());
  const auto after = negative_runs(ctx, read(ctx, "n - 4")); // the refusal was the scope's, not the compilation's
  ASSERT_TRUE(after.has_value());
  ASSERT_TRUE(after->has_value());
  EXPECT_EQ(after->value().size(), 1U);
  for (const char *text :
       {"(4^n - n)^3", "38 + n * n + 2^n + n - n * n * n", "(20 * n)^3 - 2^n", "2^n * (4^22 - 2^n)"}) {
    EXPECT_TRUE(negative_runs(ctx, read(ctx, text)).has_value()) << text; // decided or undecided, never an error
  }
}

TEST(Runs, AParametersPowerIsUndecidedOrDecidedNeverAnError) {
  Context ctx;
  EXPECT_TRUE(negative_runs(ctx, read(ctx, "n^n - 5")).has_value());
}

TEST(Runs, APowerTheDeciderCannotBeatItsPolynomialWithIsNotDecided) {
  EXPECT_EQ(runs_of("2^n - 5 * n^3"), std::nullopt);
  EXPECT_EQ(runs_of("3^n - 2^n - 5"),
            std::nullopt); // 3^n - 2^n >= 0 is among the decider's unknowns (DecideTest, row 16)
}

TEST(Runs, APowerBelowItsPolynomialForeverIsOneRun) { EXPECT_EQ(runs_of("n - 2^n"), (Pairs{{0, -1}})); }

} // namespace
} // namespace marble::math
