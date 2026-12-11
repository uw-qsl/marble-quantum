// Floors in the decider: the 6 questions that the front
// end's decider answered and marble_math left unknown, and the soundness of every answer the floors give.

#include <expected>
#include <format>
#include <random>
#include <string>
#include <vector>

#include <initializer_list>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"
#include "marble/math/Interval.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::read;
using testing::value_or_fail;

struct Question {
  const char *domain;
  const char *e;
  Tri answer; // e >= 0 on the domain: true, false (e < 0 everywhere), as the front end answered
};

TEST(Floors, TheSixQuestionsOfTask1) {
  const std::vector<Question> kQuestions = {
      {.domain = "n >= 1", .e = "2^n - 2 - 2 * div(2^n - 1, 2)", .answer = Tri::true_},
      {.domain = "n >= 2", .e = "div(2^n - 1, 2) - 1", .answer = Tri::true_},
      {.domain = "L >= 1", .e = "2^(L^2) - 1 + div(-1, 2^(L^2))", .answer = Tri::true_},
      {.domain = "", .e = "div(-1, 2^n)", .answer = Tri::false_},
      {.domain = "", .e = "-div(-1, 2^n)", .answer = Tri::true_},
      {.domain = "n >= 1", .e = "-1 - div(2^n - 1, 2)", .answer = Tri::false_},
  };
  int decided = 0;
  for (const Question &question : kQuestions) {
    Context ctx(domain_of(question.domain));
    const Tri answer = value_or_fail(nonneg(ctx, read(ctx, question.e)));
    EXPECT_EQ(answer, question.answer) << question.e << " on " << question.domain;
    decided += answer == question.answer ? 1 : 0;
  }
  EXPECT_EQ(decided, 6);
}

TEST(Floors, ModIsBoundedByItsDivisor) {
  Context ctx(domain_of("N >= 2"));
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "mod(n, N)"))), Tri::true_);
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "mod(n, N) - N"))), Tri::false_);
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "N - 1 - mod(3 * n + 1, N)"))), Tri::true_);
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "div(n, N) - n"))),
            Tri::unknown); // not affine-decidable: n - N div(n, N) >= 0
}

// A floor's defining inequalities hold for integers. An index operation's argument is an index value: in index text
// 2^(n - 1) is the index power, pow(2, n - 1), 0 at n = 0, where e is -1/2; on n >= 1 e >= 0 is decided.
TEST(Floors, ArgumentsAreIntegers) {
  const char *e = "2 * div(3 * 2^(n - 1), 2) - 3 * 2^(n - 1) + 1";
  Context wide; // div's argument is the index power, pow(2, n - 1), 0 at n = 0, where e is -1/2
  EXPECT_NE(value_or_fail(nonneg(wide, read(wide, e))), Tri::true_);
  Context narrow(domain_of("n >= 1"));
  EXPECT_EQ(value_or_fail(nonneg(narrow, read(narrow, e))), Tri::true_);
}

// A limit met inside the floors step refuses the whole decision: the degree of
// n^5000 - n, mod's coefficient, past the budget when step 5 signs it (its factors n and 1 - n^4999 do not sign it).
// Within the budget, it is decided: (n^5000 - n) (1 - mod(n, 2)) >= 0.
TEST(Floors, AnInnerLimitRefusesTheDecision) {
  const char *e = "-(n^5000 - n) * mod(n, 2) + n^5000 - n";
  Context ctx;
  EXPECT_TRUE(testing::refused(nonneg(ctx, read(ctx, e)), "decider_degree"));
  Context wide(Domain(), Budget{.decider_degree = 8'192});
  EXPECT_EQ(value_or_fail(nonneg(wide, read(wide, e))), Tri::true_);
}

// A coefficient's sign is proved through its own floors: mod(n, 2) mod(n, 3) >= 0 as mod(n, 3) >= 0
// (signed by steps 1 to 5 alone, it would be unknown).
TEST(Floors, ACoefficientIsSignedThroughItsFloors) {
  Context ctx;
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "mod(n, 2) * mod(n, 3)"))), Tri::true_);
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "-1 - mod(n, 2) * mod(n, 3)"))), Tri::false_);
}

// A round bounds every floor at once, iteratively: the step tried every floor in turn, each bound's floors in turn
// again, so ten divs would search every order of them; and a bound must not
// meet its own floor again. A variable is a natural, so each div is at
// least 0 (its weak end) and the sum is decided.
TEST(Floors, ARoundBoundsEveryFloor) {
  const auto floors = [](Context &ctx, std::uint64_t count) {
    std::string e;
    for (std::uint64_t i = 0; i < count; ++i) {
      e += std::format("div($x{}, 2) + ", i);
    }
    const PolyId p = read(ctx, e + "1");
    return testing::work_in(ctx, [&] { EXPECT_EQ(value_or_fail(nonneg(ctx, p)), Tri::true_); });
  };
  EXPECT_LT(testing::growth(floors, 500), testing::kLinear);
}

// A mod is never multiplied through by div's inequality: a product refused over the bits budget must not
// send mod(n, C k + C) there, where n - C mod(n, C k + C) >= 0 is false at n = C - 1, k = 0.
// A floor whose coefficient has no sign steps aside for the next floor of its terms: div(n, 2) comes first,
// and its coefficient mod(n, 3) - 1 has none; mod(n, 3) stands in, with the coefficient div(n, 2) >= 0, and its bound
// decides.
TEST(Floors, OnlyADivIsMultipliedThroughAndAnUnsignedFloorStepsAside) {
  // Under a bits budget the product is refused, and with it the decision: never the multiply-through.
  Context ctx(domain_of("n >= 0, k >= 0"), Budget{.number_bits = 30});
  EXPECT_TRUE(testing::refused(nonneg(ctx, read(ctx, "n - 1048576 * mod(n, 1048576 * k + 1048576)"))));
  Context positive(domain_of("n >= 1"));
  EXPECT_EQ(value_or_fail(nonneg(positive, read(positive, "mod(n, 3) * div(n, 2) - div(n, 2) + n"))), Tri::true_);
}

// Each atom's inner floors are merged once a round, however many terms hold it: merged per term, x below, 17,296 terms
// that hold B over 16,000 floors.
TEST(Floors, AnAtomsInnerFloorsAreMergedOnce) {
  const auto merged = [](Context &ctx, std::uint64_t floors) {
    std::string s = "div(n, 2)";
    for (std::uint64_t j = 3; j < floors + 2; ++j) {
      s += std::format(" + div(n, {})", j);
    }
    const std::string pb = std::format("(n + m + k + 1)^45 * div({}, 3)", s);
    const PolyId x = read(ctx, std::format("7 * div({}, 7) - {} + 6", pb, pb));
    return testing::work_in(ctx, [&] { EXPECT_EQ(value_or_fail(nonneg(ctx, x)), Tri::true_); });
  };
  EXPECT_LT(testing::growth(merged, 4'000, domain_of("n >= 0, m >= 0, k >= 0")), testing::kLinear);
}

// A floor's exact bound needs its quotient an integer: 2^n / 4 is one on n >= 2, where 2^n takes the coefficient's
// 1/4.
TEST(Floors, AQuotientByAPowerOfItsPrimeIsExact) {
  Context ctx(domain_of("n >= 2"));
  EXPECT_EQ(value_or_fail(nonneg(ctx, read(ctx, "4 * div(2^n, 4) - 2^n"))), Tri::true_);
}

// A quotient that is an integer at every integer point is exact, whatever its coefficients: (N^2 - N) / 2 has halves
// but is always an integer, so div(N^2 - N, 2) is it and mod(N^2 - N, 2) is 0 (formula_of must write
// such a polynomial as an exact div). A quotient that is not always an integer stays a div.
TEST(Floors, AnIntegerValuedQuotientIsExact) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  for (const auto &[text, exact] : std::initializer_list<std::pair<const char *, const char *>>{
           {"div(N^2 - N, 2)", "1/2 * N^2 - 1/2 * N"},
           {"div(N^2 + N, 2)", "1/2 * N^2 + 1/2 * N"},
           {"div(N^2 - N - 2, 2)", "1/2 * N^2 - 1/2 * N - 1"},
           {"div(N^3 - N, 6)", "1/6 * N^3 - 1/6 * N"},
           {"div(N^2 * M - N * M, 2)", "1/2 * M * N^2 - 1/2 * M * N"},
           {"div(N^4 - N^2, 12)", "1/12 * N^4 - 1/12 * N^2"},
       }) {
    EXPECT_EQ(ctx.text(read(ctx, text)), exact) << text;
  }
  for (const char *text : {"mod(N^2 - N, 2)", "mod(N^3 - N, 6)", "mod(N^2 * M + N * M, 2)"}) {
    EXPECT_EQ(ctx.text(read(ctx, text)), "0") << text;
  }
  for (const char *text : {"div(N^2, 2)", "div(N^2 + 1, 2)", "div(N^3 - N, 4)", "div(N * M, 2)"}) {
    EXPECT_EQ(ctx.text(read(ctx, text)).substr(0, 4), "div(") << text; // not always an integer: a floor
  }
}

// A product past the bits budget refuses the decision, never leaves it unknown, so a decision is monotone in the bits
// budget: refused below, true above.
TEST(Floors, ABitsBudgetRefusesOrDecides) {
  for (const std::uint64_t bits : {20U, 30U, 34U, 35U, 36U, 38U, 40U, 64U}) {
    Context ctx(domain_of("n >= 0"), Budget{.number_bits = bits});
    const std::expected<Tri, Error> answer = nonneg(ctx, read(ctx, "3 * n + 4 + 3 * div(n, 131072)"));
    EXPECT_TRUE(answer.has_value() ? *answer == Tri::true_ : answer.error().code == ErrorCode::budget_exceeded)
        << bits << " bits";
  }
}

// Random e = c div(p n + q, m) + r(n): every nonneg or neg answer holds at n = k, ..., k + 40.
TEST(Floors, EveryAnswerIsSound) {
  std::mt19937 random(20261011); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const auto pick = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };
  int decided = 0;
  for (int i = 0; i < 400; ++i) {
    const int k = pick(0, 3);
    const std::string e = std::format("{} * div({} * n + {}, {}) + {} * n + {}", pick(-3, 3), pick(-4, 4), pick(-6, 6),
                                      pick(1, 5), pick(-3, 3), pick(-8, 8));
    Context ctx(domain_of(std::format("n >= {}", k)));
    const PolyId p = read(ctx, e);
    const Tri answer = value_or_fail(nonneg(ctx, p));
    if (answer == Tri::unknown) {
      continue;
    }
    ++decided;
    for (int n = k; n <= k + 40; ++n) {
      Assignment at;
      at.set(*ctx.param("n"), Integer(n));
      const Rational value = *ctx.evaluate(p, at);
      EXPECT_EQ(value.sign() >= 0, answer == Tri::true_) << e << " at n = " << n << " on n >= " << k;
    }
  }
  EXPECT_GT(decided, 100);
}

// A floor within one period: div(a, m) is 0 where 0 <= a <= m - 1 is decided. Sound: m >= a +
// 1
// >= 1, so a / m is in [0, 1) and its floor is 0 wherever the two inequalities hold, which is the whole domain.
TEST(Floors, AFloorWithinOnePeriodIsZero) {
  struct Case {
    const char *domain;
    const char *e;
    const char *canonical;
  };
  const std::vector<Case> cases = {
      {.domain = "N >= 1", .e = "div(N - 1, N)", .canonical = "0"},
      {.domain = "N >= 2", .e = "div(N - 2, N)", .canonical = "0"},
      {.domain = "N >= 1", .e = "div(N - 1, N + 1)", .canonical = "0"},
      {.domain = "N >= 1", .e = "div(3 * N - 1, 3 * N)", .canonical = "0"},
      {.domain = "n >= 0", .e = "div(2^n - 1, 2^n)", .canonical = "0"},
      {.domain = "N >= 4", .e = "div(3, N)", .canonical = "0"},
      {.domain = "N >= 3", .e = "div(3, N)", .canonical = "div(3, N)"}, // 3 div 3 is 1
      {.domain = "N >= 1", .e = "div(N * N - 1, N * N)", .canonical = "0"},
      {.domain = "N >= 2, M >= 1", .e = "div(N - 1 + 0 * M, N + M)", .canonical = "0"},
      // Not within a period, or not decided to be: the floor stays.
      {.domain = "N >= 1", .e = "div(N, N)", .canonical = "div(N, N)"},         // N div N is 1
      {.domain = "N >= 1", .e = "div(N - 2, N)", .canonical = "div(N - 2, N)"}, // N - 2 < 0 at N = 1: -1
      {.domain = "N >= 1", .e = "div(N - 1, N - 1)", .canonical = "div(N - 1, N - 1)"},
      {.domain = "N >= 1", .e = "div(N + 1, N + 2)", .canonical = "0"},
      {.domain = "N >= 1", .e = "div(N + 2, N + 2)", .canonical = "div(N + 2, N + 2)"},
      {.domain = "N >= 1, M >= 1", .e = "div(M, N)", .canonical = "div(M, N)"},
  };
  for (const Case &c : cases) {
    Context ctx(domain_of(c.domain));
    EXPECT_EQ(ctx.text(read(ctx, c.e)), c.canonical) << c.e << " on " << c.domain;
  }
}

// Every floor the rule makes 0 is one: over random a = p N + q and m = r N + s on N >= k, whenever div(a, m) is read as
// 0, 0 <= a <= m - 1 at N = k, ..., k + 40 (the premises of the proof), and it fires for a fair share of them.
TEST(Floors, AFloorMadeZeroHasItsDividendWithinOnePeriod) {
  std::mt19937 random(20261013); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const auto pick = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };
  int fired = 0;
  for (int i = 0; i < 600; ++i) {
    const int k = pick(0, 3);
    const std::string a = std::format("{} * N + {}", pick(0, 3), pick(-4, 4));
    const std::string m = std::format("{} * N + {}", pick(0, 4), pick(-2, 6));
    Context ctx(domain_of(std::format("N >= {}", k)));
    const std::expected<PolyId, Error> d = ctx.parse(std::format("div({}, {})", a, m), Sort::index);
    if (!d.has_value() || ctx.text(*d) != "0") {
      continue;
    }
    const PolyId dividend = read(ctx, a);
    const PolyId divisor = read(ctx, m);
    if (ctx.constant_value(divisor).has_value() || ctx.constant_value(dividend) == Rational(0)) {
      // a div c and 0 div m are the constant divisor's and the zero dividend's rules, not this one
      continue;
    }
    ++fired;
    for (int n = k; n <= k + 40; ++n) {
      Assignment at;
      at.set(*ctx.param("N"), Integer(n));
      const Rational x = *ctx.evaluate(dividend, at);
      const Rational y = *ctx.evaluate(divisor, at);
      EXPECT_TRUE(x.sign() >= 0 && (y - x - Rational(1)).sign() >= 0) << a << " div " << m << " at N = " << n;
    }
  }
  EXPECT_GT(fired, 40);
}

// A variable of extent N is below N, so the range of $x div N is [0, 0]: range analysis divides its ends, 0 and N - 1,
// and the second is a floor within one period. Not for a larger extent or a smaller divisor. (The canonical form of
// $x div N stays the atom: canonical forms do not depend on the range of the formula that wrote them.)
TEST(Floors, ARangeBelowTheDivisorHasTheQuotientZero) {
  Context ctx(domain_of("N >= 1"));
  Formulas formulas;
  const auto range = [&](const char *e, const char *extent) {
    const Scope scope({{.name = "x", .extents = {read(ctx, extent)}}});
    const std::optional<Interval> r =
        value_or_fail(interval(ctx, formulas, value_or_fail(parse_formula(formulas, e)), scope));
    return r.has_value() ? std::format("[{}, {}]", ctx.text(r->lo), ctx.text(r->hi)) : std::string("unknown");
  };
  EXPECT_EQ(range("$x div N", "N"), "[0, 0]");
  EXPECT_EQ(range("$x div (N + 1)", "N"), "[0, 0]");
  EXPECT_EQ(range("($x + 1) div (N + 1)", "N"), "[0, 0]");
  EXPECT_EQ(range("$x div 2", "2"), "[0, 0]");
  EXPECT_EQ(range("$x div N", "N + 1"), "[0, div(N, N)]");           // x = N: N div N
  EXPECT_EQ(range("($x + 1) div N", "N"), "[div(1, N), div(N, N)]"); // x + 1 = N: N div N
  EXPECT_EQ(range("$x div 2", "N"), "[0, div(N - 1, 2)]");           // not within a period of 2
}

} // namespace
} // namespace marble::math
