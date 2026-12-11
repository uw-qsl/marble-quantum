// The magnitude bound (Magnitude.h, Bounder.h) through the pipeline: each program's circuit simulated against its
// matrix, which a bound below one of its values would not encode, and α checked against the bound where it is tight.
// Programs whose pieces need a bound: a log under a guard, Π, powers to an index.

#include <cmath>
#include <format>
#include <numbers>
#include <string_view>

#include "CompileFixture.h"
#include "Construct/Bounder.h"
#include "Entry/Compilation.h"
#include "Normalize/Transfer.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;

class MagnitudeTest : public CompileFixture {
protected:
  MagnitudeTest() { exploratory_ = true; } // log 0 and negative powers are reached (their warnings)

  // One comprehension ⟦weight | i : [N], j : [N]⟧, after `decls` (consts).
  static std::string program(const std::string &weight, const std::string &decls = "",
                             const std::string &domain = "N >= 1") {
    return R"mb(marble.program ")mb" + domain + R"mb(" {
    )mb" + decls +
           R"mb(
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  }

  // Encoded at each N in `sizes`, α there `want(N)` (none where absent).
  void expectEach(const std::string &text, const std::vector<std::int64_t> &sizes, const Matrix &matrix,
                  const std::function<double(std::int64_t)> &want = nullptr, const Point &others = {}) {
    for (const std::int64_t n : sizes) {
      Point point = others;
      point["N"] = n;
      expectEncodesAt(text, point, {n}, {n}, matrix);
      if (want != nullptr) {
        EXPECT_NEAR(alpha(text, point), want(n), 1e-9 * std::max(1.0, want(n))) << "N = " << n;
      }
    }
  }

  double alpha(const std::string &text, const Point &point) {
    Request request;
    request.lower = false;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return 0;
    }
    return reportDecimal((*c)->report().frontier[0].alpha.decimal[0]);
  }
};

// Both endpoints on i,j in [0,4], before selection or lowering can supply a tighter price.
TEST_F(MagnitudeTest, RealEndpoints) {
  struct Example {
    std::string_view formula;
    std::int64_t low;
    std::int64_t high;
    std::optional<std::int64_t> modulus = std::nullopt;
  };
  for (const Example example : {
           Example{.formula = "$i - $j", .low = -4, .high = 4},
           Example{.formula = "[$i <= $j]", .low = 0, .high = 1},
           Example{.formula = "-(2.0 * $i - 2)", .low = -6, .high = 2},
           Example{.formula = "($i / 2) + ($j / 2)", .low = 0, .high = 4},
           Example{.formula = "(1.0 * $i - 1) * (1.0 * $j - 3)", .low = -9, .high = 3},
           Example{.formula = "(($i - $j) / 2) ^ 2", .low = 0, .high = 4},
           Example{.formula = "(2.0 + $i) ^ 2", .low = 4, .high = 36},
           Example{.formula = "(-2.0 - $i) ^ 2", .low = 4, .high = 36},
           Example{.formula = "(($i - $j) / 2) ^ 3", .low = -8, .high = 8},
           Example{.formula = "($i - $j) / (-2)", .low = -2, .high = 2, .modulus = 2},
           Example{.formula = "if $i - $j <= $j - $i then $i - $j else $j - $i", .low = -4, .high = 0},
           Example{.formula = "if $i >= $j then ($i - $j) / 2 else ($j - $i) / 2", .low = 0, .high = 2},
           Example{.formula = "if $i < $j then $i - $j else $j - $i", .low = -4, .high = 0},
           Example{.formula = "if $i < $j then $j - $i else $i - $j", .low = 0, .high = 4},
       }) {
    SCOPED_TRACE(example.formula);
    compiler::detail::Compilation compilation({});
    auto read = compilation.read(std::format(R"mb(marble.program "" {{
      %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["5"], ["5"]>
      marble.return %0 : !marble.matrix<["5"], ["5"]>
    }})mb",
                                             example.formula));
    ASSERT_TRUE(read.has_value()) << read.error();
    ProgramOp program = *read;
    normalize::Terms terms(program.getLoc());
    const std::optional<normalize::TermId> piece =
        normalize::importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue());
    ASSERT_TRUE(piece.has_value());
    std::optional<normalize::Queries> queries = normalize::Queries::of(program, terms, true);
    ASSERT_TRUE(queries.has_value());
    math::ExactExprs exact(queries->context(), queries->formulas());
    normalize::Build build(*queries);
    const math::Names fixed;
    construct::MatchContext match{.queries = *queries, .build = build, .exact = exact, .fixed = fixed};
    const normalize::Term &term = terms.at(*piece);
    construct::Bounder bounder(match, term);
    if (example.modulus) {
      std::optional<construct::Bounder::Bound> bound = bounder.of(term.formula, {});
      EXPECT_TRUE(bound && bound->has_value());
      if (bound && bound->has_value()) {
        EXPECT_EQ(exact.equals(**bound, exact.number(math::Rational(*example.modulus))), math::Truth::yes);
      }
    }
    std::optional<std::optional<construct::RealRange>> range = bounder.range(term.formula, {});
    EXPECT_TRUE(range && range->has_value());
    if (range && range->has_value()) {
      EXPECT_EQ(exact.equals((*range)->lo, exact.number(math::Rational(example.low))), math::Truth::yes);
      EXPECT_EQ(exact.equals((*range)->hi, exact.number(math::Rational(example.high))), math::Truth::yes);
    }
  }
}

// An Index with its conjugates kept is bounded by its range as the Index is: conj(i) − conj(j), the conjugate of
// i − j, reads as i − j does, its modulus at most 4, not the 8 of its two parts bounded apart; so do a conjugated
// index under a scale and a difference (the sort of a conjugated Index changes, never its value).
TEST_F(MagnitudeTest, AConjugatedIndexIsBoundedByItsRange) {
  struct Example {
    std::string_view formula;
    std::int64_t low;
    std::int64_t high;
  };
  for (const Example example : {
           Example{.formula = "conj($i) - conj($j)", .low = -4, .high = 4},
           Example{.formula = "3 * conj($i - 2 * $j) + 1", .low = -23, .high = 13},
           Example{.formula = "conj(4 - $i)", .low = 0, .high = 4},
       }) {
    SCOPED_TRACE(example.formula);
    compiler::detail::Compilation compilation({});
    auto read = compilation.read(std::format(R"mb(marble.program "" {{
      %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["5"], ["5"]>
      marble.return %0 : !marble.matrix<["5"], ["5"]>
    }})mb",
                                             example.formula));
    ASSERT_TRUE(read.has_value()) << read.error();
    ProgramOp program = *read;
    normalize::Terms terms(program.getLoc());
    const std::optional<normalize::TermId> piece =
        normalize::importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue());
    ASSERT_TRUE(piece.has_value());
    std::optional<normalize::Queries> queries = normalize::Queries::of(program, terms, true);
    ASSERT_TRUE(queries.has_value());
    math::ExactExprs exact(queries->context(), queries->formulas());
    normalize::Build build(*queries);
    const math::Names fixed;
    construct::MatchContext match{.queries = *queries, .build = build, .exact = exact, .fixed = fixed};
    const normalize::Term &term = terms.at(*piece);
    construct::Bounder bounder(match, term);
    std::optional<construct::Bounder::Bound> bound = bounder.of(term.formula, {});
    ASSERT_TRUE(bound && bound->has_value());
    EXPECT_EQ(exact.equals(**bound, exact.number(math::Rational(std::max(-example.low, example.high)))),
              math::Truth::yes)
        << exact.text(**bound);
    std::optional<std::optional<construct::RealRange>> range = bounder.range(term.formula, {});
    ASSERT_TRUE(range && range->has_value());
    EXPECT_EQ(exact.equals((*range)->lo, exact.number(math::Rational(example.low))), math::Truth::yes);
    EXPECT_EQ(exact.equals((*range)->hi, exact.number(math::Rational(example.high))), math::Truth::yes);
  }
}

// The log: principal, log 0 = 0.
std::complex<double> log0(double x) { return x == 0 ? 0.0 : std::log(std::complex<double>(x, 0.0)); }
double logAtLeast1(double x) { return std::log(std::max(1.0, x)); }

// A product's brackets are facts while its other factors are bounded: [j ≤ i] makes i − j at least 0, so log(i − j) is
// real and |·| ≤ log(N − 1); exp(−log(i − j)) ≤ 1. The entry loader's α is √(N·N) times the bound.
TEST_F(MagnitudeTest, GuardedLogs) {
  const auto inverse = [](const Value &i, const Value &j) -> std::complex<double> {
    return j[0] <= i[0] ? std::exp(-log0(static_cast<double>(i[0] - j[0]))) : 0.0;
  };
  expectEach(program("exp(-log($i - $j)) * [$j <= $i]"), {1, 2, 3, 5}, inverse, [](std::int64_t n) { return n; });
  const auto above = [](const Value &i, const Value &j) -> std::complex<double> {
    return i[0] < j[0] ? log0(static_cast<double>(j[0] - i[0])) : 0.0;
  };
  // N − 1 shifts of the offsets rule (Saturate/Offsets.h), each weight at most log(N − 1)
  const auto bound = [](std::int64_t n) {
    return static_cast<double>(n - 1) * logAtLeast1(static_cast<double>(n - 1));
  };
  for (const std::string weight : {"[$i < $j] * log($j - $i)", "[$j - $i > 0] * log($j - $i)",
                                   "[not ($j <= $i)] * log($j - $i)", "[$i + 1 <= $j] * log($j - $i)"}) {
    expectEach(program(weight), {1, 2, 3, 5}, above, bound);
  }
  // under a conditional's condition, and its negation in the other branch
  const auto branches = [](const Value &i, const Value &j) -> std::complex<double> {
    return j[0] <= i[0] ? std::exp(-log0(static_cast<double>(i[0] - j[0]))) : log0(static_cast<double>(j[0] - i[0]));
  };
  expectEach(
      program("if $j <= $i then exp(-log($i - $j)) else log($j - $i)"), {1, 2, 3, 5}, branches,
      [](std::int64_t n) { return static_cast<double>(n) * std::max(1.0, logAtLeast1(static_cast<double>(n - 1))); });
}

// The decider proves (N − i)² + 1 ≥ 1 where range analysis's low end, −N² + 2N + 1, is negative:
// the log's range starts at log max(1, lo), so exp(−log(·)) is bounded by 1, real, and the circuit is written.
TEST_F(MagnitudeTest, LogsOfASquareCompleted) {
  const auto inverse = [](const Value &i, const Value &j) -> std::complex<double> {
    if (i != j) {
      return 0.0;
    }
    return 1.0 / static_cast<double>(1 + ((5 - i[0]) * (5 - i[0])));
  };
  expectEncodesAt(program("[$i == $j] * exp(-log(N * N - 2 * N * $i + $i * $i + 1))"), {{"N", 5}}, {5}, {5}, inverse);
  EXPECT_NEAR(alpha(program("[$i == $j] * exp(-log(N * N - 2 * N * $i + $i * $i + 1))"), {{"N", 5}}), 1.0, 1e-9);
}

// Without a guard, or with one that is not a factor, log of an index that may be negative is complex (arg π) and
// bounded by log max(1, |s|) + π: the facts do not leak past their product.
TEST_F(MagnitudeTest, UnguardedLogs) {
  const auto plain = [](const Value &i, const Value &j) { return log0(static_cast<double>(i[0] - j[0])); };
  expectEach(program("log($i - $j)"), {1, 2, 3, 5}, plain);
  const auto mixed = [](const Value &i, const Value &j) {
    return (j[0] <= i[0] ? 2.0 : 1.0) * log0(static_cast<double>(i[0] - j[0]));
  };
  expectEach(program("([$j <= $i] + 1) * log($i - $j)"), {1, 2, 3, 5}, mixed);
  const auto summed = [](const Value &i, const Value &j) {
    return (j[0] <= i[0] ? 2.0 : 0.0) + log0(static_cast<double>(i[0] - j[0]));
  };
  expectEach(program("[$j <= $i] * 2 + log($i - $j)"), {2, 3, 5}, summed);
  // an index at least 1 by range analysis: log(i + 1) real, at most log N
  const auto diagonal = [](const Value &i, const Value &j) {
    return i == j ? log0(static_cast<double>(i[0] + 1)) : 0.0;
  };
  expectEach(program("[$i == $j] * log($i + 1)"), {1, 2, 3, 5}, diagonal,
             [](std::int64_t n) { return std::log(static_cast<double>(n)); });
}

// Π over a shape: the body's bound to its size. An index product (the rising factorial) and a scalar one whose body
// is fixed at each size, 1 − p and p.
TEST_F(MagnitudeTest, Products) {
  const auto rising = [](std::int64_t m) {
    return [m](const Value &i, const Value &j) -> std::complex<double> {
      double out = 1;
      for (std::int64_t k = 0; k < m; ++k) {
        out *= static_cast<double>(j[0] + k);
      }
      return i == j ? out : 0.0;
    };
  };
  const std::string factorial = program("[$i == $j] * (prod $1 : Range M. $j + $1)", "", "N >= 1, M >= 1");
  for (const std::int64_t m : {1, 2, 3}) {
    expectEach(factorial, {1, 2, 4}, rising(m),
               [m](std::int64_t n) { return std::pow(static_cast<double>(n + m - 2), m); }, {{"M", m}});
  }
  consts_ = {{"p", "1/4"}};
  const auto oneFlip = [](std::int64_t n) {
    return [n](const Value &i, const Value &j) -> std::complex<double> {
      (void)j;
      double out = 1;
      for (std::int64_t k = 0; k < n; ++k) {
        out *= k == i[0] ? 0.75 : 0.25;
      }
      return out;
    };
  };
  const std::string text = program("prod $1 : Range N. if $i == $1 then 1 - @p else @p", "marble.const @p");
  for (const std::int64_t n : {1, 2, 3, 5}) {
    expectEncodesAt(text, {{"N", n}}, {n}, {n}, oneFlip(n));
    EXPECT_NEAR(alpha(text, {{"N", n}}), double(n) * std::pow(0.75, double(n)), 1e-9) << "N = " << n;
  }
}

// s^k, k an index: a fixed s by the ends of k's range (2^(i − 1), an index power, 0 at a negative exponent;
// (1/2)^((i − j)²)); 1 too where s may be 0; any other s for k ≥ 0, or an index s at any k.
TEST_F(MagnitudeTest, Powers) {
  const auto diagonal = [](const std::function<double(std::int64_t)> &f) {
    return [f](const Value &i, const Value &j) -> std::complex<double> { return i == j ? f(i[0]) : 0.0; };
  };
  // the number power 2^(i − 1), 1/2 at i = 0 (an index power's 0 would keep the bit product out), as the front end
  // writes it, and the integer power 2^(i + 1): each the bit product's, 2^-1·2^i and 2·2^i, at
  // the bound over every code of the register, the codes 2^ceil(log2 N) of them
  const auto codes = [](std::int64_t n) {
    std::int64_t c = 1;
    while (c < n) {
      c *= 2;
    }
    return static_cast<double>(c);
  };
  expectEach(program("[$i == $j] * 2.0 ^ ($i - 1)"), {1, 2, 3, 5},
             diagonal([](std::int64_t i) { return std::pow(2.0, static_cast<double>(i - 1)); }),
             [&](std::int64_t n) { return std::pow(2.0, codes(n) - 2); });
  expectEach(program("[$i == $j] * 2 ^ ($i + 1)"), {1, 2, 3, 5},
             diagonal([](std::int64_t i) { return std::pow(2.0, static_cast<double>(i + 1)); }),
             [&](std::int64_t n) { return std::pow(2.0, codes(n)); });
  // (2.0 ^ (i − 2) is 2^−2·2^i, the bit product's, at the bound over every code; an exponent no class reads instead)
  expectEach(
      program("[$i == $j] * 2.0 ^ ($i * $i - 2)"), {1, 2, 3, 5},
      diagonal([](std::int64_t i) { return std::pow(2.0, static_cast<double>((i * i) - 2)); }),
      [](std::int64_t n) { return std::max(0.25, std::pow(2.0, static_cast<double>(((n - 1) * (n - 1)) - 2))); });
  const auto gaussian = [](const Value &i, const Value &j) -> std::complex<double> {
    return std::pow(0.5, static_cast<double>((i[0] - j[0]) * (i[0] - j[0])));
  };
  expectEach(program("0.5 ^ (($i - $j) * ($i - $j))"), {1, 2, 3, 5}, gaussian, [](std::int64_t n) { return n; });
  // a const that may be 0: 0^(−1) = 0, 0^0 = 1
  const std::string fixed = program("[$i == $j] * @c ^ ($i - 1)", "marble.const @c");
  consts_ = {{"c", "0"}};
  expectEach(fixed, {1, 2, 3}, diagonal([](std::int64_t i) { return i == 1 ? 1.0 : 0.0; }),
             [](std::int64_t) { return 1.0; });
  consts_ = {{"c", "3"}};
  expectEach(fixed, {1, 2, 3, 4}, diagonal([](std::int64_t i) { return std::pow(3.0, static_cast<double>(i - 1)); }),
             [](std::int64_t n) { return std::max(1.0, std::pow(3.0, static_cast<double>(n - 2))); });
  consts_.clear();
  // a base that reads the row: (i / 2)^i, at most max(1, (N − 1) / 2)^(N − 1)
  expectEach(program("[$i == $j] * (0.5 * $i) ^ $i"), {1, 2, 3, 5},
             diagonal([](std::int64_t i) { return std::pow(0.5 * static_cast<double>(i), static_cast<double>(i)); }),
             [](std::int64_t n) {
               return std::pow(std::max(1.0, 0.5 * static_cast<double>(n - 1)), static_cast<double>(n - 1));
             });
  // an index base at any exponent: (i + 1)^(i − 1), the integer part of 1 / (i + 1) at i = 0
  expectEach(program("[$i == $j] * ($i + 1) ^ ($i - 1)"), {1, 2, 3, 5}, diagonal([](std::int64_t i) {
               return i == 0 ? 1.0 : std::pow(static_cast<double>(i + 1), static_cast<double>(i - 1));
             }));
}

// A const's value, for every number function, is the number the circuit encodes: [i = j]·c + [i = j + 1]·c², each
// circuit's block entry by entry against c computed here.
TEST_F(MagnitudeTest, AConstsValueIsItsNumberForEveryNumberFunction) {
  const std::complex<double> i(0.0, 1.0);
  const std::string text = program("[$i == $j] * @c + [$i == $j + 1] * @c * @c", "marble.const @c");
  for (const auto &[value, c] : std::vector<std::pair<std::string, std::complex<double>>>{
           {"3", 3.0},
           {"1/2", 0.5},
           {"-2", -2.0},
           {"1/3", 1.0 / 3.0},
           {"sqrt(2) / 3", std::numbers::sqrt2 / 3.0},
           {"1/10 + 2 * im", 0.1 + (2.0 * i)},
           {"phase(1, 8)", std::exp(2.0 * std::numbers::pi * i / 8.0)},
           {"exp(1)", std::numbers::e},
           {"log(2)", std::numbers::ln2},
           {"conj(1 + 2 * im)", 1.0 - (2.0 * i)},
           {"pi", std::numbers::pi},
           {"2^(1/2)", std::numbers::sqrt2},
           {"sqrt(2) * pi - im", (std::numbers::sqrt2 * std::numbers::pi) - i}}) {
    consts_ = {{"c", value}};
    expectEach(text, {1, 2, 3}, [c](const Value &row, const Value &col) -> std::complex<double> {
      return row == col ? c : row[0] == col[0] + 1 ? c * c : 0.0;
    });
  }
  consts_.clear();
}

// A const is a Value whatever its value's spelling: an integer, a fraction or an expression of integers is a number in
// a power's base and in its exponent. At c = 2, c^(i − 1) is 1/2 at i = 0, where an Index base gives 0; at c = −1,
// 2^(i·c) is 2^−i, where an Index exponent gives 0. Each circuit's block, entry by entry, against the number powers
// (0^−1 = 0, 0^0 = 1: MARBLE's total arithmetic).
TEST_F(MagnitudeTest, AConstsValueIsANumberInAPower) {
  const auto diagonal = [](const std::function<double(std::int64_t)> &f) {
    return [f](const Value &i, const Value &j) -> std::complex<double> { return i == j ? f(i[0]) : 0.0; };
  };
  const std::string base = program("[$i == $j] * @c ^ ($i - 1)", "marble.const @c");
  const std::string exponent = program("[$i == $j] * 2 ^ ($i * @c)", "marble.const @c");
  for (const auto &[text, c] : std::vector<std::pair<std::string, double>>{{"2", 2.0},
                                                                           {"2.0", 2.0},
                                                                           {"4/2", 2.0},
                                                                           {"1 + 1", 2.0},
                                                                           {"2^1", 2.0},
                                                                           {"1/2", 0.5},
                                                                           {"2^(-1)", 0.5},
                                                                           {"-1", -1.0},
                                                                           {"0", 0.0}}) {
    consts_ = {{"c", text}};
    expectEach(base, {1, 2, 3}, diagonal([c](std::int64_t i) {
                 return c == 0.0 ? (i == 1 ? 1.0 : 0.0) : std::pow(c, static_cast<double>(i - 1));
               }));
    expectEach(exponent, {1, 2, 3},
               diagonal([c](std::int64_t i) { return std::pow(2.0, static_cast<double>(i) * c); }));
  }
  consts_.clear();
}

// A value's power at an exponent that may be negative has no bound (its base may be near 0): the fallback at α found
// by lowering: at N = 3, max(0, 1, 1) = 1 (0^−1 = 0 by the convention).
TEST_F(MagnitudeTest, NoBound) {
  {
    std::optional<std::unique_ptr<Compiled>> c = compile(program("[$i == $j] * (0.5 * $i) ^ ($i - 1)"), at({3}));
    ASSERT_TRUE(c && !(*c)->failed()) << diagnostics_;
    const compiler::ResultReport &h = (*c)->report().frontier.front();
    EXPECT_TRUE(h.alphaFound);
    EXPECT_EQ(h.alpha.at, std::vector<std::string>{"1"});
  } // one compilation at a time in a context
  expectEach(program("[$i == $j] * (0.5 * $i) ^ ($i - 1)"), {2, 3, 5}, [](const Value &i, const Value &j) {
    const auto v = static_cast<double>(i[0]);
    return i == j && i[0] != 0 ? std::complex<double>(std::pow(0.5 * v, v - 1)) : 0.0;
  });
}

} // namespace
} // namespace marble::compile::testing
