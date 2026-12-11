// Questions about a product of k sums answered from its factors: which axes it reads, whether it is zero, and whether
// two products are equal. A product of k sums multiplied out has about k² coefficients of about k bits each, so an
// answer read off the expansion grows with k² or faster; each answer here is linear in k. Each ladder doubles k and
// asserts the slope of the work over its upper half; each property test checks the answers against the expanded form
// itself (the canonical form) on random small products.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Formula.h"
#include "marble/math/Interval.h"
#include "marble/math/PointValue.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

// The rungs, each twice the factors of the one before; the upper half starts at the middle rung.
constexpr std::array<unsigned, 5> kRungs = {16, 32, 64, 128, 256};

// Linear work in the factors, with slack for the bits of the products' literals; work that expands the product grows
// with exponent 2 or more.
constexpr double kLinearSlope = 1.25;

// One question asked of one fresh program: an arena, a Context on N >= 2^20 and a scope of variables over Range N (i
// and j unless named).
struct Program {
  Context ctx{testing::domain_of("N >= 1048576")};
  Formulas formulas;
  Scope scope;
  explicit Program(std::initializer_list<std::string_view> variables = {"i", "j"}) {
    const PolyId n = ctx.symbol(*ctx.param("N"));
    std::vector<Scope::Variable> bound;
    for (const std::string_view name : variables) {
      bound.push_back({.name = std::string(name), .extents = {n}});
    }
    scope = Scope(std::move(bound));
  }
  ExprId read(const std::string &text) { return value_or_fail(parse_formula(formulas, text)); }
};

// ($side + first) * ($side + first + 1) * ... , k factors.
std::string sums(std::string_view side, unsigned k, unsigned first) {
  std::string out;
  for (unsigned m = 0; m < k; ++m) {
    out += std::format("{}({} + {})", m == 0 ? "" : " * ", side, first + m);
  }
  return out;
}

TEST(ProductQuestions, ScopePointValuesRespectExactEqualityAndCanCollide) {
  Program program;
  const auto residue = [&](const char *source) {
    return value_or_fail(value_at_scope_point(program.ctx, program.formulas, program.read(source), program.scope));
  };
  constexpr std::uint64_t prime = (std::uint64_t{1} << 61U) - 1;
  EXPECT_EQ(residue("-3"), prime - 3);
  EXPECT_EQ(residue("(N + 1) * (N + 2)"), residue("N^2 + 3*N + 2"));
  EXPECT_NE(residue("(N + 1) * (N + 2)"), residue("N^2 + 3*N + 3"));
  EXPECT_EQ(residue("2305843009213693951"), residue("0"));
  EXPECT_NE(value_or_fail(canonical(program.ctx, program.formulas, program.read("2305843009213693951"))),
            value_or_fail(canonical(program.ctx, program.formulas, program.read("0"))));
  EXPECT_FALSE(residue("sqrt(2.0)"));
  EXPECT_FALSE(residue("1 / 2305843009213693951"));
}

// The work of `ask` on each rung, and the slope of the upper half: log2 of the top over the middle, per doubling.
double upperSlope(const std::function<void(Program &, unsigned)> &ask, std::string &table) {
  std::vector<std::uint64_t> work;
  for (const unsigned k : kRungs) {
    Program program;
    work.push_back(testing::work_in(program.ctx, [&] { ask(program, k); }));
    table += std::format("k = {}: {} steps; ", k, work.back());
  }
  ::testing::Test::RecordProperty("ladder", table);
  const std::size_t middle = work.size() / 2;
  EXPECT_GT(work[middle], 0U) << "nothing charged: " << table;
  if (work[middle] == 0) {
    return 0;
  }
  return std::log2(static_cast<double>(work.back()) / static_cast<double>(work[middle])) /
         static_cast<double>(work.size() - 1 - middle);
}

TEST(ProductQuestions, TheAxesABracketTimesKSumsReadsAreFoundInLinearWork) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        const auto axes = value_or_fail(reads(p.ctx, p.formulas, p.read("[$i < $j] * " + sums("$i", k, 17)), p.scope));
        EXPECT_EQ(axes.size(), 2U);
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

// Beside the k sums, factors that are no ordinary polynomial (brackets, a sign, powers of a Value), and summands that
// share the k sums: the axes are read off the shared factors and a small rest, never off the expansion.
TEST(ProductQuestions, TheAxesOfASumOfProductsSharingKSumsAreFoundInLinearWork) {
  for (const std::string_view shape : {"[$i < $j] * S + [$j == 0] * S - [$i < $j] * [$j == 0] * S", "(-1)^$j * S",
                                       "2.0^$j * 2.0^(-$i) * S", "S + (-1)^($i + $j) * S"}) {
    std::string table;
    const double slope = upperSlope(
        [&](Program &p, unsigned k) {
          std::string text(shape);
          for (std::size_t at = text.find('S'); at != std::string::npos; at = text.find('S', at + 1)) {
            text.replace(at, 1, "(" + sums("$i", k, 17) + ")");
          }
          const auto axes = value_or_fail(reads(p.ctx, p.formulas, p.read(text), p.scope));
          EXPECT_EQ(axes.size(), 2U) << shape;
        },
        table);
    EXPECT_LE(slope, kLinearSlope) << shape << ": " << table;
  }
}

// The range of a sign times k sums against that of the k sums alone: the sign's factor decides its own sign once, so
// the product so far is never compared (its corners have degree up to k); both still multiply the ends out, so their
// ratio stays flat, where comparing corners made it grow with k.
TEST(ProductQuestions, TheRangeOfASignTimesKSumsComparesNoProductSoFar) {
  std::vector<double> ratios;
  std::string table;
  for (const unsigned k : kRungs) {
    const auto rangeWork = [&](const std::string &text) {
      Program p;
      const ExprId e = p.read(text);
      return testing::work_in(p.ctx, [&] { EXPECT_TRUE(value_or_fail(interval(p.ctx, p.formulas, e, p.scope))); });
    };
    const auto plain = rangeWork(sums("$i", k, 17));
    const auto withSign = rangeWork("(-1)^$j * " + sums("$i", k, 17));
    ratios.push_back(static_cast<double>(withSign) / static_cast<double>(std::max<std::uint64_t>(plain, 1)));
    table += std::format("k = {}: {} and {} steps; ", k, plain, withSign);
  }
  ::testing::Test::RecordProperty("ladder", table);
  // over the upper half the ratio may not grow by more than a quarter of an order a doubling
  const std::size_t middle = ratios.size() / 2;
  const double growth = std::log2(ratios.back() / ratios[middle]) / static_cast<double>(ratios.size() - 1 - middle);
  EXPECT_LE(growth, 0.25) << table;
}

TEST(ProductQuestions, WhetherABracketTimesKSumsIsZeroIsDecidedInLinearWork) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        EXPECT_FALSE(
            value_or_fail(canonical_zero(p.ctx, p.formulas, p.read("[$i < $j] * " + sums("$i", k, 17)), p.scope)));
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

TEST(ProductQuestions, AProductOfParameterPolynomialsIsDecidedWithoutExpansion) {
  std::string table;
  const double slope = upperSlope(
      [](Program &program, unsigned count) {
        const auto product = sums("N", count, 17);
        EXPECT_FALSE(value_or_fail(canonical_zero(program.ctx, program.formulas, program.read(product))));
        EXPECT_TRUE(value_or_fail(canonical_zero(program.ctx, program.formulas, program.read(product + " * (N - N)"))));
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

TEST(ProductQuestions, ClosedRationalPowersAreDecidedByTheirBases) {
  Program program;
  const auto exponent = power2(100).text();
  for (const std::string numerator : {"0", "1", "-1"}) {
    const auto quotient = program.read(std::format("{} / 3 ^ {}", numerator, exponent));
    EXPECT_EQ(value_or_fail(canonical_zero(program.ctx, program.formulas, quotient)), numerator == "0");
  }
  EXPECT_TRUE(value_or_fail(canonical_zero(program.ctx, program.formulas, program.read("3 / (3 - 3)"))));
}

// The shift invariance a Toeplitz reading asks: the entry at (i + 1, j + 1) against the entry at (i, j).
TEST(ProductQuestions, ShiftedProductsAreFoundUnequalInLinearWork) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        const ExprId shifted = p.read("[$i + 1 < $j + 1] * " + sums("$i", k, 18));
        const ExprId entry = p.read("[$i < $j] * " + sums("$i", k, 17));
        EXPECT_FALSE(value_or_fail(equal(p.ctx, p.formulas, shifted, entry, p.scope)));
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

TEST(ProductQuestions, ProductsOfTheSameSumsSpelledApartAreFoundEqualInLinearWork) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        std::string reversed;
        for (unsigned m = k; m-- > 0;) {
          reversed += std::format("{}({} + $i)", reversed.empty() ? "" : " * ", 17 + m);
        }
        const ExprId left = p.read("[$i < $j] * " + sums("$i", k, 17));
        const ExprId right = p.read(reversed + " * [$i < $j]");
        EXPECT_TRUE(value_or_fail(equal(p.ctx, p.formulas, left, right, p.scope)));
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

TEST(ProductQuestions, ProductsThatDifferByAConstantAreFoundUnequalInLinearWork) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        const ExprId left = p.read(sums("$i", k, 17) + " * 2");
        const ExprId right = p.read(sums("$i", k, 17) + " * 3");
        EXPECT_FALSE(value_or_fail(equal(p.ctx, p.formulas, left, right, p.scope)));
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

// A product of k sums against itself plus a constant d: unequal for every d other than 0, and decided in work at most
// linear in k whatever d is, 1 or the prime of the point (2^61 - 1, a difference the point cannot see): the point is
// read once, and the shared product cancels before any canonical form is read.
TEST(ProductQuestions, AProductAndItselfPlusAConstantAreFoundUnequalInLinearWorkWhateverTheConstant) {
  for (const std::string_view constant : {"1", "2305843009213693951"}) {
    std::vector<std::uint64_t> work;
    std::string table;
    for (const unsigned k : kRungs) {
      Program p;
      const ExprId left = p.read(sums("$i", k, 17));
      const ExprId right = p.read("(" + sums("$i", k, 17) + ") + " + std::string(constant));
      work.push_back(testing::work_in(p.ctx, [&] {
        EXPECT_FALSE(value_or_fail(equal(p.ctx, p.formulas, left, right, p.scope))) << constant;
        EXPECT_FALSE(value_or_fail(equal(p.ctx, p.formulas, right, left, p.scope))) << constant;
      }));
      table += std::format("k = {}: {} steps; ", k, work.back());
    }
    // over the upper half's two doublings, linear work at most quadruples (a step's worth allowed where it is none)
    EXPECT_LE(work.back(), 4 * std::max<std::uint64_t>(work[work.size() / 2], 1)) << constant << ": " << table;
  }
}

// The free variables of a canonical form, read off the polynomial: the oracle the answers are checked against.
void variablesOf(const Context &ctx, PolyId p, std::set<std::string> &out) {
  std::vector<PolyId> pending = {p};
  std::set<std::uint32_t> seen;
  while (!pending.empty()) {
    const PolyId next = pending.back();
    pending.pop_back();
    if (!seen.insert(next.value()).second) {
      continue;
    }
    for (const Term &term : ctx.terms(next)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &data = ctx.data(factor.symbol);
        if (data.kind == SymbolKind::var) {
          out.insert(ctx.text(factor.symbol));
        }
        pending.insert(pending.end(), data.args.begin(), data.args.end());
      }
    }
  }
}

// Random products of a few factors drawn from sums, differences, brackets, numbers and powers over i, j and N, and
// pairs of them: a reordering, a respelling, a shift, a changed number.
class RandomProducts {
public:
  explicit RandomProducts(std::uint32_t seed) : random_(seed) {}
  std::string product(unsigned factors) {
    std::string out;
    for (unsigned m = 0; m < factors; ++m) {
      out += (m == 0 ? "" : " * ") + pick();
    }
    return out;
  }
  std::string pick() {
    static const std::vector<std::string> pool = {
        "($i + 1)",  "($i + 17)",    "($j + 3)",     "(N - $i)",     "($i - 3)",       "(2 * $j + 1)",
        "($i + $j)", "($i * $j)",    "[$i < $j]",    "[$i == 3]",    "(1 - [$j < 2])", "N",
        "3",         "(-2)",         "($i + 1) ^ 2", "(N + $j + 5)", "(0 * $i)",       "($j - $j)",
        "[$j < N]",  "($i + 1 - 1)", "(1.5)",        "(N + 1)",      "($i + 2)",       "[2 * $i < $j + 1]"};
    return pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(random_)];
  }
  unsigned below(unsigned n) { return std::uniform_int_distribution<unsigned>(0, n - 1)(random_); }

private:
  std::mt19937 random_;
};

TEST(ProductQuestions, EveryAnswerAboutARandomProductIsTheExpandedFormsAnswer) {
  for (std::uint32_t seed = 1; seed <= 300; ++seed) {
    Program p;
    RandomProducts random(seed);
    const std::string text = random.product(1 + random.below(6));
    const ExprId e = p.read(text);
    const PolyId expanded = value_or_fail(canonical(p.ctx, p.formulas, e, p.scope));
    // reads
    std::set<std::string> expected;
    variablesOf(p.ctx, expanded, expected);
    std::set<std::string> found;
    for (const Axis &axis : value_or_fail(reads(p.ctx, p.formulas, e, p.scope))) {
      found.insert("$" + axis.name);
    }
    EXPECT_EQ(found, expected) << text;
    // zero
    EXPECT_EQ(value_or_fail(canonical_zero(p.ctx, p.formulas, e, p.scope)), p.ctx.terms(expanded).empty()) << text;
  }
}

TEST(ProductQuestions, EqualityOfRandomProductsIsTheExpandedFormsEquality) {
  for (std::uint32_t seed = 1; seed <= 300; ++seed) {
    Program p;
    RandomProducts random(seed);
    const unsigned factors = 1 + random.below(5);
    std::vector<std::string> parts;
    parts.reserve(factors);
    for (unsigned m = 0; m < factors; ++m) {
      parts.push_back(random.pick());
    }
    std::string left;
    for (const auto &part : parts) {
      left += (left.empty() ? "" : " * ") + part;
    }
    // the other side: the same factors reordered, one of them perhaps replaced
    std::vector<std::string> others = parts;
    std::shuffle(others.begin(), others.end(), std::mt19937(seed));
    if (random.below(2) == 0) {
      others[random.below(factors)] = random.pick();
    }
    std::string right;
    for (const auto &part : others) {
      right += (right.empty() ? "" : " * ") + part;
    }
    const ExprId a = p.read(left);
    const ExprId b = p.read(right);
    // the oracle: the canonical forms, compared as scalars (an index value equals its embedding)
    const PolyId x = p.ctx.to_scalar(value_or_fail(canonical(p.ctx, p.formulas, a, p.scope)));
    const PolyId y = p.ctx.to_scalar(value_or_fail(canonical(p.ctx, p.formulas, b, p.scope)));
    EXPECT_EQ(value_or_fail(equal(p.ctx, p.formulas, a, b, p.scope)), x == y) << left << " against " << right;
  }
}

// The canonical forms of a and b equal, compared as scalars (an index value equals its embedding): the oracle of
// equality.
bool expandedEqual(Program &p, ExprId a, ExprId b) {
  return p.ctx.to_scalar(value_or_fail(canonical(p.ctx, p.formulas, a, p.scope))) ==
         p.ctx.to_scalar(value_or_fail(canonical(p.ctx, p.formulas, b, p.scope)));
}

// The axes e reads and whether it is zero, against its canonical form.
void expectTheExpandedFormsReadsAndZero(Program &p, ExprId e, std::string_view text) {
  const PolyId expanded = value_or_fail(canonical(p.ctx, p.formulas, e, p.scope));
  std::set<std::string> expected;
  variablesOf(p.ctx, expanded, expected);
  std::set<std::string> found;
  for (const Axis &axis : value_or_fail(reads(p.ctx, p.formulas, e, p.scope))) {
    found.insert("$" + axis.name);
  }
  EXPECT_EQ(found, expected) << text;
  EXPECT_EQ(value_or_fail(canonical_zero(p.ctx, p.formulas, e, p.scope)), p.ctx.terms(expanded).empty()) << text;
}

// `text` with each B replaced by `bracket`.
std::string withBracket(std::string_view text, std::string_view bracket) {
  std::string out;
  for (const char c : text) {
    out += c == 'B' ? std::string(bracket) : std::string(1, c);
  }
  return out;
}

// The comparisons B stands for: at any point of the scope one of them is 1 and two are 0, so each question is asked
// both where the comparison holds and where it does not.
constexpr std::array<std::string_view, 3> kComparisons = {"[$i < $j]", "[$j < $i]", "[$i == $j]"};

// A sum of products of one comparison and weights has one weight, the sum of its summands' weights: a summand's weight
// kept as its factors is replaced by that sum, so the questions read neither the first summand's factors nor a weight
// that cancels. x, y and z are variables of the scope.
TEST(ProductQuestions, ASumOfComparisonProductsIsReadByItsWeightsSum) {
  for (const std::string_view bracket : kComparisons) {
    for (const std::string_view written :
         {"B * ($x + 3) - B * ($x + 2)", "B * $x + B - B * $x", "B * $x * $y - B * $y * $x", "B * $x + B * $y",
          "B * $x * ($y + 1) + B * $z"}) {
      Program p({"i", "j", "x", "y", "z"});
      const std::string text = withBracket(written, bracket);
      expectTheExpandedFormsReadsAndZero(p, p.read(text), text);
    }
  }
}

// Equality of such sums, in both orders: equal exactly where the canonical forms are, whichever summand's weight was
// kept as factors.
TEST(ProductQuestions, SumsOfComparisonProductsAreEqualExactlyWhenTheirExpandedFormsAreInBothOrders) {
  struct Pair {
    std::string_view left;
    std::string_view right;
  };
  for (const std::string_view bracket : kComparisons) {
    for (const auto &[written, other] :
         std::initializer_list<Pair>{{.left = "B * $x + B * $y", .right = "B * $x + B * $z"},
                                     {.left = "B * $x + B * $y", .right = "B * $y + B * $x"},
                                     {.left = "B * $x + B * $y", .right = "B * ($x + $y)"},
                                     {.left = "B * ($x + 3) - B * ($x + 2)", .right = "B"},
                                     {.left = "B * $x * $y + B * $z", .right = "B * $z + B * $y * $x"},
                                     {.left = "B * $x * $y + B * $z", .right = "B * $x * $y + B * $y"},
                                     {.left = "B * $x * ($y + 1)", .right = "B * $x * $y + B * $x"}}) {
      Program p({"i", "j", "x", "y", "z"});
      const std::string left = withBracket(written, bracket);
      const std::string right = withBracket(other, bracket);
      const ExprId a = p.read(left);
      const ExprId b = p.read(right);
      const bool expected = expandedEqual(p, a, b);
      EXPECT_EQ(value_or_fail(equal(p.ctx, p.formulas, a, b, p.scope)), expected) << left << " against " << right;
      EXPECT_EQ(value_or_fail(equal(p.ctx, p.formulas, b, a, p.scope)), expected) << right << " against " << left;
    }
  }
}

// Random sums of products of one comparison (or two) and weights, and pairs of them: the summands reordered, one
// weight replaced, two summands joined under the comparison, a summand added and taken away. Every answer is the
// expanded form's, equality in both orders.
TEST(ProductQuestions, EveryAnswerAboutARandomSumOfComparisonProductsIsTheExpandedFormsAnswer) {
  static const std::vector<std::string> brackets = {
      "[$i < $j]", "[$j < $i]", "[$i == $j]", "[$i == 2]", "[$i < $j] * [$j == 1]", "(1 - [$j < 2])"};
  static const std::vector<std::string> weights = {"$x",       "$y",        "($x + 1)", "($y - $x)", "3",
                                                   "(-2)",     "($i + $j)", "N",        "($z + 2)",  "$x * $y",
                                                   "($x + 3)", "($x + 2)",  "(-1)",     "$z"};
  for (std::uint32_t seed = 1; seed <= 400; ++seed) {
    Program p({"i", "j", "x", "y", "z"});
    std::mt19937 random(seed);
    const auto below = [&](std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(random); };
    const std::string &bracket = brackets[below(brackets.size())];
    // each summand's weight, a product of one or two of the pool's
    std::vector<std::string> summands;
    for (std::size_t m = 0, count = 2 + below(2); m < count; ++m) {
      std::string weight = weights[below(weights.size())];
      if (below(2) == 0) {
        weight += " * " + weights[below(weights.size())];
      }
      summands.push_back(weight);
    }
    const auto written = [&](const std::vector<std::string> &parts, bool difference) {
      std::string out;
      for (std::size_t m = 0; m < parts.size(); ++m) {
        out += (m == 0 ? "" : (difference && m == 1 ? " - " : " + ")) + bracket + " * " + parts[m];
      }
      return out;
    };
    const bool difference = summands.size() == 2 && below(2) == 0;
    const std::string left = written(summands, difference);
    std::string right;
    switch (seed % 4) {
    case 0: { // reordered
      std::vector<std::string> others = summands;
      std::shuffle(others.begin(), others.end(), std::mt19937(seed));
      right = written(others, false);
      break;
    }
    case 1: { // one weight replaced
      std::vector<std::string> others = summands;
      others[below(others.size())] = weights[below(weights.size())];
      right = written(others, difference);
      break;
    }
    case 2: // the first two joined under the comparison
      right = bracket + " * ((" + summands[0] + ")" + (difference ? " - (" : " + (") + summands[1] + "))";
      for (std::size_t m = 2; m < summands.size(); ++m) {
        right += " + " + bracket + " * " + summands[m];
      }
      break;
    default: // a summand added and taken away
      right = std::format("{} + {} * {} - {} * {}", left, bracket, weights[below(weights.size())], bracket,
                          weights[below(weights.size())]);
      break;
    }
    const ExprId a = p.read(left);
    const ExprId b = p.read(right);
    expectTheExpandedFormsReadsAndZero(p, a, left);
    expectTheExpandedFormsReadsAndZero(p, b, right);
    const bool expected = expandedEqual(p, a, b);
    EXPECT_EQ(value_or_fail(equal(p.ctx, p.formulas, a, b, p.scope)), expected) << left << " against " << right;
    EXPECT_EQ(value_or_fail(equal(p.ctx, p.formulas, b, a, p.scope)), expected) << right << " against " << left;
  }
}

TEST(ProductQuestions, TheSignOfKSumsIsDecidedInLinearWork) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        EXPECT_EQ(value_or_fail(nonneg(p.ctx, p.formulas, p.read(sums("$i", k, 17)), p.scope)), Tri::true_);
        EXPECT_EQ(value_or_fail(nonneg(p.ctx, p.formulas, p.read("(-1 - $j) * " + sums("$i", k, 17)), p.scope)),
                  Tri::false_);
        EXPECT_EQ(value_or_fail(nonneg(p.ctx, p.formulas, p.read("($i - 5) * " + sums("$i", k, 17)), p.scope)),
                  Tri::unknown);
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

// The sign the product's range gives: true where its low end is decided at least 0, false where its high end is
// decided below 0 (the range path, with its expanded ends): the oracle a product's sign is checked against.
Tri rangeSign(Program &p, ExprId e) {
  const std::optional<Interval> range = value_or_fail(interval(p.ctx, p.formulas, e, p.scope));
  if (!range.has_value()) {
    return Tri::unknown;
  }
  const Tri low = value_or_fail(nonneg(p.ctx, range->lo));
  if (low == Tri::true_ || range->lo == range->hi) {
    return low;
  }
  return value_or_fail(nonneg(p.ctx, range->hi)) == Tri::false_ ? Tri::false_ : Tri::unknown;
}

TEST(ProductQuestions, TheSignOfARandomProductHoldsAtItsPointsAndKeepsEveryRangeAnswer) {
  static const std::vector<std::string> pool = {"($i + 1)",     "($i + 17)",    "($j + 3)",    "(N - $i)", "($i - 3)",
                                                "(2 * $j + 1)", "($i + $j)",    "($i * $j)",   "N",        "3",
                                                "(-2)",         "($i + 1) ^ 2", "($i - $j)",   "(0 * $i)", "(-1 - $j)",
                                                "($j - 2) ^ 2", "(N - 1 - $j)", "($i - 3) ^ 3"};
  for (std::uint32_t seed = 1; seed <= 400; ++seed) {
    Program p;
    std::mt19937 random(seed);
    const unsigned factors = 1 + std::uniform_int_distribution<unsigned>(0, 4)(random);
    std::string text;
    for (unsigned m = 0; m < factors; ++m) {
      text += (m == 0 ? "" : " * ") + pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(random)];
    }
    const ExprId e = p.read(text);
    const Tri sign = value_or_fail(nonneg(p.ctx, p.formulas, e, p.scope));
    const Tri byRange = rangeSign(p, e);
    if (byRange != Tri::unknown) {
      EXPECT_EQ(sign, byRange) << text;
    }
    if (sign == Tri::unknown) {
      continue;
    }
    // the value's sign at points of the box: N at its minimum and above, i and j below N
    const PolyId value = value_or_fail(canonical(p.ctx, p.formulas, e, p.scope));
    for (const std::int64_t n : {1048576, 1048577, 1048600}) {
      for (const std::int64_t i :
           {std::int64_t{0}, std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{4}, n - 2, n - 1}) {
        for (const std::int64_t j : {std::int64_t{0}, std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, n - 1}) {
          Assignment point;
          point.set(*p.ctx.param("N"), Integer(n));
          point.set(*p.ctx.var("i"), Integer(i));
          point.set(*p.ctx.var("j"), Integer(j));
          const Rational at = value_or_fail(p.ctx.evaluate(value, point));
          EXPECT_TRUE(sign == Tri::true_ ? at.sign() >= 0 : at.sign() < 0)
              << text << " at N = " << n << ", i = " << i << ", j = " << j;
        }
      }
    }
  }
}

TEST(ProductQuestions, TheRangeOfKSumsIsFoundInLinearWorkWithItsEndsAsProducts) {
  std::string table;
  const double slope = upperSlope(
      [](Program &p, unsigned k) {
        const auto range =
            value_or_fail(factored_interval(p.ctx, p.formulas, p.read("(-1 - $j) * " + sums("$i", k, 17)), p.scope));
        ASSERT_TRUE(range.has_value());
        EXPECT_TRUE(range->lo.negative);
        EXPECT_EQ(range->lo.factors.size(), k + 1);
      },
      table);
  EXPECT_LE(slope, kLinearSlope) << table;
}

// A factored end multiplied out: the oracle's form of it.
PolyId expanded(Program &p, const FactoredEnd &end) {
  PolyId out = p.ctx.constant(Rational(end.negative ? -1 : 1));
  for (const auto &[factor, copies] : end.factors) {
    out = value_or_fail(p.ctx.mul(out, value_or_fail(p.ctx.pow(factor, static_cast<std::uint32_t>(copies)))));
  }
  return out;
}

TEST(ProductQuestions, TheFactoredRangeOfARandomProductIsItsRangeAndHoldsAtItsPoints) {
  static const std::vector<std::string> pool = {
      "($i + 1)", "($i + 17)", "($j + 3)",     "(N - $i)",     "(2 * $j + 1)",  "N",        "3",
      "(-2)",     "(-1 - $j)", "($i + 1) ^ 2", "(N - 1 - $j)", "($i * $j + 1)", "(0 * $i)", "(-3 - $i - $j)"};
  for (std::uint32_t seed = 1; seed <= 300; ++seed) {
    Program p;
    std::mt19937 random(seed);
    const unsigned factors = 1 + std::uniform_int_distribution<unsigned>(0, 4)(random);
    std::string text;
    for (unsigned m = 0; m < factors; ++m) {
      text += (m == 0 ? "" : " * ") + pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(random)];
    }
    const ExprId e = p.read(text);
    const auto factored = value_or_fail(factored_interval(p.ctx, p.formulas, e, p.scope));
    if (!factored.has_value()) {
      continue;
    }
    const PolyId lo = expanded(p, factored->lo);
    const PolyId hi = expanded(p, factored->hi);
    // the forms are the ends
    EXPECT_EQ(value_or_fail(canonical(p.ctx, p.formulas, factored->lo.form, p.scope)), lo) << text;
    EXPECT_EQ(value_or_fail(canonical(p.ctx, p.formulas, factored->hi.form, p.scope)), hi) << text;
    // the range analysis of the product, where it knows one, has the same ends
    if (const auto range = value_or_fail(interval(p.ctx, p.formulas, e, p.scope)); range.has_value()) {
      EXPECT_EQ(range->lo, lo) << text;
      EXPECT_EQ(range->hi, hi) << text;
    }
    const PolyId value = value_or_fail(canonical(p.ctx, p.formulas, e, p.scope));
    for (const std::int64_t n : {1048576, 1048590}) {
      for (const std::int64_t i : {std::int64_t{0}, std::int64_t{3}, n - 1}) {
        for (const std::int64_t j : {std::int64_t{0}, std::int64_t{5}, n - 1}) {
          Assignment point;
          point.set(*p.ctx.param("N"), Integer(n));
          point.set(*p.ctx.var("i"), Integer(i));
          point.set(*p.ctx.var("j"), Integer(j));
          const Rational at = value_or_fail(p.ctx.evaluate(value, point));
          EXPECT_LE(value_or_fail(p.ctx.evaluate(lo, point)), at) << text;
          EXPECT_LE(at, value_or_fail(p.ctx.evaluate(hi, point))) << text;
        }
      }
    }
  }
}

// Random sums of products that share factors, beside factors that are no ordinary polynomial: the axes the
// shared-factor reading finds are the canonical form's.
TEST(ProductQuestions, TheAxesOfARandomSumOfProductsSharingFactorsAreTheExpandedFormsAxes) {
  static const std::vector<std::string> others = {
      "(-1)^$j", "(-1)^($i + $j)", "2.0^$i",    "2.0^(-$j)", "[$i < $j]",         "[$j == 0]",      "(1 - [$i < 2])",
      "1",       "(-3)",           "($j - $j)", "exp($i)",   "(-1)^$i * (-1)^$i", "(1 / ($j + 3))", "(1 / $j)"};
  for (std::uint32_t seed = 1; seed <= 300; ++seed) {
    Program p;
    RandomProducts random(seed);
    const std::string shared = random.product(1 + random.below(4));
    std::string text;
    const unsigned summands = 1 + random.below(3);
    for (unsigned s = 0; s < summands; ++s) {
      std::string own;
      for (unsigned m = random.below(3); m-- > 0;) {
        own += others[random.below(others.size())];
        own += " * ";
      }
      text += s == 0 ? "" : (random.below(2) == 0 ? " + " : " - ");
      text += own;
      text += shared;
    }
    expectTheExpandedFormsReadsAndZero(p, p.read(text), text);
  }
}

// The range of a random product of distinct factors of every sign, over variables of Range 8: the ends are the least
// and the greatest product of the factors' own ends (the corners), whatever the factors' order.
TEST(ProductQuestions, TheRangeOfARandomProductIsItsCornersExtremes) {
  static const std::vector<std::string> pool = {"($i + 1)", "($i - 3)",  "(2 - $j)",      "(-1)^$j", "($j - 9)",
                                                "(-2)",     "[$i < $j]", "($i + $j - 7)", "3",       "(0 - $i - 1)"};
  for (std::uint32_t seed = 1; seed <= 200; ++seed) {
    Context ctx;
    Formulas formulas;
    const PolyId eight = ctx.constant(Rational(8));
    const Scope scope(
        std::vector<Scope::Variable>{{.name = "i", .extents = {eight}}, {.name = "j", .extents = {eight}}});
    std::mt19937 random(seed);
    std::vector<std::string> factors = pool;
    std::shuffle(factors.begin(), factors.end(), random);
    factors.resize(2 + (seed % 4));
    std::string text;
    std::vector<std::pair<Rational, Rational>> ends;
    for (const auto &factor : factors) {
      text += (text.empty() ? "" : " * ") + factor;
      const auto range = value_or_fail(interval(ctx, formulas, value_or_fail(parse_formula(formulas, factor)), scope));
      ASSERT_TRUE(range) << factor;
      const std::optional<Rational> low = ctx.constant_value(range->lo);
      const std::optional<Rational> high = ctx.constant_value(range->hi);
      ASSERT_TRUE(low && high) << factor;
      ends.emplace_back(*low, *high);
    }
    std::optional<Rational> least;
    std::optional<Rational> greatest;
    for (std::uint32_t corner = 0; corner < (1U << ends.size()); ++corner) {
      Rational value(1);
      for (std::size_t f = 0; f < ends.size(); ++f) {
        value = value * (((corner >> f) & 1U) != 0 ? ends[f].second : ends[f].first);
      }
      least = !least || value < *least ? value : *least;
      greatest = !greatest || value > *greatest ? value : *greatest;
    }
    const auto range = value_or_fail(interval(ctx, formulas, value_or_fail(parse_formula(formulas, text)), scope));
    ASSERT_TRUE(range) << text;
    ASSERT_TRUE(least && greatest) << text;
    EXPECT_EQ(ctx.constant_value(range->lo), least) << text;
    EXPECT_EQ(ctx.constant_value(range->hi), greatest) << text;
  }
}

} // namespace
} // namespace marble::math
