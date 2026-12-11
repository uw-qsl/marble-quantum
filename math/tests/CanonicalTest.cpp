// Canonical forms, formula equality and reads.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <format>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../lib/ProductFactors.h"
#include "FormulaFixture.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
using Canonicals = testing::FormulaFixture;

// Formula equality holds the ring laws, index and scalar, the embedding lemma, the definitions, and the tuple law.
TEST_F(Canonicals, EqualityHoldsTheLawsOfRedesign9) {
  EXPECT_TRUE(same("$x * ($y + 2)", "2 * $x + $x * $y"));
  EXPECT_TRUE(same("$x + $y", "$y + $x"));
  EXPECT_TRUE(same("$x mod N", "$x - N * ($x div N)"));
  EXPECT_TRUE(same("$x xor $y", "$x + $y - 2 * ($x & $y)"));
  EXPECT_TRUE(same("[($x, $y) == (1, 2)]", "[$x == 1 and $y == 2]"));
  EXPECT_TRUE(same("[$x != $y]", "1 - [$y == $x]"));
  EXPECT_TRUE(same("[$x <= $y]", "1 - [$y < $x]"));
  EXPECT_TRUE(same("[$x <= $y]", "[$x < $y + 1]")); // integers
  EXPECT_TRUE(same("[2 * $x == 2 * $y]", "[$y == $x]"));
  EXPECT_TRUE(same("0.25 * $x", "$x / 4"));
  EXPECT_TRUE(same("if $x == 1 then @c else 2", "[$x == 1] * @c + (1 - [$x == 1]) * 2"));
  EXPECT_FALSE(same("$x", "$y"));
}

// The totality traps: identities that the conventions break are not equalities.
TEST_F(Canonicals, EqualityKeepsTheTotalityConventions) {
  EXPECT_FALSE(same("$x / @c * @c", "$x"));                  // c may be 0, and s/0 = 0
  EXPECT_TRUE(same("$x / 2 * 2", "$x"));                     // 2 is not 0
  EXPECT_FALSE(same("2 ^ ($x + $y)", "2 ^ $x * 2 ^ $y"));    // an index power is 0 below 0: 2^(1 - 1) = 1, 2^1 2^-1 = 0
  EXPECT_FALSE(same("@c ^ ($x + $y)", "@c ^ $x * @c ^ $y")); // a scalar base may be 0: 0^(1 - 1) = 1, 0^1 0^-1 = 0
  EXPECT_FALSE(same("2 ^ ($x - 1)", "2 ^ $x / 2"));
  EXPECT_TRUE(same("2 ^ (n + 1)", "2 * 2 ^ n")); // a parameter's exponent is >= 0: powers merge there
}

// The identities added to formula equality: the linearity of finite sums,
// (-1)^(a + b) and phase(a + b, m) as products, exp(s1 + s2) as one.
TEST_F(Canonicals, TheAmendedIdentities) {
  EXPECT_TRUE(same("sum $k : Range N. $x * $k", "$x * (sum $k : Range N. $k)"));
  EXPECT_TRUE(same("sum $k : Range N. ($k + $x)", "(sum $k : Range N. $k) + N * $x"));
  EXPECT_TRUE(same("sum $k : Range N. sum $j : Range N. $j * $k", "(sum $k : Range N. $k) * (sum $j : Range N. $j)"));
  EXPECT_TRUE(same("(-1) ^ ($x + $y)", "(-1) ^ $x * (-1) ^ $y"));
  EXPECT_TRUE(same("(-1) ^ (2 * $x + 1)", "-1"));
  EXPECT_TRUE(same("(-1) ^ $x * (-1) ^ $x", "1"));
  EXPECT_TRUE(same("phase($x + $y, N)", "phase($x, N) * phase($y, N)"));
  EXPECT_TRUE(same("phase($x + $y, 0)", "1"));
  EXPECT_TRUE(same("exp(@c + $x)", "exp(@c) * exp($x)"));
  EXPECT_TRUE(same("exp($x) * exp($x)", "exp(2 * $x)"));
}

// A power of a sign is reduced as the product of its copies is: ((-1)^N)^2 must equal (-1)^N · (-1)^N, which is 1,
// so a scale of 1 does not depend on the order of the rules.
TEST_F(Canonicals, APowerOfASignIsTheProductOfItsCopies) {
  EXPECT_EQ(canon("((-1) ^ N) ^ 2"), "1");
  EXPECT_EQ(canon("((-1) ^ $x) ^ 2"), "1");
  EXPECT_EQ(canon("((-1) ^ ($x + N)) ^ 4"), "1");
  EXPECT_EQ(canon("((-1) ^ N) ^ 3"), canon("(-1) ^ N"));
  EXPECT_TRUE(same("((-1) ^ N) ^ 2 * $x", "$x"));
  EXPECT_TRUE(same("((-1) ^ N) ^ 2", "(-1) ^ N * (-1) ^ N"));
  EXPECT_TRUE(same("((-1) ^ $x) ^ 5", "(-1) ^ $x"));
  EXPECT_EQ(canon("(2 ^ N) ^ 2"), canon("2 ^ N * 2 ^ N")); // a power that is no sign: merged as its product is
  EXPECT_FALSE(same("((-1) ^ N) ^ 2", "(-1) ^ N"));
}

// And those it must not hold: each fails somewhere under the conventions.
TEST_F(Canonicals, TheNonIdentities) {
  EXPECT_FALSE(same("$x / @c * @c", "$x"));                  // @c may be 0
  EXPECT_FALSE(same("2 ^ ($x - $y)", "2 ^ $x * 2 ^ (-$y)")); // an index power of a base other than ±1
  EXPECT_FALSE(same("log(@c * @h)", "log(@c) + log(@h)"));
  EXPECT_FALSE(same("sqrt(@c * @h)", "sqrt(@c) * sqrt(@h)"));
  EXPECT_FALSE(same("conj(sqrt(@c))", "sqrt(conj(@c))")); // not on the negative reals
  EXPECT_FALSE(same("conj(log(@c))", "log(conj(@c))"));
  // A prime's power can be a fraction where its coefficient makes the term an integer: 2^((n - 1)(N - 1)) is
  // 2 * 2^(nN - n - N), whose power is 1/2 at n = N = 1, where V mod 2 is 1, (-1)^V is -1 and [V < 2n] is 1 (
  // integrality read off the stored coefficients).
  EXPECT_FALSE(same("2 ^ ((n - 1) * (N - 1)) mod 2", "0"));
  EXPECT_FALSE(same("(-1) ^ (2 ^ ((n - 1) * (N - 1)))", "1"));
  EXPECT_FALSE(same("[2 ^ ((n - 1) * (N - 1)) < 2 * n]", "1 - [2 * n - 2 < 2 ^ ((n - 1) * (N - 1))]"));
}

// The scalar atoms with their exact values, and the identities that hold with 1/0 = 0.
TEST_F(Canonicals, ScalarAtoms) {
  EXPECT_EQ(canon("exp(0) + log(1) + sqrt(0) + log(0)"), "1");
  EXPECT_TRUE(same("im * im", "-1"));
  EXPECT_TRUE(same("log(-1)", "im * pi"));
  EXPECT_TRUE(same("sqrt(-1)", "im"));
  EXPECT_TRUE(same("conj(im * @c + 2)", "-im * conj(@c) + 2"));
  EXPECT_TRUE(same("conj(conj(@c))", "@c"));
  EXPECT_TRUE(same("conj($x * exp(im * $y))", "$x * exp(-im * $y)"));
  EXPECT_FALSE(same("conj(log(@c))", "log(conj(@c))")); // not on the branch cut
  EXPECT_TRUE(same("[$x == $y] * [$x == $y]", "[$x == $y]"));
  EXPECT_TRUE(same("1 / (1 / @c)", "@c"));
  EXPECT_TRUE(same("1 / (@c * $x)", "(1 / @c) * (1 / $x)"));
  EXPECT_TRUE(same("1 / 2 ^ n", "0.5 ^ n")); // (1/2)^k and 0.5^k are 2^-k
  EXPECT_TRUE(same("(-1.5) ^ n", "(-1) ^ n * 3 ^ n / 2 ^ n"));
  EXPECT_FALSE(same("1 / 2 ^ n", "2 ^ -n")); // the index power 2^-n is 0 for n >= 1
  EXPECT_TRUE(same("@c ^ -2", "1 / (@c * @c)"));
  EXPECT_TRUE(same("phase($x, 0)", "1")); // exp(2 pi im x / 0) = exp(0)
}

// Brackets that range analysis proves under the scope are 1 or 0 ([x ∈ σ] = 1 for an axis x of σ).
TEST_F(Canonicals, BracketsProvedByRangeAnalysis) {
  EXPECT_EQ(canon("[$x < N]"), "1");
  EXPECT_EQ(canon("[$x >= 0]"), "1");
  EXPECT_EQ(canon("[$x == N]"), "0");
  EXPECT_EQ(canon("[$t == 5]"), "0");
  EXPECT_EQ(canon("sum $k : Range N. [$k < N] * $k"), canon("sum $k : Range N. $k"));
  EXPECT_NE(canon("[$x < $y]"), "1");
  // Without the scope, an atom: [x - N < 0] = 1 - [N - x - 1 < 0], its leading coefficient positive.
  EXPECT_EQ(ctx.text(value_or_fail(canonical(ctx, formulas, read("[$x < N]")))), "-lt(N - $x - 1) + 1");
}

// A bracket proved on a subformula under two binders reads it under each: the divisor (1 + [$k < 1]) div 1 is 2 under
// Range 1 and reads $k under Range 2, so the sums are 1 and 3, and [4 < 4] is 0, in either order and whichever is
// asked first.
TEST_F(Canonicals, ABracketOnASubformulaUnderTwoBindersReadsItUnderEach) {
  const std::string_view first = "(sum $k : Range 1. 2 div ((1 + [$k < 1]) div 1))";
  const std::string_view second = "(sum $k : Range 2. 2 div ((1 + [$k < 1]) div 1))";
  const std::array either = {std::format("{} + {}", first, second), std::format("{} + {}", second, first)};
  for (const std::string &sums : either) {
    EXPECT_FALSE(same(std::format("[{} < 4]", sums), "1")) << sums;
    EXPECT_TRUE(same(std::format("[{} < 5]", sums), std::format("[{} < 5]", either[1]))) << sums;
  }
  EXPECT_EQ(canon(std::format("[{} < 4]", either[0])), canon(std::format("[{} < 4]", either[1])));
}

// A formula reads the axes free in its canonical form (the fault reads-syntactic).
TEST_F(Canonicals, ReadsComeFromCanonicalForms) {
  EXPECT_TRUE(value_or_fail(reads(ctx, formulas, read("$x - $x + 2"), scope)).empty());
  EXPECT_EQ(value_or_fail(reading(ctx, formulas, read("$x - $x + 2"), "x", "y", scope)), Reading::closed);
  EXPECT_EQ(value_or_fail(reading(ctx, formulas, read("[$x == $y]"), "x", "y", scope)), Reading::mixed);
  EXPECT_EQ(value_or_fail(reading(ctx, formulas, read("2 * $x + $t"), "x", "y", scope)), Reading::row_only);
  EXPECT_EQ(value_or_fail(reading(ctx, formulas, read("sum $k : Range N. [$k == $y]"), "x", "y", scope)),
            Reading::column_only);
  const std::vector<Axis> axes = value_or_fail(reads(ctx, formulas, read("$x.2 * $y + $x.1"), scope));
  ASSERT_EQ(axes.size(), 3U);
  EXPECT_EQ(axes[0], (Axis{.name = "x", .path = {1}}));
}

// The free variables of a polynomial as reads defines them (Canonical.h): a variable not bound, read in a term or in an
// opaque atom's arguments. The reference a fast reading is compared with, walked here on the Context's public view.
std::set<std::string> free_variables_of(const Context &ctx, PolyId p) {
  std::set<std::string> out;
  std::vector<PolyId> pending = {p};
  while (!pending.empty()) {
    const PolyId at = pending.back();
    pending.pop_back();
    for (const Term &term : ctx.terms(at)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &symbol = ctx.data(factor.symbol);
        if (symbol.kind == SymbolKind::var && !symbol.name.empty() && !std::isdigit(symbol.name.front())) {
          out.insert(symbol.name); // a bound variable is named by its de Bruijn index
        } else if (symbol.kind == SymbolKind::opaque) {
          pending.insert(pending.end(), symbol.args.begin(), symbol.args.end());
        }
      }
    }
  }
  return out;
}

// A product read off groups of factors that share nothing (FactoredReads.h, independent_factors) reads what its
// canonical form reads and is zero exactly where it is, for products whose factors share a symbol, a sign, im, an
// inverse and the atom it inverts, a power's base or exp atoms, and for products of factors that share none, against
// the canonical form multiplied out.
TEST_F(Canonicals, AProductOfFactorsReadsWhatItsCanonicalFormReads) {
  const std::vector<std::string> pool = {"[$x == 0] + [$x == 1]",
                                         "[$y == 2] - [$y < 1]",
                                         "$x + 1",
                                         "$y * $y + 2",
                                         "[$t == 1]",
                                         "(-1) ^ $x + [$y == 0]",
                                         "(-1) ^ $x - [$y == 0]",
                                         "im + $z",
                                         "im - $z",
                                         "1 / ($x + 1)",
                                         "N ^ $t + $y",
                                         "N + [$z == 1]",
                                         "2 ^ n + $t",
                                         "2 ^ (n + 1) - [$y == 1]",
                                         "exp(1) + [$z == 0]",
                                         "exp(-1) - [$t == 2]",
                                         "@c + $t",
                                         "@c - $t",
                                         "[$t < 3]",
                                         "[$x == 0] - [$x == 0]",
                                         "[$q == 1] + 3",
                                         "$x - $x + 2",
                                         "[$x == $y] + [$z < 2]"};
  std::mt19937 random(20261206); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uniform_int_distribution<std::size_t> pick(0, pool.size() - 1);
  std::uniform_int_distribution<int> width(2, 4);
  for (int round = 0; round < 400; ++round) {
    std::string product;
    for (int f = width(random); f > 0; --f) {
      product += (product.empty() ? "(" : " * (") + pool[pick(random)] + ")";
    }
    SCOPED_TRACE(product);
    const ExprId e = read(product);
    const PolyId reference = value_or_fail(canonical(ctx, formulas, e, scope));
    std::set<std::string> found;
    for (const Axis &axis : value_or_fail(reads(ctx, formulas, e, scope))) {
      found.insert(axis.name);
    }
    EXPECT_EQ(found, free_variables_of(ctx, reference));
    EXPECT_EQ(value_or_fail(canonical_zero(ctx, formulas, e, scope)), ctx.terms(reference).empty());
  }
}

// A product of factors that share no symbol is read off its factors: two sums of k brackets over x and y read both and
// are not zero, in work linear in k, where their canonical form multiplies out k^2 terms; and three such sums, k^3.
TEST_F(Canonicals, AProductOfFactorsThatShareNothingIsReadInWorkLinearInThem) {
  for (const std::size_t width : {2, 3}) {
    SCOPED_TRACE(width);
    const auto product = [&](Formulas &arena, std::uint64_t k) {
      std::string text;
      constexpr std::array<std::string_view, 3> kVariables = {"x", "y", "z"};
      for (std::size_t v = 0; v < width; ++v) {
        std::string sum;
        for (std::uint64_t a = 0; a < k; ++a) {
          sum += std::format("{}[${} == {}]", sum.empty() ? "" : " + ", kVariables[v], a);
        }
        text += (text.empty() ? "(" : " * (") + sum + ")";
      }
      return value_or_fail(parse_formula(arena, text));
    };
    const auto over = [](Context &context, std::uint64_t k) {
      const PolyId extent = testing::read(context, std::to_string(k));
      return Scope(
          {{.name = "x", .extents = {extent}}, {.name = "y", .extents = {extent}}, {.name = "z", .extents = {extent}}});
    };
    const auto readsOf = [&](Context &context, std::uint64_t k) {
      Formulas arena;
      const ExprId e = product(arena, k);
      const Scope within = over(context, k);
      return testing::work_in(context,
                              [&] { EXPECT_EQ(value_or_fail(reads(context, arena, e, within)).size(), width); });
    };
    const auto zero = [&](Context &context, std::uint64_t k) {
      Formulas arena;
      const ExprId e = product(arena, k);
      const Scope within = over(context, k);
      return testing::work_in(context, [&] { EXPECT_FALSE(value_or_fail(canonical_zero(context, arena, e, within))); });
    };
    EXPECT_LT(testing::growth(readsOf, 32), testing::kLinear);
    EXPECT_LT(testing::growth(zero, 32), testing::kLinear);
  }
}

TEST_F(Canonicals, EqualityKeepsPermutedProductsFactored) {
  EXPECT_TRUE(same("[$x.1 == $y] * ($t + 1) * ($t + 2)", "($t + 2) * ($t + 1) * [$x.1 == $y]"));
  EXPECT_FALSE(same("($t + 1) * ($t + 2) * ($t + 2)", "($t + 2) * ($t + 1) * ($t + 1)"));
  EXPECT_TRUE(same("($t + 1) * ($t + 2)", "$t ^ 2 + 3 * $t + 2"));
}

// A product compared with a number its factors' ranges put it past is decided by those ranges: (t + 1)···(t + k) on
// t in [0, 3) is at least k! everywhere, so it is neither 1 nor 0, at a cost linear in k (its canonical product would
// multiply the k sums out). A product that is the number still is (by its canonical form), and so is one whose
// factors' ranges reach the number.
TEST_F(Canonicals, AProductPastANumberByItsFactorsRangesIsNotThatNumber) {
  EXPECT_FALSE(same("($t + 1) * ($t + 2)", "1"));
  EXPECT_FALSE(same("1", "($t + 2) * ($t + 1)"));
  EXPECT_FALSE(same("($t + 1) * ($t + 2) * ($t + 3)", "0"));
  EXPECT_FALSE(same("($t + 2) * ($t + 3)", "5"));
  EXPECT_FALSE(same("($t + 1) * ($t + 1)", "1")); // ranges reach 1 at t = 0: decided by the canonical form
  EXPECT_TRUE(same("($t - $t + 1) * ($t - $t + 1)", "1"));
  const auto products = [](Context &context, std::uint64_t count) {
    Formulas arena;
    const auto three = testing::read(context, "3");
    const Scope over({{.name = "t", .extents = {three}}});
    std::string product = "($t + 1)";
    for (std::uint64_t m = 2; m <= count; ++m) {
      product += std::format(" * ($t + {})", m);
    }
    const ExprId e = value_or_fail(parse_formula(arena, product));
    const ExprId one = value_or_fail(parse_formula(arena, "1"));
    return testing::work_in(context, [&] { EXPECT_FALSE(value_or_fail(equal(context, arena, e, one, over))); });
  };
  EXPECT_LT(testing::growth(products, 256), testing::kLinear);
}

// Products with the same factors, grouped or ordered otherwise, are equal by those factors (the factors view), at a
// cost linear in their number, where their canonical products would multiply the sums out.
TEST_F(Canonicals, ProductsOfTheSameFactorsAreEqualByThoseFactors) {
  EXPECT_TRUE(same("(($t + 1) * ($t + 2)) * [$x == $y]", "[$x == $y] * ($t + 2) * ($t + 1)"));
  EXPECT_TRUE(same("-($t + 1) * ($t + 2)", "($t + 2) * ($t + 1) * -1"));
  EXPECT_FALSE(same("($t + 1) * ($t + 2) * ($t + 2)", "(($t + 2) * ($t + 1)) * ($t + 1)"));
  EXPECT_TRUE(same("($x + 1) * ($x + 2) * ($x + 3)", "(($x + 3) * (($x + 2) * ($x + 1)))"));
  const auto regrouped = [](Context &context, std::uint64_t count) {
    Formulas arena;
    const auto five = testing::read(context, "5");
    const Scope over({{.name = "x", .extents = {five}}});
    std::string flat = "($x + 1)";
    std::string nested = std::format("($x + {})", count);
    for (std::uint64_t m = 2; m <= count; ++m) {
      flat += std::format(" * ($x + {})", m);
    }
    for (std::uint64_t m = count - 1; m >= 2; m -= 2) { // pairs, in the reverse order
      nested += std::format(" * (($x + {}) * ($x + {}))", m, m - 1);
    }
    if (count % 2 == 0) {
      nested += " * ($x + 1)";
    }
    const ExprId a = value_or_fail(parse_formula(arena, flat));
    const ExprId b = value_or_fail(parse_formula(arena, nested));
    return testing::work_in(context, [&] { EXPECT_TRUE(value_or_fail(equal(context, arena, a, b, over))); });
  };
  EXPECT_LT(testing::growth(regrouped, 256), testing::kLinear);
}

// A zero-branch conditional preserves sharing around the repeated multiplication.
TEST_F(Canonicals, CountsFactorsOfASharedProductByTheirMultiplicity) {
  const ExprId positive = read("[$t >= 0]");
  const ExprId zero = read("0");
  const ExprId one = read("1");
  const auto multiply = [&](ExprId a, ExprId b) {
    return value_or_fail(formula(formulas, Formula{.op = FormulaOp::mul, .args = {a, b}}));
  };
  const auto duplicate = [&](ExprId value) {
    return value_or_fail(
        formula(formulas, Formula{.op = FormulaOp::conditional, .args = {positive, multiply(value, value), zero}}));
  };
  const ExprId first = read("$t + 2");
  const ExprId second = read("$t + 3");
  ExprId left = multiply(first, second);
  ExprId right = multiply(second, first);
  std::vector<std::uint64_t> workByDepth;
  std::vector<std::size_t> slotsByDepth;
  for (int depth = 1; depth <= 64; ++depth) {
    left = duplicate(left);
    right = duplicate(right);
    if (depth < 4 || !std::has_single_bit(static_cast<unsigned>(depth))) {
      continue;
    }
    SCOPED_TRACE(depth);
    ctx.settle_work();
    const auto work = testing::work_in(ctx, [&] {
      EXPECT_TRUE(value_or_fail(equal(ctx, formulas, left, right, scope)));
      EXPECT_FALSE(value_or_fail(equal(ctx, formulas, left, one, scope)));
      ctx.settle_work();
    });
    workByDepth.push_back(work);
    std::size_t slots = 0;
    EXPECT_TRUE(detail::count_product_factors(ctx, formulas, left, nullptr, &slots).has_value());
    EXPECT_TRUE(detail::count_product_factors(ctx, formulas, right, nullptr, &slots).has_value());
    slotsByDepth.push_back(slots);
  }
  // The three equally spaced log-depth samples in the upper half give this
  // slope. The midpoint has zero weight in the least-squares fit.
  const auto upperSlope = [](const auto &samples) {
    const auto middle = samples.size() / 2;
    const auto ratio = static_cast<double>(samples.back()) / static_cast<double>(samples[middle]);
    return std::log2(ratio) / static_cast<double>(samples.size() - 1 - middle);
  };
  EXPECT_GT(workByDepth[workByDepth.size() / 2], 0U);
  EXPECT_GT(slotsByDepth[slotsByDepth.size() / 2], 0U);
  EXPECT_LT(upperSlope(workByDepth), std::log2(testing::kLinear));
  EXPECT_LT(upperSlope(slotsByDepth), std::log2(testing::kLinear));
}

// An Index power at a negative exponent is its convention, 0, as s / 0 = 0, which the obligations refuse to reach
// the number power is the fraction 1/c^-X (Σ_{j<5} 4·2^(2 − j) is 28 at a position and 31 at a Value),
// and a geometric sum over an exponent at least 0 throughout closes.
// An answer does not depend on what was asked before it: each question asked alone in a fresh program gives the answer
// it gives asked first, last, between the others and in random orders (one fresh program a sequence, all in one
// process).
TEST(CanonicalForms, AnAnswerDoesNotDependOnTheQuestionsAskedBefore) {
  const std::vector<std::pair<std::string_view, std::string_view>> questions = {
      {"($t + 1) * (1 / ($t + 1))", "1"},
      {"$x * ($y + 2)", "2 * $x + $x * $y"},
      {"$x / 2 * 2", "$x"},
      {"($t + 1) * ($t + 2)", "$t ^ 2 + 3 * $t + 2"},
      {"($t + 1) * ($t + 2)", "1"},
      {"1", "($t + 2) * ($t + 1)"},
      {"($t + 1) * ($t + 2) * ($t + 3)", "0"},
      {"($t + 2) * ($t + 3)", "5"},
      {"($t - $t + 1) * ($t - $t + 1)", "1"},
      {"($t + 1) * ($t + 1)", "1"},
      {"[$x <= $y]", "1 - [$y < $x]"},
      {"(-1) ^ ($x + $y)", "(-1) ^ $x * (-1) ^ $y"},
      {"sum $k : Range N. ($k + $x)", "(sum $k : Range N. $k) + N * $x"},
      {"2 ^ ($x - 1)", "2 ^ $x / 2"},
      {"1 / ($x + 1) * ($x + 1)", "1"},
      {"($t + 2) / ($t + 2)", "1"},
  };
  // The answers to `order`'s questions, asked in that order in one fresh program.
  const auto answers = [&](const std::vector<std::size_t> &order) {
    Context ctx{testing::domain_of("d >= 1, n >= 1, N >= 1")};
    Formulas formulas;
    const PolyId n = ctx.symbol(*ctx.param("N"));
    const Scope scope({{.name = "t", .extents = {ctx.constant(Rational(3))}},
                       {.name = "x", .extents = {n}},
                       {.name = "y", .extents = {n}}});
    std::vector<bool> out(questions.size());
    for (const std::size_t k : order) {
      const ExprId a = value_or_fail(parse_formula(formulas, questions[k].first));
      const ExprId b = value_or_fail(parse_formula(formulas, questions[k].second));
      out[k] = value_or_fail(equal(ctx, formulas, a, b, scope));
    }
    return out;
  };
  std::vector<bool> alone(questions.size());
  for (std::size_t k = 0; k < questions.size(); ++k) {
    alone[k] = answers({k})[k];
  }
  std::vector<std::size_t> order(questions.size());
  std::ranges::iota(order, std::size_t{0});
  std::vector<std::vector<std::size_t>> orders = {order, {order.rbegin(), order.rend()}};
  std::mt19937 shuffle(20261130); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int round = 0; round < 8; ++round) {
    std::ranges::shuffle(order, shuffle);
    orders.push_back(order);
  }
  for (const auto &sequence : orders) {
    const std::vector<bool> got = answers(sequence);
    for (std::size_t k = 0; k < questions.size(); ++k) {
      EXPECT_EQ(got[k], alone[k]) << questions[k].first << " = " << questions[k].second << " at position "
                                  << std::ranges::find(sequence, k) - sequence.begin();
    }
  }
}

TEST_F(Canonicals, AGeometricSumOfANumberPowerHasItsFractions) {
  const Assignment none;
  const PolyId integer = value_or_fail(canonical(ctx, formulas, read("sum $j : Range 5. 4 * 2^(2 - $j)"), scope));
  EXPECT_EQ(value_or_fail(ctx.evaluate(integer, none)), Rational(28));
  for (const char *text : {"sum $j : Range 5. 4 * 2.0^(2 - $j)", "sum $j : Range 5. 4 * (1/2)^($j - 2)",
                           "sum $j : Range 5. 4 * 0.5^($j - 2)", "sum $j : Range 5. 4 / 2.0^($j - 2)"}) {
    EXPECT_EQ(value_or_fail(ctx.evaluate(value_or_fail(canonical(ctx, formulas, read(text), scope)), none)),
              Rational(31))
        << text; // 16 + 8 + 4 + 2 + 1
  }
  EXPECT_TRUE(same("sum $k : Range n. 2^($k + 1)", "2^(n + 1) - 2")); // X at least 0 throughout: closed
  const PolyId sum = value_or_fail(canonical(ctx, formulas, read("sum $k : Range n. 2 * 2.0^($k - 1)"), scope));
  const PolyId half = value_or_fail(canonical(ctx, formulas, read("sum $k : Range n. 2.0^($k - 1)"), scope));
  const SymbolId n = value_or_fail(ctx.param("n"));
  for (std::int64_t v = 1; v <= 6; ++v) { // the fixture's domain: n >= 1
    Assignment at;
    at.set(n, Integer(v));
    const Rational all(power2(static_cast<std::uint64_t>(v)) - Integer(1)); // Σ_{k<v} 2^k
    EXPECT_EQ(value_or_fail(ctx.evaluate(sum, at)), all) << v;
    EXPECT_EQ(value_or_fail(ctx.evaluate(half, at)), all * *Rational::fraction(Integer(1), Integer(2))) << v;
  }
}

// A sum's extents are sizes on the domain: sum $k : Range (n - 5). 1 is n - 5 where n - 5 >= 1 is decided,
// and stays a sum where it is not, since n - 5 < 1 makes Range (n - 5) no type; 2^(n - 5) likewise.
TEST(CanonicalForms, ExtentsAreSizesOnTheDomain) {
  Formulas formulas;
  Context wide;
  Context narrow(testing::domain_of("n >= 6"));
  for (const auto &[extent, size] : {std::pair{"n - 5", "n - 5"}, std::pair{"2 ^ (n - 5)", "2^(n - 5)"}}) {
    const ExprId sum = value_or_fail(parse_formula(formulas, std::format("sum $k : Range ({}). 1", extent)));
    EXPECT_NE(wide.text(value_or_fail(canonical(wide, formulas, sum))), size) << extent;
    EXPECT_EQ(narrow.text(value_or_fail(canonical(narrow, formulas, sum))), size) << extent;
  }
  // A size the decider cannot prove is a sum still, not a refusal: (n - 1)^2 + (m - 1)^2 + 1.
  const ExprId sum = value_or_fail(parse_formula(formulas, "sum $k : Range (n * n - 2 * n + m * m - 2 * m + 3). $k"));
  EXPECT_TRUE(canonical(wide, formulas, sum).has_value());
  // An extent below 1 on the whole domain is no Range, refused as a scope's is (Range (1 - n) was taken).
  Context positive(testing::domain_of("n >= 1"));
  const ExprId empty = value_or_fail(parse_formula(formulas, "sum $k : Range (1 - n). $k"));
  const std::expected<PolyId, Error> refused = canonical(positive, formulas, empty);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().code, ErrorCode::misuse) << refused.error().message;
}

// A range that cannot be decided leaves a bracket unproved; it does not refuse the canonical form ($x in Range m on a
// domain without m >= 1: the power's exponent m - 1 is not decided nonnegative).
TEST(CanonicalForms, AnUndecidedRangeLeavesTheBracket) {
  Context ctx(testing::domain_of("n >= 1"));
  Formulas formulas;
  const Scope scope({{.name = "x", .extents = {ctx.symbol(*ctx.param("m"))}}});
  const ExprId bracket = value_or_fail(parse_formula(formulas, "[n ^ $x < 5]"));
  EXPECT_EQ(ctx.text(value_or_fail(canonical(ctx, formulas, bracket, scope))), "lt(pow(n, $x) - 5)");
}

// No canonical form depends on a budget unless it is refused: a decision a budget cuts short refuses,
// and the decider's own constants, not its budget, choose its methods.
TEST(CanonicalForms, ABudgetChangesNoForm) {
  Formulas formulas;
  const ExprId a = value_or_fail(parse_formula(formulas, "2 ^ (n * n - 3 * n + 3)"));
  const ExprId b = value_or_fail(parse_formula(formulas, "2 * 2 ^ (n * n - 3 * n + 2)"));
  // An exponent only step 5 decides at least 0: a quadratic one step 5c decides, a cubic it does not.
  const ExprId cubic = value_or_fail(parse_formula(formulas, "2 ^ (n * n * n - 2 * n * n + 1)"));
  Context small(Domain(), Budget{.decider_degree = 1});
  const std::expected<PolyId, Error> limited = canonical(small, formulas, cubic);
  ASSERT_FALSE(limited.has_value());
  EXPECT_EQ(limited.error().code, ErrorCode::budget_exceeded);
  Context ctx;
  EXPECT_TRUE(value_or_fail(equal(ctx, formulas, a, b)));
  // A bracket the decider decides without step 5 is the same under any degree budget: a memoized
  // bracket form keeps its decided 0, and the power bounds' split is capped by kMaxSplitDegree, not by the degree
  // budget.
  const ExprId bracket = value_or_fail(parse_formula(formulas, "[2 ^ (n * n + 3) < 8 * n * n + 8]"));
  Context limited_bracket(Domain(), Budget{.decider_degree = 1});
  EXPECT_EQ(limited_bracket.text(value_or_fail(canonical(limited_bracket, formulas, bracket))), "0");
  EXPECT_EQ(ctx.text(value_or_fail(canonical(ctx, formulas, bracket))), "0");
}

// No canonical form depends on the work spent before it was asked: a sum Faulhaber's formula closes is closed whatever
// came first, or refused where the budget cannot hold it, never left open for want of the work left, which a memo
// would then keep as the form of the formula (the same question asked after other work, and with room).
TEST(CanonicalForms, NoFormDependsOnTheWorkSpentBefore) {
  Formulas formulas;
  const ExprId sum = value_or_fail(parse_formula(formulas, "sum $k : Range N. ($k^128 + $k) div 2"));
  const Budget budget{.compilation_steps = 1'000};
  Context fresh(testing::domain_of("N >= 1"), budget);
  const std::string closed = fresh.text(value_or_fail(canonical(fresh, formulas, sum)));
  EXPECT_EQ(closed.find("isum"), std::string::npos) << closed;
  for (const std::uint64_t before : {200, 400, 600, 800}) {
    Context ctx(testing::domain_of("N >= 1"), budget);
    for (std::uint32_t i = 0; ctx.work_spent() < before; ++i) { // other questions: sums of fresh parameters
      ASSERT_TRUE(ctx.parse(std::format("u{} + v{}", i, i)).has_value());
    }
    const std::expected<PolyId, Error> form = canonical(ctx, formulas, sum);
    if (form.has_value()) {
      const std::string text = ctx.text(*form);
      EXPECT_TRUE(text == closed) << before << ": " << text.substr(0, closed.find(" - "));
    } else {
      EXPECT_EQ(form.error().code, ErrorCode::budget_exceeded) << before;
    }
  }
}

// One rule makes an index power a monomial: the store's pow(2, n - 1) and the formula
// 2 ^ (n - 1) agree, a monomial where the domain decides n - 1 >= 0 and the atom pow(2, n - 1) where it does not.
TEST(CanonicalForms, OneRuleForAnIndexPower) {
  Formulas formulas;
  const ExprId power = value_or_fail(parse_formula(formulas, "2 ^ (n - 1)"));
  for (const auto &[domain, text] : {std::pair{"n >= 1", "2^(n - 1)"}, std::pair{"", "pow(2, n - 1)"}}) {
    Context ctx(testing::domain_of(domain));
    const PolyId stored = testing::read(ctx, "pow(2, n - 1)");
    EXPECT_EQ(ctx.text(stored), text) << domain;
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, power)), stored) << domain;
  }
}

// A Context answers for one arena: its memo is keyed by the arena's ids.
TEST(CanonicalForms, AContextAnswersForOneArena) {
  Context ctx;
  Formulas first;
  Formulas second;
  EXPECT_TRUE(canonical(ctx, first, value_or_fail(parse_formula(first, "1"))).has_value());
  const std::expected<PolyId, Error> other = canonical(ctx, second, value_or_fail(parse_formula(second, "1")));
  ASSERT_FALSE(other.has_value());
  EXPECT_EQ(other.error().code, ErrorCode::misuse);
}

// An n-ary product's factors are merged and sorted once: the same canonical form as a product
// at a time, whatever the order, the grouping, or the reductions the factors meet (im^2 = -1, [b]^k = [b], (-1)^x
// squared).
TEST_F(Canonicals, AProductOfManyFactorsIsTheSameInAnyOrderAndGrouping) {
  const std::vector<std::string> pool = {"$x",         "$y",        "N",   "d",         "2",      "3",     "-1",
                                         "im",         "@c",        "0.5", "N ^ 2",     "2 ^ n",  "2 ^ n", "(-1) ^ $x",
                                         "[$x == $y]", "[$x < $y]", "@h",  "(-1) ^ $y", "exp($x)"};
  std::mt19937 random(20261013); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const auto pick = [&](std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(random); };
  const auto joined = [](const std::vector<std::string> &parts, const char *separator) {
    std::string out;
    for (const std::string &part : parts) {
      out += (out.empty() ? "" : separator) + part;
    }
    return out;
  };
  for (int i = 0; i < 300; ++i) {
    std::vector<std::string> factors;
    for (std::size_t k = 2 + pick(9); k > 0; --k) {
      factors.push_back("(" + pool[pick(pool.size())] + ")");
    }
    const std::string flat = joined(factors, " * ");
    std::string left = factors.front();
    std::string right = factors.back();
    for (std::size_t k = 1; k < factors.size(); ++k) {
      left = std::format("({} * {})", left, factors[k]);
      right = std::format("({} * {})", factors[factors.size() - 1 - k], right);
    }
    std::ranges::shuffle(factors, random);
    const std::string expected = canon(flat);
    EXPECT_EQ(canon(left), expected) << flat;
    EXPECT_EQ(canon(right), expected) << flat;
    EXPECT_EQ(canon(joined(factors, " * ")), expected) << flat;
  }
  EXPECT_EQ(canon("im * im * im"), "-im()");
  EXPECT_EQ(canon("[$x == $y] * [$x == $y] * [$x == $y]"), canon("[$x == $y]"));
  EXPECT_EQ(canon("(-1) ^ $x * 2 * (-1) ^ $x * 3"), "6");
  EXPECT_EQ(canon("N * N * N * 2 ^ n * 2 ^ n"), canon("N ^ 3 * 2 ^ (2 * n)"));
}

// Evenness: an index form whose canonical coefficients are all even integers, whatever its spelling; a scalar never,
// and a coefficient 1/2 or 1 not.
TEST_F(Canonicals, EvennessIsTheCanonicalForms) {
  const auto even = [&](const char *s) { return value_or_fail(math::even(ctx, formulas, read(s), scope)); };
  EXPECT_TRUE(even("2 * $x * $y"));
  EXPECT_TRUE(even("(2 * $x - $x) * (3 * $y + $y)")); // 4·x·y, no number factor shows it
  EXPECT_TRUE(even("2 * ($x * $x - $x) * $y"));
  EXPECT_TRUE(even("2 * (N - 1) * $y"));
  EXPECT_TRUE(even("$x - $x")); // 0
  EXPECT_FALSE(even("$x * $y"));
  EXPECT_FALSE(even("2 * $x * $y + $x"));
  EXPECT_FALSE(even("$x * ($x + 1)")); // even at every x, but its coefficients are 1: no claim
  EXPECT_FALSE(even("2 * ($x / 2)"));  // a scalar
}

} // namespace
} // namespace marble::math
