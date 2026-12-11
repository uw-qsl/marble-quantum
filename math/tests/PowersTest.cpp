// A product as its distinct factors' powers (Canonical.h, as_powers): equal factors merged, each factor in its
// canonical form where no larger, literals folded where their value takes no more bits than their power, nothing
// expanded, and a factor shared k levels deep one power, made in work linear in the graph (a factor
// (a + … + h)^10 must not expand past the text budget, nor (N + 1) shared 12 deep take the work budget; 1 + 2 stays
// kept as built).

#include <cstdint>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "FormulaArena.h"
#include "FormulaFixture.h"
#include "marble/math/Canonical.h"
#include "marble/math/CompactScalar.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
class ProductPowers : public testing::FormulaFixture {
protected:
  // in as its powers prints out, of in's sort and equal to it.
  void expect_powers(const char *in, const char *out) {
    const ExprId e = read(in);
    const ExprId f = value_or_fail(as_powers(ctx, formulas, e, scope));
    EXPECT_EQ(print(f), out) << in;
    EXPECT_EQ(sort(formulas, f), sort(formulas, e)) << in << " as " << print(f);
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f, scope)), value_or_fail(canonical(ctx, formulas, e, scope)))
        << in << " as " << print(f);
    // its own result: a rule that writes a factor as its powers reaches a fixed point (a result that keeps only the
    // last pass would drop x * x as x ^ 2, which is the rewrite itself)
    EXPECT_EQ(value_or_fail(as_powers(ctx, formulas, f, scope)), f) << in << " as " << print(f);
  }
};

TEST_F(ProductPowers, CompactRationalProductsPreserveTheValueAndSort) {
  ExactExprs exact(ctx, formulas);
  for (const char *written : {"(1 / 2) * (1 / 2)", "-(3 / 4) * -(3 / 4)", "-((3 / 4) * (3 / 4))", "-1 * 2^3 / 2^7",
                              "1 / ((3^3 / 2^3) / (4^2 / 5^2))", "2.0 * 2 * 2", "2 * 2"}) {
    const ExprId original = read(written);
    const auto compact = value_or_fail(compact_literal_product(ctx, formulas, original));
    ASSERT_TRUE(compact.has_value()) << written;
    const ExprId factored = compact.value_or(ExprId{});
    EXPECT_EQ(sort(formulas, factored), sort(formulas, original)) << written;
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, factored, scope)),
              value_or_fail(canonical(ctx, formulas, original, scope)))
        << written;
    EXPECT_EQ(exact.rational(factored_scalar(exact, factored)), exact.rational(exact.scalar(original))) << written;
  }
  for (const char *written : {"0 * 2^5", "1 / (0 * 2^5)"}) {
    const auto zero = value_or_fail(compact_literal_product(ctx, formulas, read(written)));
    ASSERT_TRUE(zero.has_value()) << written;
    EXPECT_EQ(exact.rational(factored_scalar(exact, zero.value_or(ExprId{}))), Rational(0)) << written;
  }
  for (const char *written : {"2 * N", "2^0", "2^(-1)"}) {
    const auto product = compact_literal_product(ctx, formulas, read(written));
    ASSERT_TRUE(product) << written;
    EXPECT_FALSE(*product) << written;
  }
}

TEST_F(ProductPowers, SharedRationalProductsKeepTheirExponentsOpen) {
  ExactExprs exact(ctx, formulas);
  ExprId product = read("1 / 3");
  const auto base = exact.number(*Rational::fraction(Integer(1), Integer(3)));
  const std::size_t writtenCopies = 1024;
  const auto raw =
      formula(formulas, Formula{.op = FormulaOp::mul, .args = std::vector<ExprId>(writtenCopies, product)});
  ASSERT_TRUE(raw);
  const XId writtenPower = exact.pow_open(base, exact.number(Rational(Integer::from_natural(writtenCopies))));
  EXPECT_EQ(factored_scalar(exact, *raw), writtenPower);
  for (int depth = 0; depth < 100; ++depth) {
    const ExprId square = value_or_fail(formula(formulas, Formula{.op = FormulaOp::mul, .args = {product, product}}));
    const auto compact = value_or_fail(compact_literal_product(ctx, formulas, square));
    ASSERT_TRUE(compact.has_value());
    product = compact.value_or(ExprId{});
  }
  const auto exponent = power2(100);
  const XId expected = exact.pow_open(base, exact.number(Rational(exponent)));
  EXPECT_EQ(factored_scalar(exact, product), expected);
  EXPECT_EQ(exact.less(exact.number(Rational(0)), expected), Truth::yes);
}

TEST_F(ProductPowers, NumericMultiplesOfOnePolynomialKeepItsCanonicalForm) {
  ExactExprs exact(ctx, formulas);
  for (const char *written : {"(-2)^3 * (2^N - 5)", "2.0 * (N + 7)", "-4 * (N - 1) * 3"}) {
    const ExprId expression = read(written);
    EXPECT_EQ(factored_scalar(exact, expression), exact.scalar(expression)) << written;
  }
}

TEST_F(ProductPowers, EqualFactorsArePowersAndLiteralsFold) {
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"$x * $x", "$x ^ 2"},
           {"$x ^ 2 * $x", "$x ^ 3"},
           {"($x + 1) * ($x + 1)", "($x + 1) ^ 2"}, // not expanded
           {"-$x * $x", "-1 * $x ^ 2"},
           {"$x * $y * $x", "$x ^ 2 * $y"}, // in the order first met
           {"2 * 2", "4"},
           {"-1 * -1 * 2", "2"},
           {"(-2) * (-2) * (-2)", "-8"},
           {"2 * (1 / 2)", "1.0"}, // a scalar product's one
           {"0 * $x", "0"},
           {"exp($x) * 0", "0.0"}, // the product's sort
           {"2.0 * N", "2.0 * N"},
           {"N * 2.0 * N", "2.0 * N ^ 2"},
           {"1 / sqrt(2) * (1 / sqrt(2))", "(1 / sqrt(2)) ^ 2"},
           {"@c * @c * @c", "@c ^ 3"},
           {"$x", "$x"},                     // a factor alone
           {"$x + $x", "2 * $x"},            // no product: a factor alone, in its canonical form
           {"$x / $y * $y", "$x / $y * $y"}, // a quotient is a factor: x/y·y is not x where y may be 0
       }) {
    expect_powers(in, out);
  }
}

// Each distinct factor in its canonical form where that is no larger, then the literals folded (the
// factors as built kept (2 - 2), 1 + 2, (N + 1) - N, exp(0), N ^ 0 and 1 + 1 + 1 + 1).
TEST_F(ProductPowers, EachFactorIsItsSimplestForm) {
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"(2 - 2) * $x", "0"},
           {"(1 + 2) * $x", "3 * $x"},
           {"1 + 2", "3"}, // a factor alone
           {"1 + 1 + 1 + 1", "4"},
           {"((N + 1) - N) * $x", "$x"},
           {"N ^ 0 * $x", "$x"},
           {"exp(0.0) * N", "1.0 * N"},
           {"exp(0.0)", "1.0"},
           {"-1 * 2 ^ 1 ^ 2", "-2"},
           {"(N + N) * N", "2 * N ^ 2"},            // a factor's form a product: merged with its equal
           {"$x * ($x + 0)", "$x ^ 2"},             // a factor's form another's
           {"(-1) ^ (2 * N) * $x", "$x"},           // range analysis's: an even power of −1
           {"(1 / 2 + 1 / 2) * 2.0", "2.0"},        // the sum of quotients a literal
           {"($x + 1) * ($x + 1)", "($x + 1) ^ 2"}, // never the product's form, which expands it
           {"(($x + 1) * ($x + 1) - ($x + 1) ^ 2) * N", "0"},
           {"(($x + 1) ^ 2 + 1) * $y", "(($x + 1) ^ 2 + 1) * $y"}, // its form larger: kept
           {"exp($x - $x + $y) * $y", "exp($y) * $y"},             // the factors kept in the order met
           {"1 / 2 ^ 100 * $x", "1 / 2 ^ 100 * $x"},               // its value's text longer: kept
           {"1 / sqrt(2 ^ 100)", "1 / sqrt(2 ^ 100)"},
           {"2 ^ 3 ^ 2 * $x", "512 * $x"},  // 2 ^ 9's value no longer
           {"$x ^ (1 + 1) * $x", "$x ^ 3"}, // a factor's form a power, merged with its base
       }) {
    expect_powers(in, out);
  }
}

// Of e's sort: a scalar product whose only scalar factors fold away keeps its coefficient as a decimal:
// 0.5 * 2 * N printed N, an index formula.
TEST_F(ProductPowers, TheSortIsKept) {
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"0.5 * 2 * N", "1.0 * N"},
           {"2.0 * 0.5 * N * N", "1.0 * N ^ 2"},
           {"0.5 * 2", "1.0"},
           {"0.5 * 2 * exp($x)", "exp($x)"}, // a scalar factor carries it
           {"(1.0 - 0.5) * 2 * N", "1.0 * N"},
           {"1.0 * N", "1.0 * N"},
           {"1 * N", "N"},
       }) {
    expect_powers(in, out);
  }
}

// A canonical form is made only where it expands nothing, its terms bounded by the formula's own text (the
// canonical form of (a + … + h)^14 + 1 is never made to compare its length, nor is (a + b + c + d)^80 + k
// expanded). Kept as written, at the work of reading them.
TEST_F(ProductPowers, AFactorThatWouldExpandIsKeptWithoutItsCanonicalForm) {
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"((d + n + N + $x + $y + $z + $t + $q) ^ 14 + 1) * $x", nullptr},
           {"(($x + $y + $z + $t) ^ 80 + 1) * (($x + $y + $z + $t) ^ 80 + 2) * $q", nullptr},
           {"exp(($x + $y) ^ 40) * $z", nullptr}, // inside an atom too
           {"($x + 1) ^ (1 + 1) * $y", nullptr},  // a power to an exponent that is not a literal
           // numbers and exponents the canonical form would refuse to build (the bits, the store's exponent):
           // the shared chain's 65536 ^ 1048576
           {"65536 ^ 1048576 * $x", nullptr},
           {"N ^ 1099511627776 * $x", nullptr},
           {"exp(N) ^ 1099511627776 * $x", nullptr},
           {"2 ^ 2 ^ 70 * $x", nullptr},
           {"(2 * N) ^ 1048576 * $x", "2 ^ 1048576 * N ^ 1048576 * $x"}, // its factors' powers, as before
       }) {
    const ExprId e = read(in);
    const std::uint64_t before = ctx.work_spent();
    const ExprId f = value_or_fail(as_powers(ctx, formulas, e, scope));
    EXPECT_LE(ctx.work_spent() - before, 100U) << in;           // none of the canonical forms is made: they are refused
    EXPECT_EQ(print(f), out == nullptr ? print(e) : out) << in; // (expect_powers' check of the value would make them)
  }
}

// Every operation bounded by what the canonical form makes of it, and the compilation's own budgets (shifts,
// div, conj and a sum's binder are not one term in the bounds, and open up in the canonical form, so these must be
// refused, which ends the compilation; a lowered bits budget is consulted too).
TEST_F(ProductPowers, NoOperationIsMistakenForOneTerm) {
  const std::string s8 = "(d + n + N + $x + $y + $z + $t + $q)";
  for (const std::string &in : std::initializer_list<std::string>{
           "(" + s8 + " << 1) ^ 14 + 1", "(" + s8 + " div 1) ^ 14 + 1", "(" + s8 + " >> 0) ^ 14 + 1",
           "((2 * d + 2 * n + 2 * N + 2 * $x + 2 * $y + 2 * $z + 2 * $t + 2 * $q) div 2) ^ 14 + 1",
           "conj(1.0 * " + s8 + ") ^ 14 + 1", "(sum $k : Range N. " + s8 + " * $k) ^ 14 + 1", s8 + " ^ (1 << 4) + 1",
           "n ^ (1 << 40) + 1", "(1 << 20000000) + n", "(n << 20000000) + 1", "[" + s8 + " ^ 14 != 1] + 1",
           "(if $x == 1 then " + s8 + " else 2) ^ 14 + 1"}) {
    const ExprId e = read(in);
    const ExprId f = value_or_fail(as_powers(ctx, formulas, e, scope));
    EXPECT_EQ(f, e) << in << " as " << print(f);
  }
  EXPECT_LT(ctx.work_spent(), 1'000U); // none of the canonical forms was made
}

TEST(ProductPowersBudget, ALoweredBudgetIsTheBoundsToo) {
  Context small(testing::domain_of("n >= 1"), Budget{.number_bits = 100});
  Formulas own;
  const ExprId e = value_or_fail(parse_formula(own, "(3 ^ 70 + n) * n"));
  const ExprId f = value_or_fail(as_powers(small, own, e)); // 3^70 has 111 bits: not built, so not refused
  EXPECT_EQ(text(own, f), "(3 ^ 70 + n) * n");
  const ExprId g = value_or_fail(parse_formula(own, "(3 ^ 20 + n - 3 ^ 20) * n"));
  EXPECT_EQ(text(own, value_or_fail(as_powers(small, own, g))), "n ^ 2"); // within it, simplified as before
}

// The signs and literals together in their canonical form where that is no larger, the other factors as they are:
// factors that are 1 only together (whatever order the rules run in, ((-1) ^ N) ^ 2 is
// reduced), and the other factors are never expanded for it.
TEST_F(ProductPowers, FactorsThatCancelTogetherAreOne) {
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"((-1) ^ N) ^ 2 * $x", "$x"},
           {"(-1) ^ N * (-1) ^ N", "1"},
           {"(-1) ^ N * (-1) ^ (N + 2) * $x", "$x"},
           {"(-1) ^ (N + 1) * (-1) ^ N * $x", "-1 * $x"},
           {"2 * ($x + 1) ^ 2", "2 * ($x + 1) ^ 2"}, // the product's form, 2 * $x ^ 2 + 4 * $x + 2, longer
           // The sign cancels beside a factor the product's form would expand
           {"(-1) ^ (N - $i) * (-1) ^ (N + $j) * (N + 1) ^ 3", "(N + 1) ^ 3 * (-1) ^ $i * (-1) ^ $j"},
           {"(-1) ^ (N - $i) * (-1) ^ (N + $i) * (N + 1) ^ 3", "(N + 1) ^ 3"},
           {"((-1) ^ N) ^ 2 * (N + 1) ^ 3", "(N + 1) ^ 3"},
           {"(N + 1) ^ 3 * (-1) ^ N * ($x + $y) ^ 2 * (-1) ^ (N + 1)", "-1 * (N + 1) ^ 3 * ($x + $y) ^ 2"},
           {"(-1) ^ N * ($x + 1) ^ 2 * (-1) ^ N * $y", "($x + 1) ^ 2 * $y"},
           {"2 ^ N * ($x + 1) ^ 2 * 2 ^ (N + 1)", "($x + 1) ^ 2 * 2 ^ (2 * N + 1)"}, // a literal base: exponents added
           {"3 * ($x + 1) ^ 2 * 4 * (-1) ^ N * (-1) ^ N", "12 * ($x + 1) ^ 2"},
           {"16 ^ 2 * ($x + 1) ^ 2", "256 * ($x + 1) ^ 2"},
           // the other factors stay in the order met and as written, whatever the product's form would be
           {"exp($y) * $y * (-1) ^ N * (-1) ^ N", "exp($y) * $y"},
           {"$y * exp($x - $x + $y)", "$y * exp($y)"},
           // the second pass folds what the first left (9 / 16) ^ 2, a fixed point now
           {"(3 / 4) ^ 2 * 1 / 2 * (3 / 4) ^ 2 * (1 + 1)", "81 / 256"},
           {"(3 / 4) ^ 2 * (3 / 4) * 2 * (3 / 4) * 1 / 2", "81 / 256"},
       }) {
    expect_powers(in, out);
  }
}

// e_(k+1) = e_k · e_k with its powers taken at each step, as the Writer takes a scale's at each one scale floating
// builds: the tree of e_k has 2^k copies of e_0's factors, each step keeps one power of each, and the multiplicities
// are exact past 64 bits. Each step adds a few nodes.
TEST_F(ProductPowers, ASharedFactorIsOnePower) {
  for (const auto &[k, out] : std::initializer_list<std::pair<int, const char *>>{
           {1, "4 * (N + 1) ^ 2"},
           {2, "16 * (N + 1) ^ 4"},
           {3, "256 * (N + 1) ^ 8"}, // the literals together in their canonical form, no longer than 16 ^ 2
           {70, "65536 ^ 73786976294838206464 * (N + 1) ^ 1180591620717411303424"},
       }) {
    ExprId e = read("2 * (N + 1)");
    for (int i = 0; i < k; ++i) {
      const std::size_t before = formulas.arena().entries.size();
      e = value_or_fail(as_powers(
          ctx, formulas, value_or_fail(formula(formulas, Formula{.op = FormulaOp::mul, .args = {e, e}})), scope));
      // the product, its exponents and powers; at the first step also the canonical form it is compared with, which
      // at the later ones expands too far to be made
      EXPECT_LE(formulas.arena().entries.size(), before + 10) << k << " at " << i; // the product, exponents, powers
    }
    EXPECT_EQ(print(e), out) << k;
  }
}

// as_powers is a fixed point: its result as a product is its own powers. Random products of literals,
// signs and a few other factors, with powers; 3/4 * ... * (3/4)^2 must reach (3/4)^3 in one pass.
TEST_F(ProductPowers, ThePowersOfAProductArePowersAlready) {
  const std::vector<std::string> factors = {"3 / 4", "2",           "-1",      "(-1) ^ N", "(-1) ^ (N + 1)",
                                            "1 / 2", "N",           "(N + 1)", "exp($x)",  "3",
                                            "0.5",   "(3 / 4) ^ 2", "2 ^ N",   "(1 + 1)"};
  std::size_t checked = 0;
  for (const unsigned seed : {1U, 2U, 3U}) {
    std::mt19937_64 gen(seed);
    const auto below = [&](std::uint64_t n) { return std::uniform_int_distribution<std::uint64_t>(0, n - 1)(gen); };
    for (int round = 0; round < 1000; ++round) {
      std::string text;
      for (std::uint64_t k = 1 + below(5); k > 0; --k) {
        text += (text.empty() ? "" : " * ") + factors[below(factors.size())];
        text += below(4) == 0 ? " ^ " + std::to_string(2 + below(3)) : "";
      }
      const ExprId first = value_or_fail(as_powers(ctx, formulas, read(text.c_str()), scope));
      const ExprId second = value_or_fail(as_powers(ctx, formulas, first, scope));
      EXPECT_EQ(print(second), print(first)) << text;
      ++checked;
    }
  }
  EXPECT_EQ(checked, 3000U);
}

} // namespace
} // namespace marble::math
