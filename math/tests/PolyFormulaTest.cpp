// A polynomial as a formula (Canonical.h, formula_of): the formula's canonical form is the polynomial again.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <format>
#include <initializer_list>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::read;
using testing::value_or_fail;

// For a formula's canonical form p, formula_of(p) has the canonical form p: through every kind of atom, binders and
// bound variables, fractions and powers, index and scalar.
TEST(PolyFormula, ACanonicalFormComesBack) {
  Context ctx(domain_of("n >= 1, N >= 1"));
  Formulas formulas;
  const Scope scope({{.name = "i", .extents = {read(ctx, "N")}}, {.name = "j", .extents = {read(ctx, "N")}}});
  for (const char *text : {"0",
                           "7",
                           "-3 * N + 1",
                           "N ^ 2 - 2 * N * n + n ^ 3",
                           "2 ^ n",
                           "2 ^ (n - 1) + N",
                           "(N - 1) div 2 + 1",
                           "N mod (n + 1)",
                           "(N xor n) + (N & 3)",
                           "(N >> n) + (N << 2)",
                           "parity(N + n)",
                           "sum $k : Range N. $k",
                           "sum $k : Range N * Range 3. $k.1 * $k.2",
                           "prod $k : Range n. $k + 1",
                           "$i * N + $j",
                           "im * N + 1 / 3",
                           "exp(N) - sqrt(n)",
                           "conj(im) * log(N)",
                           "pi / 2",
                           "[N < n] * (N + 1)",
                           "phase($i * $j, N)"}) {
    const ExprId e = value_or_fail(parse_formula(formulas, text));
    const PolyId p = value_or_fail(canonical(ctx, formulas, e, scope));
    const ExprId f = value_or_fail(formula_of(ctx, formulas, p));
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f, scope)), p) << text << " as " << math::text(formulas, f);
  }
}

// An index polynomial with fractional coefficients is integer-valued: its integer multiple div the denominator.
TEST(PolyFormula, AFractionalIndexPolynomialIsAnExactDiv) {
  Context ctx(domain_of("N >= 1"));
  Formulas formulas;
  // N (N - 1) / 2, the closed form of the sum (CanonicalFaulhaber.cpp)
  const PolyId p =
      value_or_fail(canonical(ctx, formulas, value_or_fail(parse_formula(formulas, "sum $k : Range N. $k"))));
  EXPECT_FALSE(ctx.is_integral(p));
  const ExprId f = value_or_fail(formula_of(ctx, formulas, p));
  EXPECT_EQ(sort(formulas, f), Sort::index);
  EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f)), p) << math::text(formulas, f);
}

// A term of negative coefficient is subtracted where another term is positive, p - t: the front end reads a size so,
// and an extent that index-map extraction writes is one (d^L + d^(L - 1) - d must not be written
// -1 * d + d ^ L + d ^ (L + -1), which the front end refuses). With no positive term, the coefficients stay as they
// are.
TEST(PolyFormula, ANegativeTermIsSubtracted) {
  Context ctx(domain_of("N >= 1, L >= 2, d >= 2, n >= 1"));
  Formulas formulas;
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"N - 1", "N - 1"},
           {"d^L + d^(L - 1) - d", "d ^ L + d ^ (L - 1) - d"},
           {"2 * N - 3", "2 * N - 3"},
           {"N^2 - 2 * N + 1", "N ^ 2 + 1 - 2 * N"},
           {"N - n - 1", "N - (n + 1)"},
           {"2^(n - 1) + N - 5", "N + 2 ^ (n - 1) - 5"}, // the power keeps its constant: no div by 2
           {"-N - 1", "-1 * N + -1"},
           {"-3", "-3"},
           {"0", "0"},
       }) {
    const PolyId p = read(ctx, in, Sort::index);
    const ExprId f = value_or_fail(formula_of(ctx, formulas, p));
    EXPECT_EQ(math::text(formulas, f), out) << in;
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f)), p) << in; // and it is the polynomial still
  }
}

// A scalar polynomial is a scalar formula, so that it means the same as a power's base: the scalar 2N written 2 * N
// is an index, whose power at -1 is 0, not 1/(2N). A release must not write (j - j + 2.0 * N)^(i - 1) with the base
// 2 * N. Its terms all index-sorted, the first coefficient is a decimal; a Laurent power whose exponent may be negative
// is the scalar power of a scalar base; a term of a scalar atom needs neither, and a number operand (exp's) keeps
// whatever sort it is written in.
TEST(PolyFormula, AScalarPolynomialIsAScalarFormula) {
  Context ctx(domain_of("N >= 1, n >= 1"));
  Formulas formulas;
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"2 * N", "2.0 * N"},
           {"N", "1.0 * N"},
           {"0", "0.0"},
           {"7", "7.0"},
           {"N - 1", "1.0 * N - 1"},
           {"N * n + N", "1.0 * N * n + N"},
           {"2^n", "1.0 * 2 ^ n"},
           {"2^(-n)", "2.0 ^ (-1 * n)"},
           {"4 * 2^(-n)", "2.0 ^ (2 - n)"}, // 4 given to the power (PowerTerms.cpp)
           {"3^(n - N) + N", "N + 3.0 ^ (n - N)"},
           {"N^(n - 3)", "(1.0 * N) ^ (n - 3)"},
           {"N + exp(N)", "N + exp(N)"}, // a number operand's sort decides nothing
           {"sqrt(N)", "sqrt(N)"},
           {"exp(2^(-n))", "exp(2.0 ^ (-1 * n))"}, // but a Laurent power is the scalar power still
           {"N / 3", "1 / 3 * N"},
       }) {
    const PolyId p = read(ctx, in, Sort::scalar);
    const ExprId f = value_or_fail(formula_of(ctx, formulas, p));
    EXPECT_EQ(math::text(formulas, f), out) << in;
    EXPECT_EQ(sort(formulas, f), Sort::scalar) << in << " as " << math::text(formulas, f);
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f)), p) << in << " as " << math::text(formulas, f);
  }
}

// The levels of e's tree: a leaf is one.
std::size_t depth(const Formulas &formulas, ExprId e) {
  using Walk = TraversalFrame<ExprId, std::size_t>;
  return Walk::run(e, [&](ExprId value) -> Walk {
    std::size_t below = 0;
    for (const ExprId arg : node(formulas, value).args) {
      below = std::max(below, (co_await arg));
    }
    co_return below + 1;
  });
}

// The negative terms subtracted at once, the formula as deep as one term whatever their number (one
// subtraction each nested (N - 1)^796 + 1's 398 past the 400 levels a formula has; index-map extraction writes such a
// size for a power's range).
TEST(PolyFormula, NegativeTermsAreOneSubtraction) {
  Context ctx(domain_of("N >= 2"));
  Formulas formulas;
  for (const int e : {1, 2, 3, 40, 796, 2000}) {
    const PolyId p = read(ctx, std::format("(N - 1)^{} + 1", e), Sort::index);
    const ExprId f = value_or_fail(formula_of(ctx, formulas, p));
    EXPECT_LE(depth(formulas, f), 5U) << e; // sub(add, add) over mul(c, pow(N, k)) and pow's k
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f)), p) << e;
  }
}

// A subtracted term inside an exact div and inside a power's exponent: each written p - t too.
TEST(PolyFormula, ASubtractionInsideADivAndAnExponent) {
  Context ctx(domain_of("N >= 1, n >= 1"));
  Formulas formulas;
  for (const char *in : {"isum[N - 1]($1)", "2^(n - 1) - 1", "N * (N - 1) / 2 - 1"}) {
    const PolyId p = read(ctx, in, Sort::index);
    const ExprId f = value_or_fail(formula_of(ctx, formulas, p));
    const std::string written = math::text(formulas, f);
    EXPECT_EQ(written.find("+ -"), std::string::npos) << in << " as " << written;
    EXPECT_EQ(written.find("-1 *"), std::string::npos) << in << " as " << written;
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, f)), p) << in << " as " << written;
  }
}

} // namespace
} // namespace marble::math
