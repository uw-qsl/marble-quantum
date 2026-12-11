// conj pushed to the leaves (Formula.h, formula): a real formula is its own conjugate, conj distributes through the
// operations it commutes with, and stays at a const, a scalar table's entry and a branch cut; an Index's conjugate, a
// scalar, is pushed through its ring operations to its Index leaves; each pushed form's value
// is the conjugate of the formula's at every point, by the exact denotation (ExactEval.h), which conjugates by its own
// rules (ExactExprs::conj).

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

class ConjugateTest : public ::testing::Test {
protected:
  void SetUp() override {
    names.params.emplace("n", Integer(3));
    names.params.emplace("N", Integer(5));
    names.consts.emplace("c",
                         exprs.add(exprs.number(*Rational::fraction(Integer(3), Integer(10))),
                                   exprs.mul(exprs.imag(), exprs.number(*Rational::fraction(Integer(1), Integer(7))))));
    names.consts.emplace("r", exprs.number(Rational(-2)));
  }
  ExprId read(std::string_view text) { return value_or_fail(parse_formula(formulas, text)); }
  [[nodiscard]] FormulaOp op(ExprId e) const { return node(formulas, e).op; }
  // conj(e)'s pushed form against conj of e's value, at x, y over 0..4
  void conjugatesAtPoints(std::string_view e) {
    const ExprId pushed = read("conj(" + std::string(e) + ")");
    for (std::int64_t x = 0; x < 5; ++x) {
      for (std::int64_t y = 0; y < 5; ++y) {
        const Denoter::Variables at = {{"x", {Integer(x)}}, {"y", {Integer(y)}}};
        Denoter denoter(exprs, names);
        const XId want = exprs.conj(value_or_fail(denoter.scalar(read(e), at)));
        const XId got = value_or_fail(denoter.scalar(pushed, at));
        EXPECT_EQ(exprs.equals(got, want), Truth::yes)
            << e << " at x = " << x << ", y = " << y << ": " << text(formulas, pushed);
      }
    }
  }

  Formulas formulas;
  Context ctx;
  ExactExprs exprs{ctx, formulas};
  Names names;
};

// A closed integer by its form whose canonical form is an integer polynomial in the parameters reads as that
// polynomial, a size, as the Index of its value does: conj(N) − 1 and −1.0 + N are the size N − 1, not the sum −1 + N,
// so their signs and growth are a polynomial's (both are scalars: an Index's conjugate, and a decided
// bracket's value 1.0 in a certificate's entry). A bracket, a fraction, keep their operations.
TEST_F(ConjugateTest, AClosedIntegerPolynomialReadsAsItsPolynomial) {
  const std::vector<std::pair<std::string_view, std::string_view>> same = {
      {"conj(N) - 1", "N - 1"},
      {"conj(N - 1) + conj(N - 1)", "2 * N - 2"},
      {"conj(N) * conj(n) - 3 * conj(n)", "N * n - 3 * n"},
      {"-1.0 + N", "N - 1"},
      {"(-2) ^ 3 * (2 ^ n - 5) * 1.0", "(-2) ^ 3 * (2 ^ n - 5)"},
  };
  for (const auto &[scalar, index] : same) {
    EXPECT_EQ(exprs.scalar(read(scalar)), exprs.scalar(read(index))) << scalar;
    EXPECT_EQ(exprs.node(exprs.scalar(read(scalar))).op, XOp::size) << scalar;
  }
  for (const char *other : {"[N > 3] * N", "1.5 * N", "N / 2"}) {
    EXPECT_NE(exprs.node(exprs.scalar(read(other))).op, XOp::size) << other;
  }
}

// The conjugate of an Index is its value with the scalar sort. Through +, −, negation and · it is pushed to the Index
// leaves, as a scalar's conjugate is, so its summands and factors are read as the Index's are: conj(x + 2·y) is
// conj(x) + 2·conj(y), an integer literal its own conjugate inside the scalar sum. It stays at a leaf whose operation
// reads its operands' sort (div, mod, a power, a shift), at a variable, a parameter and a literal alone.
TEST_F(ConjugateTest, AnIndexConjugateIsPushedThroughTheRingOperationsToItsLeaves) {
  const std::vector<std::pair<std::string_view, std::string_view>> pushed = {
      {"$x + $y", "conj($x) + conj($y)"},
      {"$x - $y", "conj($x) - conj($y)"},
      {"-$y", "-conj($y)"},
      {"$x + 2 * $y", "conj($x) + 2 * conj($y)"},
      {"N - 1", "conj(N) - 1"},
      {"$x * $y", "conj($x) * conj($y)"},
      {"($x + 1) * ($y - 2)", "(conj($x) + 1) * (conj($y) - 2)"},
      {"$x + $y div 2", "conj($x) + conj($y div 2)"},
      {"2 * ($x mod 3)", "2 * conj($x mod 3)"},
      {"-(2 ^ ($x - 1))", "-conj(2 ^ ($x - 1))"},
  };
  for (const auto &[index, form] : pushed) {
    const ExprId conjugate = read("conj(" + std::string(index) + ")");
    EXPECT_EQ(text(formulas, conjugate), text(formulas, read(form))) << index;
    EXPECT_EQ(sort(formulas, conjugate), Sort::scalar) << index;
    conjugatesAtPoints(index);
  }
  for (const char *leaf : {"2", "-3", "$x", "N", "$x div 2", "$x mod 3", "2 ^ ($x - 1)", "$x >> 1", "$x xor $y"}) {
    const ExprId conjugate = read("conj(" + std::string(leaf) + ")");
    EXPECT_EQ(op(conjugate), FormulaOp::conj) << leaf;
    EXPECT_EQ(sort(formulas, conjugate), Sort::scalar) << leaf;
    conjugatesAtPoints(leaf);
  }
  for (const char *source : {"2 ^ (conj($x) - 1) + im", "phase(2 ^ (conj($x) - 1), 3)", "im * (3 ^ (conj($x) - 2))",
                             "conj(conj($x))", "conj($x + $y) * im", "conj(conj($x - $y))"}) {
    conjugatesAtPoints(source);
  }
}

// Pushing never changes what an enclosing operation means: the conjugate keeps the scalar sort, so a power of it is the
// number power, 2^(conj(x + y) − 1) = 1/2 at x = y = 0 where the Index power 2^(x + y − 1) is 0.
TEST_F(ConjugateTest, AnEnclosingPowerOfAPushedIndexConjugateIsTheNumberPower) {
  struct Power {
    const char *source;
    std::int64_t base;
    std::int64_t (*exponent)(std::int64_t, std::int64_t);
  };
  const std::vector<Power> powers = {
      {.source = "2 ^ (conj($x + $y) - 1)",
       .base = 2,
       .exponent = [](std::int64_t x, std::int64_t y) { return x + y - 1; }},
      {.source = "(-2) ^ conj($x - $y)", .base = -2, .exponent = [](std::int64_t x, std::int64_t y) { return x - y; }},
      {.source = "3 ^ conj(-$y)", .base = 3, .exponent = [](std::int64_t, std::int64_t y) { return -y; }},
      {.source = "2 ^ (conj(2 * $x - $y) - 4)",
       .base = 2,
       .exponent = [](std::int64_t x, std::int64_t y) { return 2 * x - y - 4; }},
  };
  for (const Power &power : powers) {
    const ExprId e = read(power.source);
    for (std::int64_t x = 0; x < 3; ++x) {
      for (std::int64_t y = 0; y < 3; ++y) {
        const std::int64_t k = power.exponent(x, y);
        Rational want(1);
        for (std::int64_t step = 0; step < (k < 0 ? -k : k); ++step) {
          want = want * Rational(power.base);
        }
        if (k < 0) {
          want = value_or_fail(divide(Rational(1), want));
        }
        Denoter denoter(exprs, names);
        const Denoter::Variables at = {{"x", {Integer(x)}}, {"y", {Integer(y)}}};
        EXPECT_EQ(exprs.equals(value_or_fail(denoter.scalar(e, at)), exprs.number(want)), Truth::yes)
            << power.source << " at x = " << x << ", y = " << y << ": " << text(formulas, e);
      }
    }
  }
}

// An Index graph shared 40 deep, e_(k+1) = e_k − e_k, is 2^40 leaves as a tree; its conjugate is pushed once a node and
// stays shared.
TEST_F(ConjugateTest, ASharedIndexGraphIsPushedOnceANode) {
  ExprId e = read("$x + 1");
  for (int k = 0; k < 40; ++k) {
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::sub, .args = {e, e}}));
  }
  ExprId leaf = value_or_fail(formula(formulas, Formula{.op = FormulaOp::conj, .args = {e}}));
  EXPECT_EQ(sort(formulas, leaf), Sort::scalar);
  for (int k = 0; k < 40; ++k) {
    ASSERT_EQ(op(leaf), FormulaOp::sub);
    ASSERT_EQ(node(formulas, leaf).args[0], node(formulas, leaf).args[1]); // shared, not copied
    leaf = node(formulas, leaf).args[0];
  }
  EXPECT_EQ(leaf, read("conj($x) + 1"));
}

TEST_F(ConjugateTest, ARealFormulaIsItsOwnConjugate) {
  for (const char *real : {"[$x == $y]", "(-1)^parity($x & $y) / sqrt(2^n)", "sqrt(N)", "log(N + 1)",
                           "exp(-$x) * (1/2)^$x", "if $x < 3 then 2 else 1/3", "sum $k : Range N. sqrt($k) * $x",
                           "prod $k : Range n. (if $x == $k then 3/4 else 1/4)", "pi * $x / 7", "sqrt($x div 2)"}) {
    EXPECT_EQ(read("conj(" + std::string(real) + ")"), read(real)) << real;
  }
}

TEST_F(ConjugateTest, ConjDistributesToTheLeaves) {
  EXPECT_EQ(read("conj(phase($x * $y, N))"), read("phase(-($x * $y), N)"));
  EXPECT_EQ(read("conj(conj(@c))"), read("@c"));
  EXPECT_EQ(read("conj(@c ^ $x)"), read("conj(@c) ^ $x")); // an integer power
  EXPECT_EQ(read("conj(2 ^ @c)"), read("2 ^ conj(@c)"));   // a power of a positive base
  EXPECT_EQ(read("conj(@c mod 3)"), read("conj(@c) mod 3"));
  EXPECT_EQ(read("conj(exp(im * $x) / @c)"), read("exp(-im * $x) / conj(@c)"));
  EXPECT_EQ(read("conj(sum $k : Range N. phase($k, N))"), read("sum $k : Range N. phase(-$k, N)"));
  EXPECT_EQ(read("conj(if $x < $y then @c else im)"), read("if $x < $y then conj(@c) else -im"));
}

TEST_F(ConjugateTest, ConjStaysAtAConstATableAndABranchCut) {
  for (const char *kept : {"conj(@c)", "conj(@w{$x})", "conj(sqrt(@c))", "conj(log(@r))", "conj((-1)^(1/2))",
                           "conj(@r ^ (1/3))", "conj(sqrt($x - $y))"}) {
    EXPECT_EQ(op(read(kept)), FormulaOp::conj) << kept;
  }
  EXPECT_EQ(op(read("conj(sqrt(@c)) + 1")), FormulaOp::add);
}

// The pushed form is the conjugate at every point: complex consts, phases, powers of both kinds, mod of numbers, and
// the branch cuts kept (√ and log of a negative, a negative base's fractional power).
TEST_F(ConjugateTest, ThePushedFormIsTheConjugateAtEveryPoint) {
  for (const char *e :
       {"phase($x * $y, N) * @c", "phase($x + 1/3, @c)", "@c ^ $x + @c ^ (-$y)", "2 ^ @c", "(1/2) ^ (@c * $x)",
        "(@c * $x) mod (2 + im)", "exp(im * $x) / (@c - $y)", "if $x < $y then @c * im else @c / im",
        "sum $k : Range N. phase($k * $x, N) * @c ^ $k", "prod $k : Range n. (@c + $k * im)", "sqrt(@r * $x)",
        "log(@r - $y)", "@r ^ (1/3)", "sqrt($x - $y) * @c", "phase(@c, 0) + phase($x, 0)"}) {
    conjugatesAtPoints(e);
  }
}

// A shared graph is conjugated once a node: ((c / c) / (c / c)) / ... nested 40 times is 2^40 leaves as a tree.
TEST_F(ConjugateTest, ASharedGraphIsConjugatedOnceANode) {
  ExprId e = read("@c + im");
  for (int k = 0; k < 40; ++k) {
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::quotient, .args = {e, e}}));
  }
  ExprId leaf = value_or_fail(formula(formulas, Formula{.op = FormulaOp::conj, .args = {e}}));
  for (int k = 0; k < 40; ++k) {
    ASSERT_EQ(op(leaf), FormulaOp::quotient);
    ASSERT_EQ(node(formulas, leaf).args[0], node(formulas, leaf).args[1]); // shared, not copied
    leaf = node(formulas, leaf).args[0];
  }
  EXPECT_EQ(leaf, read("conj(@c) + -im"));
}

// A graph whose √ and powers alternate, e_(k+1) = e_k ^ √(e_k), 40 deep, is read real once a node: real_by_form and the
// nonnegativity it reads at √ and powers share one walk (a fresh one at each would be 2^40 walks).
TEST_F(ConjugateTest, RealnessOfAnAlternatingGraphIsOneWalk) {
  ExprId e = read("2");
  for (int k = 0; k < 40; ++k) {
    const ExprId root = value_or_fail(formula(formulas, Formula{.op = FormulaOp::sqrt, .args = {e}}));
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::pow, .args = {e, root}}));
  }
  EXPECT_TRUE(real_by_form(formulas, e));
  EXPECT_EQ(value_or_fail(formula(formulas, Formula{.op = FormulaOp::conj, .args = {e}})), e);
}

} // namespace
} // namespace marble::math
