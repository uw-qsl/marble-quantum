// σ₁ of a matrix of rationals and LDLᵀ over Q(√δ) (Spectral.h): exact where σ₁² has degree at most 2 over Q, a
// rational bound within 2^−τ otherwise, against σ₁ computed in floating point; LDLᵀ reassembled exactly, and refused
// where the matrix is not positive semidefinite.

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>

#include <gtest/gtest.h>

#include "marble/math/Spectral.h"

namespace marble::math {
namespace {

using Matrix = std::vector<std::vector<Rational>>;

Rational q(std::int64_t p, std::int64_t r) { return *Rational::fraction(Integer(p), Integer(r)); }
double real(const Rational &r) {
  return static_cast<double>(r.numerator().as_int64_safe_to_add().value_or(0)) /
         static_cast<double>(
             divide(r.numerator(), r).value_or(Rational(1)).numerator().as_int64_safe_to_add().value_or(1));
}
double value(const QuadraticField &field, const Quadratic &p) {
  return real(p.a) + real(p.b) * std::sqrt(static_cast<double>(field.delta().as_int64_safe_to_add().value_or(0)));
}

// σ₁² by the power method on mᵀm, in doubles: the test's oracle.
double oracle(const Matrix &m) {
  const std::size_t c = m.front().size();
  std::vector<double> v(c, 1.0);
  double lambda = 0;
  for (int it = 0; it < 2000; ++it) {
    std::vector<double> w(c, 0.0);
    for (const std::vector<Rational> &row : m) {
      double dot = 0;
      for (std::size_t j = 0; j < c; ++j) {
        dot += real(row[j]) * v[j];
      }
      for (std::size_t j = 0; j < c; ++j) {
        w[j] += real(row[j]) * dot;
      }
    }
    double norm = 0;
    for (const double x : w) {
      norm += x * x;
    }
    norm = std::sqrt(norm);
    if (norm == 0) {
      return 0;
    }
    lambda = norm / std::sqrt([&] {
               double s = 0;
               for (const double x : v) {
                 s += x * x;
               }
               return s;
             }());
    for (std::size_t j = 0; j < c; ++j) {
      v[j] = w[j] / norm;
    }
  }
  return lambda;
}

class SpectralTest : public ::testing::Test {
protected:
  Context ctx;
};

TEST_F(SpectralTest, QuadraticArithmeticIsExact) {
  const QuadraticField f(Integer(2));
  const Quadratic one{.a = Rational(1), .b = Rational(1)};
  const Quadratic conj{.a = Rational(1), .b = Rational(-1)};
  EXPECT_EQ(f.mul(one, conj), QuadraticField::of(Rational(-1)));
  EXPECT_EQ(f.div(QuadraticField::of(Rational(-1)), one).value(), conj);
  EXPECT_EQ(f.sign(Quadratic{.a = Rational(3), .b = Rational(-2)}), 1);  // 9 > 8
  EXPECT_EQ(f.sign(Quadratic{.a = Rational(-3), .b = Rational(2)}), -1); // 9 > 8
  EXPECT_EQ(f.sign(Quadratic{.a = Rational(1), .b = Rational(-1)}), -1); // 1 < 2
  EXPECT_EQ(f.sign(Quadratic{.a = Rational(0), .b = q(1, 3)}), 1);
  EXPECT_EQ(f.sign(QuadraticField::of(Rational(0))), 0);
  EXPECT_FALSE(f.div(one, QuadraticField::of(Rational(0))).has_value());
}

// Every 2 × 2 block, a rational σ₁², a diagonal's, a zero block's, and (1 + √5)/2's square: exact.
TEST_F(SpectralTest, ExactWhereTheDegreeIsAtMostTwo) {
  const std::vector<Matrix> cases = {
      {{Rational(3), Rational(0)}, {Rational(0), Rational(1)}},
      {{Rational(0), Rational(2)}, {Rational(1), Rational(0)}},
      {{Rational(1), Rational(1)}, {Rational(0), Rational(1)}},
      {{q(-5, 3)}},
      {{Rational(-1), Rational(0), Rational(0)},
       {Rational(0), Rational(-1), Rational(0)},
       {Rational(0), Rational(0), Rational(-1)}},
      {{Rational(1), Rational(2), Rational(3)}},
      {{Rational(1), q(1, 2)}, {q(-2, 3), Rational(4)}, {Rational(0), q(7, 5)}},
      {{Rational(0), Rational(0)}, {Rational(0), Rational(0)}},
  };
  for (const Matrix &m : cases) {
    const std::expected<SquaredNorm, Error> s = squared_norm(ctx, m);
    ASSERT_TRUE(s.has_value()) << s.error().message;
    EXPECT_FALSE(s->bound.has_value());
    const QuadraticField f(s->delta);
    EXPECT_NEAR(value(f, s->squared), oracle(m), 1e-9 * std::max(1.0, oracle(m)));
  }
  const std::expected<SquaredNorm, Error> golden =
      squared_norm(ctx, {{Rational(1), Rational(1)}, {Rational(0), Rational(1)}});
  ASSERT_TRUE(golden.has_value());
  EXPECT_EQ(golden->delta, Integer(5));
  EXPECT_EQ(golden->squared, (Quadratic{.a = q(3, 2), .b = q(1, 2)}));
}

// A cubic σ₁²: a rational A ≥ σ₁ within a relative 2^−τ, of τ + 2 significant bits.
TEST_F(SpectralTest, ABoundWhereTheDegreeIsPastTwo) {
  const std::vector<Matrix> cases = {
      {{Rational(1), Rational(2), Rational(0)},
       {Rational(0), Rational(1), Rational(3)},
       {Rational(4), Rational(0), Rational(1)}},
      {{q(1, 3), Rational(-1), Rational(2), Rational(0)},
       {Rational(5), Rational(1), Rational(0), q(1, 7)},
       {Rational(0), Rational(2), Rational(1), Rational(1)},
       {Rational(1), Rational(0), Rational(-3), Rational(2)}},
  };
  for (const Matrix &m : cases) {
    const std::expected<SquaredNorm, Error> s = squared_norm(ctx, m);
    ASSERT_TRUE(s.has_value()) << s.error().message;
    ASSERT_TRUE(s->bound.has_value());
    const double sigma = std::sqrt(oracle(m));
    EXPECT_GE(real(*s->bound), sigma);
    EXPECT_LT(real(*s->bound), sigma * (1 + std::ldexp(1.0, -static_cast<int>(ctx.budget().tau))));
    EXPECT_EQ(s->squared, QuadraticField::of(*s->bound * *s->bound));
    EXPECT_LE(s->bound->numerator_bits(), ctx.budget().tau + 8);
  }
  EXPECT_FALSE(squared_norm(ctx, {}).has_value());
  EXPECT_FALSE(squared_norm(ctx, {{Rational(1)}, {Rational(1), Rational(2)}}).has_value());
}

// A block whose entries span 3^500 and 1 (a window block for a stencil with a long coefficient: s_(−1) = 3^500,
// s_0 = 2, s_1 = −7, spread over the diagonals of an 8 × 8 window): its σ₁ by Newton's iteration from above every
// root, certified by Descartes' rule, never resolving the roots near 0 (isolating every root would be costly
// at 3^200 and at 3^500). The bound within 2^−τ of σ₁ (a double power method on the block over
// 3^500), the work a tenth of the budget at most.
TEST_F(SpectralTest, ALargestRootBesideRootsOfOtherScales) {
  Integer big(1);
  for (int k = 0; k < 500; ++k) {
    big *= Integer(3);
  }
  const std::map<int, Rational> stencil{{-1, Rational(big)}, {0, Rational(2)}, {1, Rational(-7)}};
  Matrix m(8, std::vector<Rational>(8, Rational(0)));
  for (int z = 0; z < 8; ++z) {
    for (int w = 0; w < 8; ++w) {
      if (const auto s = stencil.find(w - z); s != stencil.end()) {
        m[z][w] = *divide(s->second, Rational(8 - std::abs(w - z)));
      }
    }
  }
  const std::uint64_t before = ctx.work_spent();
  const std::expected<SquaredNorm, Error> s = squared_norm(ctx, m);
  ASSERT_TRUE(s.has_value()) << s.error().message;
  EXPECT_LT(ctx.work_spent() - before, ctx.budget().compilation_steps / 10);
  std::vector<std::vector<double>> scaled(8, std::vector<double>(8)); // m / 3^500, whose squares a double holds
  for (int z = 0; z < 8; ++z) {
    for (int w = 0; w < 8; ++w) {
      scaled[z][w] = divide(m[z][w], Rational(big))->to_double();
    }
  }
  std::vector<double> v(8, 1.0);
  double lambda = 0;
  for (int it = 0; it < 4000; ++it) {
    std::vector<double> u(8, 0.0);
    for (int z = 0; z < 8; ++z) {
      double dot = 0;
      for (int w = 0; w < 8; ++w) {
        dot += scaled[z][w] * v[w];
      }
      for (int w = 0; w < 8; ++w) {
        u[w] += scaled[z][w] * dot;
      }
    }
    double norm = 0;
    double before2 = 0;
    for (int w = 0; w < 8; ++w) {
      norm += u[w] * u[w];
      before2 += v[w] * v[w];
    }
    lambda = std::sqrt(norm / before2);
    for (int w = 0; w < 8; ++w) {
      v[w] = u[w] / std::sqrt(norm);
    }
  }
  const double sigma = std::sqrt(lambda); // σ₁ / 3^500
  const Rational alpha = s->bound.has_value() ? *s->bound : Rational(0);
  ASSERT_TRUE(s->bound.has_value()); // degree past 2
  const double got = divide(alpha, Rational(big))->to_double();
  EXPECT_GE(got, sigma * (1 - 1e-9));
  EXPECT_LE(got, sigma * (1 + 1e-9));
}

// I − MᵀM/σ₁² over Q(√δ), singular: L·D·Lᵀ reassembles it exactly, a pivot 0.
TEST_F(SpectralTest, LdlReassemblesASingularCompletion) {
  for (const Matrix &m :
       std::vector<Matrix>{{{Rational(1), Rational(1)}, {Rational(0), Rational(1)}},
                           {{Rational(3), Rational(0)}, {Rational(0), Rational(1)}},
                           {{Rational(1), q(1, 2)}, {q(-2, 3), Rational(4)}, {Rational(0), q(7, 5)}}}) {
    const SquaredNorm s = squared_norm(ctx, m).value();
    const QuadraticField f(s.delta);
    const std::size_t n = m.front().size();
    std::vector<std::vector<Quadratic>> c(n, std::vector<Quadratic>(n));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        Rational g(0);
        for (const std::vector<Rational> &row : m) {
          g += row[i] * row[j];
        }
        c[i][j] = QuadraticField::sub(QuadraticField::of(Rational(i == j ? 1 : 0)),
                                      f.div(QuadraticField::of(g), s.squared).value());
      }
    }
    const std::optional<Ldl> d = ldl(ctx, f, c).value();
    ASSERT_TRUE(d.has_value());
    EXPECT_TRUE(std::ranges::any_of(d->d, [](const Quadratic &p) { return QuadraticField::is_zero(p); }));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        Quadratic sum = QuadraticField::of(Rational(0));
        for (std::size_t k = 0; k < n; ++k) {
          sum = QuadraticField::add(sum, f.mul(f.mul(d->l[i][k], d->d[k]), d->l[j][k]));
        }
        EXPECT_EQ(sum, c[i][j]) << i << ", " << j;
      }
    }
  }
}

TEST_F(SpectralTest, LdlRefusesWhatIsNotSemidefinite) {
  const QuadraticField q1(Integer(1));
  const auto of = [](std::int64_t v) { return QuadraticField::of(Rational(v)); };
  EXPECT_FALSE(ldl(ctx, q1, {{of(1), of(2)}, {of(2), of(1)}}).value().has_value()); // eigenvalue −1
  EXPECT_FALSE(ldl(ctx, q1, {{of(0), of(1)}, {of(1), of(1)}}).value().has_value()); // a zero pivot, a nonzero column
  EXPECT_TRUE(ldl(ctx, q1, {{of(0), of(0)}, {of(0), of(1)}}).value().has_value());
  EXPECT_TRUE(ldl(ctx, q1, {{of(2), of(1)}, {of(1), of(2)}}).value().has_value());
}

// The largest eigenvalue of a symmetric matrix: exact where its factor has degree at most 2, and always a rational A
// with A² ≥ λ, within 2^−τ of √λ.
TEST_F(SpectralTest, LargestEigenvalueIsExactOrBounded) {
  const double slack = 1 + std::ldexp(1.0, -static_cast<int>(ctx.budget().tau));
  const std::vector<std::pair<Matrix, double>> cases = {
      {{{Rational(2), Rational(1)}, {Rational(1), Rational(2)}}, 3.0},
      {{{Rational(1), Rational(1)}, {Rational(1), Rational(0)}}, std::numbers::phi}, // indefinite, λmax > 0
      {{{q(7, 3)}}, 7.0 / 3},
      {{{Rational(2), Rational(1), Rational(0)},
        {Rational(1), Rational(2), Rational(1)},
        {Rational(0), Rational(1), Rational(2)}},
       2 + std::numbers::sqrt2},
      {{{Rational(0), Rational(0)}, {Rational(0), Rational(0)}}, 0.0},
      {{{Rational(0), Rational(1), Rational(0)},
        {Rational(1), Rational(0), Rational(1)},
        {Rational(0), Rational(1), Rational(1)}},
       1.8019377358048383}, // x³ − x² − 2x + 1: irreducible
  };
  for (const auto &[m, lambda] : cases) {
    const std::expected<TopEigenvalue, Error> top = largest_eigenvalue(ctx, m);
    ASSERT_TRUE(top.has_value()) << top.error().message;
    const double root = std::sqrt(lambda);
    EXPECT_GE(real(top->sqrt_bound), root * (1 - 1e-15));
    EXPECT_LE(real(top->sqrt_bound), root * slack + 1e-300);
    if (top->exact.has_value()) {
      EXPECT_NEAR(value(QuadraticField(top->delta), *top->exact), lambda, 1e-12);
    }
  }
  const std::expected<TopEigenvalue, Error> three = largest_eigenvalue(ctx, cases[0].first);
  ASSERT_TRUE(three.has_value());
  ASSERT_TRUE(three->exact.has_value());
  EXPECT_EQ(three->exact->a, Rational(3));
  EXPECT_EQ(largest_eigenvalue(ctx, cases[1].first)->delta, Integer(5));
  EXPECT_EQ(largest_eigenvalue(ctx, cases[4].first)->sqrt_bound, Rational(0));
  EXPECT_FALSE(largest_eigenvalue(ctx, cases[5].first)->exact.has_value()); // a cubic: only the bound
  // λ a rational square: A is √λ exactly (19/5 is not dyadic, so no rounding could give it)
  EXPECT_EQ(largest_eigenvalue(ctx, {{Rational(4)}})->sqrt_bound, Rational(2));
  const Rational square = *Rational::fraction(Integer(361), Integer(25));
  EXPECT_EQ(largest_eigenvalue(ctx, {{square}})->sqrt_bound, *Rational::fraction(Integer(19), Integer(5)));
  EXPECT_EQ(largest_eigenvalue(ctx, {{square, Rational(0)}, {Rational(0), Rational(1)}})->sqrt_bound,
            *Rational::fraction(Integer(19), Integer(5)));
  // not a square: the bound above it, within the slack
  const Rational two = largest_eigenvalue(ctx, {{Rational(2)}})->sqrt_bound;
  EXPECT_GT(two * two, Rational(2));
  EXPECT_LE(two.to_double(), std::sqrt(2.0) * slack);
}

TEST_F(SpectralTest, LargestEigenvalueRefusesWhatItCannotAnswer) {
  EXPECT_EQ(largest_eigenvalue(ctx, {}).error().code, ErrorCode::misuse);
  EXPECT_EQ(largest_eigenvalue(ctx, {{Rational(1), Rational(2)}}).error().code, ErrorCode::misuse);
  EXPECT_EQ(largest_eigenvalue(ctx, {{Rational(1), Rational(2)}, {Rational(3), Rational(1)}}).error().code,
            ErrorCode::misuse);
  EXPECT_EQ(largest_eigenvalue(ctx, {{Rational(-1), Rational(0)}, {Rational(0), Rational(-2)}}).error().code,
            ErrorCode::misuse);
}

// The scaled form, diag(√r)·m·diag(√c) (a fused sum's core): with square scales it is the scaled matrix's σ₁; with
// others, σ₁² is the largest eigenvalue of diag(c)·mᵀ·diag(r)·m, not symmetric, of real roots all the same.
TEST_F(SpectralTest, ScaledBlocks) {
  const Matrix m{{Rational(1), Rational(2)}, {Rational(-1), Rational(1)}, {Rational(0), Rational(3)}};
  const Matrix scaled{{Rational(2), Rational(12)}, {Rational(-1), Rational(3)}, {Rational(0), q(9, 2)}};
  const std::expected<SquaredNorm, Error> squares =
      squared_norm(ctx, m, {Rational(4), Rational(1), q(1, 4)}, {Rational(1), Rational(9)});
  const std::expected<SquaredNorm, Error> plain = squared_norm(ctx, scaled);
  ASSERT_TRUE(squares.has_value() && plain.has_value());
  EXPECT_EQ(squares->delta, plain->delta);
  EXPECT_EQ(squares->squared, plain->squared);
  // [[1, 1], [1, 2]] scaled by √2 on its first column: BᵀB = [[4, 3·√2], [3·√2, 5]], σ₁² = (9 + √73)/2
  const std::expected<SquaredNorm, Error> irrational =
      squared_norm(ctx, {{Rational(1), Rational(1)}, {Rational(1), Rational(2)}}, {Rational(1), Rational(1)},
                   {Rational(2), Rational(1)});
  ASSERT_TRUE(irrational.has_value());
  EXPECT_EQ(irrational->delta, Integer(73));
  EXPECT_NEAR(value(QuadraticField(irrational->delta), irrational->squared), (9 + std::sqrt(73.0)) / 2, 1e-12);
  // misuse: a scale not positive, or one too few
  EXPECT_FALSE(squared_norm(ctx, m, {Rational(1), Rational(0), Rational(1)}, {Rational(1), Rational(1)}).has_value());
  EXPECT_FALSE(squared_norm(ctx, m, {Rational(1), Rational(1)}, {Rational(1), Rational(1)}).has_value());
}

} // namespace
} // namespace marble::math
