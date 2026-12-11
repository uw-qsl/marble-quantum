// The Schur test's weights (Select/Schur.h), in rational arithmetic: the two inequalities hold at the
// weights returned, exactly; A is ‖U‖₂ where σ₁ and the Perron vectors are rational, and else within the margin above
// the certified bound; a pattern of several components takes the largest; the weights are positive on every level the
// pattern has.

#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "Select/Schur.h"

namespace marble::select {
namespace {

using math::Rational;

// ‖U‖₂ by the power method on UᵀU in doubles: the oracle.
double norm(unsigned levels, const std::vector<unsigned> &rows, const std::vector<unsigned> &cols,
            const std::vector<Rational> &bounds) {
  std::vector<std::vector<double>> m(levels, std::vector<double>(levels, 0.0));
  for (std::size_t k = 0; k < rows.size(); ++k) {
    m[rows[k]][cols[k]] = bounds[k].to_double();
  }
  std::vector<double> v(levels, 1.0);
  double top = 0;
  for (int it = 0; it < 20000; ++it) {
    std::vector<double> u(levels, 0.0);
    for (unsigned r = 0; r < levels; ++r) {
      for (unsigned c = 0; c < levels; ++c) {
        u[r] += m[r][c] * v[c];
      }
    }
    std::vector<double> w(levels, 0.0);
    for (unsigned r = 0; r < levels; ++r) {
      for (unsigned c = 0; c < levels; ++c) {
        w[c] += m[r][c] * u[r];
      }
    }
    double size = 0;
    for (const double e : w) {
      size += e * e;
    }
    size = std::sqrt(size);
    for (unsigned c = 0; c < levels; ++c) {
      v[c] = w[c] / size;
    }
    top = std::sqrt(size);
  }
  return top;
}

// The margin above the certificate: 2^(τ + 2 − 53), and the bound's own 2^−τ.
constexpr double kAbove = 1.0 / 524288.0 + 1.0 / 2147483648.0;

void expectSchur(unsigned levels, const std::vector<unsigned> &rows, const std::vector<unsigned> &cols,
                 const std::vector<Rational> &bounds, bool bounded, bool exact) {
  const math::Context ctx;
  const std::expected<Schur, math::Error> w = schur(ctx, levels, rows, cols, bounds, bounded);
  ASSERT_TRUE(w.has_value()) << w.error().message;
  EXPECT_TRUE(schurHolds(levels, rows, cols, bounds, *w));
  const double want = norm(levels, rows, cols, bounds);
  const double a = w->alpha.to_double();
  EXPECT_GE(a, want * (1 - 1e-12));
  EXPECT_LE(a, want * (exact ? 1 + 1e-12 : 1 + kAbove));
  EXPECT_EQ(w->exact, exact);
  for (std::size_t k = 0; k < rows.size(); ++k) {
    EXPECT_GT(w->p[rows[k]].sign(), 0);
    EXPECT_GT(w->q[cols[k]].sign(), 0);
  }
}

TEST(SchurTest, RationalNormsAreExact) {
  const Rational one(1);
  expectSchur(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {one, one, one, one}, false, true); // all ones: 2
  expectSchur(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {Rational(1), Rational(2), Rational(2), Rational(1)}, false, true); // 3
  expectSchur(2, {0, 1}, {0, 1}, {Rational(3), Rational(5)}, false, true); // diagonal: two components, 5
  expectSchur(3, {0, 1, 2}, {1, 2, 0}, {Rational(2), Rational(7), Rational(4)}, false, true); // a permutation: 7
  expectSchur(2, {0}, {1}, {Rational(9)}, false, true);                                       // one block alone
  // λI + 3P, P a cycle: normal, σ₁ = λ + 3 at the uniform vectors, a repeated root beside it (the queue's phases)
  const Rational lambda = *Rational::fraction(math::Integer(4), math::Integer(5));
  expectSchur(3, {0, 1, 2, 1, 2, 0}, {0, 1, 2, 0, 1, 2},
              {lambda, lambda, lambda, Rational(3), Rational(3), Rational(3)}, false, true);
}

TEST(SchurTest, IrrationalNormsAreCertified) {
  const Rational two(2);
  const Rational one(1);
  expectSchur(2, {0, 0, 1}, {0, 1, 1}, {one, one, one}, false, false); // σ₁ = (1 + √5)/2
  expectSchur(3, {0, 0, 0, 1, 1, 2}, {0, 1, 2, 1, 2, 2}, {one, two, one, two, one, Rational(3)}, false, false);
  // the bounds above an irrational α: no exact route
  expectSchur(2, {0, 0, 1, 1}, {0, 1, 0, 1}, {one, one, one, one}, true, false);
}

constexpr std::uint32_t kSeed = 7;
std::mt19937 generator(std::uint32_t seed) { return std::mt19937(seed); }

TEST(SchurTest, RandomPatterns) {
  std::mt19937 gen = generator(kSeed);
  for (int round = 0; round < 40; ++round) {
    const unsigned levels = 2 + gen() % 3;
    std::vector<unsigned> rows;
    std::vector<unsigned> cols;
    std::vector<Rational> bounds;
    for (unsigned r = 0; r < levels; ++r) {
      for (unsigned c = 0; c < levels; ++c) {
        if (gen() % 3 != 0) {
          rows.push_back(r);
          cols.push_back(c);
          bounds.emplace_back(static_cast<std::int64_t>(1 + gen() % 9));
        }
      }
    }
    if (rows.empty()) {
      continue;
    }
    const math::Context ctx;
    const std::expected<Schur, math::Error> w = schur(ctx, levels, rows, cols, bounds, true);
    ASSERT_TRUE(w.has_value()) << w.error().message;
    EXPECT_TRUE(schurHolds(levels, rows, cols, bounds, *w)) << round;
    const double want = norm(levels, rows, cols, bounds);
    EXPECT_GE(w->alpha.to_double(), want * (1 - 1e-12)) << round;
    EXPECT_LE(w->alpha.to_double(), want * (1 + kAbove)) << round;
  }
}

// The test itself: a weight that is too small fails, a larger A holds.
TEST(SchurTest, TheInequalitiesAreChecked) {
  const math::Context ctx;
  const std::vector<unsigned> rows{0, 0, 1};
  const std::vector<unsigned> cols{0, 1, 1};
  const std::vector<Rational> bounds{Rational(1), Rational(2), Rational(3)};
  std::expected<Schur, math::Error> w = schur(ctx, 2, rows, cols, bounds, true);
  ASSERT_TRUE(w.has_value());
  EXPECT_TRUE(schurHolds(2, rows, cols, bounds, *w));
  Schur low = *w;
  low.alpha = low.alpha * Rational(9) * *math::divide(Rational(1), Rational(10));
  EXPECT_FALSE(schurHolds(2, rows, cols, bounds, low));
  Schur zero = *w;
  zero.q[1] = Rational(0);
  EXPECT_FALSE(schurHolds(2, rows, cols, bounds, zero));
}

} // namespace
} // namespace marble::select
