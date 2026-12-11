// Linear systems over Q (math/lib/RationalSolve.h): a consistent system's particular solution and nullspace, an
// inconsistent one, no rows, a zero column, a rank-deficient one, and least squares with no unknowns and with some.

#include <gtest/gtest.h>

#include "Metered.h"
#include "RationalSolve.h"
#include "marble/math/Budget.h"

namespace marble::math::detail {
namespace {

using Matrix = std::vector<std::vector<Rational>>;

Rational q(std::int64_t p, std::int64_t r) { return *Rational::fraction(Integer(p), Integer(r)); }

// Every solution a·(x₀ + Σ c_f·n_f) = b, checked at x₀ and at x₀ + each n_f.
void expectSolves(const Matrix &a, const std::vector<Rational> &b, const Solutions &s) {
  const auto apply = [&](const std::vector<Rational> &x) {
    std::vector<Rational> out(a.size());
    for (std::size_t r = 0; r < a.size(); ++r) {
      for (std::size_t c = 0; c < x.size(); ++c) {
        out[r] += a[r][c] * x[c];
      }
    }
    return out;
  };
  EXPECT_EQ(apply(s.particular), b);
  for (const std::vector<Rational> &n : s.nullspace) {
    EXPECT_EQ(apply(n), std::vector<Rational>(a.size()));
  }
}

class RationalSolveTest : public ::testing::Test {
protected:
  Budget budget;
  Meter meter{budget};
};

TEST_F(RationalSolveTest, AConsistentSystemAndItsNullspace) {
  const Matrix a = {{Rational(1), Rational(2), Rational(3)}, {Rational(2), Rational(4), Rational(7)}};
  const std::vector<Rational> b = {Rational(1), q(5, 2)};
  const auto s = solve_rational(meter, a, b, 3);
  ASSERT_TRUE(s.has_value());
  ASSERT_TRUE(s->has_value());
  const Solutions &solved = **s;
  EXPECT_EQ(solved.nullspace.size(), 1U); // rank 2 of 3
  expectSolves(a, b, solved);
}

TEST_F(RationalSolveTest, AnInconsistentSystemHasNone) {
  const Matrix a = {{Rational(1), Rational(1)}, {Rational(2), Rational(2)}};
  const auto s = solve_rational(meter, a, {Rational(1), Rational(3)}, 2);
  ASSERT_TRUE(s.has_value());
  EXPECT_FALSE(s->has_value());
}

TEST_F(RationalSolveTest, NoRowsAZeroColumnAndRankDeficiency) {
  const auto none = solve_rational(meter, {}, {}, 3); // every x: the nullspace is the whole space
  ASSERT_TRUE(none.has_value());
  ASSERT_TRUE(none->has_value());
  const Solutions &everything = **none;
  EXPECT_EQ(everything.particular, std::vector<Rational>(3));
  EXPECT_EQ(everything.nullspace.size(), 3U);
  const Matrix zero = {{Rational(0), Rational(1)}, {Rational(0), Rational(2)}}; // column 0 free, rank 1
  const auto s = solve_rational(meter, zero, {Rational(1), Rational(2)}, 2);
  ASSERT_TRUE(s.has_value());
  ASSERT_TRUE(s->has_value());
  const Solutions &solved = **s;
  EXPECT_EQ(solved.nullspace.size(), 1U);
  expectSolves(zero, {Rational(1), Rational(2)}, solved);
  const auto ragged = solve_rational(meter, {{Rational(1)}}, {Rational(1)}, 2);
  ASSERT_FALSE(ragged.has_value());
  EXPECT_EQ(ragged.error().code, ErrorCode::internal);
}

TEST_F(RationalSolveTest, LeastSquares) {
  const auto empty = least_squares(meter, {{}, {}}, {Rational(1), Rational(2)}, 0); // no unknowns
  ASSERT_TRUE(empty.has_value());
  EXPECT_TRUE(empty->empty());
  // ‖(x, x) + (−1, −3)‖ least at x = 2; a rank-deficient q (two equal columns) takes any minimizer: x₁ + x₂ = 2
  const auto one = least_squares(meter, {{Rational(1)}, {Rational(1)}}, {Rational(-1), Rational(-3)}, 1);
  ASSERT_TRUE(one.has_value());
  EXPECT_EQ(*one, std::vector<Rational>{Rational(2)});
  const auto two =
      least_squares(meter, {{Rational(1), Rational(1)}, {Rational(1), Rational(1)}}, {Rational(-1), Rational(-3)}, 2);
  ASSERT_TRUE(two.has_value());
  EXPECT_EQ((*two)[0] + (*two)[1], Rational(2));
}

// The elimination is charged before it runs, a step for every 1,024 operations (Metered.h): a 32 × 32 system's.
TEST_F(RationalSolveTest, TheWorkIsCharged) {
  constexpr std::size_t kSize = 32;
  Matrix a(kSize, std::vector<Rational>(kSize));
  for (std::size_t i = 0; i < kSize; ++i) {
    for (std::size_t j = 0; j < kSize; ++j) {
      a[i][j] = Rational(static_cast<std::int64_t>(i == j ? kSize : (i * j) % 3));
    }
  }
  const std::uint64_t before = meter.spent();
  ASSERT_TRUE(solve_rational(meter, a, std::vector<Rational>(kSize, Rational(1)), kSize).has_value());
  EXPECT_GT(meter.spent(), before);
}

} // namespace
} // namespace marble::math::detail
