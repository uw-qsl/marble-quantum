// The series of small_sign (ExactSmall.h): a term never lies at or past the rest's power, so that lead() measures the
// rest from there. Scaled by 1/2, the term t^5 of a series whose rest is rho·t^6 stays t^5, below the rest (moving a
// rational's powers of q into the power would make (1/2)·t^5 become t^6 at the rest's power, and lead() would read the
// rest from the next term, below what it is). Only the long division's rest-free copies move them
// (put_normal), where (1/2)·t^5 is t^6.

#include <gtest/gtest.h>

#include "ExactSmall.h"
#include "marble/math/ExactExpr.h"

namespace marble::math::small {

struct SmallSeriesTest : ::testing::Test {
  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  Rational half = *Rational::fraction(Integer(1), Integer(2));
  Shared shared{.x = x, .t = half, .halving = 1, .open = {}, .zeros = Zeros(x, half, 1)};
  Small small{shared, 1};

  std::optional<Series> scaled(const Series &s, XId c, const Rational &bound) {
    return small.scaled(s, c, bound, Integer(0));
  }
  bool put_normal(Series &s, const Integer &e, XId c) { return small.put_normal(s, e, c); }
};

TEST_F(SmallSeriesTest, AScaledTermStaysBelowTheRest) {
  const Series s{.terms = {{Integer(0), x.number(Rational(1))}, {Integer(5), x.number(Rational(1))}},
                 .rho = Rational(1),
                 .top = Integer(6)};
  const std::optional<Series> out = scaled(s, x.number(half), half);
  ASSERT_TRUE(out.has_value());
  for (const auto &[e, c] : out->terms) {
    EXPECT_LT(e, out->top) << x.text(c);
  }
  EXPECT_EQ(out->terms.size(), 2U);
  EXPECT_EQ(out->rho, half);
  Series normal{.terms = {}, .rho = Rational(0), .top = Integer(0)};
  ASSERT_TRUE(put_normal(normal, Integer(5), x.number(half)));
  ASSERT_EQ(normal.terms.size(), 1U);
  EXPECT_EQ(normal.terms.begin()->first, Integer(6)); // (1/2)·t^5 is t^6
}

} // namespace marble::math::small
