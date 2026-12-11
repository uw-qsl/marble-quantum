// Nested square roots decided exactly (ExactTower.cpp): √(3 + 2√2) = 1 + √2 and
// the like, each root adjoined to the tower only after deciding that its radicand is no square in it; values that
// differ below every ball; the two forms of one root; a tower past its degree.

#include <gtest/gtest.h>

#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactTowerTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId root(XId v) { return x.sqrt(v); }
  XId root(std::int64_t v) { return root(n(v)); }
  XId pow2(std::int64_t k) { return x.number(*Rational::fraction(Integer(1), power2(static_cast<std::uint64_t>(k)))); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactTowerTest, ARootOfASumThatIsASquare) {
  // (1 + √2)², (√2 + √3)², (2 + √3), (1 + √5)² as radicands
  EXPECT_EQ(x.equals(root(x.add(n(3), x.mul(n(2), root(2)))), x.add(n(1), root(2))), Truth::yes);
  EXPECT_EQ(x.equals(root(x.add(n(5), x.mul(n(2), root(6)))), x.add(root(2), root(3))), Truth::yes);
  EXPECT_EQ(x.equals(root(x.add(n(7), x.mul(n(4), root(3)))), x.add(n(2), root(3))), Truth::yes);
  EXPECT_EQ(x.equals(root(x.add(n(6), x.mul(n(2), root(5)))), x.add(n(1), root(5))), Truth::yes);
  // √(2 + √3) = (√6 + √2)/2
  EXPECT_EQ(x.equals(root(x.add(n(2), root(3))), x.quotient(x.add(root(6), root(2)), n(2))), Truth::yes);
  // and not the neighbours
  EXPECT_EQ(x.equals(root(x.add(n(3), x.mul(n(2), root(2)))), x.add(n(1), root(3))), Truth::no);
  EXPECT_EQ(x.equals(root(x.add(n(3), x.mul(n(2), root(2)))), x.sub(root(2), n(1))), Truth::no);
}

// √(1 + √2) is no element of Q(√2): adjoined, not folded; its square is 1 + √2 and its product with itself is that.
TEST_F(ExactTowerTest, ARootThatIsNoSquareIsAdjoined) {
  const XId r = root(x.add(n(1), root(2)));
  EXPECT_EQ(x.is_zero(x.sub(x.mul(r, r), x.add(n(1), root(2)))), Truth::yes);
  EXPECT_EQ(x.is_zero(x.sub(x.pow(r, n(4)), x.add(n(3), x.mul(n(2), root(2))))), Truth::yes);
  EXPECT_EQ(x.equals(x.pow(r, n(2)), x.add(n(1), root(2))), Truth::yes);
  EXPECT_EQ(x.equals(r, x.add(n(1), root(2))), Truth::no);
  // a quotient by a root: r / r = 1, r · (1/r) − 1 = 0
  EXPECT_EQ(x.is_zero(x.sub(x.quotient(r, r), n(1))), Truth::yes);
  EXPECT_EQ(x.is_zero(x.sub(x.mul(r, x.quotient(n(1), r)), n(1))), Truth::yes);
  // two nested roots of one radicand, and of its multiple by a square
  EXPECT_EQ(x.equals(root(x.mul(n(4), x.add(n(1), root(2)))), x.mul(n(2), r)), Truth::yes);
  // a depth of two: √(1 + √(1 + √2))² = 1 + √(1 + √2)
  const XId s = root(x.add(n(1), r));
  EXPECT_EQ(x.is_zero(x.sub(x.mul(s, s), x.add(n(1), r))), Truth::yes);
}

// Values that differ below every ball (1024 bits) are told apart by the tower, as the flat form tells apart roots of
// rationals.
TEST_F(ExactTowerTest, ValuesThatDifferBelowEveryBall) {
  const XId r = root(x.add(n(1), root(2)));
  const XId moved = x.mul(r, x.add(n(1), pow2(1200)));
  EXPECT_EQ(x.equals(moved, r), Truth::no);
  EXPECT_EQ(x.is_zero(x.sub(x.mul(moved, moved), x.mul(r, r))), Truth::no);
}

// √(1 + 2^−60·√2) and 2^−30·√(2^60 + √2) are one value, and have one form (the sum's content out of the
// root: 2^−60 = (2^−30)²), so that they are equal before any test.
TEST_F(ExactTowerTest, TheContentOfARadicandIsOutOfTheRoot) {
  const XId a = root(x.add(n(1), x.mul(pow2(60), root(2))));
  const XId b = x.mul(pow2(30), root(x.add(x.number(Rational(power2(60))), root(2))));
  EXPECT_EQ(a, b);
  EXPECT_EQ(x.equals(a, b), Truth::yes);
  // a content that is not a square: √(2 + 2√3) = √2·√(1 + √3), the same form either way
  const XId c = root(x.add(n(2), x.mul(n(2), root(3))));
  const XId d = x.mul(root(2), root(x.add(n(1), root(3))));
  EXPECT_EQ(x.equals(c, d), Truth::yes);
  // a primitive radicand has its coefficients integers with gcd 1: 1/2 + √3/3 scaled by 6 is 3 + 2√3
  const XId e = root(x.add(x.number(*Rational::fraction(Integer(1), Integer(2))), x.quotient(root(3), n(3))));
  const XId f = x.quotient(root(x.add(n(3), x.mul(n(2), root(3)))), root(6));
  EXPECT_EQ(x.equals(e, f), Truth::yes);
}

// A radicand that is d times a square (the quadratic formula's a/d branch: y = w·g): √(1 + √2)·√(√2 − 1) = √(2 − 1) =
// 1; and a root of a negative value, √(1 − √2), which has no real value: never decided, the safe branch.
TEST_F(ExactTowerTest, ARadicandDTimesASquareAndANegativeOne) {
  const XId up = root(x.add(n(1), root(2)));
  const XId down = root(x.sub(root(2), n(1)));
  EXPECT_EQ(x.equals(x.mul(up, down), n(1)), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(up, down), n(2)), Truth::no);
  // √(2 − √2), no square in Q(√2) nor 1 + √2 times one in Q(√2, √(1 + √2)): adjoined, its square its radicand
  const XId twice = root(x.sub(n(2), root(2)));
  EXPECT_EQ(x.is_zero(x.sub(x.mul(twice, twice), x.sub(n(2), root(2)))), Truth::yes);
  const XId negative = root(x.sub(n(1), root(2)));
  EXPECT_NE(x.is_zero(x.sub(negative, negative)), Truth::no); // the difference of a value and itself is never nonzero
  EXPECT_NE(x.equals(x.mul(negative, negative), x.sub(n(1), root(2))), Truth::no);
}

// The tower is bounded by Budget::value_size (2^k coordinates) and the meter: past it no decision, never a partial one.
TEST(ExactTowerBudget, PastTheDegreeNoDecision) {
  for (const std::uint64_t nodes : {std::uint64_t{4}, Budget{}.value_size}) {
    Context ctx(Domain(), Budget{.value_size = nodes});
    Formulas formulas;
    ExactExprs x{ctx, formulas};
    const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
    // three independent nested roots: degree 8
    const XId a = x.sqrt(x.add(n(1), x.sqrt(n(2))));
    const XId b = x.sqrt(x.add(n(1), x.sqrt(n(3))));
    const XId c = x.sqrt(x.add(n(1), x.sqrt(n(5))));
    const XId sum = x.add(std::vector<XId>{a, b, c});
    const XId twice = x.add(sum, sum);
    const Truth want = nodes == 4 ? Truth::unknown : Truth::yes;
    EXPECT_EQ(x.equals(twice, x.mul(n(2), sum)), twice == x.mul(n(2), sum) ? Truth::yes : want) << nodes;
    EXPECT_EQ(x.is_zero(x.sub(x.mul(sum, sum),
                              x.add(std::vector<XId>{
                                  x.mul(a, a), x.mul(b, b), x.mul(c, c),
                                  x.mul(n(2), x.add(std::vector<XId>{x.mul(a, b), x.mul(a, c), x.mul(b, c)}))}))),
              want)
        << nodes;
  }
}

// A decision cut short by what the meter around it had left is the cut's answer, not the value's: asked again with
// room, it is decided. A recipe's limit is its own only where the meter around has that much left (MeterScope), so an
// answer kept from a cut would answer for what was asked before. √(3 + 2√2) − (1 + √2) is 0, which only the tower
// decides; it is asked first inside a candidate of every size up to the one that decides it, then outside.
TEST(ExactTowerBudget, ADecisionCutByTheMeterAroundIsAskedAgain) {
  std::uint64_t cut = 0; // the candidates whose answer was cut
  for (std::uint64_t steps = 1; steps <= Budget{}.decision_steps; steps *= 2) {
    Context ctx;
    Formulas formulas;
    ExactExprs x{ctx, formulas};
    const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
    const XId zero = x.sub(x.sqrt(x.add(n(3), x.mul(n(2), x.sqrt(n(2))))), x.add(n(1), x.sqrt(n(2))));
    Truth inside = Truth::unknown;
    {
      const MeterScope candidate(ctx, ScopeKind::attempt, steps);
      inside = x.is_zero(zero);
    }
    EXPECT_EQ(x.is_zero(zero), Truth::yes) << steps;
    if (inside == Truth::yes) {
      break;
    }
    ++cut;
  }
  EXPECT_GT(cut, 0U); // the question was cut at least once
}

} // namespace
} // namespace marble::math
