// Sums of products of square roots of rationals decided by their form (ExactExpr.h, radical_zero; ExactRadicals.cpp):
// equal values written apart (the Carleman matrix's α, a square of a sum, a root of a square times a prime past trial
// division), and values that differ below every ball's precision, which only the form tells apart.

#include <gtest/gtest.h>

#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactRadicalsTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  XId root(XId v) { return x.sqrt(v); }
  XId root(std::int64_t v) { return root(n(v)); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactRadicalsTest, TheCarlemanAlphaWrittenTwoWays) {
  // 15/2·√3·(27/2·√2 + 72·√3) = 1620 + 405/4·√6 = 3·√3·(180·√3 + 135/4·√2)
  const XId a = x.mul(std::vector<XId>{q(15, 2), root(3), x.add(x.mul(q(27, 2), root(2)), x.mul(n(72), root(3)))});
  const XId b = x.mul(std::vector<XId>{n(3), root(3), x.add(x.mul(n(180), root(3)), x.mul(q(135, 4), root(2)))});
  EXPECT_EQ(x.equals(a, b), Truth::yes);
  EXPECT_EQ(x.equals(a, x.add(b, q(1, 1000))), Truth::no);
}

TEST_F(ExactRadicalsTest, EqualValuesWrittenApart) {
  const XId s = x.add(root(2), root(3));
  EXPECT_EQ(x.equals(x.mul(s, s), x.add(n(5), x.mul(n(2), root(6)))), Truth::yes);
  EXPECT_EQ(x.equals(x.pow(s, n(4)), x.add(n(49), x.mul(n(20), root(6)))), Truth::yes);
  EXPECT_EQ(x.equals(root(8), x.mul(n(2), root(2))), Truth::yes);
  EXPECT_EQ(x.equals(root(q(1, 2)), x.quotient(root(2), n(2))), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(root(12), root(3)), n(6)), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(std::vector<XId>{root(2), root(3), root(6)}), n(6)), Truth::yes);
  EXPECT_EQ(x.is_zero(x.sub(x.mul(root(15), root(10)), x.mul(n(5), root(6)))), Truth::yes);
  // a square of a prime past trial division: no factoring, the coprime basis splits it from 7
  const Integer p = *Integer::from_decimal("2305843009213693951"); // 2^61 − 1
  const XId big = x.number(Rational(p * p * Integer(7)));
  EXPECT_EQ(x.equals(root(big), x.mul(x.number(Rational(p)), root(7))), Truth::yes);
}

TEST_F(ExactRadicalsTest, ValuesThatDifferBelowEveryBall) {
  // √2·(1 + 2^−1100) and √2 differ by about 2^−1100, below the decider's 1024-bit balls: no by the form
  const XId tiny = x.number(*Rational::fraction(Integer(1), power2(1100)));
  const XId moved = x.mul(root(2), x.add(n(1), tiny));
  EXPECT_EQ(x.equals(moved, root(2)), Truth::no);
  EXPECT_EQ(x.is_zero(x.sub(x.add(root(2), root(3)), x.add(root(3), x.mul(root(2), x.add(n(1), tiny))))), Truth::no);
}

// Past the budget no decision, never a partial form: a product of sums of roots whose expansion has more terms than
// the nodes budget, and a power whose squaring passes it (its squaring is never cut short).
// Equal values written apart, so that only the form could decide them: unknown under a budget of 4 nodes, yes
// without (the tower, on its own terms cap, may decide the power's pair at either).
TEST(ExactRadicalsBudget, PastTheBudgetNoDecision) {
  for (const std::uint64_t nodes : {std::uint64_t{4}, Budget{}.value_size}) {
    Context ctx(Domain(), Budget{.value_size = nodes});
    Formulas formulas;
    ExactExprs x{ctx, formulas};
    const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
    const auto root = [&](std::int64_t v) { return x.sqrt(n(v)); };
    std::vector<XId> sums;
    for (const std::int64_t p : {2, 3, 5, 7}) { // (1 + √p) for four primes: 16 terms
      sums.push_back(x.add(n(1), root(p)));
    }
    const XId product = x.mul(sums);
    const XId split = x.mul(x.mul(sums[0], sums[1]), x.mul(sums[2], sums[3]));
    const Truth want = nodes == 4 ? Truth::unknown : Truth::yes;
    EXPECT_EQ(x.equals(product, split), product == split ? Truth::yes : want) << nodes;
    const XId sum = x.add(std::vector<XId>{root(2), root(3), root(5)});
    // the tower may still prove the equality inside its own terms cap: yes or unknown, never a wrong no
    const Truth same = x.equals(x.pow(sum, n(4)), x.mul(x.mul(sum, sum), x.mul(sum, sum)));
    EXPECT_TRUE(same == Truth::yes || (nodes == 4 && same == Truth::unknown)) << nodes;
  }
}

TEST_F(ExactRadicalsTest, OtherValuesAreLeftToTheBalls) {
  // a value of another kind beside radicals is an indeterminate of the formal expansion (ExactFormal.cpp):
  // e·(√2 + √3)² is e·(5 + 2√6); what only an identity of the other kind equates (log 2 + log 3 and log 6 beside a
  // radical; log π + log 2 and log 2π) is left to the enclosures: not at all (the logs of rationals alone are decided:
  // ExactEvalTest). e·e and e² are one form (e^a·e^b = e^(a + b))
  const XId unit = x.exp(n(1));
  const XId s = x.add(root(2), root(3));
  EXPECT_EQ(x.equals(x.mul(unit, x.mul(s, s)), x.mul(unit, x.add(n(5), x.mul(n(2), root(6))))), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(x.mul(unit, unit), root(2)), x.mul(x.exp(n(2)), root(2))), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(x.add(x.log(n(2)), x.log(n(3))), root(2)), x.mul(x.log(n(6)), root(2))), Truth::unknown);
  EXPECT_EQ(x.equals(x.mul(x.add(x.log(x.pi()), x.log(n(2))), root(2)), x.mul(x.log(x.mul(n(2), x.pi())), root(2))),
            Truth::unknown);
}

} // namespace
} // namespace marble::math
