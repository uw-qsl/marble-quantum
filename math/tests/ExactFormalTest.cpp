// Values equal as polynomials in formal indeterminates (ExactExpr.h, formally_equal; ExactFormal.cpp): one α reached by
// two routes in selection, a sum of products distributed one way and the other over nested
// roots, which the difference's tower left undecided; roots of rationals merged by gcds (√2·√6 = 2·√3); and what the
// expansion does not decide is left to the zero test (a value that differs below every ball).

#include <gtest/gtest.h>

#include "IsolatedTest.h"

#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactFormalTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  XId root(XId v) { return x.sqrt(v); }
  XId root(std::int64_t v) { return root(n(v)); }
  XId nested(std::int64_t a, std::int64_t b) { return root(x.add(n(a), x.mul(n(2), root(b)))); } // √(a + 2√b)
  XId mul(std::vector<XId> f) { return x.mul(f); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// ½·S·(√5 + ½·t) + 4√2·S against ½√5·S + ¼·t·S + 4√2·S, S = √(94 + 2√229), t = √(214 + 2√9469)
TEST_F(ExactFormalTest, ASumOfProductsDistributedTwoWays) {
  const XId s = nested(94, 229);
  const XId t = nested(214, 9469);
  const XId a = x.add(mul({q(1, 2), s, x.add(root(5), x.mul(q(1, 2), t))}), mul({n(4), root(2), s}));
  const XId b = x.add(std::vector<XId>{mul({q(1, 2), root(5), s}), mul({q(1, 4), t, s}), mul({n(4), root(2), s})});
  EXPECT_EQ(x.equals(a, b), Truth::yes);
  EXPECT_EQ(x.equals(a, x.add(b, mul({q(1, 1000), s}))), Truth::no);
}

TEST(ExactFormalDepthDeathTest, PublicEqualityOfSharedAndFlatSums) {
  test::expectChildSuccess([&] {
    for (const int depth : {32, 100'000}) {
      Context context;
      Formulas formulas;
      ExactExprs values(context, formulas);
      const XId pi = values.pi();
      const XId one = values.number(1);
      XId shared = pi;
      for (int i = 0; i < depth; ++i) {
        shared = values.butterfly(shared, one, false);
      }
      const XId flat = values.add(pi, values.number(depth));
      EXPECT_NE(shared, flat);
      EXPECT_EQ(values.equals(shared, flat), Truth::yes) << depth;
      EXPECT_EQ(values.equals(shared, values.add(pi, values.number(depth + 1))), Truth::no) << depth;
    }
  });
}

// √6·t + 32√3 against 2√2·(8√6 + ½√3·t): √2·√6 = 2√3 and √2·√3 = √6 by gcds
TEST_F(ExactFormalTest, RootsOfRationalsMergeInAMonomial) {
  const XId t = nested(214, 9469);
  const XId a = x.add(x.mul(root(6), t), x.mul(n(32), root(3)));
  const XId b = mul({n(2), root(2), x.add(x.mul(n(8), root(6)), mul({q(1, 2), root(3), t}))});
  EXPECT_EQ(x.equals(a, b), Truth::yes);
  EXPECT_EQ(x.equals(mul({root(2), root(3), t}), x.mul(root(6), t)), Truth::yes);
  EXPECT_EQ(x.equals(mul({root(10), root(15), t}), mul({n(5), root(6), t})), Truth::yes);
}

// a nested root's square is its radicand: (√(3 + 2√2))²·S = (3 + 2√2)·S
TEST_F(ExactFormalTest, ARootSquaredIsItsRadicand) {
  const XId r = nested(3, 2);
  const XId s = nested(94, 229);
  EXPECT_EQ(x.equals(mul({r, r, s}), x.mul(x.add(n(3), x.mul(n(2), root(2))), s)), Truth::yes);
  EXPECT_EQ(x.equals(mul({x.pow(x.add(r, n(1)), n(2)), s}),
                     x.mul(x.add(std::vector<XId>{n(4), x.mul(n(2), root(2)), x.mul(n(2), r)}), s)),
            Truth::yes);
}

// unequal expansions say nothing: a value 2^−1100 off, below every ball, is still told apart by the zero test
TEST_F(ExactFormalTest, UnequalExpansionsLeaveTheZeroTest) {
  const XId tiny = x.number(*Rational::fraction(Integer(1), power2(1100)));
  EXPECT_EQ(x.equals(x.mul(root(2), x.add(n(1), tiny)), root(2)), Truth::no);
}

// roots of negative radicands do not merge (√−2·√−3 = −√6): never yes, the balls tell them apart
TEST_F(ExactFormalTest, RootsOfNegativesDoNotMerge) {
  const XId t = nested(214, 9469);
  EXPECT_EQ(x.equals(mul({root(-2), root(-3), t}), x.mul(root(6), t)), Truth::no);
  EXPECT_EQ(x.equals(mul({root(-2), root(-3), t}), x.neg(x.mul(root(6), t))), Truth::yes);
}

// a quotient by a divisor whose expansion is 0 is 0 (a / 0 = 0), by one that is a rational a scale
TEST_F(ExactFormalTest, AQuotientByZeroOrByARational) {
  const XId t = nested(214, 9469);
  const XId zero = x.sub(x.mul(root(2), root(2)), n(2));
  EXPECT_EQ(x.equals(x.quotient(t, x.add(zero, x.mul(t, n(0)))), n(0)), Truth::yes);
  EXPECT_EQ(x.equals(x.quotient(x.mul(n(3), t), n(6)), x.mul(q(1, 2), t)), Truth::yes);
}

// (v² − 1)/(v − 1) is v + 1, v an indeterminate (π, an exponential, a logarithm): a quotient by a value decided not 0
// is cross-multiplied, where the expansion alone takes it as one indeterminate and no ball tells equal values apart
TEST_F(ExactFormalTest, AQuotientByAValueDecidedNotZeroIsCrossMultiplied) {
  const XId tiny = x.number(*Rational::fraction(Integer(1), power2(1100)));
  for (const XId v : {x.pi(), x.exp(q(1, 4)), x.log(n(3))}) {
    const XId sum = x.add(n(1), v);
    const XId fraction = x.quotient(x.sub(x.mul(v, v), n(1)), x.sub(v, n(1)));
    EXPECT_EQ(x.equals(sum, fraction), Truth::yes) << x.text(v);
    EXPECT_EQ(x.is_zero(x.sub(sum, fraction)), Truth::yes) << x.text(v);
    EXPECT_EQ(x.less(sum, fraction), Truth::no) << x.text(v);
    EXPECT_EQ(x.less(fraction, sum), Truth::no) << x.text(v);
    EXPECT_NE(x.equals(x.add(sum, tiny), fraction), Truth::yes) << x.text(v); // unequal fractions say nothing
    EXPECT_EQ(x.equals(x.add(sum, q(1, 1000)), fraction), Truth::no) << x.text(v);
  }
}

// fractions over different divisors are put over one; a fraction's fraction and a negative whole power are fractions
TEST_F(ExactFormalTest, FractionsOverDifferentDivisors) {
  const XId pi = x.pi();
  const XId e = x.exp(n(1));
  const XId below = x.sub(pi, n(1));
  const XId above = x.add(pi, n(1));
  // 1/(π − 1) − 1/(π + 1) = 2/(π² − 1)
  EXPECT_EQ(
      x.equals(x.sub(x.quotient(n(1), below), x.quotient(n(1), above)), x.quotient(n(2), x.sub(x.mul(pi, pi), n(1)))),
      Truth::yes);
  // 1/(1/(π + 1)) = π + 1, (π·e + e)/(e·(π + 1)) = 1, (π − 1)^(−1) = 1/(π − 1)
  EXPECT_EQ(x.equals(x.quotient(n(1), x.quotient(n(1), above)), above), Truth::yes);
  EXPECT_EQ(x.equals(x.quotient(x.add(x.mul(pi, e), e), x.mul(e, above)), n(1)), Truth::yes);
  EXPECT_EQ(x.equals(x.pow(below, n(-1)), x.quotient(n(1), below)), Truth::yes);
  // e/(π − 1) + π/(e + 2) = (e² + 2e + π² − π)/((π − 1)(e + 2))
  EXPECT_EQ(x.equals(x.add(x.quotient(e, below), x.quotient(pi, x.add(e, n(2)))),
                     x.quotient(x.add(std::vector<XId>{x.mul(e, e), x.mul(n(2), e), x.mul(pi, pi), x.neg(pi)}),
                                x.mul(below, x.add(e, n(2))))),
            Truth::yes);
  EXPECT_NE(x.equals(x.add(x.quotient(e, below), x.quotient(pi, x.add(e, n(2)))),
                     x.quotient(x.add(std::vector<XId>{x.mul(e, e), x.mul(n(2), e), x.mul(pi, pi), pi}),
                                x.mul(below, x.add(e, n(2))))),
            Truth::yes);
}

// a geometric sum's closed form against its terms, at m terms: (e^(m/4) − 1)/(e^(1/4) − 1) = 1 + e^(1/4) + … +
// e^((m − 1)/4), what selection asks of one α reached as a sum's points and as its closed form
TEST_F(ExactFormalTest, AGeometricSumsClosedFormIsItsTerms) {
  for (const int terms : {2, 3, 8, 32}) {
    std::vector<XId> points;
    points.reserve(static_cast<std::size_t>(terms));
    for (int k = 0; k < terms; ++k) {
      points.push_back(x.exp(q(k, 4)));
    }
    const XId closed = x.quotient(x.sub(x.exp(q(terms, 4)), n(1)), x.sub(x.exp(q(1, 4)), n(1)));
    EXPECT_EQ(x.equals(x.add(points), closed), Truth::yes) << terms;
    points.back() = x.exp(q(terms, 4));
    EXPECT_EQ(x.equals(x.add(points), closed), Truth::no) << terms;
  }
}

// a divisor decided 0 is never cross-multiplied: (π·z)/z is 0 where z is (a / 0 = 0), not π. z = log 6 − log 2 − log 3
// stays written (no number is made of it) and is 0 by the decision of its logs. The 0 its quotient is holds under a
// product, a power and a reciprocal too, beside a fraction that is cross-multiplied; and a divisor that is 0 only by
// the fractions themselves (1/F(e), F(v) = (v² − 1)/(v − 1) − (v + 1)) is found 0 the same way.
TEST_F(ExactFormalTest, AQuotientByAValueDecidedZeroIsZero) {
  const XId pi = x.pi();
  const XId e = x.exp(n(1));
  const XId z = x.add(std::vector<XId>{x.log(n(6)), x.neg(x.log(n(2))), x.neg(x.log(n(3)))});
  ASSERT_FALSE(x.rational(z).has_value()) << "folded as built: " << x.text(z);
  ASSERT_EQ(x.is_zero(z), Truth::yes);
  const XId quotient = x.quotient(x.mul(pi, n(7)), z);
  EXPECT_NE(x.equals(quotient, x.mul(pi, n(7))), Truth::yes);
  EXPECT_EQ(x.equals(x.add(n(1), quotient), n(1)), Truth::yes);
  const auto crossed = [&](XId v) { return x.quotient(x.sub(x.mul(v, v), n(1)), x.sub(v, n(1))); }; // v + 1
  const XId sum = x.add(pi, n(1));
  EXPECT_EQ(x.equals(x.add(crossed(pi), x.quotient(n(7), z)), sum), Truth::yes);
  EXPECT_EQ(x.equals(x.add(crossed(pi), x.mul(e, x.quotient(n(7), z))), sum), Truth::yes) << "under a product";
  EXPECT_EQ(x.equals(x.add(crossed(pi), x.pow(x.quotient(n(7), z), n(2))), sum), Truth::yes) << "under a power";
  EXPECT_EQ(x.equals(x.add(crossed(pi), x.pow(z, n(-1))), sum), Truth::yes) << "a reciprocal of 0";
  const auto difference = [&](XId v) { return x.sub(crossed(v), x.add(v, n(1))); }; // F(v) = 0
  const XId q = x.quotient(n(1), difference(e));                                    // 1 / 0 = 0
  EXPECT_EQ(x.is_zero(x.add(std::vector<XId>{difference(pi), x.mul(e, x.add(pi, q)), x.neg(x.mul(e, pi))})),
            Truth::yes);
  EXPECT_EQ(x.is_zero(x.add(std::vector<XId>{difference(pi), x.pow(x.add(pi, q), n(2)), x.neg(x.mul(pi, pi))})),
            Truth::yes);
}

// Its work follows what is written. The closed form of 2m terms against its points; a sum of m fractions over m
// different divisors that each reduce over their own divisor (1/(π + j) − (π + j + 1)/(π + j) is −1; ((d + 2)² − 4)/d −
// (d + 4) is 0): fractions of one divisor are added before any two divisors are multiplied; and a divisor inside a
// divisor inside a divisor, m deep, none decided (z = 2^(log 3) − 3^(log 2) is 0 by no form read here): each is asked
// once for the decision, where asking each again under every divisor above it took 2^m questions.
TEST(ExactFormalWork, AFractionsWorkFollowsItsTerms) {
  const auto ladder = [](const auto &steps) {
    std::vector<std::uint64_t> out;
    for (const int size : {32, 64, 128}) {
      out.push_back(steps(size));
    }
    return out;
  };
  const auto linear = [](const std::vector<std::uint64_t> &steps, const char *what) {
    EXPECT_LE(steps[2], 3 * steps[1]) << what << ": " << steps[0] << ", " << steps[1] << ", " << steps[2];
  };
  linear(ladder([](int terms) {
           Context ctx;
           Formulas formulas;
           ExactExprs x{ctx, formulas};
           const auto q = [&](std::int64_t p, std::int64_t r) {
             return x.number(*Rational::fraction(Integer(p), Integer(r)));
           };
           std::vector<XId> points;
           points.reserve(static_cast<std::size_t>(terms));
           for (int k = 0; k < terms; ++k) {
             points.push_back(x.exp(q(k, 4)));
           }
           const XId closed = x.quotient(x.sub(x.exp(q(terms, 4)), q(1, 1)), x.sub(x.exp(q(1, 4)), q(1, 1)));
           const XId sum = x.add(points);
           const std::uint64_t before = ctx.work_spent();
           EXPECT_EQ(x.equals(sum, closed), Truth::yes) << terms;
           return ctx.work_spent() - before;
         }),
         "a closed form against its terms");
  for (const bool vanishing : {false, true}) {
    linear(ladder([&](int divisors) {
             Context ctx;
             Formulas formulas;
             ExactExprs x{ctx, formulas};
             const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
             std::vector<XId> terms;
             for (int j = 0; j < divisors; ++j) {
               const XId d = x.add(x.pi(), n(j));
               if (vanishing) { // ((d + 2)² − 4)/d − (d + 4)
                 terms.push_back(x.quotient(x.sub(x.pow(x.add(d, n(2)), n(2)), n(4)), d));
                 terms.push_back(x.neg(x.add(d, n(4))));
               } else { // 1/d − (d + 1)/d, and 1 to cancel it
                 terms.push_back(x.quotient(n(1), d));
                 terms.push_back(x.neg(x.quotient(x.add(d, n(1)), d)));
                 terms.push_back(n(1));
               }
             }
             const XId sum = x.add(terms);
             const std::uint64_t before = ctx.work_spent();
             EXPECT_EQ(x.is_zero(sum), Truth::yes) << divisors;
             return ctx.work_spent() - before;
           }),
           vanishing ? "fractions that vanish over their own divisors" : "fractions that are numbers over their own");
  }
  linear(ladder([](int depth) {
           Context ctx;
           Formulas formulas;
           ExactExprs x{ctx, formulas};
           const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
           const XId z = x.sub(x.pow(n(2), x.log(n(3))), x.pow(n(3), x.log(n(2))));
           EXPECT_EQ(x.is_zero(z), Truth::unknown) << "decided now: take another undecided zero";
           XId v = z;
           for (int j = 1; j <= depth; ++j) {
             v = x.add(x.quotient(n(j), x.add(v, z)), z);
           }
           const std::uint64_t before = ctx.work_spent();
           EXPECT_NE(x.is_zero(v), Truth::no) << depth; // 0 by the convention at every level; undecided here
           return ctx.work_spent() - before;
         }),
         "divisors nested in divisors");
}

// a power past the budget's nodes is one indeterminate, never expanded (a monomial of 2^40 factors): the roots beside
// it still merge
TEST(ExactFormalBudget, APowerPastTheNodesIsAnIndeterminate) {
  Context ctx(Domain(), Budget{.value_size = 4});
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  const XId big = x.pow(x.pi(), x.number(Rational(power2(40))));
  const XId root2 = x.sqrt(x.number(Rational(2)));
  const XId root3 = x.sqrt(x.number(Rational(3)));
  EXPECT_EQ(x.equals(x.mul(std::vector<XId>{big, root2, root3}), x.mul(big, x.sqrt(x.number(Rational(6))))),
            Truth::yes);
}

// an account too small for one product gives no expansion, so no answer from it: the pair the expansion decides is
// left undecided, never answered wrong
TEST(ExactFormalBudget, PastTheAccountNoAnswer) {
  Context ctx(Domain(), Budget{.compilation_steps = 1});
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
  const auto nested = [&](std::int64_t a, std::int64_t b) { return x.sqrt(x.add(n(a), x.mul(n(2), x.sqrt(n(b))))); };
  const XId s = nested(94, 229);
  const XId t = nested(214, 9469);
  const XId half = x.number(*Rational::fraction(Integer(1), Integer(2)));
  const XId a = x.add(x.mul(std::vector<XId>{half, s, x.add(x.sqrt(n(5)), x.mul(half, t))}), x.mul(n(4), s));
  const XId b = x.add(std::vector<XId>{x.mul(std::vector<XId>{half, x.sqrt(n(5)), s}),
                                       x.mul(std::vector<XId>{half, half, t, s}), x.mul(n(4), s)});
  EXPECT_NE(x.equals(a, b), Truth::no);
}

} // namespace
} // namespace marble::math
