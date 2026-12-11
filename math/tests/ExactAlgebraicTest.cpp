// Algebraic numbers in the exact expressions (ExactAlgebraic.h): a root
// of an integer polynomial and the parts of one as nodes, their enclosures, their exact equality, sign and order, their
// text, and the words the reader takes.

#include <limits>

#include <gtest/gtest.h>

#include "IsolatedTest.h"

#include "ExactAlgebraic.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/ExactValueQueries.h"

namespace marble::math {
namespace {

using Algebraic = ExactExprs::Algebraic;

// A root of an integer polynomial as a node, and the multiplicity of its factor.
struct Root {
  XId node;
  std::uint64_t multiplicity = 1;
};

class ExactAlgebraicTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  static std::vector<Integer> poly(std::initializer_list<std::int64_t> coefficients) {
    std::vector<Integer> out;
    for (const std::int64_t c : coefficients) {
      out.emplace_back(c);
    }
    return out;
  }
  // The roots of the polynomial (lowest coefficient first), as nodes.
  std::vector<Root> roots(std::initializer_list<std::int64_t> coefficients) {
    detail::IntPoly p;
    slong i = 0;
    for (const std::int64_t c : coefficients) {
      fmpz_poly_set_coeff_si(p.get(), i++, c);
    }
    std::vector<Root> out;
    for (LocatedRoot &r : locate_roots(p)) {
      out.push_back(Root{.node = x.algebraic().node(std::move(r.value), r.place), .multiplicity = r.multiplicity});
    }
    return out;
  }
  // The real root of x³ − 2, the one of x⁵ − x − 1
  XId cube() {
    for (const Root &r : roots({-2, 0, 0, 1})) {
      if (x.is_real(r.node) == Truth::yes) {
        return r.node;
      }
    }
    ADD_FAILURE();
    return n(0);
  }
  XId quintic() {
    for (const Root &r : roots({-1, -1, 0, 0, 0, 1})) {
      if (x.is_real(r.node) == Truth::yes) {
        return r.node;
      }
    }
    ADD_FAILURE();
    return n(0);
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactAlgebraicTest, RationalsAndRealQuadraticsFoldToTheirRadicals) {
  const std::vector<Root> two = roots({6, -5, 1}); // x² − 5x + 6 = (x − 2)(x − 3)
  ASSERT_EQ(two.size(), 2U);
  EXPECT_TRUE((two[0].node == n(2) && two[1].node == n(3)) || (two[0].node == n(3) && two[1].node == n(2)));
  const std::vector<Root> surd = roots({-2, 0, 1}); // x² − 2
  ASSERT_EQ(surd.size(), 2U);
  const XId root2 = x.sqrt(n(2));
  EXPECT_TRUE((surd[0].node == x.neg(root2) && surd[1].node == root2) ||
              (surd[1].node == x.neg(root2) && surd[0].node == root2));
  const std::vector<Root> golden = roots({-1, -1, 1}); // x² − x − 1
  ASSERT_EQ(golden.size(), 2U);
  const XId phi = x.quotient(x.add(n(1), x.sqrt(n(5))), n(2));
  EXPECT_TRUE(x.equals(golden[0].node, phi) == Truth::yes || x.equals(golden[1].node, phi) == Truth::yes);
}

TEST_F(ExactAlgebraicTest, TheMultiplicityIsTheFactorsExponent) {
  const std::vector<Root> both = roots({-4, 8, -5, 1}); // (x − 1)(x − 2)²
  ASSERT_EQ(both.size(), 2U);
  EXPECT_EQ(both[0].multiplicity, 1U);
  EXPECT_EQ(both[0].node, n(1));
  EXPECT_EQ(both[1].multiplicity, 2U);
  EXPECT_EQ(both[1].node, n(2));
}

TEST_F(ExactAlgebraicTest, ARootOfDegreeThreeIsDecidedExactly) {
  const XId r = cube(); // 2^(1/3)
  EXPECT_EQ(x.decimal(r, 10), "1.259921050");
  EXPECT_EQ(x.is_real(r), Truth::yes);
  EXPECT_EQ(x.equals(x.pow(r, n(3)), n(2)), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(r, x.mul(r, r)), n(2)), Truth::yes);
  EXPECT_EQ(x.is_zero(x.sub(x.pow(r, n(3)), n(2))), Truth::yes);
  EXPECT_EQ(x.is_zero(x.sub(x.mul(r, r), r)), Truth::no);
  EXPECT_EQ(x.less(r, q(126, 100)), Truth::yes);
  EXPECT_EQ(x.less(q(125, 100), r), Truth::yes);
  EXPECT_EQ(x.less(n(0), r), Truth::yes);
  EXPECT_TRUE(x.positive_form(r));
  // 2^(1/3)·2^(2/3) = 2, the second as the square over 2^(1/3)
  EXPECT_EQ(x.equals(x.mul(r, x.quotient(x.mul(r, r), r)), x.mul(r, r)), Truth::yes);
  // the interned node: the same root again is the same node
  EXPECT_EQ(cube(), r);
}

TEST_F(ExactAlgebraicTest, ARootThatNoRadicalsReachIsDecided) {
  const XId r = quintic(); // x⁵ − x − 1, 1.167303978
  EXPECT_EQ(x.decimal(r, 10), "1.167303978");
  EXPECT_EQ(x.equals(x.sub(x.pow(r, n(5)), r), n(1)), Truth::yes);
  EXPECT_EQ(x.less(r, q(1167304, 1000000)), Truth::yes);
  EXPECT_EQ(x.less(q(1167303, 1000000), r), Truth::yes);
  EXPECT_EQ(x.equals(r, x.sqrt(q(1363, 1000))), Truth::no);
  EXPECT_EQ(x.is_zero(x.sub(x.pow(r, n(4)), x.add(n(1), x.quotient(n(1), r)))), Truth::yes); // r⁵ = r + 1
}

TEST_F(ExactAlgebraicTest, ThePartsOfAComplexRoot) {
  XId w = n(0); // the root of x³ − 2 in the upper half plane: 2^(1/3)·e^(2πi/3)
  for (const Root &r : roots({-2, 0, 0, 1})) {
    if (x.is_real(r.node) == Truth::no &&
        x.less(n(0), x.algebraic().part(r.node, Algebraic::Kind::im).value()) == Truth::yes) {
      w = r.node;
    }
  }
  ASSERT_NE(w, n(0));
  const XId re = x.algebraic().part(w, Algebraic::Kind::re).value();
  const XId im = x.algebraic().part(w, Algebraic::Kind::im).value();
  const XId mod = x.algebraic().part(w, Algebraic::Kind::abs2).value();
  EXPECT_EQ(x.is_real(re), Truth::yes);
  EXPECT_EQ(x.is_real(w), Truth::no);
  EXPECT_EQ(x.equals(x.mul(n(2), re), x.neg(cube())), Truth::yes);                         // Re = −2^(1/3)/2
  EXPECT_EQ(x.equals(x.mul(mod, x.mul(cube(), cube())), x.pow(cube(), n(4))), Truth::yes); // |w|² = 2^(2/3)
  EXPECT_EQ(x.equals(x.add(x.mul(re, re), x.mul(im, im)), mod), Truth::yes);
  EXPECT_EQ(x.less(im, n(0)), Truth::no);
  EXPECT_EQ(x.less(n(0), im), Truth::yes);
  EXPECT_EQ(x.equals(x.add(re, x.mul(x.imag(), im)), w), Truth::yes);
  // the parts of a real root and of a rational: itself, 0, its square
  EXPECT_EQ(x.algebraic().part(cube(), Algebraic::Kind::re).value(), cube());
  EXPECT_EQ(x.algebraic().part(cube(), Algebraic::Kind::im).value(), n(0));
  EXPECT_EQ(x.algebraic().part(n(3), Algebraic::Kind::abs2).value(), n(9));
}

TEST_F(ExactAlgebraicTest, TheTextReadsBack) {
  const XId r = quintic();
  const std::string text = x.text(r);
  EXPECT_TRUE(text.starts_with("alg["));
  const std::expected<XId, Error> back = x.parse(text);
  ASSERT_TRUE(back.has_value()) << text;
  EXPECT_EQ(*back, r);
  const XId w = [&] {
    for (const Root &root : roots({-2, 0, 0, 1})) {
      if (x.is_real(root.node) == Truth::no) {
        return root.node;
      }
    }
    return n(0);
  }();
  const XId e = x.add(x.mul(r, x.algebraic().part(w, Algebraic::Kind::re).value()), q(1, 3));
  const std::expected<XId, Error> again = x.parse(x.text(e));
  ASSERT_TRUE(again.has_value()) << x.text(e);
  EXPECT_EQ(*again, e);
  EXPECT_FALSE(x.parse("alg[1, 0, 1; 7]").has_value());    // a place past the degree
  EXPECT_FALSE(x.parse("alg[0, 1, 0, 1; 0]").has_value()); // x³ + x is reducible
}

TEST_F(ExactAlgebraicTest, TheNearestDoubleIsCorrectlyRounded) {
  const std::optional<double> d = x.nearest(cube());
  ASSERT_TRUE(d.has_value());
  EXPECT_DOUBLE_EQ(*d, std::cbrt(2.0));
  const std::optional<double> e = x.nearest(x.sqrt(cube()));
  ASSERT_TRUE(e.has_value());
  EXPECT_DOUBLE_EQ(*e, std::sqrt(std::cbrt(2.0)));
  EXPECT_EQ(x.rotation(cube()).rotation, Rotation::r);
}

TEST_F(ExactAlgebraicTest, AnExpressionSquaredAndRootedMeetsItself) {
  const XId a = x.sqrt(x.add(cube(), n(1))); // √(2^(1/3) + 1)
  EXPECT_EQ(x.equals(x.mul(a, a), x.add(cube(), n(1))), Truth::yes);
  EXPECT_EQ(x.equals(x.abs(x.sub(a, n(2))), x.sub(n(2), a)), Truth::yes);
  EXPECT_EQ(x.less(a, n(2)), Truth::yes);
}

// Accumulate cbrt(2) + depth through shared sums, then subtract the same number written in one addition.
// Each query gets its own context so the only warm entries are the ones requested here.
std::uint64_t workForNestedAlgebraicSum(int depth, bool warm, const Budget &budget = {}) {
  Context context(Domain{}, budget);
  Formulas formulas;
  ExactExprs values(context, formulas);
  const auto cubeRoot = values.parse("alg[-2, 0, 0, 1; 0]");
  if (!cubeRoot) {
    ADD_FAILURE() << cubeRoot.error().message;
    return 0;
  }
  const XId one = values.number(Rational(1));
  XId sum = *cubeRoot;
  for (int i = 0; i < depth; ++i) {
    sum = values.butterfly(sum, one, false);
    if (warm && !values.algebraic().exact(sum)) {
      ADD_FAILURE() << "undecided intermediate sum at " << i;
      return 0;
    }
  }
  const XId difference = values.sub(sum, values.add(*cubeRoot, values.number(Rational(depth))));
  EXPECT_EQ(values.is_zero(difference), Truth::yes) << depth << ", warm=" << warm;
  return context.work_spent();
}

TEST(AlgebraicEvaluation, CacheOrderPreservesExactAnswers) {
  for (const bool warm : {false, true}) {
    workForNestedAlgebraicSum(205, warm);
  }
}

TEST(AlgebraicEvaluationDeathTest, WorkGrowsWithTheNumberOfSharedSums) {
  // Measure the completed computation at both sizes. A decision cut would only measure its work allowance.
  constexpr auto ample = std::numeric_limits<std::uint64_t>::max();
  const Budget budget{.compilation_steps = ample, .decision_steps = ample};
  test::expectChildSuccess([&] {
    for (const bool warm : {false, true}) {
      const auto half = workForNestedAlgebraicSum(50'000, warm, budget);
      const auto full = workForNestedAlgebraicSum(100'000, warm, budget);
      EXPECT_GT(half, 0U);
      EXPECT_LE(full, 3 * half);
    }
  });
}

TEST_F(ExactAlgebraicTest, ASharedSumPaysForCombiningItsTwoOperands) {
  XId value = cube();
  const XId one = n(1);
  const auto increment = x.algebraic().exact(one);
  ASSERT_TRUE(increment);
  for (int i = 0; i < 16; ++i) {
    const auto left = x.algebraic().exact(value);
    ASSERT_TRUE(left);
    value = x.butterfly(value, one, false);
    const auto before = ctx.work_spent();
    ASSERT_TRUE(x.algebraic().exact(value));
    const auto charge = detail::algebraic_binary_ops(degree_of(left->get()), degree_of(increment->get()),
                                                     height_of(left->get()), height_of(increment->get()));
    const auto steps = charge.dividedBy(kStepOps).atMost(ctx.budget().compilation_steps);
    ASSERT_TRUE(steps);
    // One combining operation and rounding at the meter boundary, with slack in the ratio.
    EXPECT_LE(ctx.work_spent() - before, 3 * (*steps + 1) / 2);
  }
}

TEST(AlgebraicEvaluation, AStoppedQuestionReportsTheLimitingAllowance) {
  for (const bool local : {true, false}) {
    const Budget budget = local ? Budget{.decision_steps = 10'000} : Budget{};
    Context context(Domain{}, budget);
    Formulas formulas;
    ExactExprs values(context, formulas);
    const auto root = values.parse("alg[-2, 0, 0, 1; 0]");
    ASSERT_TRUE(root);
    // A zero no expansion shows: the flat sum times r³ − 1 = 1 (r the root, a node of no arithmetic to the expansion),
    // which only the algebraic value decides.
    const XId one = values.sub(values.mul(std::vector<XId>{*root, *root, *root}), values.number(Rational(1)));
    const auto ask = [&](int depth, int increment) {
      const XId step = values.number(Rational(increment));
      XId sum = *root;
      for (int i = 0; i < depth; ++i) {
        sum = values.butterfly(sum, step, false);
      }
      const XId flat = values.add(*root, values.number(Rational(std::int64_t{depth} * increment)));
      return values.is_zero(values.sub(sum, values.mul(flat, one)));
    };
    if (local) {
      BudgetStops::Causes causes;
      const BudgetStops collect(context, causes);
      EXPECT_EQ(ask(205, 1), Truth::unknown);
      ASSERT_TRUE(causes.contains("decision_steps"));
      EXPECT_TRUE(causes.at("decision_steps").advice().contains("Raise decision_steps"));
      EXPECT_FALSE(expression_refusal(values));
      EXPECT_EQ(ask(1, 2), Truth::yes);
    } else {
      for (int step = 1; !expression_refusal(values); ++step) {
        const auto before = context.work_spent();
        (void)ask(205, step);
        ASSERT_TRUE(expression_refusal(values) || context.work_spent() > before);
      }
      EXPECT_EQ(ask(180, 51), Truth::unknown);
      const auto &failure = expression_refusal(values); // also checked by the Python truth queries
      ASSERT_TRUE(failure);
      EXPECT_EQ(failure->kind(), RefusalKind::resource);
      ASSERT_TRUE(failure->resource());
      EXPECT_EQ(failure->resource()->remedy.limit, "compilation_steps");
      EXPECT_TRUE(failure->resource()->remedy.advice().contains("Raise compilation_steps"));
    }
  }
}

// Each square root can double the degree of the algebraic number. Its enclosure can decide the sign even when
// building the exact number exceeds the arithmetic budget.
TEST_F(ExactAlgebraicTest, ADeepExpressionIsNoStackOverflow) {
  XId e = cube();
  for (int i = 0; i < 400; ++i) {
    e = x.sqrt(x.add(e, n(1)));
  }
  EXPECT_TRUE(x.algebraic().reads(e));
  EXPECT_FALSE(x.algebraic().as_exact_expression(e).has_value());
  EXPECT_FALSE(x.context().meter_refusal());
  EXPECT_TRUE(x.parse("1").has_value()); // a different operation can still use the compilation's remaining work
  EXPECT_EQ(x.is_zero(e), Truth::no);    // the ball excludes 0
  EXPECT_EQ(x.less(n(0), e), Truth::yes);
  XId unrelated = n(7);
  for (int i = 0; i < 400; ++i) {
    unrelated = x.add(x.mul(unrelated, q(1, 2)), x.sqrt(n(i + 2)));
  }
  EXPECT_FALSE(x.algebraic().reads(unrelated));
}

// Words the reader takes exactly: algfoo is no abs2.
TEST_F(ExactAlgebraicTest, OnlyTheFourWordsAreRead) {
  EXPECT_TRUE(x.parse("alg[-2, 0, 0, 1; 0]").has_value());
  EXPECT_TRUE(x.parse("algre[-2, 0, 0, 1; 1]").has_value());
  EXPECT_FALSE(x.parse("algfoo[-2, 0, 0, 1; 1]").has_value());
  EXPECT_FALSE(x.parse("algs[-2, 0, 0, 1; 1]").has_value());
}

} // namespace
} // namespace marble::math
