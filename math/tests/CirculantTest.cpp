// The symbol route's mathematics (Circulant.h): the supremum of |ĉ|
// exactly, and the rotations of the signal processing, checked by running the one-qubit recursion they describe at
// points of the circle against P(z) = Σ_j c_(dmin + j)·z^j / A.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <format>
#include <limits>
#include <numbers>

#include <gtest/gtest.h>

#include "marble/math/Circulant.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

using Complex = std::complex<double>;

class CirculantTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  static Rational frac(std::int64_t p, std::int64_t r) { return *Rational::fraction(Integer(p), Integer(r)); }
  static Stencil stencil(std::initializer_list<std::pair<std::int64_t, Rational>> terms) {
    return Stencil{.terms = std::vector<std::pair<std::int64_t, Rational>>(terms)};
  }
  // The supremum and the route of a stencil that has them: a failed test, and a default, where it has not.
  SymbolSupremum supremum(const Stencil &s) {
    const std::optional<SymbolRoute> route = routeOf(s);
    return route ? route->supremum : SymbolSupremum{.alpha = n(0), .squared = n(0)};
  }
  double value(XId e) {
    const std::optional<double> d = x.nearest(e);
    EXPECT_TRUE(d.has_value()) << "no nearest double; its ball at 20 digits: " << x.decimal(e, 20) << " real? "
                               << static_cast<int>(x.is_real(e)) << " node " << static_cast<int>(x.node(e).op);
    return d.value_or(0);
  }
  // sup |ĉ| by a fine grid, for comparison
  static double sampled(const Stencil &s) {
    double best = 0;
    for (int k = 0; k <= 20000; ++k) {
      const double theta = std::numbers::pi * k / 20000;
      Complex sum = 0;
      for (const auto &[d, c] : s.terms) {
        sum += c.to_double() * std::polar(1.0, static_cast<double>(d) * theta);
      }
      best = std::max(best, std::abs(sum));
    }
    return best;
  }
  // The route's recursion at z = e^(iθ): Ry(rotations[0]) on |0⟩, then for each later rotation the signal diag(z, 1)
  // and Ry(rotation); the amplitude of |0⟩ is P(z).
  Complex amplitude(const SymbolRoute &route, double theta) {
    const Complex z = std::polar(1.0, theta);
    const auto ry = [&](XId angle, Complex &a, Complex &b) {
      const double half = value(angle) / 2;
      const Complex u = std::cos(half) * a - std::sin(half) * b;
      const Complex v = std::sin(half) * a + std::cos(half) * b;
      a = u;
      b = v;
    };
    Complex a = 1;
    Complex b = 0;
    ry(route.rotations[0], a, b);
    for (std::size_t k = 1; k < route.rotations.size(); ++k) {
      a *= z;
      ry(route.rotations[k], a, b);
    }
    return a;
  }
  static Complex target(const Stencil &s, double theta, double alpha) {
    const std::int64_t shift = s.terms.front().first;
    Complex sum = 0;
    for (const auto &[d, c] : s.terms) {
      sum += c.to_double() * std::polar(1.0, static_cast<double>(d - shift) * theta);
    }
    return sum / alpha;
  }
  // The route of a stencil: nullopt where it declines; a failed test where it errs.
  std::optional<SymbolRoute> routeOf(const Stencil &s) {
    std::expected<std::optional<SymbolRoute>, Error> route = symbol_route(x, s);
    if (!route.has_value()) {
      ADD_FAILURE() << route.error().message;
      return std::nullopt;
    }
    return *std::move(route);
  }
  // The route's P against the stencil's, at 25 points
  void expectRoute(const Stencil &s) {
    const std::optional<SymbolRoute> route = routeOf(s);
    if (!route) {
      ADD_FAILURE() << "declined";
      return;
    }
    const double alpha = value(route->supremum.alpha);
    EXPECT_NEAR(alpha, sampled(s), 1e-6 * alpha);
    EXPECT_GE(alpha, sampled(s) - 1e-12);
    EXPECT_EQ(route->rotations.size(), static_cast<std::size_t>(s.terms.back().first - s.terms.front().first) + 1);
    for (int k = 0; k < 25; ++k) {
      const double theta = 2 * std::numbers::pi * k / 25;
      EXPECT_LT(std::abs(amplitude(*route, theta) - target(s, theta, alpha)), 1e-9) << "theta " << theta;
    }
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(CirculantTest, TheSupremumOfAdvectionDiffusion) {
  const Stencil s = stencil({{-1, Rational(3)}, {0, Rational(-2)}, {1, Rational(-1)}}); // R12 at a = 4, b = 1
  const SymbolSupremum sup = supremum(s);
  EXPECT_EQ(sup.squared, q(64, 3)); // a rational folds
  EXPECT_EQ(x.decimal(sup.alpha, 10), "4.618802154");
  EXPECT_EQ(x.equals(sup.alpha, x.quotient(n(8), x.sqrt(n(3)))), Truth::yes);
}

TEST_F(CirculantTest, TheSupremumOfTheFourthOrderFirstDerivative) {
  const Stencil s = stencil({{-2, frac(1, 12)}, {-1, frac(-2, 3)}, {1, frac(2, 3)}, {2, frac(-1, 12)}}); // R14
  const SymbolSupremum sup = supremum(s);
  EXPECT_EQ(x.decimal(sup.alpha, 10), "1.372221980"); // cos t = 1 − √6/2, a quadratic's radicals
  EXPECT_EQ(x.is_real(sup.squared), Truth::yes);
  EXPECT_EQ(x.node(sup.squared).op != XOp::algebraic, true); // folded into radicals
}

TEST_F(CirculantTest, TheSupremumOfTheSixthOrderFirstDerivativeIsACubicsRoot) {
  const Stencil s = stencil(
      {{-3, frac(-1, 60)}, {-2, frac(3, 20)}, {-1, frac(-3, 4)}, {1, frac(3, 4)}, {2, frac(-3, 20)}, {3, frac(1, 60)}});
  const SymbolSupremum sup = supremum(s);
  EXPECT_EQ(x.decimal(sup.alpha, 10), "1.585978396"); // x = 1 − (5/2)^(1/3), A² in the cubic field
  // exact: A² is a root of an integer polynomial of degree 3, and A ≥ every sampled |ĉ|
  EXPECT_EQ(x.node(sup.squared).op, XOp::algebraic);
  EXPECT_GE(value(sup.alpha), sampled(s));
  EXPECT_EQ(x.less(sup.alpha, q(1585978397, 1000000000)), Truth::yes);
  EXPECT_EQ(x.less(q(1585978395, 1000000000), sup.alpha), Truth::yes);
}

// A touched endpoint: every term the same sign, the supremum the sum of magnitudes, at θ = π as well as 0 when the
// offsets alternate; the second derivative of order four attains 16/3 at π.
TEST_F(CirculantTest, AnEndpointIsTheSumOfMagnitudes) {
  const Stencil s =
      stencil({{-2, frac(-1, 12)}, {-1, frac(4, 3)}, {0, frac(-5, 2)}, {1, frac(4, 3)}, {2, frac(-1, 12)}});
  const SymbolSupremum sup = supremum(s);
  EXPECT_EQ(sup.alpha, q(16, 3));
  // an interior maximum among far offsets
  const Stencil t = stencil({{0, Rational(1)}, {1, Rational(2)}, {5, Rational(-3)}});
  const SymbolSupremum u = supremum(t);
  EXPECT_GE(value(u.alpha), sampled(t));
  EXPECT_NEAR(value(u.alpha), sampled(t), 1e-6);
  // equal terms of one sign: the sum, at θ = 0
  const Stencil ones = stencil({{-1, Rational(1)}, {0, Rational(1)}, {1, Rational(1)}});
  EXPECT_EQ(supremum(ones).alpha, n(3));
}

TEST_F(CirculantTest, TheRotationsOfAdvectionDiffusion) {
  expectRoute(stencil({{-1, Rational(3)}, {0, Rational(-2)}, {1, Rational(-1)}}));
}

TEST_F(CirculantTest, TheRotationsOfTheFourthOrderFirstDerivative) {
  expectRoute(stencil({{-2, frac(1, 12)}, {-1, frac(-2, 3)}, {1, frac(2, 3)}, {2, frac(-1, 12)}}));
}

TEST_F(CirculantTest, TheRotationsOfTheSixthOrderFirstDerivative) {
  expectRoute(stencil({{-3, frac(-1, 60)},
                       {-2, frac(3, 20)},
                       {-1, frac(-3, 4)},
                       {1, frac(3, 4)},
                       {2, frac(-3, 20)},
                       {3, frac(1, 60)}}));
}

TEST_F(CirculantTest, TheRotationsOfTheFourthOrderSecondDerivative) {
  expectRoute(stencil({{-2, frac(-1, 12)}, {-1, frac(4, 3)}, {0, frac(-5, 2)}, {1, frac(4, 3)}, {2, frac(-1, 12)}}));
}

// Reach 1, 2, 3; asymmetric; one-sided; a gap; offsets of one sign; a shift's scale (one offset: nothing to do).
TEST_F(CirculantTest, TheRotationsOfOtherStencils) {
  expectRoute(stencil({{0, Rational(1)}, {1, Rational(1)}}));
  expectRoute(stencil({{-1, Rational(1)}, {1, Rational(-1)}}));
  expectRoute(stencil({{-1, Rational(2)}, {0, Rational(-5)}, {1, Rational(2)}}));
  expectRoute(stencil({{0, Rational(1)}, {2, Rational(1)}})); // two touching points, ±1
  expectRoute(stencil({{3, Rational(2)}, {4, Rational(-1)}, {6, frac(1, 3)}}));
  expectRoute(stencil({{-2, Rational(1)}, {-1, Rational(-3)}, {0, Rational(3)}, {1, Rational(-1)}})); // (S − 1)³
  expectRoute(stencil({{-1, frac(1, 2)}, {0, frac(1, 3)}, {1, frac(1, 5)}, {2, frac(-1, 7)}}));
  const std::expected<std::optional<SymbolRoute>, Error> one = symbol_route(x, stencil({{4, Rational(7)}}));
  EXPECT_TRUE(one.has_value() && !one->has_value());
}

// The same rotations at the same stencil are the same nodes, and the work is the stencil's: twice the stencil's
// coefficients (a scale) change α and not the angles.
TEST_F(CirculantTest, AScaleChangesAlphaAndNotTheRotations) {
  const Stencil s = stencil({{-1, Rational(3)}, {0, Rational(-2)}, {1, Rational(-1)}});
  const Stencil t = stencil({{-1, Rational(6)}, {0, Rational(-4)}, {1, Rational(-2)}});
  const std::optional<SymbolRoute> a = routeOf(s);
  const std::optional<SymbolRoute> b = routeOf(t);
  if (!a || !b) {
    ADD_FAILURE() << "declined";
    return;
  }
  EXPECT_EQ(x.equals(x.mul(n(2), a->supremum.alpha), b->supremum.alpha), Truth::yes);
  ASSERT_EQ(a->rotations.size(), b->rotations.size());
  for (std::size_t k = 0; k < a->rotations.size(); ++k) {
    EXPECT_NEAR(value(a->rotations[k]), value(b->rotations[k]), 1e-12) << k;
  }
}

// Lemma 4: an antisymmetric stencil of even span has its middle rotation exactly 0 (a value, not a ball that holds 0),
// and the rotations beside it are each other's negatives (modulo 2π).
TEST_F(CirculantTest, AnAntisymmetricStencilsMiddleRotationIsExactlyZero) {
  for (const Stencil &s : {stencil({{-1, Rational(1)}, {1, Rational(-1)}}),
                           stencil({{-2, frac(1, 12)}, {-1, frac(-2, 3)}, {1, frac(2, 3)}, {2, frac(-1, 12)}}),
                           stencil({{-3, frac(-1, 60)},
                                    {-2, frac(3, 20)},
                                    {-1, frac(-3, 4)},
                                    {1, frac(3, 4)},
                                    {2, frac(-3, 20)},
                                    {3, frac(1, 60)}}),
                           stencil({{0, Rational(2)}, {2, Rational(-2)}, {5, Rational(0)}}),
                           stencil({{5, frac(3, 2)}, {8, Rational(0)}, {9, frac(-3, 2)}, {7, Rational(0)}})}) {
    Stencil clean;
    for (const auto &t : s.terms) {
      if (!t.second.is_zero()) {
        clean.terms.push_back(t);
      }
    }
    marble::sort(clean.terms, [](const auto &a, const auto &b) { return a.first < b.first; });
    const std::optional<SymbolRoute> route = routeOf(clean);
    if (!route) {
      ADD_FAILURE() << "declined";
      continue;
    }
    const std::size_t span = route->rotations.size() - 1;
    if (span % 2 == 0) {
      EXPECT_EQ(x.rational(route->rotations[span / 2]), Rational(0)) << span;
    }
    for (std::size_t k = 1; 2 * k < span; ++k) {
      EXPECT_NEAR(value(route->rotations[k]) + value(route->rotations[span - k]), 0, 1e-12) << k;
    }
  }
}

TEST_F(CirculantTest, AnEndpointZeroAndAnOppositeEndpointNormFixTheOddLayers) {
  for (const std::int64_t end : {-1, -2, -3}) {
    const std::int64_t beside = 4 * -end + 2;
    for (const std::int64_t perturbation : {0, -1}) {
      SCOPED_TRACE(end);
      SCOPED_TRACE(perturbation);
      // At zero perturbation P(1)=0 and P(-1)=-1. The unscaled polynomial at z=e^(iθ),
      // after removing z², has derivative 8·end·cos θ+2·beside in cos θ, which is positive.
      // The same endpoint stays maximal after the perturbation, but P(1) is no longer zero.
      const Stencil s = stencil({{-2, Rational(end)},
                                 {-1, Rational(beside)},
                                 {0, Rational(-2 * (end + beside) + perturbation)},
                                 {1, Rational(beside)},
                                 {2, Rational(end)}});
      const auto route = routeOf(s);
      ASSERT_TRUE(route.has_value());
      ASSERT_EQ(route->rotations.size(), 5U);
      for (const std::size_t layer : {1U, 3U}) {
        const auto angle = route->rotations[layer];
        const auto classification = x.rotation(angle);
        EXPECT_TRUE(classification.decided);
        EXPECT_EQ(classification.rotation, perturbation == 0 ? Rotation::t : Rotation::r);
        if (perturbation == 0) {
          ASSERT_TRUE(classification.quarters.has_value());
          EXPECT_EQ(fmpz_fdiv_ui(classification.quarters->raw(), 2), 1U);
          const auto half = x.mul(q(1, 2), angle);
          EXPECT_EQ(x.rotation(half).rotation, Rotation::r);
        }
      }
      const double alpha = value(route->supremum.alpha);
      for (const double theta : {0.0, 1.0, 2.0, std::numbers::pi}) {
        EXPECT_LT(std::abs(amplitude(*route, theta) - target(s, theta, alpha)), 1e-9);
      }
    }
  }
}

// Every stencil of reach 3 on offsets 0..3 with coefficients in ±1, ±2 (and 0 inside): the route's P against the
// stencil's, or a decline; a decline is a case with no resolved factor, none of these.
TEST_F(CirculantTest, EverySmallStencilIsRoutedOrDeclined) {
  int routed = 0;
  int declined = 0;
  const std::array<std::int64_t, 5> values = {-2, -1, 0, 1, 2};
  for (int code = 0; code < 625; code += 7) {
    Stencil s;
    int rest = code;
    for (std::int64_t d = 0; d < 4; ++d) {
      const std::int64_t v = values[static_cast<std::size_t>(rest % 5)];
      rest /= 5;
      if (v != 0) {
        s.terms.emplace_back(d, Rational(v));
      }
    }
    if (s.terms.size() < 2) {
      continue;
    }
    std::string shown;
    for (const auto &[d, c] : s.terms) {
      shown += std::format(" {}:{}", d, c.text());
    }
    SCOPED_TRACE(shown);
    const std::optional<SymbolRoute> route = routeOf(s);
    if (!route) {
      ++declined;
      continue;
    }
    ++routed;
    const double alpha = value(route->supremum.alpha);
    for (int k = 0; k < 7; ++k) {
      const double theta = 2 * std::numbers::pi * k / 7 + 0.1;
      EXPECT_LT(std::abs(amplitude(*route, theta) - target(s, theta, alpha)), 1e-9) << code;
    }
  }
  EXPECT_GT(routed, 40);
  EXPECT_EQ(declined, 0);
}

TEST_F(CirculantTest, TheBudgetEndsTheRouteBeforeItRuns) {
  Budget small;
  small.compilation_steps = 1;
  Context tight(Domain(), small);
  Formulas f;
  ExactExprs y(tight, f);
  const auto out = symbol_route(y, stencil({{-3, frac(-1, 60)},
                                            {-2, frac(3, 20)},
                                            {-1, frac(-3, 4)},
                                            {1, frac(3, 4)},
                                            {2, frac(-3, 20)},
                                            {3, frac(1, 60)}}));
  ASSERT_FALSE(out.has_value());
  EXPECT_EQ(out.error().code, ErrorCode::budget_exceeded);
}

// The stencil's preconditions: ascending offsets, no zero coefficient (a repeated or unsorted offset, a zero at an end,
// would build another stencil's polynomial); and no terms is no route.
TEST_F(CirculantTest, ABadStencilIsMisuse) {
  for (const Stencil &s :
       {stencil({{0, Rational(1)}, {0, Rational(1)}, {1, Rational(1)}}),
        stencil({{0, Rational(1)}, {2, Rational(1)}, {1, Rational(1)}}), stencil({{0, Rational(1)}, {1, Rational(0)}}),
        stencil({{0, Rational(0)}, {1, Rational(1)}}), stencil({{3, Rational(1)}, {1, Rational(1)}})}) {
    const std::expected<std::optional<SymbolRoute>, Error> route = symbol_route(x, s);
    ASSERT_FALSE(route.has_value());
    EXPECT_EQ(route.error().code, ErrorCode::misuse);
  }
  const std::expected<std::optional<SymbolRoute>, Error> none = symbol_route(x, Stencil{});
  EXPECT_TRUE(none.has_value() && !none->has_value());
}

TEST_F(CirculantTest, CertificateWorkUsesTheCommonSpacing) {
  const Rational maximum = frac(153, 8);
  std::uint64_t first = 0;
  for (const std::int64_t distance : {1, 8, 64, 512}) {
    Context fresh;
    Formulas formulas;
    const ExactExprs exact(fresh, formulas);
    const auto result = symbol_supremum_bounds(
        exact, stencil({{-distance, Rational(-1)}, {0, Rational(3)}, {distance, Rational(2)}}), 32);
    ASSERT_TRUE(result) << distance;
    EXPECT_EQ(result->first, maximum) << distance;
    EXPECT_EQ(result->second, maximum) << distance;
    if (distance == 1) {
      first = fresh.work_spent();
    }
    EXPECT_LE(fresh.work_spent(), 2 * first) << distance;
  }
}

// Both the span and the active work allowance are checked before dense polynomial allocation.
TEST_F(CirculantTest, ASpanPastTheWorkIsRefusedAtOnce) {
  const std::int64_t limit = Budget{}.stencil_span;
  for (const std::uint64_t steps : {std::uint64_t{0}, Budget{}.compilation_steps}) {
    for (const std::int64_t span : {limit, limit + 1, static_cast<std::int64_t>(std::uint64_t{1} << 20U),
                                    static_cast<std::int64_t>(std::uint64_t{1} << 60U)}) {
      Context fresh(Domain(), Budget{.compilation_steps = steps});
      Formulas formulas;
      ExactExprs exact(fresh, formulas);
      const auto result = symbol_route(exact, stencil({{0, Rational(1)}, {span, Rational(1)}}));
      ASSERT_FALSE(result) << span;
      EXPECT_EQ(result.error().code, ErrorCode::budget_exceeded);
      const bool cutsWork = span <= limit;
      EXPECT_EQ(result.error().site(), cutsWork ? "math.work" : "math.symbol-span") << span;
      ASSERT_TRUE(result.error().resource());
      EXPECT_EQ(result.error().resource()->name, knobName(cutsWork ? Knob::compilation_steps : Knob::stencil_span))
          << span;
      EXPECT_LE(fresh.work_spent(), 10U) << span;
    }
  }
}

TEST_F(CirculantTest, TheFixedIndexBoundaryPrecedesTheWorkEstimate) {
  constexpr auto firstImpossible = std::numeric_limits<std::int64_t>::max();
  for (const auto &budget : {Budget{}, Budget{.compilation_steps = knob(Knob::compilation_steps).maximum}}) {
    for (const std::int64_t span : {firstImpossible - 1, firstImpossible}) {
      Context context(Domain(), budget);
      Formulas formulas;
      ExactExprs exact(context, formulas);
      const auto result = symbol_route(exact, stencil({{0, Rational(1)}, {span, Rational(1)}}));
      ASSERT_FALSE(result);
      EXPECT_EQ(result.error().site(), span == firstImpossible ? "math.symbol-index" : "math.symbol-span") << span;
    }
  }
}

} // namespace
} // namespace marble::math
