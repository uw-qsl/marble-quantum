// The σ₁ certificate's algebra: sums of polynomials over an interval, the Ritz bound in closed form
// against the Ritz value computed densely, the least size from which signs hold, and the certificates of tight and not
// tight, each on fixed instances.

#include "marble/math/PolynomialSum.h"

#include <array>
#include <cmath>
#include <complex>
#include <random>

#include <gtest/gtest.h>

#include "BlocksFixture.h"
#include "Certify/Decided.h"
#include "Certify/PolySums.h"
#include "Certify/Ring.h"
#include "Certify/Ritz.h"
#include "Certify/Tight.h"
#include "Certify/WitnessForm.h"
#include "marble/Transforms/Faults.h"

namespace marble::certify {
namespace {

using math::Integer;
using math::PolyId;
using math::Rational;
using math::XId;

// A context on N ≥ 1 with its exact expressions.
struct World {
  math::Context ctx{*math::Domain::parse("N >= 1")};
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  PolyId n = ctx.symbol(*ctx.param("N"));
  Failures failures;

  PolyId constant(std::int64_t v) { return ctx.constant(Rational(v)); }
  Rational at(PolyId p, std::int64_t value) {
    math::Assignment a;
    a.set(*ctx.param("N"), Integer(value));
    return *ctx.evaluate(p, a);
  }
  double value(XId e, std::int64_t value) {
    math::Names names;
    names.params["N"] = Integer(value);
    return x.approx(*x.at(e, names)).real();
  }
};

// Σ_(i = L)^(U − 1) p(i), brute force
Rational brute(const std::vector<Rational> &p, std::int64_t lower, std::int64_t upper) {
  Rational sum;
  for (std::int64_t i = lower; i < upper; ++i) {
    Rational term;
    Rational power(1);
    for (const Rational &c : p) {
      term += c * power;
      power = power * Rational(i);
    }
    sum += term;
  }
  return sum;
}

// Faulhaber's sums with parameter ends and parameter coefficients: Σ_(i = 1)^(N − 1) ((N − 2)·i³ − 3i + N²), shifted
// and multiplied polynomials, at N = 2 … 9.
TEST(PolySumsTest, ClosedSumsAgreeWithBruteForce) {
  World w;
  const PolyId nMinus2 = *w.ctx.sub(w.n, w.constant(2));
  const PolyId nSquared = *w.ctx.mul(w.n, w.n);
  const IndexPoly p{nSquared, w.constant(-3), w.constant(0), nMinus2};
  const IndexPoly q{w.n, w.constant(1)}; // N + i
  const std::optional<IndexPoly> product = w.failures.keep(times(w.ctx, p, q));
  ASSERT_TRUE(product.has_value());
  const std::optional<IndexPoly> moved = w.failures.keep(shifted(w.ctx, *product, Integer(-2)));
  ASSERT_TRUE(moved.has_value());
  for (const std::int64_t n : {2, 3, 4, 7, 9}) {
    const auto coefficients = [&](const IndexPoly &poly) {
      std::vector<Rational> out;
      for (const PolyId c : poly) {
        out.push_back(w.at(c, n));
      }
      return out;
    };
    const std::optional<PolyId> sum = w.failures.keep(
        math::sum_polynomial_over_interval(w.ctx, *product, w.constant(1), *w.ctx.sub(w.n, w.constant(1))));
    ASSERT_TRUE(sum.has_value());
    EXPECT_TRUE(w.at(*sum, n) == brute(coefficients(*product), 1, n - 1)) << "N = " << n;
    // p(i − 2) summed over [2, N): the shift moves the polynomial, not the interval
    const std::optional<PolyId> moves =
        w.failures.keep(math::sum_polynomial_over_interval(w.ctx, *moved, w.constant(2), w.n));
    ASSERT_TRUE(moves.has_value());
    EXPECT_TRUE(w.at(*moves, n) == brute(coefficients(*moved), 2, n)) << "N = " << n;
  }
}

// The Ritz value √λ of a symmetric B against a Gram matrix G: σ₁(L⁻¹·B·L⁻ᵀ) for G = L·Lᵀ, by Cholesky and the power
// method, the oracle.
double dense(const std::vector<std::vector<double>> &g, const std::vector<std::vector<double>> &b) {
  const std::size_t k = g.size();
  std::vector<std::vector<double>> l(k, std::vector<double>(k, 0.0));
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = g[i][j];
      for (std::size_t m = 0; m < j; ++m) {
        s -= l[i][m] * l[j][m];
      }
      l[i][j] = i == j ? std::sqrt(s) : s / l[j][j];
    }
  }
  std::vector<std::vector<double>> inv(k, std::vector<double>(k, 0.0)); // L⁻¹
  for (std::size_t c = 0; c < k; ++c) {
    for (std::size_t i = 0; i < k; ++i) {
      double s = i == c ? 1.0 : 0.0;
      for (std::size_t m = 0; m < i; ++m) {
        s -= l[i][m] * inv[m][c];
      }
      inv[i][c] = s / l[i][i];
    }
  }
  std::vector<std::vector<double>> t(k, std::vector<double>(k, 0.0));
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      for (std::size_t p = 0; p < k; ++p) {
        for (std::size_t q = 0; q < k; ++q) {
          t[i][j] += inv[i][p] * b[p][q] * inv[j][q]; // L⁻¹·B·L⁻ᵀ
        }
      }
    }
  }
  return compile::testing::sigma(t);
}

// Ritz over 1, 2 and 3 vectors whose Gram and B entries are polynomials in N (the vectors 1, i, i² of Range N, B_ab =
// G_(a + 1, b) + G_(a, b + 1) − 3G_(ab), symmetric and indefinite): the closed form at N = 5 … 12 against the dense
// value, and the sizes below which the Gram matrix is singular excluded by the bound's thresholds.
TEST(RitzTest, TheClosedFormIsTheDenseRitzValue) {
  World w;
  const auto entry = [&](std::size_t a, std::size_t b) { // G_ab = Σ_(i < N) i^(a + b)
    IndexPoly poly(a + b + 1, w.constant(0));
    poly[a + b] = w.constant(1);
    return *math::sum_polynomial_over_interval(w.ctx, poly, w.constant(0), w.n);
  };
  const auto laplace = [&](std::size_t a, std::size_t b) {
    const PolyId sum = *w.ctx.add(entry(a + 1, b), entry(a, b + 1));
    return *w.ctx.sub(sum, *w.ctx.scale(entry(a, b), Rational(3)));
  };
  for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
    std::vector<std::vector<PolyId>> gram(k);
    std::vector<std::vector<PolyId>> b(k);
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        gram[i].push_back(entry(i, j));
        b[i].push_back(laplace(i, j));
      }
    }
    const std::optional<RitzBound> r = ritz(w.x, w.failures, gram, b);
    ASSERT_TRUE(r.has_value()) << "k = " << k;
    const std::int64_t least = r->from.contains("N") ? *r->from.at("N").as_int64_safe_to_add() : 1;
    EXPECT_GE(least, static_cast<std::int64_t>(k)) << "k vectors of Range N are independent from N = k";
    for (std::int64_t n = std::max<std::int64_t>(least, 5); n <= 12; ++n) {
      std::vector<std::vector<double>> g(k, std::vector<double>(k));
      std::vector<std::vector<double>> bd(k, std::vector<double>(k));
      for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
          g[i][j] = w.at(gram[i][j], n).to_double();
          bd[i][j] = w.at(b[i][j], n).to_double();
        }
      }
      EXPECT_NEAR(w.value(r->value, n), dense(g, bd), 1e-6 * dense(g, bd)) << "k = " << k << ", N = " << n;
    }
  }
}

TEST(RitzTest, RankOneTraceGivesTheSameNormWithoutACharacteristicPolynomial) {
  World w;
  const PolyId scale = *w.ctx.add(w.n, w.constant(3));
  const std::array<std::int64_t, 3> row = {1, -2, 3};
  const std::array<std::int64_t, 3> column = {2, 0, 1};
  std::vector<std::vector<PolyId>> gram(3, std::vector<PolyId>(3, w.constant(0)));
  std::vector<std::vector<PolyId>> b = gram;
  for (std::size_t i = 0; i < row.size(); ++i) {
    gram[i][i] = *w.ctx.scale(w.n, Rational(static_cast<std::int64_t>(i + 1)));
    for (std::size_t j = 0; j < column.size(); ++j) {
      b[i][j] = *w.ctx.scale(scale, Rational(row[i] * column[j]));
    }
  }
  const auto result = ritz(w.x, w.failures, gram, b, RitzRank::atMostOne);
  ASSERT_TRUE(result);
  EXPECT_TRUE(result->characteristicPolynomial.empty());
  for (const std::int64_t n : {1, 4, 65}) {
    const double expected = std::sqrt(26.0) * (1.0 + 3.0 / static_cast<double>(n));
    EXPECT_NEAR(w.value(result->value, n), expected, 1e-9 * expected) << n;
  }
}

// The Gram matrix's rank decides the bound: dropping the thresholds (the fault ritz-rank-unchecked) leaves k = 3
// tapers valid at N = 1, where their Gram matrix has rank 1.
TEST(RitzTest, TheThresholdsExcludeTheSizesWhereTheGramMatrixIsSingular) {
  World w;
  const auto sum = [&](std::size_t power) {
    IndexPoly poly(power + 1, w.constant(0));
    poly[power] = w.constant(1);
    return *math::sum_polynomial_over_interval(w.ctx, poly, w.constant(0), w.n);
  };
  std::vector<std::vector<PolyId>> gram(3);
  std::vector<std::vector<PolyId>> b(3);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      gram[i].push_back(sum(i + j));
      b[i].push_back(sum(i + j + 1)); // any symmetric entries
    }
  }
  const std::optional<RitzBound> r = ritz(w.x, w.failures, gram, b);
  ASSERT_TRUE(r.has_value());
  ASSERT_TRUE(r->from.contains("N"));
  EXPECT_EQ(r->from.at("N"), Integer(3)) << "1, i, i² are independent on Range N from N = 3";
}

// leastFrom: the least N from which a polynomial in N is nonnegative on {N ≥ v} (a quadratic with roots 3 and 5), a
// polynomial in 2^n by Taylor coefficients (the decider's one-parameter step takes none), and unsettled signs.
TEST(DecidedTest, TheLeastSizeFromWhichSignsHold) {
  World w;
  const PolyId quadratic = *w.ctx.mul(*w.ctx.sub(w.n, w.constant(3)), *w.ctx.sub(w.n, w.constant(5)));
  const auto from = leastFrom(w.ctx, w.failures, {quadratic}, {});
  ASSERT_TRUE(from.has_value());
  EXPECT_EQ(from->at("N"), Integer(5)); // N² − 8N + 15 is negative at 4, zero at 5, positive beyond
  const auto strictly = leastFrom(w.ctx, w.failures, {}, {quadratic});
  ASSERT_TRUE(strictly.has_value());
  EXPECT_EQ(strictly->at("N"), Integer(6)); // positive from 6 (at 5 it is 0)
  EXPECT_FALSE(
      leastFrom(w.ctx, w.failures, {*w.ctx.sub(w.constant(0), w.n)}, {}).has_value()); // −N is negative at every size
  // 2^(2n) − 40·2^n − 1 ≥ 0 from the n with 2^n ≥ 40.03…: n = 6
  math::Context cn{*math::Domain::parse("n >= 1")};
  const PolyId t = *cn.power(math::PowerBase(Integer(2)), cn.symbol(*cn.param("n")));
  const PolyId big = *cn.sub(*cn.sub(*cn.mul(t, t), *cn.scale(t, Rational(40))), cn.constant(Rational(1)));
  const auto exponential = leastFrom(cn, w.failures, {big}, {});
  ASSERT_TRUE(exponential.has_value());
  EXPECT_EQ(exponential->at("n"), Integer(6));
  // a polynomial in 2^n that is negative from some size on is no threshold, and found so at once (the Taylor shift at
  // 2^v is bounded at v ≤ 1,024: unbounded, it made numbers of 2^40 bits)
  const PolyId negative = *cn.sub(t, *cn.mul(t, t));
  EXPECT_FALSE(leastFrom(cn, w.failures, {negative}, {}).has_value());
  EXPECT_FALSE(leastFrom(cn, w.failures, {}, {negative}).has_value());
}

// not tight: α/hi unbounded where α grows faster than hi, a number times a parameter factor.
TEST(TightTest, NotTightWhereAnUpperBoundIsBelowAlphaByAGrowingFactor) {
  World w;
  math::Names names;
  names.params["N"] = Integer(4);
  const XId n = w.x.size(w.n);
  const XId nSquared = w.x.mul(n, n);
  EXPECT_TRUE(ratioUnbounded(w.x, w.failures, w.x.mul(w.x.number(Rational(3)), nSquared),
                             w.x.mul(w.x.number(Rational(7)), n), names));
  EXPECT_FALSE(
      ratioUnbounded(w.x, w.failures, w.x.mul(w.x.number(Rational(3)), n), w.x.mul(w.x.number(Rational(7)), n), names));
  EXPECT_FALSE(ratioUnbounded(w.x, w.failures, n, w.x.mul(w.x.number(Rational(7)), nSquared), names)); // hi above α
}

// tight by the limit: α = 2N² + 1 against lo = 2N² − N + 1 has the limit 1, C = 17/16 from the N where 17·lo ≥ 16·α
// (N ≥ 32 … 33: −16N + 17 + … ), and α against 3N² − 1 has the limit 2/3 < 1 (then lo would exceed α: no certificate).
TEST(TightTest, TheLimitAndTheSizeFromWhichItHolds) {
  World w;
  math::Names names;
  names.params["N"] = Integer(4);
  const XId n = w.x.size(w.n);
  const XId one = w.x.number(Rational(1));
  const XId alpha = w.x.add(w.x.mul(w.x.number(Rational(2)), w.x.mul(n, n)), one);
  const std::vector<XId> parts{w.x.mul(w.x.number(Rational(2)), w.x.mul(n, n)), w.x.neg(n), one};
  const XId lo = w.x.add(parts);
  const std::optional<TightCertificate> t = tightByLimit(w.x, w.failures, alpha, lo, names);
  ASSERT_TRUE(t.has_value());
  EXPECT_TRUE(t->constant == *Rational::fraction(Integer(17), Integer(16)));
  // C·lo ≥ α: (17/16)(2N² − N + 1) ≥ 2N² + 1 ⟺ 2N² − 17N + 1 ≥ 0 ⟺ N ≥ 9 (at 8: 128 − 136 + 1 < 0)
  EXPECT_EQ(t->from.at("N"), Integer(9));
  EXPECT_FALSE(tightByLimit(w.x, w.failures, w.x.mul(n, n), n, names).has_value()); // α/lo = N: not a limit
}

// α = (1/2)·(2N − 2) reads as a scalar polynomial (the 1/2), lo = N − 1 as an index one: one value, so C = 1, compared
// as values, not by sort (17/16 by the limit before, where the transposed diagonal's α and lo were one value).
TEST(TightTest, OneValueInTwoSortsIsTightWithinOne) {
  World w;
  math::Names names;
  names.params["N"] = Integer(4);
  const PolyId twice = *w.ctx.add(*w.ctx.scale(w.n, Rational(2)), w.constant(-2));
  const XId alpha = w.x.mul(w.x.number(*Rational::fraction(Integer(1), Integer(2))), w.x.size(twice));
  const XId lo = w.x.size(*w.ctx.add(w.n, w.constant(-1)));
  const std::optional<TightCertificate> t = tightByLimit(w.x, w.failures, alpha, lo, names);
  ASSERT_TRUE(t.has_value());
  EXPECT_TRUE(t->constant == Rational(1));
  EXPECT_EQ(t->from.at("N"), Integer(2)); // lo > 0
}

// A profile's entry at one index of a small component (the witness's values where the push enumerates them):
// taper(v)·e^(2πi·turn·v), conjugated for yᴴ; 0 outside a box, exactly; none on a box whose ends read a parameter.
TEST(EntryTest, AProfilesEntryAtAnIndex) {
  World w;
  const Rational half = *Rational::fraction(Integer(1), Integer(2));
  const Rational quarter = *Rational::fraction(Integer(1), Integer(4));
  const IndexPoly one{w.constant(1)};
  const auto entry = [&](const Profile &p, std::int64_t v, Side side) {
    const std::optional<XId> e = entryAt(w.x, w.failures, p, v, side);
    EXPECT_TRUE(e.has_value()) << v;
    return e ? w.x.approx(*e) : std::complex<double>(NAN, NAN);
  };
  const Profile uniform{.turn = Rational(0), .taper = one, .support = std::nullopt, .name = "uniform"};
  const Profile alternating{.turn = half, .taper = one, .support = std::nullopt, .name = "alternating"};
  const Profile quarterTurn{.turn = quarter, .taper = one, .support = std::nullopt, .name = "character"};
  for (std::int64_t v = 0; v < 16; ++v) {
    EXPECT_EQ(entry(uniform, v, Side::column), std::complex<double>(1, 0)) << v;
    EXPECT_NEAR(entry(alternating, v, Side::column).real(), v % 2 == 0 ? 1 : -1, 1e-15) << v;
    EXPECT_NEAR(entry(alternating, v, Side::row).real(), v % 2 == 0 ? 1 : -1, 1e-15) << v;
    // i^v, and its conjugate (−i)^v
    const std::array<std::complex<double>, 4> powers{{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};
    const std::complex<double> power = powers.at(static_cast<std::size_t>(v % 4));
    EXPECT_NEAR(std::abs(entry(quarterTurn, v, Side::column) - power), 0, 1e-15) << v;
    EXPECT_NEAR(std::abs(entry(quarterTurn, v, Side::row) - std::conj(power)), 0, 1e-15) << v;
  }
  // the bump (i + 1)(N − i): 3(N − 2) at 2, a polynomial in N
  const std::optional<PolyId> less = Ring(w.ctx, w.failures).sub(w.n, w.constant(1));
  ASSERT_TRUE(less.has_value());
  const Profile bump{
      .turn = Rational(0), .taper = {w.n, *less, w.constant(-1)}, .support = std::nullopt, .name = "bump"};
  const std::optional<XId> atTwo = entryAt(w.x, w.failures, bump, 2, Side::column);
  ASSERT_TRUE(atTwo.has_value());
  EXPECT_DOUBLE_EQ(w.value(*atTwo, 5), 9.0);
  EXPECT_DOUBLE_EQ(w.value(*atTwo, 9), 21.0);
  // the taper i is 0 at 0, a number the push leaves out
  const Profile byI{.turn = half, .taper = {w.constant(0), w.constant(1)}, .support = std::nullopt, .name = "by i"};
  // an entry that is exactly the number 0
  const auto zero = [&](const Profile &p, std::int64_t v) {
    const std::optional<XId> e = entryAt(w.x, w.failures, p, v, Side::column);
    return e.has_value() && w.x.rational(*e) == Rational(0);
  };
  EXPECT_TRUE(zero(byI, 0));
  EXPECT_NEAR(entry(byI, 3, Side::column).real(), -3, 1e-15);
  // on the box [1, 3): 0 at 0 and from 3 on, the profile inside
  const Profile boxed{.turn = half, .taper = one, .support = std::pair(w.constant(1), w.constant(3)), .name = "box"};
  for (const std::int64_t outside : {0, 3, 4, 15}) {
    EXPECT_TRUE(zero(boxed, outside)) << outside;
  }
  EXPECT_FALSE(zero(boxed, 1));
  EXPECT_NEAR(entry(boxed, 1, Side::column).real(), -1, 1e-15);
  EXPECT_NEAR(entry(boxed, 2, Side::row).real(), 1, 1e-15);
  // a box with an end in N: no entry (where it starts or ends depends on the size)
  const Profile open{.turn = Rational(0), .taper = one, .support = std::pair(w.constant(0), w.n), .name = "open"};
  EXPECT_FALSE(entryAt(w.x, w.failures, open, 1, Side::column).has_value());
  EXPECT_FALSE(w.failures.first().has_value());
}

} // namespace
} // namespace marble::certify
