// A product state against windows' matrices (Certify/ProductState.h): κ against the dense expectation
// ⟨ψ^⊗c|M|ψ^⊗c⟩ of a window that is not symmetric, and the exact value of a sum of windows with a complex scale at the
// state the search chose.

#include <cmath>
#include <complex>

#include <gtest/gtest.h>

#include "Certify/ProductState.h"

namespace marble::certify {
namespace {

using construct::StateTerm;
using math::Rational;

// A 2^c × 2^c matrix of rationals with no symmetry: (3r + 5s + 1)/(r + 2) − [r = s].
std::vector<std::vector<Rational>> window(unsigned c, std::int64_t shift) {
  const std::size_t size = std::size_t{1} << c;
  std::vector<std::vector<Rational>> m(size, std::vector<Rational>(size));
  for (std::size_t r = 0; r < size; ++r) {
    for (std::size_t s = 0; s < size; ++s) {
      const auto ri = static_cast<std::int64_t>(r);
      const auto si = static_cast<std::int64_t>(s);
      m[r][s] = *Rational::fraction(math::Integer(3 * ri + 5 * si + shift), math::Integer(ri + 2)) -
                (r == s ? Rational(1) : Rational(0));
    }
  }
  return m;
}

// ⟨ψ^⊗c|M|ψ^⊗c⟩ for ψ = (a, b) real, bit m of an index the m-th qubit (bit 0 the first amplitude).
double expectation(const std::vector<std::vector<Rational>> &m, unsigned c, double a, double b) {
  const auto amplitude = [&](std::size_t index) {
    double out = 1;
    for (unsigned k = 0; k < c; ++k) {
      out *= ((index >> k) & 1U) != 0 ? b : a;
    }
    return out;
  };
  double sum = 0;
  for (std::size_t r = 0; r < m.size(); ++r) {
    for (std::size_t s = 0; s < m.size(); ++s) {
      sum += m[r][s].to_double() * amplitude(r) * amplitude(s);
    }
  }
  return sum;
}

TEST(StateTermTest, KappaIsTheDenseExpectation) {
  for (const unsigned c : {1U, 2U, 3U}) {
    const auto m = window(c, 2);
    const std::optional<std::vector<Rational>> kappa = StateTerm::kappaOf(m, c);
    ASSERT_TRUE(kappa.has_value());
    ASSERT_EQ(kappa->size(), 2 * c + 1);
    for (const double theta : {0.3, 1.1, 2.0, 2.9, -0.7}) {
      const double a = std::cos(theta / 2);
      const double b = std::sin(theta / 2);
      double value = 0;
      for (unsigned zeros = 0; zeros <= 2 * c; ++zeros) {
        value += (*kappa)[zeros].to_double() * std::pow(a, zeros) * std::pow(b, 2 * c - zeros);
      }
      EXPECT_NEAR(value, expectation(m, c, a, b), 1e-9) << "c = " << c << ", theta = " << theta;
    }
  }
  // a matrix that is not 2^c square gives none (no entry is read past the window)
  EXPECT_FALSE(StateTerm::kappaOf(window(2, 0), 3).has_value());
  EXPECT_FALSE(StateTerm::kappaOf(window(2, 0), 1).has_value());
  auto ragged = window(2, 0);
  ragged[1].pop_back();
  EXPECT_FALSE(StateTerm::kappaOf(ragged, 2).has_value());
}

// The state the search chooses (the grid x = a/4, z = ±√(1 − x²), by the real multiplicities) and the exact value
// there: 3·M₁ + 2i·M₂ on windows of two qubits: |3E₁ + 2iE₂| = √(9E₁² + 4E₂²) at the state that maximizes |3E₁|.
TEST(ProductStateTest, TheValueIsTheDenseExpectationAtTheChosenStateWithAComplexScale) {
  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  constexpr unsigned kBits = 2;
  const auto m1 = window(2, 2);
  const auto m2 = window(2, -3);
  const math::XId three = x.number(Rational(3));
  const math::XId twoI = x.mul(x.number(Rational(2)), x.root(*Rational::fraction(math::Integer(1), math::Integer(4))));
  const std::optional<std::vector<Rational>> kappa1 = StateTerm::kappaOf(m1, 2);
  const std::optional<std::vector<Rational>> kappa2 = StateTerm::kappaOf(m2, 2);
  ASSERT_TRUE(kappa1 && kappa2);
  const std::vector<StateTerm> terms{StateTerm{.multiplicity = three, .width = 2, .kappa = *kappa1},
                                     StateTerm{.multiplicity = twoI, .width = 2, .kappa = *kappa2}};
  const auto measure = [&](math::XId m) -> std::optional<math::RealBall> {
    return x.is_real(m) == math::Truth::yes ? x.real_ball(m) : std::nullopt;
  };
  const std::optional<ProductState> state = productState(x, terms, measure, kBits);
  ASSERT_TRUE(state.has_value());
  // the search's choice, redone densely over the same grid
  double best = 0;
  double e1 = 0;
  double e2 = 0;
  const auto span = static_cast<std::int64_t>(1U << kBits);
  for (std::int64_t k = -span; k <= span; ++k) {
    const double xv = static_cast<double>(k) / static_cast<double>(span);
    for (const int side : {1, -1}) {
      const double z = std::sqrt(std::max(0.0, 1 - xv * xv)) * side;
      const double a = std::sqrt((1 + z) / 2);
      const double b = (xv < 0 ? -1 : 1) * std::sqrt((1 - z) / 2);
      const double first = 3 * expectation(m1, 2, a, b);
      if (std::abs(first) > best * (1 + 1e-12)) {
        best = std::abs(first);
        e1 = first;
        e2 = 2 * expectation(m2, 2, a, b);
      }
    }
  }
  ASSERT_GT(best, 0);
  const double value = x.approx(state->value).real();
  EXPECT_NEAR(value, std::sqrt(e1 * e1 + e2 * e2), 1e-9) << state->rule;
  EXPECT_GE(value, best * (1 - 1e-12)) << "the modulus of a sum with a second window is not below the first's";
}

} // namespace
} // namespace marble::certify
