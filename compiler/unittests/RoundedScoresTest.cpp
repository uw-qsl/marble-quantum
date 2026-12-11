// The searches that rank candidates, the same on every platform: the frequency, product-state and window-norm searches
// in balls, each tested by what its balls hold, and the thinning cost on integers, exactly.

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "Certify/Certifier.h"
#include "Certify/Frequency.h"
#include "Certify/ProductState.h"
#include "Construct/AnchoredSymmetry.h"
#include "Select/Skyline.h"
#include "marble/math/ComplexBall.h"
#include "marble/math/RealBall.h"

namespace marble {
namespace {

using math::Integer;
using math::Rational;
using math::RealBall;

// Every point of every frequency grid is a ball of its exact turn's cosine and sine: the four axes hold their exact
// coordinates, every point holds the cosine and sine of 2πk/2^bits enclosed independently (π times the fraction),
// and each ball is narrow.
TEST(RoundedScores, EveryFrequencyTurnHoldsItsExactPoint) {
  constexpr long precision = 160;
  const RealBall pi = RealBall::pi(precision);
  for (unsigned bits = 0; bits <= certify::Certifier::kCharacterBits; ++bits) {
    const auto &table = certify::frequencyTurns(bits);
    const auto size = std::uint64_t{1} << bits;
    ASSERT_EQ(table.size(), static_cast<std::size_t>(size));
    for (std::uint64_t turn = 0; turn < size; ++turn) {
      SCOPED_TRACE(::testing::Message() << "turn " << turn << "/" << size);
      const auto &[cosine, sine] = table[static_cast<std::size_t>(turn)];
      const Rational fraction =
          Rational::fraction(Integer::from_natural(2 * turn), Integer::from_natural(size)).value();
      const auto [wantSine, wantCosine] = pi.mul(RealBall::of(fraction, precision), precision).sin_cos(precision);
      EXPECT_TRUE(cosine.overlaps(wantCosine));
      EXPECT_TRUE(sine.overlaps(wantSine));
      EXPECT_TRUE(cosine.sub(wantCosine, precision).within(-50));
      EXPECT_TRUE(sine.sub(wantSine, precision).within(-50));
      if ((4 * turn) % size == 0) { // an axis: its coordinates are 0 and ±1, held
        const auto quarter = static_cast<std::size_t>(4 * turn / size);
        const std::array<std::pair<std::int64_t, std::int64_t>, 4> axes = {{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};
        EXPECT_TRUE(cosine.overlaps(RealBall::of(Rational(axes[quarter].first), precision)));
        EXPECT_TRUE(sine.overlaps(RealBall::of(Rational(axes[quarter].second), precision)));
      }
    }
  }
}

// The symbol's modulus at a frequency holds the exact modulus: at the eighths of the turn every point is 0, ±1 or
// ±√2/2, so for rational coefficients the modulus squared is A + B·√2 with A and B rational, computed exactly here.
TEST(RoundedScores, AFrequencyModulusHoldsTheExactModulus) {
  constexpr long precision = 128;
  const auto ball = [](const Rational &q) { return RealBall::of(q, precision); };
  const std::vector<std::pair<Rational, Rational>> coefficients = {
      {Rational::fraction(Integer(5), Integer(7)).value(), Rational::fraction(Integer(-7), Integer(9)).value()},
      {Rational::fraction(Integer(1), math::power2(57)).value(), Rational::fraction(Integer(-3), Integer(64)).value()},
      {Rational(-2), Rational::fraction(Integer(1), Integer(3)).value()}};
  certify::Samples samples{.offsets = {{1}, {2}, {3}}, .coefficients = {}};
  for (const auto &[re, im] : coefficients) {
    samples.coefficients.emplace_back(ball(re), ball(im));
  }
  // the k-th eighth's cosine and sine as a + b·√2: (a, b) pairs
  using Root = std::pair<Rational, Rational>;
  const Rational half = Rational::fraction(Integer(1), Integer(2)).value();
  const std::array<std::pair<Root, Root>, 8> eighths = {{{{Rational(1), Rational(0)}, {Rational(0), Rational(0)}},
                                                         {{Rational(0), half}, {Rational(0), half}},
                                                         {{Rational(0), Rational(0)}, {Rational(1), Rational(0)}},
                                                         {{Rational(0), -half}, {Rational(0), half}},
                                                         {{Rational(-1), Rational(0)}, {Rational(0), Rational(0)}},
                                                         {{Rational(0), -half}, {Rational(0), -half}},
                                                         {{Rational(0), Rational(0)}, {Rational(-1), Rational(0)}},
                                                         {{Rational(0), half}, {Rational(0), -half}}}};
  const auto &turns = certify::frequencyTurns(3);
  for (std::uint64_t frequency = 0; frequency < 8; ++frequency) {
    Root real{Rational(0), Rational(0)};
    Root imaginary{Rational(0), Rational(0)};
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
      const auto &[cosine, sine] = eighths[(samples.offsets[i][0] * frequency) & 7U];
      const auto &[re, im] = coefficients[i];
      real.first += re * cosine.first - im * sine.first;
      real.second += re * cosine.second - im * sine.second;
      imaginary.first += re * sine.first + im * cosine.first;
      imaginary.second += re * sine.second + im * cosine.second;
    }
    const Rational a = real.first * real.first + Rational(2) * real.second * real.second +
                       imaginary.first * imaginary.first + Rational(2) * imaginary.second * imaginary.second;
    const Rational b = Rational(2) * (real.first * real.second + imaginary.first * imaginary.second);
    const RealBall modulus = certify::modulusAt(samples, turns, {frequency}, 7);
    EXPECT_TRUE(modulus.mul(modulus, precision).overlaps(RealBall::of(a, b, Integer(2), precision))) << frequency;
  }
}

// A product state's expectation holds the exact value of its polynomial at rational Bloch coordinates and rational
// weights, Σ_i w_i Σ_A κ_A (x/2)^[A odd] ((1 + z)/2)^⌊A/2⌋ ((1 − z)/2)^(c − ⌈A/2⌉), computed exactly here; a term with
// no weight is left out.
TEST(RoundedScores, AProductStateExpectationHoldsTheExactValue) {
  constexpr long precision = 64;
  const auto frac = [](std::int64_t p, std::int64_t q) { return Rational::fraction(Integer(p), Integer(q)).value(); };
  const std::vector<construct::StateTerm> terms = {
      {.multiplicity = {}, .width = 1, .kappa = {Rational(1), frac(-1, 3), Rational(0)}},
      {.multiplicity = {},
       .width = 3,
       .kappa = {Rational(0), Rational(2), frac(1, 7), Rational(0), frac(-5, 2), Rational(1), Rational(3)}},
      {.multiplicity = {}, .width = 2, .kappa = {Rational(4), Rational(4), Rational(4), Rational(4), Rational(4)}}};
  const std::vector<Rational> weights = {frac(3, 2), Rational(math::power2(60)), frac(-1, 9)};
  const auto power = [](const Rational &base, unsigned exponent) {
    Rational out(1);
    for (unsigned i = 0; i < exponent; ++i) {
      out = out * base;
    }
    return out;
  };
  for (const auto &[x, z] : std::vector<std::pair<Rational, Rational>>{{Rational(0), frac(1, 2)},
                                                                       {frac(1, 2), frac(-3, 4)},
                                                                       {frac(-255, 256), frac(1, 9)},
                                                                       {Rational(1), Rational(0)}}) {
    for (const bool leaveOutTheLast : {false, true}) {
      Rational want(0);
      std::vector<std::optional<RealBall>> balls;
      for (std::size_t i = 0; i < terms.size(); ++i) {
        const bool out = leaveOutTheLast && i + 1 == terms.size();
        balls.push_back(out ? std::nullopt : std::optional(RealBall::of(weights[i], precision)));
        if (out) {
          continue;
        }
        const auto &term = terms[i];
        for (unsigned zeros = 0; zeros <= 2 * term.width; ++zeros) {
          const Rational cross = (zeros & 1U) != 0 ? x * frac(1, 2) : Rational(1);
          want += weights[i] * term.kappa[zeros] * cross * power((Rational(1) + z) * frac(1, 2), zeros / 2) *
                  power((Rational(1) - z) * frac(1, 2), term.width - ((zeros + 1) / 2));
        }
      }
      const RealBall value =
          certify::productStateExpectation(terms, balls, RealBall::of(x, precision), RealBall::of(z, precision));
      EXPECT_TRUE(value.overlaps(RealBall::of(want, precision)));
      const RealBall scale = RealBall::of(math::abs(want) + Rational(1), precision); // narrow relative to the value
      EXPECT_TRUE(value.sub(RealBall::of(want, precision), precision).div(scale, precision)->within(-40));
    }
  }
}

// The window norm's estimate is enclosed: of a rank-one matrix u·w† it holds σ₁ = ‖u‖·‖w‖ (a round reaches w's
// direction); of the zero matrix it is exactly 0; of a diagonal matrix it is certainly no more than its largest
// entry's modulus, and near it.
TEST(RoundedScores, AWindowNormEstimateHoldsWhatPowerIterationReaches) {
  using math::ComplexBall;
  constexpr long precision = construct::kRankBits;
  const auto cx = [](std::int64_t re, std::int64_t im) {
    return ComplexBall(RealBall::of(Rational(re), precision), RealBall::of(Rational(im), precision));
  };
  // u = (1, 2i, −1), w = (3, 1 − i, 0): M[r][c] = u_r·conj(w_c), ‖u‖² = 6, ‖w‖² = 11
  const std::vector<std::pair<std::int64_t, std::int64_t>> u = {{1, 0}, {0, 2}, {-1, 0}};
  const std::vector<std::pair<std::int64_t, std::int64_t>> w = {{3, 0}, {1, -1}, {0, 0}};
  construct::Symmetry::Mat rankOne(3, std::vector<ComplexBall>(3));
  for (std::size_t r = 0; r < 3; ++r) {
    for (std::size_t c = 0; c < 3; ++c) {
      const auto [a, b] = u[r];
      const auto [p, q] = w[c]; // u_r·conj(w_c) = (a + ib)(p − iq)
      rankOne[r][c] = cx((a * p) + (b * q), (b * p) - (a * q));
    }
  }
  const RealBall sigma = construct::estimateWindowNorm(rankOne);
  const auto root = RealBall::of(Rational(66), precision).sqrt(precision);
  ASSERT_TRUE(root.has_value());
  EXPECT_TRUE(sigma.overlaps(*root));
  EXPECT_TRUE(sigma.sub(*root, precision).within(-40));
  const RealBall zero = construct::estimateWindowNorm(construct::Symmetry::Mat(2, std::vector<ComplexBall>(2)));
  EXPECT_TRUE(zero.within(-1000));
  construct::Symmetry::Mat diagonal(4, std::vector<ComplexBall>(4));
  diagonal[0][0] = cx(3, 0);
  diagonal[1][1] = cx(0, -2);
  diagonal[2][2] = cx(1, 0);
  const RealBall largest = construct::estimateWindowNorm(diagonal);
  EXPECT_FALSE(largest.above(RealBall::of(Rational(3), precision)));
  EXPECT_TRUE(largest.above(RealBall::of(Rational::fraction(Integer(29), Integer(10)).value(), precision)));
}

// The thinning cost is exact: T + w_R·R + w_C·C on integers, past a double's significand (2^52 + 3, where a double
// rounding each weighted count would change the last bit) and past the doubles' range.
TEST(RoundedScores, ThinningCostIsExact) {
  for (const std::int64_t extra : {2, 3, 4}) {
    const Integer count = math::power2(52) + Integer(extra);
    for (const std::int64_t t : {0, 1, 2}) {
      EXPECT_EQ(select::thinningCost(Integer(t), count, Integer(0), Integer(3), Integer(0)),
                Integer(t) + (Integer(3) * count));
      EXPECT_EQ(select::thinningCost(Integer(t), Integer(0), count, Integer(0), Integer(3)),
                Integer(t) + (Integer(3) * count));
    }
  }
  const Integer huge = math::power2(1100) + Integer(1);
  EXPECT_EQ(select::thinningCost(Integer(2), huge, Integer(5), Integer(7), Integer(1)),
            Integer(2) + (Integer(7) * huge) + Integer(5));
}

} // namespace
} // namespace marble
