// The σ₁ certificate's circulants beyond t = 0 and π: the characters at fractions of the turn and the
// symbol's supremum, against dense σ₁ and the symbols sampled finely.

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <random>

#include "Certify/SymbolSup.h"
#include "CertifyFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using math::Rational;

Rational rational(std::int64_t p, std::int64_t q = 1) {
  return *Rational::fraction(math::Integer(p), math::Integer(q));
}

// max_t |Σ_d c_d e^(i d t)|² on a grid of 2^14 points (a lower bound of the supremum, within about (reach·2π/2^14)² of
// it, relatively)
constexpr int kGrid = 16384; // 2^14
double sampledSquared(const std::map<std::int64_t, Rational> &c) {
  double best = 0;
  for (int k = 0; k <= kGrid; ++k) {
    const double t = std::numbers::pi * k / kGrid;
    std::complex<double> a;
    for (const auto &[d, v] : c) {
      a += v.to_double() * std::polar(1.0, static_cast<double>(d) * t);
    }
    best = std::max(best, std::norm(a));
  }
  return best;
}

// The rational points ((1-u²)/(1+u²), 2u/(1+u²)) and their reflections lie on the unit circle exactly.
Rational sampledLower(const std::map<std::int64_t, Rational> &coefficients) {
  Rational best;
  constexpr std::int64_t samples = 64;
  for (std::int64_t index = 0; index <= samples; ++index) {
    const Rational u = rational(index, samples);
    const Rational denominator = Rational(1) + u * u;
    const Rational sine = *divide(Rational(2) * u, denominator);
    for (const Rational &cosine :
         {*divide(Rational(1) - u * u, denominator), *divide(u * u - Rational(1), denominator)}) {
      Rational real;
      Rational imaginary;
      for (const auto &[offset, coefficient] : coefficients) {
        Rational re(1);
        Rational im;
        for (std::int64_t power = 0; power < std::abs(offset); ++power) {
          Rational next = re * cosine - im * sine;
          im = re * sine + im * cosine;
          re = std::move(next);
        }
        real += coefficient * re;
        imaginary += coefficient * (offset < 0 ? -im : im);
      }
      best = std::max(best, real * real + imaginary * imaginary);
    }
  }
  return best;
}

constexpr std::uint64_t kBits = 32;

std::optional<Rational> boundOf(const std::map<std::int64_t, Rational> &coefficients, std::uint64_t bits,
                                math::Context &context) {
  math::Formulas formulas;
  const math::ExactExprs exact(context, formulas);
  math::Stencil stencil;
  for (const auto &[offset, coefficient] : coefficients) {
    if (!coefficient.is_zero()) {
      stencil.terms.emplace_back(offset, coefficient);
    }
  }
  return certify::supremumSquared(stencil, bits, exact);
}

// The Laplacian −2 + 2cos t (sup 4, so 16 squared), 3 + 2cos t (25), cos t (1) and the zero symbol (0).
TEST(SymbolSupTest, ClosedSuprema) {
  math::Context ctx;
  const auto bound = [&ctx](const std::map<std::int64_t, Rational> &c) {
    const std::optional<Rational> m = boundOf(c, kBits, ctx);
    return m ? m->to_double() : -1.0;
  };
  EXPECT_NEAR(bound({{0, rational(-2)}, {1, rational(1)}, {-1, rational(1)}}), 16.0, 16e-9);
  EXPECT_NEAR(bound({{0, rational(3)}, {1, rational(1)}, {-1, rational(1)}}), 25.0, 25e-9);
  EXPECT_NEAR(bound({{1, rational(1, 2)}, {-1, rational(1, 2)}}), 1.0, 1e-9);
  EXPECT_EQ(bound({}), 0.0);
  EXPECT_EQ(bound({{0, rational(0)}}), 0.0);
}

// The bound is above the supremum (the upper end of what the search brackets, not the best point it found) and within
// 2^-30 of it: the fourth-order first derivative, whose maximum is interior (cos t = 1 − √6/2), and 40 random
// symbols of reach up to 5, complex-free (the symbol's terms real).
TEST(SymbolSupTest, AboveTheSupremumAndTightAboutIt) {
  math::Context ctx;
  const std::map<std::int64_t, Rational> derivative{
      {1, rational(2, 3)}, {-1, rational(-2, 3)}, {2, rational(-1, 12)}, {-2, rational(1, 12)}};
  std::vector<std::map<std::int64_t, Rational>> symbols{derivative};
  std::mt19937 rng(7); // NOLINT(bugprone-random-generator-seed): a fixed seed is the point, the same symbols every run
  for (int s = 0; s < 40; ++s) {
    std::map<std::int64_t, Rational> c;
    const int reach = 1 + static_cast<int>(rng() % 5);
    for (int d = -reach; d <= reach; ++d) {
      if (rng() % 3 != 0) {
        c.emplace(d, rational(static_cast<std::int64_t>(rng() % 21) - 10, 1 + static_cast<std::int64_t>(rng() % 6)));
      }
    }
    symbols.push_back(std::move(c));
  }
  for (const auto &c : symbols) {
    const std::optional<Rational> m = boundOf(c, kBits, ctx);
    ASSERT_TRUE(m.has_value());
    const double sampled = sampledSquared(c);
    EXPECT_GE(*m, sampledLower(c)) << "not an upper bound";
    EXPECT_LE(m->to_double(), sampled * (1 + 1e-4) + 1e-12) << "not tight";
  }
  // the derivative's closed form: (1 + √6/6)²·(√6 − 3/2)
  const double closed = std::pow(1 + std::sqrt(6.0) / 6, 2) * (std::sqrt(6.0) - 1.5);
  const std::optional<Rational> sup = boundOf(derivative, kBits, ctx);
  ASSERT_TRUE(sup.has_value());
  EXPECT_NEAR(sup->to_double(), closed, closed * 1e-9);
}

// A spent certificate account stops the search without guessing a bound.
TEST(SymbolSupTest, AnExhaustedSearchGivesNone) {
  math::Context ctx;
  const std::map<std::int64_t, Rational> c{{0, rational(1)}, {1, rational(2)}, {-5, rational(-1)}};
  const math::MeterScope scope(ctx, math::ScopeKind::certificate, 1);
  EXPECT_FALSE(boundOf(c, kBits, ctx).has_value());
  const auto &refused = scope.refusal();
  ASSERT_TRUE(refused.has_value());
  ASSERT_TRUE(refused->resource().has_value());
  EXPECT_EQ(refused->resource()->name, math::knobName(math::Knob::certificate_steps_per_size));
}

// The stationary-point search depends on polynomial degree. Raising precision only refines its outward enclosure.
TEST(SymbolSupTest, TheMeterGovernsRefinementEvenNearFlatMaxima) {
  // The first symbol is 36 - 16 cos^4(t), with squared maximum 1296.
  // The second perturbs the coefficients by a rational factor with an odd denominator.
  const std::map<std::int64_t, Rational> coefficients{
      {-4, rational(-1)}, {-2, rational(-4)}, {0, rational(30)}, {2, rational(-4)}, {4, rational(-1)}};
  for (const Rational &scale : {Rational(1), rational(1, 7)}) {
    auto scaled = coefficients;
    for (auto &[offset, coefficient] : scaled) {
      coefficient *= scale;
    }
    const std::array<std::uint64_t, 6> precision{20, 40, 80, 160, 320, 640};
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : precision) {
      math::Context context;
      const auto bound = boundOf(scaled, bits, context);
      ASSERT_TRUE(bound.has_value()) << bits;
      const Rational maximum = Rational(1296) * scale * scale;
      EXPECT_GE(*bound, maximum);
      const Rational tolerance = *Rational::fraction(math::Integer(1), math::power2(bits));
      EXPECT_LE(*bound, maximum * (Rational(1) + tolerance));
      steps.push_back(context.work_spent());
      math::Budget tight;
      tight.compilation_steps = steps.back() / 2;
      math::Context starved{math::Domain(), tight};
      EXPECT_FALSE(boundOf(scaled, bits, starved).has_value());
      EXPECT_TRUE(starved.meter_refused());
    }
    const double slope = std::log2(static_cast<double>(steps.back()) / static_cast<double>(steps[3])) / 2;
    EXPECT_LT(slope, 2.5);
  }
}

// Dense storage is checked before allocation, including at and far beyond the span limit.
TEST(SymbolSupTest, TheWorkIsChargedBeforeItRuns) {
  const std::int64_t limit = math::Budget{}.stencil_span;
  for (const auto span : {std::int64_t{4096}, std::int64_t{4097}, static_cast<std::int64_t>(std::uint64_t{1} << 20U),
                          static_cast<std::int64_t>(std::uint64_t{1} << 60U)}) {
    for (const auto steps : {std::uint64_t{0}, math::Budget{}.compilation_steps}) {
      math::Context context(math::Domain(), math::Budget{.compilation_steps = steps});
      EXPECT_FALSE(boundOf({{0, Rational(1)}, {1, Rational(-1)}, {span, Rational(1)}}, kBits, context)) << span;
      const auto &refusal = context.meter_refusal();
      ASSERT_TRUE(refusal) << span;
      ASSERT_TRUE(refusal->resource());
      const auto resource = span <= limit ? math::Knob::compilation_steps : math::Knob::stencil_span;
      EXPECT_EQ(refusal->resource()->name, math::knobName(resource)) << span;
    }
  }
  const Rational big{math::power2(3000) + math::Integer(1)};
  const std::map<std::int64_t, Rational> wide{
      {1, big * rational(2, 3)}, {-1, big * rational(-2, 3)}, {2, big * rational(-1, 12)}, {-2, big * rational(1, 12)}};
  math::Context free;
  ASSERT_TRUE(boundOf(wide, kBits, free).has_value());
  const std::uint64_t needed = free.work_spent();
  EXPECT_GT(needed, 1U);
  math::Budget tight;
  tight.compilation_steps = needed / 2;
  math::Context starved{math::Domain(), tight};
  EXPECT_FALSE(boundOf(wide, kBits, starved).has_value());
}

class CirculantFractionsTest : public CertifyFixture {};

// The periodic central first derivative S − Sᵀ, a(t) = 2i·sin t, σ₁ = 2 at t = π/2: neither 0 nor π, the character at
// the quarter turn, from n = 2 (and exact: lo = hi = 2). At n = 1 (two points) the matrix is 0.
TEST_F(CirculantFractionsTest, AQuarterTurn) {
  const std::string text = R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == ($i + 1) mod 2 ^ n] - [$j == ($i - 1) mod 2 ^ n]">) : !marble.matrix<["2^n"], ["2^n"]>
    marble.return %0 : !marble.matrix<["2^n"], ["2^n"]>
  })mb";
  const std::vector<compiler::ResultReport> results = heads(text, {2, 3, 5});
  for (const compiler::ResultReport &r : results) {
    for (const compiler::CertificateReport &certificate : r.certificates) {
      const std::string &lo = certificate.lo.decimal;
      EXPECT_EQ(lo, "2.000000000") << r.realization << " " << certificate.lo.rule;
    }
  }
  ASSERT_FALSE(results.empty());
  for (const compiler::CertificateReport &c : results.front().certificates) {
    EXPECT_EQ(c.verdicts.tight, "yes") << results.front().realization; // its α is σ₁
  }
}

// The fourth-order stencil on 2^n points, 1.5 the LCU's α: lo at the best p/256 from n = 8, at a smaller denominator
// below (the best frequency of the grid, exact at n ≤ 8), and the supremum 1.3722219798 above it, so r ≤ 1.5/1.37…
TEST_F(CirculantFractionsTest, TheFourthOrderDerivativeAtEveryFraction) {
  const std::string text = R"mb(marble.program "n >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2/3 * ([$j == ($i + 1) mod 2 ^ n] - [$j == ($i - 1) mod 2 ^ n]) - 1/12 * ([$j == ($i + 2) mod 2 ^ n] - [$j == ($i - 2) mod 2 ^ n])">) : !marble.matrix<["2^n"], ["2^n"]>
    marble.return %0 : !marble.matrix<["2^n"], ["2^n"]>
  })mb";
  const double hi = 1.3722219798;
  for (const std::vector<std::int64_t> &sizes : {std::vector<std::int64_t>{3, 4, 5, 6}, {8, 9}}) {
    for (const compiler::ResultReport &r : heads(text, sizes)) {
      for (std::size_t k = 0; k < sizes.size(); ++k) {
        const double lo = reportDecimal(r.certificates[k].lo.decimal);
        // σ₁ = max_k |a(2πk/2^n)|: the grid of size 2^n holds the characters, so lo is σ₁ at n ≤ 8
        double exact = 0;
        const auto m = static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(sizes[k]));
        for (std::int64_t q = 0; q < m; ++q) {
          const double t = 2 * std::numbers::pi * static_cast<double>(q) / static_cast<double>(m);
          exact = std::max(exact, std::abs((4.0 / 3) * std::sin(t) - (1.0 / 6) * std::sin(2 * t)));
        }
        EXPECT_NEAR(lo, exact, 1e-9 * exact) << "n = " << sizes[k] << " " << r.certificates[k].lo.rule;
        EXPECT_LE(lo, hi);
      }
      EXPECT_NEAR(reportDecimal(r.certificates.front().hi.decimal), hi, 1e-8) << r.certificates.front().hi.rule;
    }
  }
}

} // namespace
} // namespace marble::compile::testing
