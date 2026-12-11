// The σ₁ certificate's witnesses: the Rayleigh quotients of the
// alternating and tapered vectors and their closed forms, the Ritz bound over a few of them, a rank-one piece, a
// tensor product, and the entries that no witness sums.

#include <cmath>
#include <numbers>

#include "BlocksFixture.h"
#include "CertifyFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class WitnessTest : public CertifyFixture {
protected:
  static std::string program(const std::string &parameter, const std::string &formula, const std::string &shape) {
    return "marble.program \"" + parameter + "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + formula +
           "\">) : " + shape + "\n  marble.return %0 : " + shape + "\n}";
  }
  // The ball's lower end (a certified enclosure of the value, "[lo, hi]").
  // a ball "[a, b]"'s a
  static double lower(const std::string &ball) {
    return reportDecimal(std::string_view(ball).substr(1, ball.find(',') - std::min<std::size_t>(1, ball.size())));
  }
};

// σ₁ of the Dirichlet Laplacian 2I − S − Sᵀ on Range N is 2 + 2cos(π/(N + 1)). The alternating vector gives 4 − 2/N
// (xᴴLx = 4N − 2), the tapered one (−1)^i·(i + 1)(N − i) gives 4 − 10/(N² + 2N + 2), Ritz over several of them gets
// within 1.4·10⁻⁴/(N + 1)² of σ₁: lo is at least each, and at most σ₁, at every size.
TEST_F(WitnessTest, TheDirichletLaplacianByAlternatingAndTaperedVectors) {
  const std::string text =
      program("N >= 4", "2 * [$i == $j] - [$j == $i + 1] - [$j == $i - 1]", R"t(!marble.matrix<["N"], ["N"]>)t");
  const std::vector<std::int64_t> sizes{4, 8, 64, 1024};
  const std::vector<compiler::ResultReport> results = heads(text, sizes, "N");
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const auto n = static_cast<double>(sizes[k]);
      const double sigma1 = 2 + 2 * std::cos(std::numbers::pi / (n + 1));
      const double lo = lower(r.certificates[k].lo.ball);
      EXPECT_GE(lo, 4 - 2 / n - 1e-12) << "N = " << n << " " << r.certificates[k].lo.rule;
      EXPECT_GE(lo, 4 - 10 / (n * n + 2 * n + 2) - 1e-12) << "N = " << n << " " << r.certificates[k].lo.rule;
      EXPECT_LE(lo, sigma1 * (1 + 1e-12)) << "N = " << n << " " << r.certificates[k].lo.rule;
    }
    const compiler::CertificateReport &largest = r.certificates.back();            // N = 1024
    EXPECT_NE(largest.lo.rule.find("Ritz"), std::string::npos) << largest.lo.rule; // the strongest at the large sizes
    EXPECT_EQ(largest.hi.decimal, "4.000000000");
  }
  // α = 4 and lo → 4 for the headline: tight with C = 1.0625 (the limit's step above 1), from the N₀ the decider finds
  EXPECT_EQ(results.front().certificates.back().verdicts.tight, "yes");
  EXPECT_EQ(results.front().certificates.back().verdicts.constant, "1.062500000");
}

// The alternating vector on the queue generator (non-normal; α = 2(λ + μ) = 5): xᵀQx/‖x‖² = −5(1 − 2^−b), so lo is at
// least 5(1 − 2^−b) (the tapered vectors do better), at most α, and tight with α/lo ≤ 17/16 from b = 5.
TEST_F(WitnessTest, TheAlternatingVectorOfAQueue) {
  const std::string text =
      program("b >= 1", "[$i == $j + 1] + 3/2 * [$i == $j - 1] - [$i == $j] * ([$j < 2 ^ b - 1] + 3/2 * [0 < $j])",
              R"t(!marble.matrix<["2^b"], ["2^b"]>)t");
  const std::vector<std::int64_t> sizes{1, 2, 4, 6};
  const std::vector<compiler::ResultReport> results = heads(text, sizes, "b");
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const double want = 5 * (1 - std::pow(2.0, -static_cast<double>(sizes[k])));
      EXPECT_GE(lower(r.certificates[k].lo.ball), want * (1 - 1e-12))
          << "b = " << sizes[k] << " " << r.certificates[k].lo.rule;
      EXPECT_LE(lower(r.certificates[k].lo.ball), 5.0) << "b = " << sizes[k] << " " << r.certificates[k].lo.rule;
    }
  }
  EXPECT_EQ(results.front().certificates.back().verdicts.tight, "yes");
}

// u·1ᵀ − I with u(i) = i + 1 on Range N: span(u, 1) reduces it, so Ritz over {1, i} is exact: σ₁ =
// 577782.3976215 at N = 1000, ~N²/√3, and the dense σ₁ at the small sizes.
TEST_F(WitnessTest, ARankOnePieceMinusTheIdentityByRitz) {
  const std::string text = program("N >= 2", "$i + 1 - [$i == $j]", R"t(!marble.matrix<["N"], ["N"]>)t");
  const std::vector<std::int64_t> sizes{2, 3, 7, 12, 1000};
  const std::vector<compiler::ResultReport> results = heads(text, sizes, "N");
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
      const auto n = static_cast<std::size_t>(sizes[k]);
      std::vector<std::vector<double>> m(n, std::vector<double>(n));
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          m[i][j] = static_cast<double>(i + 1) - (i == j ? 1.0 : 0.0);
        }
      }
      EXPECT_NEAR(reportDecimal(r.certificates[k].lo.decimal), sigma(m), 1e-7 * sigma(m)) << "N = " << n;
    }
    EXPECT_NEAR(lower(r.certificates.back().lo.ball), 577782.3976215, 1e-6);
    EXPECT_NE(r.certificates.back().lo.rule.find("Ritz"), std::string::npos) << r.certificates.back().lo.rule;
  }
}

// A Kronecker product: the witnesses are tensor products of the factors', and lo is the product (L ⊗ L has σ₁ =
// σ₁(L)², and the product of the Rayleigh quotients is at most it).
TEST_F(WitnessTest, ATensorProductOfLaplacians) {
  const std::string text = R"mb(marble.program "N >= 4" {
    %l = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == $i + 1] - [$j == $i - 1]">) : !marble.matrix<["N"], ["N"]>
    %k = marble.kron %l, %l : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N", "N"], ["N", "N"]>
    marble.return %k : !marble.matrix<["N", "N"], ["N", "N"]>
  })mb";
  const std::vector<std::int64_t> sizes{4, 6};
  for (const compiler::ResultReport &r : heads(text, sizes, "N")) {
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const auto n = static_cast<double>(sizes[k]);
      const double sigma1 = std::pow(2 + 2 * std::cos(std::numbers::pi / (n + 1)), 2);
      const double lo = lower(r.certificates[k].lo.ball);
      EXPECT_GE(lo, std::pow(4 - 2 / n, 2) - 1e-9)
          << "N = " << n << " " << r.certificates[k].lo.rule; // alternating ⊗ alternating
      EXPECT_LE(lo, sigma1 * (1 + 1e-12)) << "N = " << n << " " << r.certificates[k].lo.rule;
    }
  }
}

// A product of stencils: x is pushed through the right factor (a sum of three pieces on different supports, the ends of
// the Laplacian) and then the left. L·L has σ₁ = σ₁(L)², and by Cauchy–Schwarz xᴴL²x/‖x‖² = ‖Lx‖²/‖x‖² ≥ (xᴴLx/‖x‖²)²:
// lo is at least the alternating vector's square and at most σ₁². (A class that holds a product of itself, A = A·I, is
// not pushed through again while it is pushed: ToleranceTest.AProductsLeftFactorKeepsTheControl crashed the stack.)
TEST_F(WitnessTest, AProductOfStencils) {
  const std::string text = R"mb(marble.program "N >= 4" {
    %l = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == $i + 1] - [$j == $i - 1]">) : !marble.matrix<["N"], ["N"]>
    %p = marble.matmul %l, %l : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %p : !marble.matrix<["N"], ["N"]>
  })mb";
  const std::vector<std::int64_t> sizes{4, 6, 12};
  const std::vector<compiler::ResultReport> results = heads(text, sizes, "N");
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const auto n = static_cast<double>(sizes[k]);
      const double sigma1 = std::pow(2 + 2 * std::cos(std::numbers::pi / (n + 1)), 2);
      const double lo = lower(r.certificates[k].lo.ball);
      EXPECT_GE(lo, std::pow(4 - 2 / n, 2) - 1e-9) << "N = " << n << " " << r.certificates[k].lo.rule;
      EXPECT_LE(lo, sigma1 * (1 + 1e-12)) << "N = " << n << " " << r.certificates[k].lo.rule;
    }
  }
}

// A bracket whose threshold lies above the domain's minimum ([i < N − 2] on N ≥ 1: its interval is ordered from N = 2,
// [i < N − 3] from N = 3): the threshold is found by the decider (a polynomial in one parameter is searched upward, not
// only checked at the minimum), and the bound holds from the later of them. Missing it would decline the whole program.
// Each size keeps its own strongest: the corner entry's 2 at N = 3 and 4, the witness from N = 8.
TEST_F(WitnessTest, AThresholdAboveTheDomainsMinimumIsFound) {
  const std::string text =
      program("N >= 1", "2 * [$i == $j] * [$i < N - 2] - [$j == $i + 1] * [$i < N - 3] - [$j == $i - 1] * [$j < N - 3]",
              R"t(!marble.matrix<["N"], ["N"]>)t");
  // the domain is cut to the least target: the sizes below the threshold are in it, so that the threshold is not N ≥ 1
  const std::vector<std::int64_t> sizes{1, 2, 3, 4, 8, 50};
  const std::vector<compiler::ResultReport> results = heads(text, sizes, "N");
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const compiler::CertificateReport &c = r.certificates[k];
      if (sizes[k] < 3) {
        EXPECT_EQ(c.lo.decimal, "unknown") << "N = " << sizes[k] << " is below the bound's threshold";
        continue;
      }
      EXPECT_LE(lower(c.lo.ball), 4.0) << "N = " << sizes[k]; // the Laplacian on N − 2 rows: σ₁ < 4
      if (sizes[k] >= 8) { // past the corner entry's 2 the witness is the strongest there, from the decider's N₀
        EXPECT_TRUE(c.lo.rule.find("Rayleigh") != std::string::npos || c.lo.rule.find("Ritz") != std::string::npos)
            << c.lo.rule;
        EXPECT_EQ(c.lo.validFrom, (std::vector<std::pair<std::string, std::string>>{{"N", "3"}}));
      }
    }
  }
}

// Entries no sum closes (a Gaussian kernel): no witness bound is claimed, and lo stays at the largest entry (σ₁ ≥ 1),
// below σ₁.
TEST_F(WitnessTest, ANonPolynomialEntryHasNoRayleighQuotient) {
  const std::string text =
      program("N >= 2", "exp(0 - ($i - $j) * ($i - $j) / 16)", R"t(!marble.matrix<["N"], ["N"]>)t");
  for (const compiler::ResultReport &r : heads(text, {2, 5}, "N")) {
    for (const compiler::CertificateReport &c : r.certificates) {
      EXPECT_EQ(c.lo.rule.find("Rayleigh"), std::string::npos) << c.lo.rule;
      EXPECT_EQ(c.lo.rule.find("Ritz"), std::string::npos) << c.lo.rule;
    }
  }
}

} // namespace
} // namespace marble::compile::testing
