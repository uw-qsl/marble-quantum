// The σ₁ certificate (Certify/): its lower bounds against σ₁ itself (closed forms here, dense σ₁ for
// the blocks), the circulant's characters and their thresholds, the blocks' compression to a pair, and the report's
// fields (lo, hi, r's interval, the verdicts).

#include <cmath>

#include "BlocksFixture.h"
#include "CertifyFixture.h"
#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class CertifyTest : public CertifyFixture {};

// 4^n·(S + Sᵀ − 2I) on Qubits n, periodic: its eigenvalues 4^n·(2cos(2πk/2^n) − 2), σ₁ = 4^(n+1) at k = 2^(n−1)
// (the character at t = π) for n ≥ 1; at n = 0 the zero matrix. lo = 4^(n+1) from n ≥ 1, every result alike, not
// bounded (norm grows), r = α/σ₁.
TEST_F(CertifyTest, APeriodicLaplacianByTheCharacterAtPi) {
  const std::string text = R"mb(marble.program "n >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<"4 ^ n * ([$j == ($i + 1) mod 2 ^ n] - 2 * [$i == $j] + [$j == ($i - 1) mod 2 ^ n])">) : !marble.matrix<["2^n"], ["2^n"]>
    marble.return %0 : !marble.matrix<["2^n"], ["2^n"]>
  })mb";
  const std::vector<std::int64_t> sizes{0, 1, 2, 3};
  const std::vector<compiler::ResultReport> results = heads(text, sizes);
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    EXPECT_EQ(r.certificates.front().lo.decimal, "unknown") << r.realization; // the zero matrix at n = 0
    for (std::size_t k = 1; k < sizes.size(); ++k) {
      const compiler::CertificateReport &c = r.certificates[k];
      const double sigma = std::pow(4.0, static_cast<double>(sizes[k] + 1));
      ASSERT_NE(c.lo.decimal, "unknown") << r.realization;
      EXPECT_NEAR(reportDecimal(c.lo.decimal), sigma, 1e-9 * sigma) << r.realization;
      EXPECT_NEAR(reportDecimal(c.ratioHigh), reportDecimal(r.alpha.decimal[k]) / sigma, 1e-8) << r.realization;
      EXPECT_EQ(c.lo.validFrom, (std::vector<std::pair<std::string, std::string>>{{"n", "1"}})) << r.realization;
      EXPECT_NE(c.lo.rule.find("t = π"), std::string::npos) << c.lo.rule;
      EXPECT_EQ(c.verdicts.bounded, "no") << c.lo.expression;
      EXPECT_EQ(c.verdicts.witness, c.lo.rule);
    }
  }
}

// The 2D Laplacian (S + Sᵀ − 2I) ⊗ I + I ⊗ (S + Sᵀ − 2I) on Qubits n ⊗ Qubits n: the symbols' Kronecker sum, σ₁ = 8 at
// (π, π) for n ≥ 1.
TEST_F(CertifyTest, AKroneckerSumOfCirculants) {
  const std::string text = R"mb(marble.program "n >= 0" {
    %l = marble.comp "i", "j" (#marble.scalar<"[$j == ($i + 1) mod 2 ^ n] - 2 * [$i == $j] + [$j == ($i - 1) mod 2 ^ n]">) : !marble.matrix<["2^n"], ["2^n"]>
    %e = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2^n"], ["2^n"]>
    %a = marble.kron %l, %e : (!marble.matrix<["2^n"], ["2^n"]>, !marble.matrix<["2^n"], ["2^n"]>) -> !marble.matrix<["2^n", "2^n"], ["2^n", "2^n"]>
    %b = marble.kron %e, %l : (!marble.matrix<["2^n"], ["2^n"]>, !marble.matrix<["2^n"], ["2^n"]>) -> !marble.matrix<["2^n", "2^n"], ["2^n", "2^n"]>
    %s = marble.add %a, %b : (!marble.matrix<["2^n", "2^n"], ["2^n", "2^n"]>, !marble.matrix<["2^n", "2^n"], ["2^n", "2^n"]>) -> !marble.matrix<["2^n", "2^n"], ["2^n", "2^n"]>
    marble.return %s : !marble.matrix<["2^n", "2^n"], ["2^n", "2^n"]>
  })mb";
  const std::vector<compiler::ResultReport> results = heads(text, {1, 2, 3});
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (const compiler::CertificateReport &c : r.certificates) {
      ASSERT_NE(c.lo.decimal, "unknown") << r.realization;
      EXPECT_NEAR(reportDecimal(c.lo.decimal), 8.0, 1e-9) << r.realization;
      EXPECT_EQ(c.verdicts.bounded, "yes"); // hi = α, a constant
    }
  }
}

// On Range 5 (an odd modulus) the character at π is no frequency: lo by t = 0 only, the uniform vector, |a(0)| =
// |1 + 1 + 3| = 5, which is σ₁ there (a(t) = 3 + 2cos t is largest at t = 0); and an open stencil (no mod) is no
// circulant.
TEST_F(CertifyTest, AnOddModulusUsesNoPi) {
  const std::string periodic = R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == ($i + 1) mod 5] + 3 * [$i == $j] + [$j == ($i - 1) mod 5]">) : !marble.matrix<["5"], ["5"]>
    marble.return %0 : !marble.matrix<["5"], ["5"]>
  })mb";
  const std::vector<compiler::ResultReport> results = heads(periodic, {});
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    const compiler::CertificateReport &c = r.certificates.front(); // the one size
    ASSERT_NE(c.lo.decimal, "unknown") << r.realization;
    EXPECT_LE(reportDecimal(c.lo.decimal), 5.0 + 1e-9) << r.realization;
    EXPECT_EQ(c.lo.rule.find("t = π"), std::string::npos) << c.lo.rule;
  }
}

// The character at π on every modulus even by its form, from its threshold: the periodic Laplacian,
// σ₁ = 4 on an even modulus, on 2^(n+1) (even from n = 0), 2·N (always), 3·2^n (from n = 1); and none on 2^n + 1.
TEST_F(CertifyTest, ThePiCharacterOnEveryEvenModulus) {
  struct Case {
    std::string extent;
    std::string name;
    std::vector<std::int64_t> sizes;
    std::vector<std::pair<std::string, std::string>> from; // the π bound's threshold, beyond the domain's minimum
    bool even;
  };
  const std::vector<Case> cases{
      {.extent = "2 ^ (n + 1)", .name = "n", .sizes = {0, 1, 2}, .from = {}, .even = true},
      {.extent = "2 * N", .name = "N", .sizes = {1, 2, 3}, .from = {{"N", "1"}}, .even = true},
      {.extent = "3 * 2 ^ n", .name = "n", .sizes = {1, 2}, .from = {{"n", "1"}}, .even = true},
      {.extent = "2 ^ n + 1", .name = "n", .sizes = {1, 2}, .from = {{"n", "1"}}, .even = false}};
  for (const Case &c : cases) {
    SCOPED_TRACE(c.extent);
    const std::string shape = "!marble.matrix<[\"" + c.extent + "\"], [\"" + c.extent + "\"]>";
    std::string text = "marble.program \"" + c.name + " >= " + std::to_string(c.sizes.front()) +
                       "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$j == ($i + 1) mod (";
    text += c.extent + ")] - 2 * [$i == $j] + [$j == ($i - 1) mod (" + c.extent + ")]\">) : " + shape;
    text += "\n  marble.return %0 : " + shape + "\n}";
    const std::vector<compiler::ResultReport> results = heads(text, c.sizes, c.name);
    ASSERT_FALSE(results.empty());
    for (const compiler::ResultReport &r : results) {
      for (const compiler::CertificateReport &s : r.certificates) {
        EXPECT_EQ(s.lo.rule.find("t = π") != std::string::npos, c.even) << s.lo.rule;
        if (c.even) {
          EXPECT_EQ(s.lo.validFrom, c.from) << r.realization;
          EXPECT_EQ(s.lo.decimal, "4.000000000") << r.realization;
        }
      }
    }
  }
}

// A stencil's brackets on a rectangle, 2^(n+1) rows (the modulus) by 2^n columns, or its transpose: no circulant (the
// columns are not the modulus's), so not |a(0)| = 3, which is above σ₁ (√5 at n = 1); lo, wherever known, at most σ₁.
TEST_F(CertifyTest, ARectangularStencilIsNoCirculant) {
  for (const bool tall : {true, false}) {
    const std::string shape =
        tall ? R"t(!marble.matrix<["2^(n+1)"], ["2^n"]>)t" : R"t(!marble.matrix<["2^n"], ["2^(n+1)"]>)t";
    const std::string body = tall ? "[$j == $i] + [$j == ($i + 1) mod 2 ^ (n + 1)] + [$j == ($i - 1) mod 2 ^ (n + 1)]"
                                  : "[$i == $j] + [$i == ($j + 1) mod 2 ^ (n + 1)] + [$i == ($j - 1) mod 2 ^ (n + 1)]";
    std::string text = "marble.program \"n >= 1\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"";
    text += body;
    text += "\">) : ";
    text += shape;
    text += "\n  marble.return %0 : ";
    text += shape;
    text += "\n}";
    const std::vector<std::int64_t> sizes{1, 2};
    const std::vector<compiler::ResultReport> results = heads(text, sizes);
    ASSERT_FALSE(results.empty());
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const std::size_t wide = std::size_t{2} << static_cast<std::size_t>(sizes[k]);
      std::vector<std::vector<double>> m(wide, std::vector<double>(wide / 2, 0.0));
      for (std::size_t i = 0; i < wide; ++i) {
        for (const std::size_t j : {i, (i + 1) % wide, (i + wide - 1) % wide}) {
          if (j < wide / 2) {
            m[i][j] += 1;
          }
        }
      }
      const double sigma1 = sigma(m); // the transpose's alike
      for (const compiler::ResultReport &r : results) {
        const compiler::CertificateReport &c = r.certificates[k];
        EXPECT_EQ(c.lo.rule.find("circulant"), std::string::npos) << r.realization << " " << c.lo.rule;
        if (c.lo.decimal != "unknown") {
          EXPECT_LE(reportDecimal(c.lo.decimal), sigma1 * (1 + 1e-9)) << r.realization << " " << c.lo.rule;
        }
      }
    }
  }
}

// 2·(I ⊗ I ⊗ L), L the periodic Laplacian (σ₁ 4 from n = 1): lo = 8 = σ₁ from n = 1. The n-ary ⊗'s prefix I ⊗ I is
// built in the class of I ⊗ I ⊗ L and must not take its lo (32 against α = 8, an internal error).
TEST_F(CertifyTest, AKroneckerChainsPrefixTakesNotItsClasssBound) {
  const std::string text = R"t(marble.program "n >= 1" {
    %i = marble.comp "a", "b" (#marble.scalar<"[$a == $b]">) : !marble.matrix<["2"], ["2"]>
    %l = marble.comp "i", "j" (#marble.scalar<"[$j == ($i + 1) mod 2 ^ n] - 2 * [$i == $j] + [$j == ($i - 1) mod 2 ^ n]">) : !marble.matrix<["2^n"], ["2^n"]>
    %k = marble.kron %i, %i, %l : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>, !marble.matrix<["2^n"], ["2^n"]>) -> !marble.matrix<["2", "2", "2^n"], ["2", "2", "2^n"]>
    %s = marble.scale (#marble.scalar<"2">) %k : !marble.matrix<["2", "2", "2^n"], ["2", "2", "2^n"]>
    marble.return %s : !marble.matrix<["2", "2", "2^n"], ["2", "2", "2^n"]>
  })t";
  const std::vector<compiler::ResultReport> results = heads(text, {1, 2});
  ASSERT_FALSE(results.empty());
  for (const compiler::ResultReport &r : results) {
    for (const compiler::CertificateReport &certificate : r.certificates) {
      const std::string &lo = certificate.lo.decimal;
      ASSERT_NE(lo, "unknown") << r.realization;
      EXPECT_NEAR(reportDecimal(lo), 8.0, 1e-9) << r.realization << " " << certificate.lo.rule;
    }
  }
}

// The weighted blocks Σ_k E(r_k, s_k) ⊗ X_k ⊗ I_N, X_k dense: lo the largest σ₁(X_k) (the compression to one pair, then
// X_k ⊗ I's), at most σ₁ of the whole.
TEST_F(CertifyTest, TheBlocksCompressToAPair) {
  const std::vector<Term> terms{{0, 0, random(2, 3, 11)}, {0, 1, random(2, 3, 12)}, {1, 1, random(2, 3, 13)}};
  const std::string text = program(2, terms);
  Request request = at({1, 2});
  request.lower = false;
  std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
  ASSERT_TRUE(compiled.has_value()) << diagnostics_;
  double largest = 0;
  for (const Term &t : terms) {
    largest = std::max(largest, sigmaOf(t.block));
  }
  // σ₁ of the whole (I_N aside): the 4 × 6 matrix of the blocks
  std::vector<std::vector<double>> whole(4, std::vector<double>(6, 0.0));
  for (const Term &t : terms) {
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        whole[2 * t.row + i][3 * t.col + j] += static_cast<double>(t.block[i][j]);
      }
    }
  }
  const double sigma1 = sigma(whole);
  for (const compiler::ResultReport &r : (*compiled)->report().frontier) {
    for (const compiler::CertificateReport &certificate : r.certificates) {
      const std::string &lo = certificate.lo.decimal;
      ASSERT_NE(lo, "unknown") << r.realization;
      EXPECT_GE(reportDecimal(lo), largest * (1 - 1e-9)) << certificate.lo.rule;
      EXPECT_LE(reportDecimal(lo), sigma1 * (1 + 1e-9)) << certificate.lo.rule;
    }
  }
}

// The unit vector z = e_0 on Qubits n (a map from Unit, every row a constant): an isometry, σ₁ = 1; z·z′, its
// projector, σ₁ = 1 by the product's rule (z′ a co-isometry); and a partial map [i = j + 1] on Range N (no mod: its
// last column has none), whose σ₁ is 1 for N ≥ 2 but which the certificate does not claim at σ₁ (a row flag), while
// lo ≤ σ₁ still holds wherever lo is known.
TEST_F(CertifyTest, MapsAndTheirIsometries) {
  const std::string z = R"mb(marble.program "n >= 0" {
    %0 = marble.comp "a", "u" (#marble.scalar<"[$a == 0]">) : !marble.matrix<["2^n"], []>
    marble.return %0 : !marble.matrix<["2^n"], []>
  })mb";
  const std::string projector = R"mb(marble.program "n >= 0" {
    %0 = marble.comp "a", "u" (#marble.scalar<"[$a == 0]">) : !marble.matrix<["2^n"], []>
    %1 = marble.adjoint %0 : !marble.matrix<["2^n"], []> -> !marble.matrix<[], ["2^n"]>
    %2 = marble.matmul %0, %1 : (!marble.matrix<["2^n"], []>, !marble.matrix<[], ["2^n"]>) -> !marble.matrix<["2^n"], ["2^n"]>
    marble.return %2 : !marble.matrix<["2^n"], ["2^n"]>
  })mb";
  for (const std::string *text : {&z, &projector}) {
    const std::vector<compiler::ResultReport> results = heads(*text, {0, 1, 3});
    ASSERT_FALSE(results.empty());
    for (const compiler::ResultReport &r : results) {
      for (const compiler::CertificateReport &certificate : r.certificates) {
        const std::string &lo = certificate.lo.decimal;
        EXPECT_EQ(lo, "1.000000000") << r.realization << " " << certificate.lo.rule;
      }
      for (const compiler::CertificateReport &certificate : r.certificates) {
        EXPECT_EQ(certificate.verdicts.tight, "yes") << r.realization;
      }
    }
  }
  const std::string partial = R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + 1]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  for (const compiler::ResultReport &r : heads(partial, {2, 5}, "N")) {
    for (const compiler::CertificateReport &certificate : r.certificates) {
      const std::string &lo = certificate.lo.decimal;
      if (lo != "unknown") {
        EXPECT_LE(reportDecimal(lo), 1.0 + 1e-9) << certificate.lo.rule;
      }
    }
  }
}

} // namespace
} // namespace marble::compile::testing
