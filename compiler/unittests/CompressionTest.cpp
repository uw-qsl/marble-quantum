// The compression (Compression.cpp, CompressionPlan.cpp): F1 at σ₁ by the
// sectors of its velocity reversals; the compression alone, with the scalar part of either sign and one that dominates;
// the two-sided form at c = 0; blocks that are not a power of 2, padded from padding codes and from valid vectors; the
// compression inside larger terms; and what compression leaves. The sectors' cases are CompressionSectorsTest.cpp.
// Every circuit simulated against its matrix, its lemma counted, α against σ₁ computed apart.

#include <cmath>
#include <set>

#include "CompressionFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// The gate: F1 at α = √(17251 + 81√44457)/32 = 5.790087 = σ₁, from the eight sectors of the three velocity
// reversals: four blocks, each a 2 × 2 dense core. The fused sum (7.200271) and the baseline (355/4) stay on the
// frontier; every column simulated.
TEST_F(CompressionFixture, F1AtSigma1) {
  const std::string text = program(kF1, R"("3", "3", "3")", kF1Tables);
  {
    Request request;
    request.lower = false;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const compiler::Report &report = (*c)->report();
    ASSERT_GE(report.frontier.size(), 3U);
    const compiler::ResultReport &h = report.frontier.front();
    EXPECT_EQ(h.realization, "compression⟨split 2+2+2+2, c = -1, σ₁⟩");
    EXPECT_EQ(h.alpha.expression, "1/32 * sqrt(17251 + 81 * sqrt(44457))"); // a root's content out of it
    EXPECT_EQ(h.alpha.decimal.front(), "5.790087099");
    // the lemma's counts, equal to the circuit's (expectEncodesAt below): the sectors' frames, the windows' flags, four
    // 2 × 2 cores
    EXPECT_EQ(h.t.at.front(), "312");
    EXPECT_EQ(h.r.at.front(), "105");
    EXPECT_EQ(h.qubits.at.front(), "16");
    EXPECT_TRUE(countsExactAtEverySize(h));
    EXPECT_TRUE(h.efficient);
    // α is σ₁ exactly: lo = α, r = 1, tight; and the certificate's lo is the class's
    // (its members' facts joined), so that every result has lo = σ₁ and r ≤ α/σ₁, tight with that constant
    const compiler::CertificateReport &certificate = h.certificates.front(); // the one size
    EXPECT_EQ(certificate.lo.expression, h.alpha.expression);
    EXPECT_EQ(certificate.lo.at, h.alpha.at.front()); // the same value (lo's decimal rounds down, α's to nearest)
    EXPECT_EQ(certificate.ratioHigh, "1.000000000");
    EXPECT_EQ(certificate.verdicts.tight, "yes");
    EXPECT_EQ(certificate.verdicts.constant, "1");
    EXPECT_EQ(certificate.verdicts.bounded, "yes");
    std::set<std::string> alphas;
    for (const compiler::ResultReport &r : report.frontier) {
      alphas.insert(r.alpha.decimal.front());
      EXPECT_EQ(r.certificates.front().lo.at, h.alpha.at.front()) << r.realization;
      EXPECT_NEAR(reportDecimal(r.certificates.front().ratioHigh), reportDecimal(r.alpha.decimal.front()) / 5.790087099,
                  1e-8)
          << r.realization;
      EXPECT_EQ(r.certificates.front().verdicts.tight, "yes") << r.realization; // α/σ₁ a closed constant
    }
    EXPECT_TRUE(alphas.contains("7.200270911")); // the fused sum
    // the baseline (355/4), an LCU, is off the frontier: the fused sum and the compression
    // each cost less in every measure
    EXPECT_FALSE(alphas.contains("88.75000000"));
  }
  expectEncodesAt(text, {}, {3, 3, 3}, {3, 3, 3},
                  [](const Value &a, const Value &b) -> std::complex<double> { return f1(a, b); });
}

// The negative control: the same circuit against F1 with one entry changed, or F1 with its sign, is far from it.
TEST_F(CompressionFixture, F1IsNotItsNeighbours) {
  const std::string text = program(kF1, R"("3", "3", "3")", kF1Tables);
  EXPECT_LT(deviation(text, {3, 3, 3}, [](const Value &a, const Value &b) -> std::complex<double> { return f1(a, b); }),
            1e-9);
  EXPECT_GT(deviation(text, {3, 3, 3},
                      [](const Value &a, const Value &b) -> std::complex<double> {
                        return f1(a, b) + (a == Value{1, 0, 2} && b == Value{0, 1, 2} ? 0.01 : 0.0);
                      }),
            1e-3);
  EXPECT_GT(
      deviation(text, {3, 3, 3}, [](const Value &a, const Value &b) -> std::complex<double> { return -f1(a, b); }), 1);
}

// Compression alone, no symmetry (24 values have too many involutions to try): a rank-one A₀ = u·vᵀ on Range 24 has S =
// span{u, v}, a 2 × 2 core in a window of 2; c of either sign. (On Range 6 dense, at the same α with fewer gates, is
// the headline.)
TEST_F(CompressionFixture, TheScalarPartOfEitherSign) {
  const Table a0 = outer(vec(24, 1), vec(24, 2));
  const compiler::ResultReport minus = expectCompressed({.extents = {24}, .a0 = a0, .c = -2}, "2, c = -2, σ₁");
  EXPECT_FALSE(minus.realization.contains("split"));
  expectCompressed({.extents = {24}, .a0 = a0, .c = 3}, "2, c = 3, σ₁");
}

// The scalar part split in summands the normal form keeps apart (−1·I + −2·I): c is their sum.
TEST_F(CompressionFixture, AScalarPartInSeveralSummands) {
  const Table a0 = outer(vec(24, 1), vec(24, 2));
  expectCompressed({.extents = {24}, .a0 = a0, .c = -3, .parts = 2}, "2, c = -3, σ₁");
}

// A₀ = 2·q₀q₂ᵀ + 3·q₁q₃ᵀ with the four q mutually orthogonal: S = span{q₀…q₃} has dimension 4, a 4 × 4 core (not
// symmetric, c on its diagonal) whose σ₁² has a factor of degree 2.
TEST_F(CompressionFixture, AFourDimensionalCore) {
  Table a0 = outer(orthogonal(24, 0), orthogonal(24, 2));
  for (auto &row : a0) {
    for (std::int64_t &v : row) {
      v *= 2;
    }
  }
  Table second = outer(orthogonal(24, 1), orthogonal(24, 3));
  for (auto &row : second) {
    for (std::int64_t &v : row) {
      v *= 3;
    }
  }
  expectCompressed({.extents = {24}, .a0 = sum(a0, second), .c = -2}, "4, c = -2, σ₁");
}

// |c| above the core's norm: A = c·(I − e₀e₀ᵀ), whose core is 0 and whose α is |c|, every other value on the rest.
TEST_F(CompressionFixture, TheScalarPartDominates) {
  Table a0(24, std::vector<std::int64_t>(24, 0));
  a0[0][0] = -5;
  const compiler::ResultReport h = expectCompressed({.extents = {24}, .a0 = a0, .c = 5}, "1, c = 5, σ₁");
  EXPECT_EQ(h.alpha.expression, "5");
}

// The two-sided form at c = 0: |0⟩⟨1| (where V alone would give 0), and a rank-two non-Hermitian matrix whose left and
// right spaces differ.
TEST_F(CompressionFixture, TheTwoSidedForm) {
  Table e01(24, std::vector<std::int64_t>(24, 0));
  e01[0][1] = 1;
  expectCompressed({.extents = {24}, .a0 = e01, .c = 0}, "1, c = 0, σ₁");
  const Table a0 = sum(outer(vec(24, 1), vec(24, 2)), outer(vec(24, 3), vec(24, 4)));
  expectCompressed({.extents = {24}, .a0 = a0, .c = 0}, "2, c = 0, σ₁");
}

// A block of 3 is padded to a window of 4 by an eigenvector of c: from a padding code (Range 24 has eight) and, where
// the register has none (Range 32), from a valid unit vector orthogonalized. A₀ = Σ_k q_kq_kᵀ over three orthogonal
// vectors, with c = −1 and with c = 0.
TEST_F(CompressionFixture, ABlockThatIsNotAPowerOfTwo) {
  for (const std::int64_t n : {24, 32}) {
    Table a0 = outer(orthogonal(static_cast<std::size_t>(n), 0), orthogonal(static_cast<std::size_t>(n), 0));
    for (std::size_t k = 1; k < 3; ++k) {
      a0 = sum(a0, outer(orthogonal(static_cast<std::size_t>(n), k), orthogonal(static_cast<std::size_t>(n), k)));
    }
    expectCompressed({.extents = {n}, .a0 = a0, .c = -1}, "3, c = -1, σ₁");
    expectCompressed({.extents = {n}, .a0 = a0, .c = 0}, "3, c = 0, σ₁");
  }
}

// A large register (46³ = 97,336 products, the largest under the N³ ≤ nodes cap): a rank-one A₀ + c·I on Range 46,
// whose frame reduction runs over 64 rows.
TEST_F(CompressionFixture, TheLargestRegister) {
  expectCompressed({.extents = {46}, .a0 = outer(vec(46, 1), vec(46, 2)), .c = -2}, "2, c = -2, σ₁");
}

// Past the N³ ≤ nodes cap: a rank-one A₀ + c·I on Range 100, whose plan's work the meter bounds,
// compressed at σ₁ and simulated on every column.
TEST_F(CompressionFixture, ARegisterPastTheOldCap) {
  expectCompressed({.extents = {100}, .a0 = outer(vec(100, 1), vec(100, 2)), .c = -2}, "2, c = -2, σ₁");
}

// What compression leaves: A₀ of full rank (S is all the valid space) and a parametric shape. A register past N³ ≤
// nodes (Range 50) is no longer one: the plan's Gram–Schmidt is charged by the rank it meets, the meter its bound, so a
// rank-one A₀ + c·I on Range 50 compresses.
TEST_F(CompressionFixture, WhatItLeaves) {
  const Table full = {{3, 1, 0, 2}, {1, 4, 1, 0}, {0, 1, 5, 1}, {2, 0, 1, 6}};
  EXPECT_TRUE(head(Case{.extents = {4}, .a0 = full, .c = -1}.text()).realization.starts_with("dense"));
  EXPECT_TRUE(head(Case{.extents = {50}, .a0 = outer(vec(50, 1), vec(50, 2)), .c = -1}.text())
                  .realization.starts_with("compression"));
  EXPECT_EQ(head(R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j + 1 - [$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                 {{"N", "3"}})
                .realization.find("compression"),
            std::string::npos);
  // an entry that is not rational (im·u·vᵀ − 2·I, or √2 on the diagonal) is left to the others
  const Case k{.extents = {24}, .a0 = outer(vec(24, 1), vec(24, 2)), .c = 0};
  std::string text = k.text();
  text.replace(text.find("@m{($a) * 24 + $b}"), std::string("@m{($a) * 24 + $b}").size(),
               "im * @m{($a) * 24 + $b} - 2 * [$a == $b]");
  EXPECT_FALSE(head(text).realization.starts_with("compression"));
  text = k.text();
  text.replace(text.find("@m{($a) * 24 + $b}"), std::string("@m{($a) * 24 + $b}").size(),
               "@m{($a) * 24 + $b} + sqrt(2) * [$a == $b]");
  EXPECT_FALSE(head(text).realization.starts_with("compression"));
}

// The compression as a part of larger terms, which lower it in other registers and under a branch: (A₀ + c·I) @ D,
// that plus a diagonal (the sum combinator's controlled form), and (A₀ + c·I) ⊗ a 2 × 2 diagonal; each simulated
// against the product, sum and Kronecker product of the matrices.
TEST_F(CompressionFixture, AsAPartOfALargerTerm) {
  const std::size_t n = 24;
  const Table a0 = outer(vec(n, 1), vec(n, 2));
  const Case base{.extents = {24}, .a0 = a0, .c = -2};
  std::string values;
  for (const std::vector<std::int64_t> &row : a0) {
    for (const std::int64_t v : row) {
      values += (values.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
    }
  }
  const std::string head24 = R"mb(marble.program "" {
    marble.table @m : scalar ["576"] = [)mb" +
                             values + R"mb(]
    %0 = marble.comp "a", "b" (#marble.scalar<"@m{$a * 24 + $b}">) : !marble.matrix<["24"], ["24"]>
    %1 = marble.comp "a", "b" (#marble.scalar<"-2 * [$a == $b]">) : !marble.matrix<["24"], ["24"]>
    %2 = marble.add %0, %1 : (!marble.matrix<["24"], ["24"]>, !marble.matrix<["24"], ["24"]>) -> !marble.matrix<["24"], ["24"]>
    %3 = marble.comp "a", "b" (#marble.scalar<"($a + 1) * [$a == $b]">) : !marble.matrix<["24"], ["24"]>
)mb";
  const auto diagonal = [](const Value &r, const Value &c) { return r == c ? static_cast<double>(r[0] + 1) : 0.0; };
  // @ D
  const std::string product =
      head24 +
      R"mb(    %4 = marble.matmul %2, %3 : (!marble.matrix<["24"], ["24"]>, !marble.matrix<["24"], ["24"]>) -> !marble.matrix<["24"], ["24"]>
    marble.return %4 : !marble.matrix<["24"], ["24"]>
  })mb";
  expectEncodesAt(product, {}, {24}, {24}, [&](const Value &r, const Value &c) -> std::complex<double> {
    double sum = 0;
    for (std::int64_t k = 0; k < 24; ++k) {
      sum += base.at(r, {k}) * diagonal({k}, c);
    }
    return sum;
  });
  // the least α·(T + R); the least α is the dense block of the whole product, parameter-free and of full rank
  EXPECT_TRUE(onFrontier(product, "compression⟨")) << head(product).realization;
  // @ D, plus a diagonal E: the sum combinator's controlled form around the product that holds the compression
  const std::string total =
      head24 +
      R"mb(    %4 = marble.matmul %2, %3 : (!marble.matrix<["24"], ["24"]>, !marble.matrix<["24"], ["24"]>) -> !marble.matrix<["24"], ["24"]>
    %5 = marble.comp "a", "b" (#marble.scalar<"(3 - $a) * [$a == $b]">) : !marble.matrix<["24"], ["24"]>
    %6 = marble.add %4, %5 : (!marble.matrix<["24"], ["24"]>, !marble.matrix<["24"], ["24"]>) -> !marble.matrix<["24"], ["24"]>
    marble.return %6 : !marble.matrix<["24"], ["24"]>
  })mb";
  expectEncodesAt(total, {}, {24}, {24}, [&](const Value &r, const Value &c) -> std::complex<double> {
    double sum = r == c ? static_cast<double>(3 - r[0]) : 0.0;
    for (std::int64_t k = 0; k < 24; ++k) {
      sum += base.at(r, {k}) * diagonal({k}, c);
    }
    return sum;
  });
  EXPECT_TRUE(onFrontier(total, "compression⟨")) << head(total).realization;
  // ⊗ a 2 × 2 diagonal
  const std::string kron =
      head24 +
      R"mb(    %4 = marble.comp "a", "b" (#marble.scalar<"(1 + $a) * [$a == $b]">) : !marble.matrix<["2"], ["2"]>
    %5 = marble.kron %2, %4 : (!marble.matrix<["24"], ["24"]>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["24", "2"], ["24", "2"]>
    marble.return %5 : !marble.matrix<["24", "2"], ["24", "2"]>
  })mb";
  expectEncodesAt(kron, {}, {24, 2}, {24, 2}, [&](const Value &r, const Value &c) -> std::complex<double> {
    return base.at({r[0]}, {c[0]}) * (r[1] == c[1] ? static_cast<double>(r[1] + 1) : 0.0);
  });
  EXPECT_NE(head(kron).realization.find("compression⟨"), std::string::npos) << head(kron).realization;
}

// Compression reads a fixed shape's values only within N³ ≤ nodes: with a scalar part on Range 16 it evaluates the
// matrix (and finds A₀ of full rank); on Range 2^16 and 2^40 it evaluates nothing, and the compilation does the work it
// did before compression (the e-graph the same, the steps of 2^16 within those of Range 16 and a few more).
TEST_F(CompressionFixture, AFixedShapeIsNotEnumerated) {
  const auto fixed = [](std::int64_t m) {
    return R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 0.5 ^ $i - [$i == $j]">) : !marble.matrix<[")mb" +
           std::to_string(m) + R"mb("], [")mb" + std::to_string(m) + R"mb("]>
    marble.return %0 : !marble.matrix<[")mb" +
           std::to_string(m) + R"mb("], [")mb" + std::to_string(m) + R"mb("]>
  })mb";
  };
  const auto workOf = [&](std::int64_t m) {
    Request request;
    request.lower = false;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> c = compile(fixed(m), request);
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return Compiled::Work{};
    }
    return (*c)->work();
  };
  const Compiled::Work small = workOf(16);
  const Compiled::Work large = workOf(pow2(16));
  const Compiled::Work huge = workOf(pow2(40));
  EXPECT_LE(large.steps, 4 * small.steps);
  EXPECT_EQ(large.classes, small.classes);
  EXPECT_EQ(huge.classes, small.classes);
}

} // namespace
} // namespace marble::compile::testing
