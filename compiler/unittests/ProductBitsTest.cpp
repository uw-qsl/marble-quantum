// The product over bits (BitProduct.h): c·Π_k q(bit k of x, bit k of y) on Qubits n for any per-bit factor q, read
// up to its spelling (a prod, a sum in an exponent, (−1)^parity, a table, the bits as & 1, mod 2 or div 2^k),
// each circuit simulated against its matrix, its lemma counted, α = |c|·Π_k σ₁(Q_k) checked. G7, the bit-flip channel,
// and H^⊗n in five spellings among them.

#include <bit>
#include <format>
#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

const std::string kBi = "($i >> $1 & 1)";
const std::string kBj = "($j >> $1 & 1)";

std::string program(const std::string &weight, const std::string &decls = "", const std::string &extent = "2 ^ n") {
  return R"mb(marble.program "n >= 1" {
    )mb" +
         decls + R"mb(
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         weight + R"mb(">) : !marble.matrix<[")mb" + extent + R"mb("], [")mb" + extent + R"mb("]>
    marble.return %0 : !marble.matrix<[")mb" +
         extent + R"mb("], [")mb" + extent + R"mb("]>
  })mb";
}

using Bit = std::function<std::complex<double>(std::int64_t, std::int64_t)>;

// c·Π_{k<bits} q(bit k of row, bit k of col).
Matrix perBit(const Bit &q, std::int64_t bits, std::complex<double> c = 1.0) {
  return [=](const Value &row, const Value &col) {
    std::complex<double> out = c;
    for (std::int64_t k = 0; k < bits; ++k) {
      out *= q(shr(row[0], static_cast<unsigned>(k)) % 2, shr(col[0], static_cast<unsigned>(k)) % 2);
    }
    return out;
  };
}

// u where the bits agree, v where not.
Bit agree(double u, double v) {
  return [=](std::int64_t a, std::int64_t b) -> std::complex<double> { return a == b ? u : v; };
}

const Bit kHadamard = [](std::int64_t a, std::int64_t b) -> std::complex<double> {
  return (a == 1 && b == 1 ? -1.0 : 1.0) / std::numbers::sqrt2;
};

class ProductBitsTest : public CompileFixture {
protected:
  // The program at n, its circuit simulated against `matrix`; its headline's realization and α; its report.
  compiler::ResultReport expectProduct(const std::string &text, std::int64_t n, const Matrix &matrix, double alpha,
                                       const std::string &realization = "product over bits⟨LCU per bit⟩") {
    const std::int64_t m = pow2(n);
    expectEncodesAt(text, {{"n", n}}, {m}, {m}, matrix);
    compiler::ResultReport head = this->head(text, n);
    if (!realization.empty()) { // empty: a tie another construction may take (Walsh–Hadamard's)
      EXPECT_EQ(head.realization, realization) << text << diagnostics_;
    }
    EXPECT_TRUE(head.efficient && countsExactAtEverySize(head)) << head.realization;
    if (!head.alpha.decimal.empty()) {
      EXPECT_NEAR(reportDecimal(head.alpha.decimal.front()), alpha, 1e-9 * std::max(1.0, alpha)) << text;
    }
    return head;
  }

  compiler::ResultReport head(const std::string &text, std::int64_t n) {
    return report(text, {{"n", std::to_string(n)}}).value_or(noResult());
  }
};

const std::string kBitFlip = "prod $1 : Range n. (if " + kBi + " == " + kBj + " then 1 - @p else @p)";

// G7: the bit-flip channel at p = 1/4, n = 1 to 3, α = (3/4 + 1/4)^n = 1 exactly, efficient, in 2n rotations (θ = π/3
// is no T-class angle), n CNOTs and 2n qubits; p = 0 (the identity, the diagonal's), p = 1 (X on every bit, a
// reflection on the bit alone) and p = 1/2 (rank one).
TEST_F(ProductBitsTest, BitFlip) {
  for (const std::int64_t n : {1, 2, 3}) {
    for (const auto &[text, p, realization] :
         std::vector<std::tuple<std::string, double, std::string>>{{"1/4", 0.25, "product over bits⟨LCU per bit⟩"},
                                                                   {"0", 0, "diagonal⟨bit product⟩"},
                                                                   {"1", 1, "product over bits⟨rotation per bit⟩"},
                                                                   {"1/2", 0.5, "product over bits⟨LCU per bit⟩"}}) {
      consts_ = {{"p", text}};
      expectProduct(program(kBitFlip, "marble.const @p"), n, perBit(agree(1 - p, p), n), 1.0, realization);
    }
  }
}

TEST_F(ProductBitsTest, BitFlipCosts) {
  consts_ = {{"p", "1/4"}};
  for (const std::int64_t n : {2, 3}) {
    const compiler::ResultReport g7 = head(program(kBitFlip, "marble.const @p"), n);
    EXPECT_EQ(g7.t.at[0], "0");
    EXPECT_EQ(g7.r.at[0], std::to_string(2 * n));
    EXPECT_EQ(g7.qubits.at[0], std::to_string(2 * n));
    EXPECT_EQ(g7.gates.at[0], std::to_string(3 * n)); // Ry(θ), CNOT, Ry(−θ): the phase between them is 0
    EXPECT_EQ(g7.alpha.at[0], "1");
  }
}

// Opposite signs, α = (|u| + |v|)^n (σ₁ of u·I + v·X is |u| + |v|), and a closed scale c, its phase too; u = 0 is
// v·X, a reflection.
TEST_F(ProductBitsTest, SignsAndScale) {
  const std::string signs = "prod $1 : Range n. (if " + kBi + " == " + kBj + " then 1 else -2)";
  const std::string swapped = "prod $1 : Range n. (if " + kBj + " == " + kBi + " then -3 else 1)";
  const std::string zero = "prod $1 : Range n. (if " + kBi + " == " + kBj + " then 0 else -2)";
  for (const std::int64_t n : {1, 2, 3}) {
    const double a = std::pow(3.0, static_cast<double>(n));
    expectProduct(program(signs), n, perBit(agree(1, -2), n), a);
    expectProduct(program("(-5) * (" + signs + ")"), n, perBit(agree(1, -2), n, -5.0), 5 * a);
    expectProduct(program(swapped), n, perBit(agree(-3, 1), n), std::pow(4.0, static_cast<double>(n)));
    expectProduct(program(zero), n, perBit(agree(0, -2), n), std::pow(2.0, static_cast<double>(n)),
                  "product over bits⟨rotation per bit⟩");
  }
}

// H^⊗n as a product (a scale inside or outside it), a conditional, a polynomial in the bits, a table, the bits written
// mod 2 and div 2^k: each the reflection Ry(π/2)·Z = H on every bit, one gate, α = 1, no T and no R; and the
// Walsh–Hadamard transform unnormalized, (−1)^parity(i & j) and the sum in an exponent of −1 or of phase(·, 2), α =
// √2^n, n H (Walsh–Hadamard's construction ties it, first in the catalogue).
TEST_F(ProductBitsTest, Hadamards) {
  const std::string table = R"(marble.table @q : scalar ["2", "2"] = ["1", "1", "1", "-1"])";
  const std::vector<std::pair<std::string, std::string>> spellings{
      {"prod $1 : Range n. (-1) ^ (" + kBi + " * " + kBj + ") / sqrt(2)", ""},
      {"prod $1 : Range n. (if " + kBi + " == 1 and " + kBj + " == 1 then -1 else 1) / sqrt(2)", ""},
      {"1 / sqrt(2 ^ n) * (prod $1 : Range n. (-1) ^ (" + kBi + " * " + kBj + "))", ""},
      {"prod $1 : Range n. (1 - 2 * " + kBi + " * " + kBj + ") / sqrt(2)", ""},
      {"prod $1 : Range n. @q{" + kBi + ", " + kBj + "} / sqrt(2)", table},
      {"prod $1 : Range n. (-1) ^ ((($i >> $1) mod 2) * (($j div 2 ^ $1) mod 2)) / sqrt(2)", ""},
  };
  for (const std::int64_t n : {1, 2, 3}) {
    for (const auto &[weight, decls] : spellings) {
      const compiler::ResultReport h =
          expectProduct(program(weight, decls), n, perBit(kHadamard, n), 1.0, "product over bits⟨rotation per bit⟩");
      EXPECT_EQ(h.t.at.front(), "0") << weight;
      EXPECT_EQ(h.r.at.front(), "0") << weight;
      EXPECT_EQ(h.qubits.at.front(), std::to_string(n)) << weight;
      EXPECT_EQ(h.gates.at.front(), std::to_string(n)) << weight;
    }
    const double root = std::pow(std::numbers::sqrt2, static_cast<double>(n));
    for (const std::string &weight :
         {std::string("(-1) ^ parity($i & $j)"), std::format("(-1) ^ (sum $1 : Range n. {} * {})", kBi, kBj),
          std::format("phase(sum $1 : Range n. {} * {}, 2)", kBi, kBj)}) {
      const compiler::ResultReport walsh = expectProduct(program(weight), n, perBit(kHadamard, n, root), root, "");
      EXPECT_EQ(walsh.r.at.front(), "0") << weight;
      EXPECT_EQ(walsh.gates.at.front(), std::to_string(n)) << weight << ": " << walsh.realization; // n H
    }
  }
}

// A positive 2 × 2, [[3, 1], [1, 2]]: σ₁ = (5 + √5)/2 a bit, four R a bit (the rotations around the LCU and its own
// two); a factor of its own on every bit beside it, (−1)^parity(i), and the closed scale.
TEST_F(ProductBitsTest, Positive) {
  const std::string table = R"(marble.table @q : scalar ["2", "2"] = ["3", "1", "1", "2"])";
  const Bit q = [](std::int64_t a, std::int64_t b) -> std::complex<double> {
    return a == 0 ? (b == 0 ? 3.0 : 1.0) : (b == 0 ? 1.0 : 2.0);
  };
  const Bit signed_ = [&](std::int64_t a, std::int64_t b) { return q(a, b) * (a == 1 ? -1.0 : 1.0); };
  for (const std::int64_t n : {1, 2, 3}) {
    const double a = std::pow((5 + std::sqrt(5.0)) / 2, static_cast<double>(n));
    const std::string weight = std::format("prod $1 : Range n. @q{{{}, {}}}", kBi, kBj);
    const compiler::ResultReport head = expectProduct(program(weight, table), n, perBit(q, n), a);
    EXPECT_EQ(head.t.at.front(), "0");
    EXPECT_EQ(head.r.at.front(), std::to_string(4 * n));
    EXPECT_EQ(head.qubits.at.front(), std::to_string(2 * n));
    expectProduct(program("2 * (-1) ^ parity($i) * (" + weight + ")", table), n, perBit(signed_, n, 2.0), 2 * a);
  }
}

// A binder over fewer bits than the register's: the top bit's factor is 1 there, J = [[1, 1], [1, 1]] (σ₁ 2); over
// more, the binder's bits past the register read 0 (a bit position past the operand: a convention, so exploratory)
// and give q(0, 0) each, a scalar.
TEST_F(ProductBitsTest, Runs) {
  exploratory_ = true;
  for (const std::int64_t n : {2, 3}) {
    const std::int64_t m = pow2(n);
    const Matrix fewer = [=](const Value &row, const Value &col) {
      return perBit(agree(2, 1), n - 1)({row[0] % (m / 2)}, {col[0] % (m / 2)});
    };
    expectProduct(program(std::format("prod $1 : Range (n - 1). (if {} == {} then 2 else 1)", kBi, kBj)), n, fewer,
                  std::pow(3.0, static_cast<double>(n - 1)) * 2);
    expectProduct(program(std::format("prod $1 : Range (n + 1). (if {} == {} then 2 else 1)", kBi, kBj)), n,
                  perBit(agree(2, 1), n, 2.0), 2 * std::pow(3.0, static_cast<double>(n)));
  }
}

// Each plan under a sum's branch control (every gate one control more), its lemma counted against the circuit: the
// LCU, the reflection, a diagonal's multiplexed rotation and a phase, two at a time.
TEST_F(ProductBitsTest, UnderControls) {
  const std::string eq = kBi + " == " + kBj;
  const std::vector<std::pair<std::string, Bit>> pieces{
      {"prod $1 : Range n. (if " + eq + " then 3 else 1)", agree(3, 1)},
      {"prod $1 : Range n. (-1) ^ (" + kBi + " * " + kBj + ") / sqrt(2)", kHadamard},
      {"[$i == $j] * (prod $1 : Range n. 0.5 ^ " + kBi + ")",
       [](std::int64_t a, std::int64_t b) -> std::complex<double> { return a == b ? (a == 1 ? 0.5 : 1.0) : 0.0; }},
      {"[$i == $j] * (prod $1 : Range n. im ^ " + kBj + ")",
       [](std::int64_t a, std::int64_t b) -> std::complex<double> {
         return a == b ? (a == 1 ? std::complex<double>(0, 1) : 1.0) : 0.0;
       }},
  };
  for (std::size_t p = 0; p < pieces.size(); ++p) {
    for (std::size_t q = p + 1; q < pieces.size(); ++q) {
      for (const std::int64_t n : {1, 2}) {
        const std::int64_t m = pow2(n);
        const Matrix a = perBit(pieces[p].second, n);
        const Matrix b = perBit(pieces[q].second, n);
        expectEncodesAt(sumOf(pieces[p].first, pieces[q].first, R"("2 ^ n")", R"("2 ^ n")", "n >= 1"), {{"n", n}}, {m},
                        {m}, [&](const Value &row, const Value &col) { return a(row, col) + b(row, col); });
      }
    }
  }
}

// What it leaves to the other constructions: a body reading k, or bit k + 1; a complex factor off the diagonal; two
// binders over different bits; a power of 0; a scale that reads the row.
TEST_F(ProductBitsTest, Leaves) {
  const std::string eq = kBi + " == " + kBj;
  const std::vector<std::string> weights{
      "prod $1 : Range n. (if " + eq + " then $1 + 1 else 1)",
      "prod $1 : Range n. (if " + eq + " then 1 + 1im else 1)",
      "prod $1 : Range n. (if ($i >> ($1 + 1) & 1) == " + kBj + " then 2 else 1)",
      "(prod $1 : Range n. (if " + eq + " then 2 else 1)) * (prod $1 : Range (n - 1). (if " + eq + " then 3 else 1))",
      "0 ^ (sum $1 : Range n. " + kBi + " * " + kBj + ")",
      "(1 + $i) * prod $1 : Range n. (if " + eq + " then 2 else 1)",
  };
  for (const std::string &weight : weights) {
    const std::string realization = headline(program(weight), {{"n", 3}});
    EXPECT_EQ(realization.find("product over bits"), std::string::npos) << weight << ": " << realization;
  }
}

} // namespace
} // namespace marble::compile::testing
