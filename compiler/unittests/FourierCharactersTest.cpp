// The characters for any multiplier (StepFormsTransformsBases.cpp, FourierRead.cpp, Characters.cpp): ⟦c·phase(a·x·y,
// N)⟧ with a = 2^s·u, the transform after y ↦ u·y on its odd part and the character block on its 2^α part; the adjoint
// a = −1 (Z_N's transform's, which the conjugate's push writes), units past ±1, a power of 2 sharing N's (α = √(g·N), g
// = gcd(a, N)), and the first K columns or rows. Every circuit simulated against its matrix and its lemma counted
// against it.

#include <numbers>
#include <numeric>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::string program(const std::string &weight, const std::string &rows = R"("N")", const std::string &cols = R"("N")",
                    const std::string &domain = "N >= 2") {
  const std::string type = "!marble.matrix<[" + rows + "], [" + cols + "]>";
  return "marble.program \"" + domain + "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + weight +
         "\">) : " + type + "\n  marble.return %0 : " + type + "\n}";
}

// c·e^(2πi·a·i·j/N).
Matrix character(std::int64_t a, std::int64_t n, double c = 1.0) {
  return [=](const Value &i, const Value &j) -> std::complex<double> {
    const std::int64_t e = ((a % n + n) % n) * (i[0] % n) % n * (j[0] % n) % n;
    return c * std::polar(1.0, 2 * std::numbers::pi * static_cast<double>(e) / static_cast<double>(n));
  };
}

// α = |c|·√(g·N), g = gcd(a, N).
double alphaOf(std::int64_t a, std::int64_t n, double c = 1.0) {
  return c * std::sqrt(static_cast<double>(std::gcd(a < 0 ? -a : a, n) * n));
}

class FourierCharactersTest : public CompileFixture {
protected:
  // The program at N = n: its circuit against the matrix, its headline's realization and α.
  void expectCharacters(const std::string &text, std::int64_t n, std::int64_t rows, std::int64_t cols,
                        const Matrix &matrix, double alpha, const std::string &realization) {
    expectEncodesAt(text, {{"N", n}}, {rows}, {cols}, matrix);
    const std::optional<compiler::ResultReport> head = report(text, {{"N", std::to_string(n)}});
    ASSERT_TRUE(head.has_value()) << text << diagnostics_;
    EXPECT_EQ(head->realization, realization) << text << " at N = " << n;
    EXPECT_TRUE(head->efficient && countsExactAtEverySize(*head)) << text;
    EXPECT_NEAR(reportDecimal(head->alpha.decimal.front()), alpha, 1e-9 * alpha) << text << " at N = " << n;
  }
};

// Z_N's adjoint, phase(−(i·j), N)/√N (the QFT's A' and conj): unitary, α = 1, at N odd,
// even and a power of 2 at the size; and with a scale.
TEST_F(FourierCharactersTest, TheAdjoint) {
  for (const std::int64_t n : {2, 3, 4, 5, 6, 7}) {
    const double root = std::sqrt(static_cast<double>(n));
    expectCharacters(program("phase(-($i * $j), N) / sqrt(N)"), n, n, n, character(-1, n, 1 / root), 1.0,
                     "fourier⟨Z_N⟩");
  }
  for (const std::int64_t n : {3, 6}) {
    const double root = std::sqrt(static_cast<double>(n));
    expectCharacters(program("-2 * phase(-($i * $j), N)"), n, n, n, character(-1, n, -2.0), 2 * root, "fourier⟨Z_N⟩");
  }
}

// a = 2^s·(±1) on a parametric N: g = 2^min(s, tz(N)), the block's all-ones bits on the 2^α part, the odd part's twist
// 2^s mod K; at N odd (g = 1), N = 2·odd, 4·odd, a power of 2, and s past tz(N); 2 mod 5 a product by the twist
// alone (no 2-part).
TEST_F(FourierCharactersTest, APowerOfTwoMultiplier) {
  for (const std::int64_t a : {2, -2, 4, 8}) { // 8 past tz(N) at every N but 8
    const std::string weight = "phase(" + std::to_string(a) + " * $i * $j, N)";
    for (const std::int64_t n : {3, 4, 6, 12}) {
      expectCharacters(program(weight), n, n, n, character(a, n), alphaOf(a, n), "fourier⟨Z_N⟩");
    }
  }
  expectCharacters(program("phase(2 * $i * $j, N)"), 5, 5, 5, character(2, 5), alphaOf(2, 5), "fourier⟨Z_N⟩");
}

// On 2^n: any odd unit (the QFT's phases times u: its T and R the QFT's), and 2^s·u, s ≤ n or past it (all ones).
TEST_F(FourierCharactersTest, TheQftWithAUnit) {
  for (const std::int64_t a : {3, -3, 5, 7, 6, -12, 32}) {
    for (std::int64_t n = 1; n <= 4; ++n) {
      const std::int64_t size = pow2(n);
      const std::string text =
          program("phase(" + std::to_string(a) + " * $i * $j, 2 ^ n)", R"("2 ^ n")", R"("2 ^ n")", "n >= 1");
      expectEncodesAt(text, {{"n", n}}, {size}, {size}, character(a, size));
      const std::optional<compiler::ResultReport> head = report(text, {{"n", std::to_string(n)}});
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      EXPECT_EQ(head->realization, "characters⟨QFT⟩") << a << " at n = " << n;
      EXPECT_NEAR(reportDecimal(head->alpha.decimal.front()), alphaOf(a, size), 1e-9) << a << " at n = " << n;
      const std::int64_t m =
          n - std::min<std::int64_t>(std::countr_zero(static_cast<std::uint64_t>(a < 0 ? -a : a)), n);
      EXPECT_EQ(head->t.at.front(), std::to_string(3 * std::max<std::int64_t>(0, m - 1))) << a << " at n = " << n;
      EXPECT_EQ(head->r.at.front(),
                std::to_string(3 * std::max<std::int64_t>(0, m - 1) * std::max<std::int64_t>(0, m - 2) / 2))
          << a << " at n = " << n;
    }
  }
}

// A unit past ±1 on a literal size, dense kept out by a budget of 256 nodes a value (its core on 8 rows is 512): 5 mod
// 6, 5 and 7 mod 12 (the 2-part's unit 3 mod 4), 2 mod 9 (an odd N, a = 2^1·1), −3 mod 7. Each the headline at α = √N
// (the entry loader's table, at α = N, the other route left).
TEST_F(FourierCharactersTest, AUnitOnALiteralSize) {
  budget_.value_size = 256;
  for (const auto &[a, n] :
       std::vector<std::pair<std::int64_t, std::int64_t>>{{5, 6}, {5, 12}, {7, 12}, {2, 9}, {-3, 7}}) {
    const std::string size = "\"" + std::to_string(n) + "\"";
    const std::string text =
        program("phase(" + std::to_string(a) + " * $i * $j, " + std::to_string(n) + ")", size, size, "N >= 1");
    // an odd part of three qubits or more: the columns that cover each bit of the input
    const std::vector<std::uint64_t> some =
        n % 3 != 0 || n == 9 ? std::vector<std::uint64_t>{0, 1, 2, 4} : std::vector<std::uint64_t>{};
    expectEncodesAt(text, {{"N", 1}}, {n}, {n}, character(a, n), some);
    EXPECT_EQ(headline(text, {{"N", 1}}), "fourier⟨Z_N⟩") << a << " mod " << n;
  }
}

// The first K columns, or rows, of the transform (a unit a): Range N × Range (N − 1) and the mirror, Range (N − 2)
// rows; Qubits n × Range 3 and Range 5 columns of the QFT. α = √N, as the square's.
TEST_F(FourierCharactersTest, NarrowerSides) {
  for (const std::int64_t n : {3, 4, 6, 8}) {
    const double root = std::sqrt(static_cast<double>(n));
    expectCharacters(program("phase($i * $j, N)", R"("N")", R"("N - 1")"), n, n, n - 1, character(1, n), root,
                     "fourier⟨Z_N⟩");
    expectCharacters(program("phase(-($i * $j), N)", R"("N - 1")", R"("N")"), n, n - 1, n, character(-1, n), root,
                     "fourier⟨Z_N⟩");
    expectCharacters(program("phase($i * $j, N)", R"("N - 2")", R"("N")", "N >= 3"), n, n - 2, n, character(1, n), root,
                     "fourier⟨Z_N⟩");
  }
  for (std::int64_t n = 2; n <= 3; ++n) {
    const std::int64_t size = pow2(n);
    for (const std::int64_t k : {3, 4}) {
      const std::string text =
          program("phase(3 * $i * $j, 2 ^ n)", R"("2 ^ n")", "\"" + std::to_string(k) + "\"", "n >= 2");
      expectEncodesAt(text, {{"n", n}}, {size}, {k}, character(3, size));
      EXPECT_EQ(headline(text, {{"n", n}}), "characters⟨QFT⟩") << k << " columns at n = " << n;
    }
  }
}

// The lemma is the circuit, gates too (FourierZnTest's FourierCounted for a = 1): the adjoint, a = 2 and −4 at N
// odd, even, past a limb's odd part and a power of 2 at the size.
class FourierTwisted : public FourierCharactersTest, public ::testing::WithParamInterface<std::int64_t> {};

TEST_P(FourierTwisted, TheLemmaIsTheCircuit) {
  for (const std::string weight : {"phase(-($i * $j), N)", "phase(2 * $i * $j, N)", "phase(-4 * $i * $j, N)"}) {
    Request request;
    request.targets.push_back({{"N", std::to_string(GetParam())}});
    std::optional<std::unique_ptr<Compiled>> c = compile(program(weight), request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const compiler::Report &report = (*c)->report();
    ASSERT_EQ(report.circuits.size(), 1U);
    ASSERT_FALSE(report.circuits[0].refusal.has_value()) << report.circuits[0].refusal.value_or("");
    const compiler::ResultReport &h = report.frontier.front();
    const compiler::CircuitReport &circuit = report.circuits[0];
    EXPECT_EQ(h.realization, "fourier⟨Z_N⟩") << weight;
    EXPECT_TRUE(countsExactAtEverySize(h)) << weight;
    EXPECT_EQ(std::to_string(circuit.t), h.t.at.front()) << weight << " at N = " << GetParam();
    EXPECT_EQ(std::to_string(circuit.r), h.r.at.front()) << weight << " at N = " << GetParam();
    EXPECT_EQ(std::to_string(circuit.qubits), h.qubits.at.front()) << weight << " at N = " << GetParam();
    EXPECT_EQ(std::to_string(circuit.gates), h.gates.at.front()) << weight << " at N = " << GetParam();
  }
}

INSTANTIATE_TEST_SUITE_P(Sizes, FourierTwisted,
                         ::testing::Values(3, 5, 6, 7, 9, 10, 12, 15, 16, 20, 24, 33, 63, 96, 100, 255, 1001, 3072));

// Under a sum's branch control, its lemma counted against its circuit: the adjoint plus I, and a = 2 plus I.
TEST_F(FourierCharactersTest, UnderASum) {
  for (const std::int64_t n : {3, 4, 6}) {
    for (const std::int64_t a : {-1, 2}) {
      const Matrix f = character(a, n);
      expectEncodesAt(
          sumOf("phase(" + std::to_string(a) + " * $i * $j, N)", "[$i == $j]", R"("N")", R"("N")", "N >= 2"),
          {{"N", n}}, {n}, {n}, [&](const Value &i, const Value &j) { return f(i, j) + (i == j ? 1.0 : 0.0); });
    }
  }
}

// Left to others: a unit past ±1 on a parametric N (not decided prime to it), a narrower side with all-ones bits, a
// narrower side not decided at most N, a modulus other than the larger side's.
TEST_F(FourierCharactersTest, WhatItLeaves) {
  EXPECT_NE(headline(program("phase(3 * $i * $j, N)"), {{"N", 5}}), "fourier⟨Z_N⟩");
  EXPECT_NE(headline(program("phase(2 * $i * $j, N)", R"("N")", R"("N - 1")"), {{"N", 6}}), "fourier⟨Z_N⟩");
  const std::string two = "marble.program \"N >= 2, M >= 1\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<"
                          "\"phase($i * $j, N)\">) : !marble.matrix<[\"N\"], [\"M\"]>\n  marble.return %0 : "
                          "!marble.matrix<[\"N\"], [\"M\"]>\n}";
  EXPECT_NE(headline(two, {{"N", 5}, {"M", 3}}), "fourier⟨Z_N⟩");
  EXPECT_NE(headline(program("phase($i * $j, 2 * N)"), {{"N", 5}}), "fourier⟨Z_N⟩");
}

// Efficient at sizes no circuit is written for: the adjoint at N = 2^100 and 2^100 + 1, a = 2 and a narrower side.
TEST_F(FourierCharactersTest, Large) {
  for (const std::string n : {"1267650600228229401496703205376", "1267650600228229401496703205377"}) {
    for (const std::string &text : {program("phase(-($i * $j), N) / sqrt(N)"), program("phase(2 * $i * $j, N)"),
                                    program("phase($i * $j, N)", R"("N")", R"("N - 1")")}) {
      const std::optional<compiler::ResultReport> head = report(text, {{"N", n}});
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      EXPECT_EQ(head->realization, "fourier⟨Z_N⟩") << text;
      EXPECT_TRUE(head->efficient) << text << " at " << n;
    }
  }
}

} // namespace
} // namespace marble::compile::testing
