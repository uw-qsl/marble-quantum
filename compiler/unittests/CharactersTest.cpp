// The Fourier constructions (Characters.cpp, WalshHadamard.h): the characters by the QFT, at α = √(g·2^n) = σ₁, counted
// (3(n − 1) T + 3(n − 1)(n − 2)/2 R), its conjugate, a = 2^s·a′ with s > 0,
// a complex scale; Walsh–Hadamard at √(2^n), both spellings; every circuit simulated; and what each leaves to others.

#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::string program(const std::string &weight, const std::string &shape = R"("2 ^ n")") {
  const std::string type = "!marble.matrix<[" + shape + "], [" + shape + "]>";
  return R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         weight + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

std::complex<double> character(std::int64_t a, std::int64_t i, std::int64_t j, std::int64_t size) {
  const double turns = static_cast<double>((a * i * j) % size) / static_cast<double>(size);
  return std::polar(1.0, 2 * std::numbers::pi * turns);
}

class CharactersTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, std::int64_t n) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"n", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier.front();
  }
};

// The QFT: α = 1, its count exactly, every column simulated, n = 1 to 5. Its circuit is the matrix itself: it acts on
// the matrix's own qubits and projects none, so the matrix is α times a unitary and σ₁ = α is proved (not left to one
// entry, 1/√(2^n), which is all the formula shows of a matrix nobody proved unitary).
TEST_F(CharactersTest, TheQft) {
  const std::string text = program("phase($i * $j, 2 ^ n) / sqrt(2 ^ n)");
  for (std::int64_t n = 1; n <= 5; ++n) {
    const compiler::ResultReport h = head(text, n);
    EXPECT_EQ(h.realization, "characters⟨QFT⟩");
    EXPECT_EQ(h.alpha.decimal.front(), "1.000000000");
    ASSERT_FALSE(h.certificates.empty());
    EXPECT_EQ(h.certificates.front().lo.decimal, "1.000000000") << "n = " << n;
    EXPECT_EQ(h.certificates.front().lo.rule, "the unitary circuit of characters⟨QFT⟩") << "n = " << n;
    EXPECT_EQ(h.certificates.front().verdicts.tight, "yes") << "n = " << n;
    EXPECT_EQ(h.t.at.front(), std::to_string(3 * (n - 1)));
    EXPECT_EQ(h.r.at.front(), std::to_string(3 * (n - 1) * (n - 2) / 2));
    EXPECT_TRUE(h.efficient);
    const std::int64_t size = pow2(n);
    const double scale = 1 / std::sqrt(static_cast<double>(size));
    expectEncodesAt(text, {{"n", n}}, {size}, {size},
                    [&](const Value &i, const Value &j) { return scale * character(1, i[0], j[0], size); });
  }
}

// Its conjugate (a = −1), and a = 2^s with s = 1, 2: the top s bits the all-ones block, α = √(2^(n+s)) = σ₁.
TEST_F(CharactersTest, ConjugateAndEvenMultipliers) {
  for (const std::int64_t a : {-1, 2, 4, -2}) {
    const std::string text = program("phase(" + std::to_string(a) + " * $i * $j, 2 ^ n)");
    const std::int64_t n = 4;
    const std::int64_t size = pow2(n);
    const compiler::ResultReport h = head(text, n);
    EXPECT_EQ(h.realization, "characters⟨QFT⟩") << a;
    const auto s = static_cast<double>(std::countr_zero(static_cast<std::uint64_t>(std::abs(a))));
    EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), std::sqrt(std::pow(2.0, static_cast<double>(n) + s)), 1e-8)
        << a;
    // The whole transform (s = 0) is α times a unitary, whatever α is. With s > 0 the circuit projects its top s
    // bits onto |+⟩ inside the character block and keeps s more qubits: it is not the matrix itself, and σ₁ = α is not
    // read off it (a list of steps does not show that projection; the qubits it keeps do).
    ASSERT_FALSE(h.certificates.empty());
    const bool whole = h.certificates.front().lo.rule == "the unitary circuit of characters⟨QFT⟩";
    EXPECT_EQ(whole, s == 0) << a << ": " << h.certificates.front().lo.rule;
    if (s == 0)
      EXPECT_NEAR(reportDecimal(h.certificates.front().lo.decimal), reportDecimal(h.alpha.decimal.front()), 1e-8) << a;
    expectEncodesAt(text, {{"n", n}}, {size}, {size},
                    [&](const Value &i, const Value &j) { return character(a, i[0], j[0], size); });
  }
}

// A complex scale's phase is a global phase: im·phase(i·j, 2^n).
TEST_F(CharactersTest, AComplexScale) {
  const std::string text = program("im * phase($i * $j, 2 ^ n)");
  const std::int64_t size = 8;
  const compiler::ResultReport h = head(text, 3);
  ASSERT_FALSE(h.certificates.empty());
  // √8 times a unitary: σ₁ = α (the report rounds a lower bound down and α up)
  EXPECT_NEAR(reportDecimal(h.certificates.front().lo.decimal), reportDecimal(h.alpha.decimal.front()), 1e-8);
  EXPECT_EQ(h.certificates.front().verdicts.tight, "yes");
  expectEncodesAt(text, {{"n", 3}}, {size}, {size}, [&](const Value &i, const Value &j) {
    return std::complex<double>(0, 1) * character(1, i[0], j[0], size);
  });
}

// Walsh–Hadamard, written (−1)^parity(i & j) or phase(parity(j & i), 2): α = √(2^n)·|c|, n H.
TEST_F(CharactersTest, WalshHadamard) {
  for (const std::string weight : {"(-1) ^ parity($i & $j) / sqrt(2 ^ n)", "phase(parity($j & $i), 2) / sqrt(2 ^ n)",
                                   "phase(parity($j & $i) / 2, 1) / sqrt(2 ^ n)"}) {
    for (std::int64_t n = 1; n <= 4; ++n) {
      const compiler::ResultReport h = head(program(weight), n);
      EXPECT_EQ(h.realization, "1 / sqrt(2^n) · Walsh–Hadamard⟨H⟩") << weight;
      EXPECT_EQ(h.alpha.decimal.front(), "1.000000000");
      EXPECT_EQ(h.t.at.front(), "0");
      EXPECT_EQ(h.r.at.front(), "0");
      const std::int64_t size = pow2(n);
      expectEncodesAt(program(weight), {{"n", n}}, {size}, {size}, [&](const Value &i, const Value &j) {
        return (std::popcount(static_cast<std::uint64_t>(i[0]) & static_cast<std::uint64_t>(j[0])) % 2 == 0 ? 1.0
                                                                                                            : -1.0) /
               std::sqrt(static_cast<double>(size));
      });
    }
  }
}

// Left to other constructions: a modulus that is not the register's size, a register of a size that is no power of 2
// (an odd multiplier past ±1 is the QFT's with that unit: FourierCharactersTest).
TEST_F(CharactersTest, WhatTheyLeave) {
  EXPECT_NE(head(program("phase($i * $j, 2 ^ (n + 1))"), 3).realization, "characters⟨QFT⟩");
  EXPECT_NE(head(program("phase($i * $j, 6)", R"("6")"), 3).realization, "characters⟨QFT⟩");
  EXPECT_NE(head(program("(-1) ^ parity($i & $j)", R"("6")"), 3).realization.rfind("Walsh", 0), 0U);
}

} // namespace
} // namespace marble::compile::testing
