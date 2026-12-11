// The symbol route (Construct/SymbolConstruction.h): a periodic stencil on Range 2^n
// as the QFT, a diagonal ĉ/A by generalized signal processing, and the QFT back, at α = A = sup |ĉ| exactly; every
// circuit simulated against the circulant written by hand, its counts within the lemma, and what the route leaves.

#include <cmath>
#include <format>
#include <numbers>

#include "AnchoredFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using Stencil = std::map<std::int64_t, std::string>; // offset d (M|j⟩ ∋ |j + d⟩) to the coefficient's formula

// Σ_d c_d·[i ≡ j + d (mod 2^n)] as the front end writes a stencil: one comprehension, on Range 2^n.
std::string program(const Stencil &s, const std::string &consts = "") {
  std::string body;
  for (const auto &[d, c] : s) {
    const std::string bracket = d == 0 ? "[$i == $j]" : std::format("[$i == ($j + {}) mod (2 ^ n)]", d);
    body += std::format("{}({}) * {}", body.empty() ? "" : " + ", c, bracket);
  }
  const std::string type = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
  return R"mb(marble.program "n >= 0" {
)mb" + consts +
         R"mb(    %0 = marble.comp "i", "j" (#marble.scalar<")mb" + body + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

// sup |ĉ| on a fine grid: the test's oracle, a lower bound of A
double symbolMax(const std::map<std::int64_t, double> &s) {
  double best = 0;
  for (int k = 0; k < 20'000; ++k) {
    const double theta = std::numbers::pi * k / 20'000;
    std::complex<double> v = 0;
    for (const auto &[d, c] : s) {
      v += c * std::polar(1.0, static_cast<double>(d) * theta);
    }
    best = std::max(best, std::abs(v));
  }
  return best;
}

class SymbolTest : public CompileFixture {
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
    work_ = (*c)->work();
    return (*c)->report().frontier.front();
  }
  // the circulant simulated: the matrix [i ≡ j + d]·c_d, the offsets aliasing modulo 2^n
  void expectCirculant(const std::string &text, const std::map<std::int64_t, double> &s,
                       const std::vector<std::int64_t> &ns) {
    for (const std::int64_t n : ns) {
      const std::int64_t size = pow2(n);
      expectEncodesAt(text, {{"n", n}}, {size}, {size}, [&](const Value &i, const Value &j) -> std::complex<double> {
        double v = 0;
        for (const auto &[d, c] : s) {
          v += (((j[0] + d) % size) + size) % size == i[0] ? c : 0.0;
        }
        return v;
      });
    }
  }
  // the route is the headline, at A = sup |ĉ| (at least the grid's) to `digits` digits
  void expectRoute(const std::string &text, const std::map<std::int64_t, double> &s, std::int64_t n) {
    const compiler::ResultReport h = head(text, n);
    EXPECT_EQ(h.realization, "symbol⟨circulant⟩");
    EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), symbolMax(s), 1e-6);
    EXPECT_GE(reportDecimal(h.alpha.decimal.front()) + 1e-9, symbolMax(s));
    EXPECT_TRUE(h.efficient);
    EXPECT_TRUE(countsExactAtEverySize(h)); // its counts are the circuit's: expectEncodesAt compares them
  }
};

// R12: (a/2 + b)·S + (−2b)·I + (b − a/2)·S⁻¹ at a = 4, b = 1 (the program's j == i ∓ 1 are offsets ±1), A = 8/√3.
TEST_F(SymbolTest, AdvectionDiffusionAtItsSymbolsSupremum) {
  consts_ = {{"a", "4"}, {"b", "1"}};
  const Stencil s = {{1, "@a / 2 + @b"}, {0, "-2 * @b"}, {-1, "@b - @a / 2"}};
  const std::string text = program(s, "    marble.const @a\n    marble.const @b\n");
  const std::map<std::int64_t, double> values = {{1, 3.0}, {0, -2.0}, {-1, -1.0}};
  for (const std::int64_t n : {1, 2, 3}) {
    expectRoute(text, values, n);
    const compiler::ResultReport h = head(text, n);
    EXPECT_EQ(h.alpha.decimal.front(), "4.618802154");
  }
  expectCirculant(text, values, {0, 1, 2, 3, 4}); // n = 0: the one entry Σ c_d = 0, at the same α
}

TEST_F(SymbolTest, TheFourthAndSixthOrderFirstDerivatives) {
  const Stencil order4 = {{1, "2/3"}, {-1, "-2/3"}, {2, "-1/12"}, {-2, "1/12"}};
  const std::map<std::int64_t, double> v4 = {{1, 2.0 / 3}, {-1, -2.0 / 3}, {2, -1.0 / 12}, {-2, 1.0 / 12}};
  expectRoute(program(order4), v4, 3);
  EXPECT_EQ(head(program(order4), 3).alpha.decimal.front(), "1.372221980");
  expectCirculant(program(order4), v4, {1, 2, 3, 4});
  const Stencil order6 = {{1, "3/4"}, {-1, "-3/4"}, {2, "-3/20"}, {-2, "3/20"}, {3, "1/60"}, {-3, "-1/60"}};
  const std::map<std::int64_t, double> v6 = {{1, 0.75},  {-1, -0.75},   {2, -0.15},
                                             {-2, 0.15}, {3, 1.0 / 60}, {-3, -1.0 / 60}};
  expectRoute(program(order6), v6, 3);
  EXPECT_EQ(head(program(order6), 3).alpha.decimal.front(), "1.585978396");
  expectCirculant(program(order6), v6, {1, 2, 3, 4});
}

// R16's second derivative of order 4: A = 16/3 = σ₁ at every n (θ = π is a frequency), exactly
TEST_F(SymbolTest, TheSecondDerivativeAtItsExactNorm) {
  const Stencil s = {{0, "-5/2"}, {1, "4/3"}, {-1, "4/3"}, {2, "-1/12"}, {-2, "-1/12"}};
  const std::map<std::int64_t, double> v = {{0, -2.5}, {1, 4.0 / 3}, {-1, 4.0 / 3}, {2, -1.0 / 12}, {-2, -1.0 / 12}};
  for (const std::int64_t n : {1, 2, 3}) {
    expectRoute(program(s), v, n);
    const compiler::ResultReport h = head(program(s), n);
    EXPECT_EQ(h.alpha.expression, "16/3");
  }
  expectCirculant(program(s), v, {1, 2, 3, 4});
}

// What the route is not for, and what it adds to: a stencil of one offset (a scale of a shift), a size that is no power
// of 2, a coefficient that is no rational; the other candidates build them.
TEST_F(SymbolTest, WhatItLeaves) {
  EXPECT_NE(head(program({{0, "5"}}), 3).realization, "symbol⟨circulant⟩");
  EXPECT_NE(head(program({{2, "-3"}}), 3).realization, "symbol⟨circulant⟩");
  const std::string rows = R"(!marble.matrix<["6"], ["6"]>)";
  const std::string six = R"mb(marble.program "n >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] + [$i == ($j + 1) mod 6]">) : )mb" +
                          rows +
                          R"mb(
    marble.return %0 : )mb" +
                          rows + "\n  }";
  EXPECT_NE(head(six, 3).realization, "symbol⟨circulant⟩");
  consts_ = {{"s", "2"}};
  EXPECT_NE(head(program({{0, "sqrt(@s)"}, {1, "1"}}, "    marble.const @s\n"), 3).realization, "symbol⟨circulant⟩");
}

// Asymmetric, one-sided, with a gap, complex symbols (antisymmetric c_d), a reach of 1, 2, 3 and a negative reach: each
// at its supremum, below the sum of the magnitudes (where the sum of the shifts, an LCU, is as cheap and as small: I +
// S, (S − I)³, are its, not this route's), every circuit simulated, n = 1 to 3.
TEST_F(SymbolTest, OtherStencils) {
  const std::vector<std::pair<Stencil, std::map<std::int64_t, double>>> cases = {
      {{{-1, "2"}, {0, "1"}, {1, "-1"}}, {{-1, 2.0}, {0, 1.0}, {1, -1.0}}}, // reach 1 on both sides
      {{{1, "1"}, {-1, "-1"}, {2, "1/2"}, {-2, "-1/2"}}, {{1, 1.0}, {-1, -1.0}, {2, 0.5}, {-2, -0.5}}}, // complex
      {{{0, "1"}, {1, "1"}, {2, "-1"}}, {{0, 1.0}, {1, 1.0}, {2, -1.0}}},                               // one-sided
      {{{3, "2"}, {4, "-1"}, {6, "1/3"}}, {{3, 2.0}, {4, -1.0}, {6, 1.0 / 3}}}, // a gap, shifted by 3
      {{{-1, "1/2"}, {0, "1/3"}, {1, "1/5"}, {2, "-1/7"}}, {{-1, 0.5}, {0, 1.0 / 3}, {1, 0.2}, {2, -1.0 / 7}}},
      {{{-3, "1"}, {0, "-2"}, {2, "1"}}, {{-3, 1.0}, {0, -2.0}, {2, 1.0}}}, // a negative reach of 3
  };
  for (const auto &[s, values] : cases) {
    double magnitudes = 0;
    for (const auto &[d, c] : values) {
      magnitudes += std::abs(c);
    }
    ASSERT_LT(symbolMax(values), magnitudes - 1e-3) << program(s);
    const std::string text = program(s);
    expectRoute(text, values, 2);
    expectCirculant(text, values, {0, 1, 2, 3});
  }
}

// The shift W^dmin's phases dmin·π/2^e by their residue (SymbolConstruction.h): a multiple of π (e ≤ tz(dmin)) is I or
// Z, no Clifford, the next an S, then a T and R; the lemma's Cliffords are the circuit's (the fixture lowers each also
// under clifford+t, where an exact leaf's Cliffords must equal its circuit's): dmin = −1, −2 and −4, n = 1 to 4.
TEST_F(SymbolTest, TheShiftsPhasesAreCountedByTheirResidue) {
  const std::vector<std::pair<Stencil, std::map<std::int64_t, double>>> cases = {
      {{{-1, "-1"}, {0, "-2"}, {1, "3"}}, {{-1, -1.0}, {0, -2.0}, {1, 3.0}}},
      {{{1, "1"}, {-1, "-1"}, {2, "1"}, {-2, "-1/2"}}, {{1, 1.0}, {-1, -1.0}, {2, 1.0}, {-2, -0.5}}},
      {{{-4, "1"}, {0, "-1/2"}, {2, "1/3"}}, {{-4, 1.0}, {0, -0.5}, {2, 1.0 / 3}}},
  };
  for (const auto &[s, values] : cases) {
    expectCirculant(program(s), values, {1, 2, 3, 4});
  }
}

// The eval programs write a stencil with the column's bracket [j == (i ± d) mod 2^n] (offset ∓d), the language also as
// a difference [(i − j) mod 2^n == c] (offset c ≥ 0): each form's circuit equals its circulant at n = 1 to 4 (α is the
// same under d → −d, so an orientation error shows only here).
TEST_F(SymbolTest, TheOtherBracketForms) {
  const std::string type = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
  const auto wrap = [&](const std::string &body) {
    return R"mb(marble.program "n >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           body + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
           type + "\n  }";
  };
  // R12's form: 3 [j == (i − 1) mod N] − 2 [i == j] − [j == (i + 1) mod N]: offsets +1, 0, −1 (j = i − 1 is i = j + 1)
  const std::string column = wrap("3 * [$j == ($i - 1) mod (2 ^ n)] - 2 * [$i == $j] - [$j == ($i + 1) mod (2 ^ n)]");
  expectRoute(column, {{1, 3.0}, {0, -2.0}, {-1, -1.0}}, 3);
  expectCirculant(column, {{1, 3.0}, {0, -2.0}, {-1, -1.0}}, {1, 2, 3, 4});
  // a one-sided stencil, the column form with a plus: [j == (i + 2) mod N] is offset −2
  const std::string sided = wrap("[$i == $j] + [$j == ($i + 1) mod (2 ^ n)] - [$j == ($i + 2) mod (2 ^ n)]");
  expectRoute(sided, {{0, 1.0}, {-1, 1.0}, {-2, -1.0}}, 3);
  expectCirculant(sided, {{0, 1.0}, {-1, 1.0}, {-2, -1.0}}, {1, 2, 3, 4});
  // the difference form, offsets 0, 1, 2 (needs N > 2): [(i − j) mod N == c] is offset c
  const std::string difference =
      wrap("[($i - $j) mod (2 ^ n) == 0] + [($i - $j) mod (2 ^ n) == 1] - [($i - $j) mod (2 ^ n) == 2]");
  expectRoute(difference, {{0, 1.0}, {1, 1.0}, {2, -1.0}}, 3);
  expectCirculant(difference, {{0, 1.0}, {1, 1.0}, {2, -1.0}}, {2, 3, 4});
}

// A stencil inside a family (Σ_k, an index in its offsets) is read with the outer sum, never as a circulant of its own:
// the route declines it (the class has an env), and the circuit is the family's.
TEST_F(SymbolTest, AStencilInsideAFamilyIsLeftToTheFamily) {
  Program p("n >= 1", "2 ^ n");
  const std::string result = p.sum(
      "k", "3", [&] { return p.add({p.scale("2", p.comp("[$i == ($j + $k) mod (2 ^ n)]")), p.comp("[$i == $j]")}); });
  const std::string text = p.finish(result);
  EXPECT_FALSE(headline(text, {{"n", 3}}).contains("symbol⟨circulant⟩"));
  expectCirculant(text, {{0, 5.0}, {1, 2.0}, {2, 2.0}}, {2, 3}); // Σ_k (2 S^k + I) = 5 I + 2 S + 2 S²
}

// The same work at every n: the exact work (steps, expressions) and the e-graph are the stencil's, so the compile at
// N = 2^100 is no larger than at n = 4; its circuit is written with the lemma's counts.
TEST_F(SymbolTest, TheWorkIsTheStencilsAtEverySize) {
  const std::string text = program({{1, "3"}, {0, "-2"}, {-1, "-1"}});
  head(text, 4);
  const Compiled::Work small = work_;
  const compiler::ResultReport big = head(text, 100);
  EXPECT_EQ(big.realization, "symbol⟨circulant⟩");
  expectWorkAsSmall(small);
  Request lowered;
  lowered.targets.push_back({{"n", "100"}});
  std::optional<std::unique_ptr<Compiled>> circuit = compile(text, lowered);
  ASSERT_TRUE(circuit.has_value()) << diagnostics_;
  expectCounted((*circuit)->report());
  ASSERT_FALSE((*circuit)->report().circuits.empty());
  for (const compiler::CircuitReport &written : (*circuit)->report().circuits) {
    EXPECT_FALSE(written.refusal.has_value());
  }
}

} // namespace
} // namespace marble::compile::testing
