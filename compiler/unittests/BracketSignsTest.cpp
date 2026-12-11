// A bracket's signs (Saturate/Rules/BracketSigns.h): a comparison of two values each 0 or 1 (or each ±1) also tried as
// (1 ± (−1)^(a + b))/2, its exponent read mod 2. Each circuit simulated against its matrix, at padded sizes too; the
// same programs without the rule fall back.

#include <bit>
#include <complex>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::string program(const std::string &body, const std::string &shape, const std::string &domain) {
  const std::string type = "!marble.matrix<[" + shape + "], [" + shape + "]>";
  return "marble.program \"" + domain + "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + body +
         "\">) : " + type + "\n  marble.return %0 : " + type + "\n}";
}

std::int64_t parity(std::int64_t x) { return std::popcount(static_cast<std::uint64_t>(x)) % 2; }

struct Case {
  std::string formula;
  std::function<bool(std::int64_t, std::int64_t)> value;
  bool onlyLowBit = false;
};

std::vector<Case> cases() {
  return {
      {.formula = "[($i + $j) mod 2 == 0]",
       .value = [](std::int64_t i, std::int64_t j) { return (i + j) % 2 == 0; },
       .onlyLowBit = true},
      {.formula = "[parity($i xor $j) == 0]",
       .value = [](std::int64_t i, std::int64_t j) { return parity(i) == parity(j); }},
      {.formula = "[parity($i) == parity($j)]",
       .value = [](std::int64_t i, std::int64_t j) { return parity(i) == parity(j); }},
      {.formula = "[parity($i) != parity($j)]",
       .value = [](std::int64_t i, std::int64_t j) { return parity(i) != parity(j); }},
      {.formula = "[(-1) ^ parity($i) == (-1) ^ parity($j)]",
       .value = [](std::int64_t i, std::int64_t j) { return parity(i) == parity(j); }},
      {.formula = "[($i & 1) == ($j & 1)]",
       .value = [](std::int64_t i, std::int64_t j) { return i % 2 == j % 2; },
       .onlyLowBit = true},
      {.formula = "[($i + 3 * $j) mod 4 mod 2 == 1]",
       .value = [](std::int64_t i, std::int64_t j) { return (i + 3 * j) % 2 == 1; },
       .onlyLowBit = true},
      {.formula = "[$i == $j] * [parity($i) == 0]",
       .value = [](std::int64_t i, std::int64_t j) { return i == j && parity(i) == 0; }},
  };
}

class BracketSignsTest : public CompileFixture {};

// Simulate each comparison on padded and qubit ranges, and check its exact
// costs at width 100. With the rule off, the mixed parity needs the fallback.
TEST_F(BracketSignsTest, Encodes) {
  for (const Case &c : cases()) {
    for (const auto &[shape, param, sizes, domain] :
         std::vector<std::tuple<std::string, std::string, std::vector<std::int64_t>, std::string>>{
             {R"("N")", "N", {3, 6}, "N >= 2"}, {R"("2 ^ n")", "n", {1, 3}, "n >= 1"}}) {
      const std::string text = program(c.formula, shape, domain);
      for (const std::int64_t k : sizes) {
        const std::int64_t m = param == "n" ? pow2(k) : k;
        expectEncodesAt(text, {{param, k}}, {m}, {m}, [&](const Value &row, const Value &col) -> std::complex<double> {
          return c.value(row[0], col[0]) ? 1.0 : 0.0;
        });
      }
      const std::string large = param == "n" ? "100" : "1267650600228229401496703205376";
      const std::optional<compiler::ResultReport> head = report(text, {{param, large}});
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      EXPECT_TRUE(head->efficient) << c.formula << ": " << head->realization;
      const bool diagonal = c.formula.starts_with("[$i == $j]");
      // At a proved register width, reading just bit zero gives two all-ones
      // blocks of dimension 2^99 (possibly after exchanging column parity).
      const bool positioned = c.onlyLowBit && param == "n";
      const std::string alpha = diagonal     ? "1"
                                : positioned ? "633825300114114700748351602688"
                                             : "1267650600228229401496703205376";
      EXPECT_EQ(head->alpha.at, (std::vector{alpha})) << c.formula;
      EXPECT_EQ(head->t.at, (std::vector<std::string>{"0"})) << c.formula;
      EXPECT_EQ(head->r.at, (std::vector<std::string>{"0"})) << c.formula;
      EXPECT_EQ(head->qubits.at, (std::vector<std::string>{diagonal     ? "101"
                                                           : positioned ? "199"
                                                                        : "202"}))
          << c.formula;
    }
  }
  withoutRules_ = {"bracket signs"};
  const std::optional<compiler::ResultReport> without =
      report(program("[parity($i) == parity($j)]", R"("2 ^ n")", "n >= 1"), {{"n", "100"}});
  ASSERT_TRUE(without.has_value()) << diagnostics_;
  EXPECT_NE(without->realization.find("loader"), std::string::npos) << without->realization;
}

// What it leaves, each still simulated right: sides past [0, 1] ([(i + j) mod 3 = 0], [(i & 3) = (j & 3)]), and a
// sign beside a bit ([(−1)^i = j mod 2]).
TEST_F(BracketSignsTest, WhatItLeaves) {
  const std::vector<Case> leaves{
      {.formula = "[($i + $j) mod 3 == 0]", .value = [](std::int64_t i, std::int64_t j) { return (i + j) % 3 == 0; }},
      {.formula = "[($i & 3) == ($j & 3)]", .value = [](std::int64_t i, std::int64_t j) { return i % 4 == j % 4; }},
      {.formula = "[(-1) ^ $i == $j mod 2]",
       .value = [](std::int64_t i, std::int64_t j) { return i % 2 == 0 && j % 2 == 1; }},
  };
  for (const Case &c : leaves) {
    const std::string text = program(c.formula, R"("N")", "N >= 2");
    for (const std::int64_t n : {3, 5}) {
      expectEncodesAt(text, {{"N", n}}, {n}, {n}, [&](const Value &row, const Value &col) -> std::complex<double> {
        return c.value(row[0], col[0]) ? 1.0 : 0.0;
      });
    }
  }
}

} // namespace
} // namespace marble::compile::testing
