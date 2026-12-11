// A bitwise bracket's bits (Normalize/BitwiseBrackets.cpp): [e(x, y) = 0], e of the two variables by & and xor, also
// tried as the product over the bits of [e(x_k, y_k) = 0]. Each circuit simulated against its matrix; without the
// rule, a fallback.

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

std::uint64_t u(std::int64_t x) { return static_cast<std::uint64_t>(x); }

using Case = std::pair<std::string, std::function<std::complex<double>(std::int64_t, std::int64_t)>>;

class BitwiseBracketsTest : public CompileFixture {};

// The disjoint pairs [(i & j) = 0] (the 0 on either side), the pairs with i's bits among j's [(i & (i xor j)) = 0], and
// the disjoint pairs beside a sign of each bit, on Qubits n: efficient at n = 100; without the rule, a fallback.
TEST_F(BitwiseBracketsTest, Encodes) {
  const auto disjoint = [](std::int64_t i, std::int64_t j) { return (u(i) & u(j)) == 0; };
  const std::vector<Case> cases{
      {"[($i & $j) == 0]", [=](std::int64_t i, std::int64_t j) { return disjoint(i, j) ? 1.0 : 0.0; }},
      {"[0 == ($j & $i)]", [=](std::int64_t i, std::int64_t j) { return disjoint(i, j) ? 1.0 : 0.0; }},
      {"[($i & ($i xor $j)) == 0]", [](std::int64_t i, std::int64_t j) { return (u(i) & ~u(j)) == 0 ? 1.0 : 0.0; }},
      {"[($i & $j) == 0] * (-1) ^ parity($i)",
       [=](std::int64_t i, std::int64_t j) {
         return disjoint(i, j) ? (std::popcount(static_cast<std::uint64_t>(i)) % 2 != 0 ? -1.0 : 1.0) : 0.0;
       }},
  };
  for (const auto &[body, entry] : cases) {
    const std::string text = program(body, R"("2 ^ n")", "n >= 1");
    for (const std::int64_t n : {1, 2, 3}) {
      const std::int64_t m = pow2(n);
      expectEncodesAt(text, {{"n", n}}, {m}, {m},
                      [&](const Value &row, const Value &col) { return entry(row[0], col[0]); });
    }
    const std::optional<compiler::ResultReport> head = report(text, {{"n", "100"}});
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_TRUE(head->efficient) << body << ": " << head->realization;
    EXPECT_NE(head->realization.find("product over bits"), std::string::npos) << body << ": " << head->realization;
  }
  withoutRules_ = {"side cut",    "bitwise brackets", "scale extraction", "diagonal factors",
                   "scale split", "Kronecker split",  "image extraction"};
  const std::optional<compiler::ResultReport> without =
      report(program("[($i & $j) == 0]", R"("2 ^ n")", "n >= 1"), {{"n", "100"}});
  ASSERT_TRUE(without.has_value()) << diagnostics_;
  EXPECT_NE(without->realization.find("loader"), std::string::npos) << without->realization;
}

// What it leaves, each still simulated right: a register not of 2^w values (Range N), a constant past 0, and a
// variable read beside its bits ([(i & j) = i]).
TEST_F(BitwiseBracketsTest, WhatItLeaves) {
  const std::vector<std::tuple<std::string, std::string, std::string, Case>> leaves{
      {"[($i & $j) == 0]",
       R"("N")",
       "N >= 2",
       {"", [](std::int64_t i, std::int64_t j) { return (u(i) & u(j)) == 0 ? 1.0 : 0.0; }}},
      {"[($i & $j) == 1]",
       R"("2 ^ n")",
       "n >= 1",
       {"", [](std::int64_t i, std::int64_t j) { return (u(i) & u(j)) == 1 ? 1.0 : 0.0; }}},
      {"[($i & $j) == $i]",
       R"("2 ^ n")",
       "n >= 1",
       {"", [](std::int64_t i, std::int64_t j) { return (u(i) & u(j)) == u(i) ? 1.0 : 0.0; }}},
  };
  for (const auto &[body, shape, domain, c] : leaves) {
    const std::string text = program(body, shape, domain);
    for (const std::int64_t k : {2, 3}) {
      const std::int64_t m = shape == R"("N")" ? k + 3 : pow2(k);
      const std::string param = shape == R"("N")" ? "N" : "n";
      expectEncodesAt(text, {{param, shape == R"("N")" ? m : k}}, {m}, {m},
                      [&](const Value &row, const Value &col) { return c.second(row[0], col[0]); });
    }
  }
}

} // namespace
} // namespace marble::compile::testing
