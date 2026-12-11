// Compression beside a parameter: I on Qubits n ⊗
// F1, at σ₁(F1) = 5.790087, simulated; at n = 8 and n = 64 the same e-graph, its steps and
// expressions within a factor of 4 (the numbers at n): compression runs on F1's parameter-free class only. Work, not
// time. And S5 as an optional candidate: a refusal in its scope never fails the compilation; the class matrices it
// reads within Budget::construction_plan_size entries, whatever their children.

#include "CompressionFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

TEST_F(CompressionFixture, BesideAParametricRegister) {
  const std::string cube = R"(!marble.matrix<["3", "3", "3"], ["3", "3", "3"]>)";
  const std::string id = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
  const std::string both = R"(!marble.matrix<["2 ^ n", "3", "3", "3"], ["2 ^ n", "3", "3", "3"]>)";
  const std::string text = std::string(R"mb(marble.program "n >= 1" {
)mb") + kF1Tables + R"mb(    %0 = marble.comp "a", "b" (#marble.scalar<")mb" +
                           kF1 + R"mb(">) : )mb" + cube + R"mb(
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )mb" +
                           id + R"mb(
    %2 = marble.kron %1, %0 : ()mb" +
                           id + ", " + cube + ") -> " + both + R"mb(
    marble.return %2 : )mb" +
                           both + R"mb(
  })mb";
  const auto at = [&](std::int64_t n) -> std::pair<Compiled::Work, double> {
    Request request;
    request.lower = false;
    request.targets.push_back({{"n", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    const compiler::ResultReport &h = (*c)->report().frontier.front();
    EXPECT_TRUE(h.efficient) << h.realization;
    EXPECT_EQ(h.realization, "(diagonal⟨identity⟩ ⊗ compression⟨split 2+2+2+2, c = -1, σ₁⟩)");
    return {(*c)->work(), reportDecimal(h.alpha.decimal.front())};
  };
  const auto [small, smallAlpha] = at(8);
  const auto [large, largeAlpha] = at(64);
  EXPECT_NEAR(smallAlpha, 5.790087099, 1e-9); // σ₁(F1)
  EXPECT_EQ(largeAlpha, smallAlpha);
  EXPECT_EQ(large.classes, small.classes);
  EXPECT_EQ(large.nodes, small.nodes);
  EXPECT_LE(large.steps, 4 * std::max<std::uint64_t>(small.steps, 1));
  EXPECT_LE(large.expressions, 4 * std::max<std::uint64_t>(small.expressions, 1));
  expectEncodesAt(text, {{"n", 1}}, {2, 3, 3, 3}, {2, 3, 3, 3},
                  [&](const Value &r, const Value &c) -> std::complex<double> {
                    return r[0] == c[0] ? f1({r[1], r[2], r[3]}, {c[1], c[2], c[3]}) : 0.0;
                  });
}

// S5 is an optional candidate: its work runs in a scope of half the compilation's remaining steps and
// nodes, and a refusal there leaves the class to the others, never fails the compilation. The cases, at 46 ×
// 46 (dense takes no block that large, S5 does): a table of rank 12 with 24-digit entries, less 3·I, which failed ("a
// characteristic polynomial needs more than 10000000 steps", the dense core's estimate refused on the shared meter),
// and a comprehension of 3^(30·k), whose class matrix, Gram–Schmidt and text were made uncharged, at 3^(30·k) and
// 3^(100·k). Both compile within the budget, their headline the entry loader.
TEST_F(CompressionFixture, AnOptionalCandidateNeverFailsACompilation) {
  const auto compiles = [&](const std::string &body) {
    const std::string type = R"(!marble.matrix<["46"], ["46"]>)";
    Request request;
    request.lower = false;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> c = compile(
        "marble.program \"\" {\n" + body + " : " + type + "\n    marble.return %0 : " + type + "\n  }", request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    EXPECT_FALSE((*c)->failed()) << diagnostics_;
    ASSERT_FALSE((*c)->report().frontier.empty());
    // the block the entry loader's (the identity's multiple a summand of its own where 46·a is no part to extract)
    EXPECT_NE((*c)->report().frontier.front().realization.find("entry loader⟨per-value loader⟩"), std::string::npos)
        << (*c)->report().frontier.front().realization;
    EXPECT_LE((*c)->work().steps, math::Budget{}.compilation_steps);
  };
  // U·Vᵀ with U, V 46 × 12 of factors in [−10^12, 10^12] from a linear congruential generator
  constexpr std::int64_t kHalf = 1'000'000'000'000;
  std::uint64_t state = 1;
  const auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return math::Integer(static_cast<std::int64_t>((state >> 11U) % (2 * kHalf + 1)) - kHalf);
  };
  std::vector<std::vector<math::Integer>> u(46), v(46);
  for (auto *factor : {&u, &v}) {
    for (std::vector<math::Integer> &row : *factor) {
      for (int k = 0; k < 12; ++k) {
        row.push_back(next());
      }
    }
  }
  std::string entries;
  for (int a = 0; a < 46; ++a) {
    for (int b = 0; b < 46; ++b) {
      math::Integer sum(0);
      for (int k = 0; k < 12; ++k) {
        sum += u[a][k] * v[b][k];
      }
      entries += (entries.empty() ? "\"" : ", \"") + sum.text() + "\"";
    }
  }
  compiles("    marble.table @m : scalar [\"2116\"] = [" + entries +
           "]\n    %0 = marble.comp \"a\", \"b\" (#marble.scalar<\"@m{$a * 46 + $b} - 3 * [$a == $b]\">)");
  // of full rank, a Vandermonde matrix (3^(30·(46·i + j)) is the rank one the exponential split reads)
  compiles(R"mb(    %0 = marble.comp "i", "j" (#marble.scalar<"3 ^ (30 * $i * $j)">))mb");
}

// Every class matrix within Budget::construction_plan_size entries before it is made: K = u @ v, the outer product of a
// column and a row of m, in two products a @ K @ b + c @ K @ b on 2 × 2 shapes. The product is
// declined before its m² entries are made when past the budget (m = 400 here), and the
// compilation goes on. The same with K = u ⊗ v, and at m = 200, where K's 40000 entries fit and are made.
TEST_F(CompressionFixture, TheClassMatricesStayInTheBudget) {
  const auto program = [](const std::string &m, const std::string &op) {
    const std::string col = R"(!marble.matrix<[")" + m + R"("], []>)";
    const std::string row = R"(!marble.matrix<[], [")" + m + R"("]>)";
    const std::string wide = R"(!marble.matrix<["2"], [")" + m + R"("]>)";
    const std::string tall = R"(!marble.matrix<[")" + m + R"("], ["2"]>)";
    const std::string square = R"(!marble.matrix<[")" + m + R"("], [")" + m + R"("]>)";
    const std::string two = R"(!marble.matrix<["2"], ["2"]>)";
    return R"mb(marble.program "" {
    %a = marble.comp "i", "j" (#marble.scalar<"$i + 1">) : )mb" +
           wide + R"mb(
    %u = marble.comp "i", "x" (#marble.scalar<"1">) : )mb" +
           col + R"mb(
    %v = marble.comp "x", "j" (#marble.scalar<"1">) : )mb" +
           row + R"mb(
    %b = marble.comp "i", "j" (#marble.scalar<"$j + 1">) : )mb" +
           tall + R"mb(
    %c = marble.comp "i", "j" (#marble.scalar<"$i + 2">) : )mb" +
           wide + R"mb(
    %k = marble.)mb" +
           op + " %u, %v : (" + col + ", " + row + ") -> " + square + R"mb(
    %t = marble.matmul %a, %k, %b : ()mb" +
           wide + ", " + square + ", " + tall + ") -> " + two + R"mb(
    %s = marble.matmul %c, %k, %b : ()mb" +
           wide + ", " + square + ", " + tall + ") -> " + two + R"mb(
    %r = marble.add %t, %s : ()mb" +
           two + ", " + two + ") -> " + two + R"mb(
    marble.return %r : )mb" +
           two + R"mb(
  })mb";
  };
  for (const std::string op : {"matmul", "kron"}) {
    for (const std::string m : {"400", "200"}) {
      Request request;
      request.lower = false;
      request.targets.push_back({});
      std::optional<std::unique_ptr<Compiled>> c = compile(program(m, op), request);
      ASSERT_TRUE(c.has_value()) << diagnostics_;
      EXPECT_FALSE((*c)->failed()) << diagnostics_;
      EXPECT_FALSE((*c)->report().frontier.empty()) << op << " at " << m;
      const std::uint64_t entries = (*c)->work().matrixEntries;
      EXPECT_LE(entries, math::Budget{}.construction_plan_size) << op << " at " << m;
      if (m == "200") {
        EXPECT_GE(entries, 200U * 200U) << op; // K made: the budget declines only what is past it
      }
    }
  }
}

} // namespace
} // namespace marble::compile::testing
