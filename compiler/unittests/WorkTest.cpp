// Compile time does not depend on N: programs on Qubits n compiled at n = 8,
// 32 and 64 with lowering off, a fallback among them, do the same work up to a small factor (the arithmetic on the
// numbers at n): the e-graph is the same at every n, and marble_math's steps and the exact expressions grow by at most
// kRatio. An enumeration of the register would multiply them by 2^56. Counted in steps and nodes, never in seconds.
// With lowering on, a fallback at n = 64 is past the lowering budget: no circuit at that size, its realization, costs
// and verdicts reported.

#include <cmath>
#include <format>
#include <tuple>

#include "Compile/LowerAll.h"
#include "CompileFixture.h"
#include "Construct/Loader.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// How much more work n = 64 may do than n = 8: the numbers at n are 8 times as long, and their arithmetic costs a few
// times that.
constexpr std::uint64_t kRatio = 4;

std::string program(const std::string &weight) {
  return R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         weight + R"mb(">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
  })mb";
}

class WorkTest : public CompileFixture {
protected:
  Compiled::Work workAt(const std::string &text, std::int64_t n) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"n", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c.has_value()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    const std::unique_ptr<Compiled> &compiled = *c;
    if (compiled->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    efficient_ = compiled->report().frontier.front().efficient;
    return compiled->work();
  }
  bool efficient_ = false;
};

TEST_F(WorkTest, DoesNotDependOnN) {
  for (const std::string weight :
       {"[$i == $j xor 1]", "[$i == $j] * (-1.0) ^ ($j & 1)", "[$i == $j] * ($i + 1)", "[$i >> 1 == $j]",
        "[$i == $j] * ($i * $i + 1)", "[$i == $j] * 1 / ($i + 1)", "[$i == $j] * 0.5 ^ $i"}) {
    const bool fallback = weight.contains("1 / "); // the rest certified efficient (i·i + 1: diag(i)² + I)
    const std::string text = program(weight);
    const Compiled::Work small = workAt(text, 8);
    for (const std::int64_t n : {32, 64}) {
      const Compiled::Work large = workAt(text, n);
      EXPECT_EQ(large.classes, small.classes) << weight << " at n = " << n;
      EXPECT_EQ(large.nodes, small.nodes) << weight << " at n = " << n;
      EXPECT_LE(large.steps, kRatio * std::max<std::uint64_t>(small.steps, 1)) << weight << " at n = " << n;
      EXPECT_LE(large.expressions, kRatio * std::max<std::uint64_t>(small.expressions, 1)) << weight << " at n = " << n;
      EXPECT_GT(large.expressions, 0U) << weight;
      EXPECT_EQ(efficient_, !fallback) << weight << " at n = " << n;
    }
  }
}

// The steps are the compilation's own (the meter is the MLIR context's, shared by every compilation in it): the same
// program compiled twice in one context
// spends about the same steps, a few fewer the second time (the context's caches, one Context a domain), never their
// sum.
TEST_F(WorkTest, TheStepsAreTheCompilationsOwn) {
  const std::string text = program("[$i == $j xor 1]");
  const Compiled::Work first = workAt(text, 8);
  const Compiled::Work second = workAt(text, 8);
  EXPECT_GT(first.steps, 0U);
  EXPECT_LE(second.steps, first.steps);
  EXPECT_GE(2 * second.steps, first.steps);
}

// A fixed shape is priced without its values either, past what the table class classifies (4^W within
// Budget::value_size): 0.5^i on Range 2^16 is not evaluated value by value.
TEST_F(WorkTest, AFixedShapeIsNotEnumerated) {
  const auto fixed = [](std::int64_t m) {
    return R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 0.5 ^ $i">) : !marble.matrix<[")mb" +
           std::to_string(m) + R"mb("], [")mb" + std::to_string(m) + R"mb("]>
    marble.return %0 : !marble.matrix<[")mb" +
           std::to_string(m) + R"mb("], [")mb" + std::to_string(m) + R"mb("]>
  })mb";
  };
  const Compiled::Work small = workAt(fixed(16), 1);
  const Compiled::Work large = workAt(fixed(pow2(16)), 1);
  EXPECT_LE(large.steps, kRatio * std::max<std::uint64_t>(small.steps, 1));
  EXPECT_LE(large.expressions, kRatio * std::max<std::uint64_t>(small.expressions, 1));
  // the rank-one class's sides likewise, (i + 1)(j + 2) on Range 2^40:
  // 4^W past the budget's nodes, its states are not evaluated value by value
  const auto rankOne = [](std::int64_t m) {
    const std::string type = "!marble.matrix<[\"" + std::to_string(m) + "\"], [\"" + std::to_string(m) + "\"]>";
    return R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * ($j + 2)">) : )mb" +
           type + R"mb(
    marble.return %0 : )mb" +
           type + R"mb(
  })mb";
  };
  const Compiled::Work few = workAt(rankOne(16), 1);
  const Compiled::Work many = workAt(rankOne(pow2(40)), 1);
  EXPECT_LE(many.steps, kRatio * std::max<std::uint64_t>(few.steps, 1));
  EXPECT_LE(many.expressions, kRatio * std::max<std::uint64_t>(few.expressions, 1));
}

TEST_F(WorkTest, LoweringAcceptsGateLimitsThroughTheMaximum) {
  const auto maximum = math::knob(math::Knob::circuit_gates).maximum;
  for (const auto limit : {maximum - 1, maximum}) {
    EXPECT_EQ(gatesAllowed(math::Budget{.circuit_gates = limit}).text(), std::to_string(limit));
  }
}

// The priced gate check refuses the fallback at n = 64 before lowering. Its realization and costs are reported
// with a warning. The circuit at n = 3 is written.
TEST_F(WorkTest, TheLoweringBudget) {
  Request request;
  request.targets = {{{"n", "3"}}, {{"n", "64"}}};
  std::optional<std::unique_ptr<Compiled>> c = compile(program("[$i == $j] * 1 / ($i + 1)"), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const std::unique_ptr<Compiled> &compiled = *c;
  const compiler::Report &report = compiled->report();
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_EQ(report.frontier.front().realization, "per-value loader⟨diagonal⟩");
  EXPECT_EQ(report.frontier.front().alpha.at.size(), 2U);
  ASSERT_EQ(report.circuits.size(), 2U);
  EXPECT_FALSE(report.circuits[0].refusal.has_value());
  const std::optional<std::string> &refusal = report.circuits[1].refusal;
  ASSERT_TRUE(refusal.has_value());
  if (refusal) {
    EXPECT_NE(refusal->find("past the limit circuit_gates"), std::string::npos) << *refusal;
  }
  EXPECT_TRUE(compiled->circuits()[0]);
  EXPECT_FALSE(compiled->circuits()[1]);
  EXPECT_FALSE(compiled->failed()); // a warning, an error under --strict only
  EXPECT_TRUE(std::ranges::any_of(report.warnings, [](const compiler::Warning &w) { return w.code == "lowering"; }));
  c.reset(); // one compilation at a time in a context
  request.strict = true;
  std::optional<std::unique_ptr<Compiled>> strict = compile(program("[$i == $j] * 1 / ($i + 1)"), request);
  ASSERT_TRUE(strict.has_value()) << diagnostics_;
  const std::unique_ptr<Compiled> &strictCompiled = *strict;
  EXPECT_TRUE(strictCompiled->failed());
}

TEST_F(WorkTest, TheLoadersStoredValueWidthIsFixed) {
  const auto maximum = math::kLargestTableWidth;
  const math::Context context;
  const auto workRefusal = construct::angleRefusal(context, maximum, false);
  ASSERT_TRUE(workRefusal.has_value());
  EXPECT_NE(workRefusal->find("compilation_steps"), std::string::npos) << *workRefusal;
  for (const unsigned width : {maximum + 1, maximum + 2, 100U}) {
    const auto limitRefusal = construct::angleRefusal(context, width, false);
    ASSERT_TRUE(limitRefusal.has_value());
    EXPECT_NE(limitRefusal->find(std::format("past the fixed {}-qubit limit", maximum)), std::string::npos)
        << *limitRefusal;
    EXPECT_NE(limitRefusal->find("stored values register width"), std::string::npos) << *limitRefusal;
    EXPECT_EQ(limitRefusal->find("--budget circuit_gates="), std::string::npos) << *limitRefusal;
  }
}

// Cliffords count too: x ⊕ (2^n − 1) on Qubits n is n X gates, no T or R; at n = 2^21 it is past the
// lowering budget's 2^20 gates and refused: the budget counts every gate, not only T and R.
TEST_F(WorkTest, TheLoweringBudgetCountsCliffords) {
  Request request;
  request.targets = {{{"n", "3"}}, {{"n", std::to_string(pow2(21))}}};
  std::optional<std::unique_ptr<Compiled>> c = compile(program("[$i == $j xor (2 ^ n - 1)]"), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const std::unique_ptr<Compiled> &compiled = *c;
  const compiler::Report &report = compiled->report();
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_EQ(report.frontier.front().t.at.back(), "0");
  EXPECT_EQ(report.frontier.front().r.at.back(), "0");
  ASSERT_EQ(report.circuits.size(), 2U);
  EXPECT_FALSE(report.circuits[0].refusal.has_value());
  EXPECT_EQ(report.circuits[0].gates, 3U);
  const std::optional<std::string> &refusal = report.circuits[1].refusal;
  ASSERT_TRUE(refusal.has_value());
  if (refusal) {
    EXPECT_NE(refusal->find("2097152 gates"), std::string::npos) << *refusal;
  }
  EXPECT_FALSE(compiled->circuits()[1]);
}

// A term that several operands share is selected, priced and written once, and like terms are collected:
// the chain X_{k+1} = X_k + 2·X_k, as written an LCU of 2^depth leaves, has as its headline 3·X_k at each level, one
// leaf (over the table, the dense block of the class's matrix, which ties it): at depth 64 its work is at most
// kChainRatio times depth 16's, α is 3^48 times as large, and its T and R are depth 16's. Over a 2 × 2 table, and over
// a fallback on Qubits n, its one warning the piece's.
TEST_F(WorkTest, ASharedTermIsSelectedOnce) {
  constexpr std::uint64_t kChainRatio = 8; // four times the depth, and the numbers' growth
  for (const auto &[domain, leaf, side] :
       {std::tuple<std::string, std::string, std::string>{"", R"(@t{$i * 2 + $j})", R"(["2"])"},
        {"n >= 1", "[$i == $j] * 1 / ($i + 1)", R"(["2 ^ n"])"}}) {
    const std::string m = std::format("!marble.matrix<{0}, {0}>", side);
    const auto at = [&](int depth) -> std::pair<Compiled::Work, compiler::ResultReport> {
      std::string text = std::format(R"mb(marble.program "{}" {{
    marble.table @t : scalar ["4"] = ["1", "2", "3", "4"]
    %x0 = marble.comp "i", "j" (#marble.scalar<"{}">) : {}
)mb",
                                     domain, leaf, m);
      for (int k = 0; k < depth; ++k) {
        text += std::format(R"mb(    %s{0} = marble.scale (#marble.scalar<"2">) %x{0} : {2}
    %x{1} = marble.add %x{0}, %s{0} : ({2}, {2}) -> {2}
)mb",
                            k, k + 1, m);
      }
      text += std::format("    marble.return %x{} : {}\n  }}", depth, m);
      Request request;
      request.lower = false;
      request.targets.push_back(domain.empty() ? std::map<std::string, std::string>{}
                                               : std::map<std::string, std::string>{{"n", "8"}});
      std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
      if (!c.has_value() || (*c)->report().frontier.empty()) {
        ADD_FAILURE() << diagnostics_;
        return {};
      }
      EXPECT_EQ((*c)->report().warnings.size(), domain.empty() ? 0U : 1U) << leaf;
      return {(*c)->work(), (*c)->report().frontier.front()};
    };
    const auto [small, few] = at(16);
    const auto [large, many] = at(64);
    EXPECT_LE(large.steps, kChainRatio * std::max<std::uint64_t>(small.steps, 1)) << leaf;
    EXPECT_LE(large.expressions, kChainRatio * std::max<std::uint64_t>(small.expressions, 1)) << leaf;
    std::string threes;
    for (int k = 0; k < 64; ++k) {
      threes += "3 · ";
    }
    // over the table, the class's own dense (of the matrix 3^64·X) ties the chain of scales and is found first
    EXPECT_TRUE((many.realization.starts_with(threes) && !many.realization.substr(threes.size()).starts_with("3 · ")) ||
                (domain.empty() && many.realization == "dense⟨σ₁⟩"))
        << many.realization;
    EXPECT_EQ(many.t.at, few.t.at) << leaf;
    EXPECT_EQ(many.r.at, few.r.at) << leaf;
    ASSERT_FALSE(few.alpha.decimal.empty());
    ASSERT_FALSE(many.alpha.decimal.empty());
    EXPECT_NEAR(reportDecimal(many.alpha.decimal.front()) / reportDecimal(few.alpha.decimal.front()) /
                    std::pow(3.0, 48),
                1.0, 1e-8)
        << leaf;
  }
}

} // namespace
} // namespace marble::compile::testing
