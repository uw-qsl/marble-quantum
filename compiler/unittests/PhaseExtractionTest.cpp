// Phase extraction (Saturate/Rules/PhaseExtraction.h), exp(π·i·t + z) → phase(t, 2)·exp(z): explored alone, it adds
// forms where an exponential's exponent holds both terms whose exponential is a phase and other terms, and each
// form has the entry's value (formula equality, which is sound); an exponential that is a phase alone, a real one, or
// one whose imaginary part is no rational turn is left alone.

#include <format>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "CompileFixture.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "marble/compiler/Report.h"

namespace marble::compile::testing {
namespace {

class PhaseExtractionTest : public CompileFixture {
protected:
  // The entry's comprehension explored with phase extraction alone: the forms it added, and whether each of them has
  // the written entry's value.
  struct Explored {
    std::uint64_t applications = 0;
    bool everyFormHasTheValue = true;
  };

  std::optional<Explored> explore(std::string_view entry) {
    const std::string text = std::format(R"mb(marble.program "n >= 6" {{
      %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    }})mb",
                                         entry);
    auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context_);
    EXPECT_TRUE(module) << diagnostics_;
    if (!module) {
      return std::nullopt;
    }
    std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    EXPECT_TRUE(seeded.has_value());
    if (!seeded) {
      return std::nullopt;
    }
    saturate::Seeded &state = **seeded;
    const auto names = saturate::explorationRuleNames();
    std::set<std::string> excluded(names.begin(), names.end());
    excluded.erase("phase extraction");
    compiler::Report report;
    EXPECT_TRUE(mlir::succeeded(saturate::explore(state, excluded, report)));
    Explored out;
    for (const auto &[rule, count] : report.trace.explorationRules) {
      out.applications += rule == "phase extraction" ? count : 0;
    }
    const normalize::Term written = state.terms->at(state.written);
    for (const auto node : state.graph->nodes(state.root)) {
      const normalize::Term &form = state.terms->at(state.graph->node(node).term);
      if (form.kind != normalize::Kind::comp) {
        continue;
      }
      const mlir::FailureOr<bool> equal = state.queries->equal(written, {}, written.formula, form.formula);
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): read only where the question succeeded, on this line
      out.everyFormHasTheValue = out.everyFormHasTheValue && mlir::succeeded(equal) && *equal;
    }
    return out;
  }
};

TEST_F(PhaseExtractionTest, AnExponentialWithARealPartAndATurnGainsAForm) {
  for (const std::string_view entry :
       {"[$i == $j] * exp((-1 + 2 * pi * im) * $i / 2 ^ n)", "[$i == $j] * exp(-$i / 2 ^ n + 2 * pi * im * $i / 2 ^ n)",
        "[$i == $j] * exp(pi * im * $i - $i / 2 ^ n)",
        "exp(2 * pi * im * $i * $j / 2 ^ n + 2 * pi * im * $i / 2 ^ n - $j / 2 ^ n)"}) {
    SCOPED_TRACE(entry);
    const std::optional<Explored> explored = explore(entry);
    ASSERT_TRUE(explored.has_value());
    EXPECT_GE(explored->applications, 1U);
    EXPECT_TRUE(explored->everyFormHasTheValue);
  }
}

TEST_F(PhaseExtractionTest, AnExponentialWithNoPartToExtractIsLeftAlone) {
  for (const std::string_view entry :
       {"[$i == $j] * exp(2 * pi * im * $i / 2 ^ n)", "[$i == $j] * exp(-$i / 2 ^ n)",
        "[$i == $j] * exp((-1 + im) * $i / 2 ^ n)", "[$i == $j] * exp(pi * pi * im * $i - $i / 2 ^ n)"}) {
    SCOPED_TRACE(entry);
    const std::optional<Explored> explored = explore(entry);
    ASSERT_TRUE(explored.has_value());
    EXPECT_EQ(explored->applications, 0U);
  }
}

} // namespace
} // namespace marble::compile::testing
