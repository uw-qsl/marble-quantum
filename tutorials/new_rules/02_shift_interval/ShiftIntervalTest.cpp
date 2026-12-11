// The two sides of shift interval in the same e-class, with the surrounding formula intact (a shift or a value
// compared with that reads an index, a fractional quotient, and a shift not proved at least 0, are left alone); and a
// ring with a square well whose bottom is a block of the register, written with >>, compiled to an efficient circuit.
#include <set>

#include "CompileFixture.h"
#include "RuleValues.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "marble/compiler/Report.h"

namespace marble::compile::testing {
namespace {

class ShiftIntervalTest : public CompileFixture {};

// Each class as the terms it contains, independent of the order in which the graph assigns ids.
auto classMembers(const saturate::EGraph &graph) {
  std::set<std::set<std::uint32_t>> classes;
  for (const auto id : graph.classes()) {
    std::set<std::uint32_t> members;
    for (const auto node : graph.nodes(id)) {
      members.insert(graph.node(node).term.value);
    }
    classes.insert(std::move(members));
  }
  return classes;
}

mlir::LogicalResult exploreShiftInterval(saturate::Seeded &seeded, compiler::Report &report) {
  const auto names = saturate::explorationRuleNames();
  std::set<std::string> excluded(names.begin(), names.end());
  excluded.erase("shift interval");
  return saturate::explore(seeded, excluded, report);
}

TEST_F(ShiftIntervalTest, AddsTheProvedRightSideInItsScalarContext) {
  for (const auto &[left, right] : std::initializer_list<std::pair<std::string_view, std::optional<std::string_view>>>{
           {"[$i >> 2 == 1]", "[$i >= 2 ^ 2] * [$i < (1 + 1) * 2 ^ 2]"},
           {"[$i == $j] * (3 + [$j >> N - 2 == 0])", "[$i == $j] * (3 + [$j >= 0] * [$j < 2 ^ (N - 2)])"},
           {"[$i >> 1 == 0.5]", std::nullopt},
           {"[1 / 2 == $i >> 1]", std::nullopt},
           {"[$i >> 1 == -0.5]", std::nullopt},
           {"[$i >> 1 == 3 / 2]", std::nullopt},
           {"[$i >> 1 == N - 2]", "[$i >= (N - 2) * 2 ^ 1] * [$i < (N - 2 + 1) * 2 ^ 1]"},
           {"[$i >> $j == 0]", std::nullopt},
           {"[$i >> 1 == $j]", std::nullopt},
           {"[$i >> 1 - N == 0]", std::nullopt}}) {
    SCOPED_TRACE(left);
    const std::string text = R"mb(marble.program "N >= 3" {
      %0 = marble.comp "i", "j" (#marble.scalar<"0">) : !marble.matrix<["2 ^ N"], ["2 ^ N"]>
      marble.return %0 : !marble.matrix<["2 ^ N"], ["2 ^ N"]>
    })mb";
    auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context_);
    ASSERT_TRUE(module);
    // Exercise the rule itself on negative cases that the IR verifier already rejects.
    auto program = *module->getOps<ProgramOp>().begin();
    auto entry = *program.getBody().getOps<CompOp>().begin();
    const auto body = math::parse_formula(MarbleDialect::of(&context_).formulas(), left);
    ASSERT_TRUE(body.has_value());
    entry.setBodyAttr(ScalarAttr::get(&context_, *body));
    const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(program, {});
    ASSERT_TRUE(seeded.has_value());
    auto &s = **seeded;
    const auto written = classMembers(*s.graph);
    compiler::Report report;
    ASSERT_TRUE(mlir::succeeded(exploreShiftInterval(s, report)));
    math::Context exactContext;
    math::ExactExprs exact(exactContext, s.queries->formulas());
    const math::Names at{.params = {{"N", math::Integer(3)}}};
    for (const auto node : s.graph->nodes(s.graph->find(s.root))) {
      const auto published = s.graph->node(node).term;
      if (published != s.written) {
        ASSERT_TRUE(normalize::testing::sameRuleValue(*s.terms, s.written, published, exact, at))
            << "Prove the quotient is a whole number before publishing the shift interval.";
      }
    }
    if (!right) {
      EXPECT_EQ(classMembers(*s.graph), written);
      continue;
    }
    const auto rhs = math::parse_formula(s.queries->formulas(), *right);
    ASSERT_TRUE(rhs.has_value());
    const normalize::Term comp = s.terms->at(s.written);
    const std::optional<normalize::TermId> alternative = s.build->comp(comp.type, comp.row, comp.col, *rhs);
    ASSERT_TRUE(alternative.has_value());
    const std::optional<normalize::TermId> normal =
        s.driver->normal(*alternative, {}, normalize::ReductionOf::alternative);
    ASSERT_TRUE(normal.has_value());
    // The right side and its reduced form joined the written program's class.
    EXPECT_EQ(s.graph->classOf(*alternative, {}), std::optional(s.graph->find(s.root)));
    EXPECT_EQ(s.graph->classOf(*normal, {}), std::optional(s.graph->find(s.root)));
  }
}

// The two neighbours on a ring of 2^n points and a well of depth 2 on its second quarter, [i >> (n - 2) == 1]:
// encoded exactly, and efficient only through the rule (the well alone is a diagonal of an interval of i).
TEST_F(ShiftIntervalTest, AWellOnABlockOfTheRingIsEfficient) {
  const std::string ring = R"mb(marble.program "n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == ($i + 1) mod 2 ^ n] + [$i == ($j + 1) mod 2 ^ n] + 2 * [$i == $j] * [$i >> n - 2 == 1]">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
  })mb";
  for (const unsigned n : {2U, 3U, 4U}) {
    SCOPED_TRACE(n);
    const auto size = static_cast<std::int64_t>(std::uint64_t{1} << n);
    expectEncodesAt(ring, {{"n", n}}, {size}, {size}, [size](const Value &row, const Value &column) {
      const std::int64_t i = row[0];
      const std::int64_t j = column[0];
      const bool neighbours = j == (i + 1) % size || i == (j + 1) % size;
      const bool well = i == j && i >= size / 4 && i < size / 2;
      return std::complex<double>((neighbours ? 1.0 : 0.0) + (well ? 2.0 : 0.0));
    });
  }
  const std::optional<compiler::ResultReport> interval = report(ring, {{"n", "40"}});
  withoutRules_ = {"shift interval"};
  const std::optional<compiler::ResultReport> written = report(ring, {{"n", "40"}});
  ASSERT_TRUE(interval && written);
  EXPECT_TRUE(interval->efficient);
  EXPECT_FALSE(written->efficient);
  EXPECT_EQ(interval->alpha.at, written->alpha.at);
}

} // namespace
} // namespace marble::compile::testing
