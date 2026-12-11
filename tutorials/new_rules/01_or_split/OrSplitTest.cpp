// The two sides of or split in the same e-class, with the surrounding formula intact (an entry with no or, and an or
// with an or inside, are left alone); and the prices and circuits for neighbouring points on a path and a ring.
#include <cstdlib>
#include <format>
#include <set>

#include "CompileFixture.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "marble/compiler/Report.h"

namespace marble::compile::testing {
namespace {

class OrSplitTest : public CompileFixture {};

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

mlir::LogicalResult exploreOrSplit(saturate::Seeded &seeded, compiler::Report &report) {
  const auto names = saturate::explorationRuleNames();
  std::set<std::string> excluded(names.begin(), names.end());
  excluded.erase("or split");
  return saturate::explore(seeded, excluded, report);
}

TEST_F(OrSplitTest, AddsTheProvedRightSideInItsScalarContext) {
  for (const auto &[left, right] : std::initializer_list<std::pair<std::string_view, std::optional<std::string_view>>>{
           {"[$i == $j or $i == $j + 1]", "[$i == $j] + [$i == $j + 1] - [$i == $j] * [$i == $j + 1]"},
           {"3 / (2 + [$i < $j or $j == 0])", "3 / (2 + ([$i < $j] + [$j == 0] - [$i < $j] * [$j == 0]))"},
           {"[$i < $j or $j == 0]", "[$i < $j] + [$j == 0] - [$i < $j] * [$j == 0]"},
           {"[not ($i >= $j and $j != 0)]", "[$i < $j] + [$j == 0] - [$i < $j] * [$j == 0]"},
           {"[not not ($i < $j or $j == 0)]", "[$i < $j] + [$j == 0] - [$i < $j] * [$j == 0]"},
           {"1 - [$i >= $j and $j != 0]", "[$i < $j] + [$j == 0] - [$i < $j] * [$j == 0]"},
           {"[$i == 0 or $j == 1] * [$i == 2 or $j == 3]", std::nullopt},
           {"[$i == $j]", std::nullopt},
           {"[$i == $j or ($j == 0 or $i == 0)]", std::nullopt},
           {"[$i < $j and $j == 0]", std::nullopt}}) {
    SCOPED_TRACE(left);
    const std::string text = std::format(R"mb(marble.program "N >= 2" {{
      %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["N"], ["N"]>
      marble.return %0 : !marble.matrix<["N"], ["N"]>
    }})mb",
                                         left);
    auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context_);
    ASSERT_TRUE(module);
    const std::optional<std::unique_ptr<saturate::Seeded>> seeded =
        saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    ASSERT_TRUE(seeded.has_value());
    auto &s = **seeded;
    const auto expected = *s.graph;
    compiler::Report report;
    ASSERT_TRUE(mlir::succeeded(exploreOrSplit(s, report)));
    if (!right) {
      EXPECT_EQ(classMembers(*s.graph), classMembers(expected));
      continue;
    }
    const auto rhs = math::parse_formula(s.queries->formulas(), *right);
    ASSERT_TRUE(rhs.has_value());
    const normalize::Term written = s.terms->at(s.written);
    const std::optional<normalize::TermId> alternative = s.build->comp(written.type, written.row, written.col, *rhs);
    ASSERT_TRUE(alternative.has_value());
    const std::optional<normalize::TermId> normal =
        s.driver->normal(*alternative, {}, normalize::ReductionOf::alternative);
    ASSERT_TRUE(normal.has_value());
    // The right side and its reduced form joined the written program's class.
    EXPECT_EQ(s.graph->classOf(*alternative, {}), std::optional(s.graph->find(s.root)));
    EXPECT_EQ(s.graph->classOf(*normal, {}), std::optional(s.graph->find(s.root)));
  }
}

// Offsets already finds an efficient circuit for the path. Check the matrix and keep its price with OrSplit enabled.
TEST_F(OrSplitTest, ThePathsNeighboursAreTwoShifts) {
  const std::string path = R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == $i + 1 or $j == $i - 1]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  const auto neighbours = [](const Value &row, const Value &column) {
    return std::complex<double>(std::abs(row[0] - column[0]) == 1 ? 1.0 : 0.0);
  };
  for (const std::int64_t size : {2, 5, 8}) {
    SCOPED_TRACE(size);
    expectEncodesAt(path, {{"N", size}}, {size}, {size}, neighbours);
  }
  const std::optional<compiler::ResultReport> split = report(path, {{"N", "64"}});
  withoutRules_ = {"or split"};
  const std::optional<compiler::ResultReport> written = report(path, {{"N", "64"}});
  ASSERT_TRUE(split && written);
  EXPECT_TRUE(split->efficient);
  EXPECT_EQ(split->alpha.at, written->alpha.at);
  EXPECT_LE(std::stoull(split->t.at.front()), std::stoull(written->t.at.front()));
}

// On the ring, the same split exposes modular shifts and replaces a per-value loader.
TEST_F(OrSplitTest, TheRingGainsAnEfficientCircuit) {
  const std::string ring = R"mb(marble.program "n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == ($i + 1) mod 2 ^ n or $j == ($i - 1) mod 2 ^ n]">)
      : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
  })mb";
  for (const unsigned bits : {2U, 3U}) {
    const auto size = static_cast<std::int64_t>(std::uint64_t{1} << bits);
    expectEncodesAt(ring, {{"n", bits}}, {size}, {size}, [size](const Value &row, const Value &column) {
      const auto distance = std::abs(row[0] - column[0]);
      return std::complex<double>(distance == 1 || distance == size - 1 ? 1.0 : 0.0);
    });
  }
  const auto split = report(ring, {{"n", "6"}});
  withoutRules_ = {"or split"};
  const auto written = report(ring, {{"n", "6"}});
  ASSERT_TRUE(split && written);
  EXPECT_TRUE(split->efficient);
  EXPECT_FALSE(written->efficient);
  const auto nonCliffordCount = [](const compiler::ResultReport &result) {
    return std::stoull(result.t.at.front()) + std::stoull(result.r.at.front());
  };
  EXPECT_LT(nonCliffordCount(*split), nonCliffordCount(*written));
}

} // namespace
} // namespace marble::compile::testing
