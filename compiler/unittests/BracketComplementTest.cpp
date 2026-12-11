// The two sides of bracket complement in the same e-class, with the surrounding formula intact.
#include <algorithm>
#include <array>
#include <format>
#include <set>
#include <vector>

#include "CompileFixture.h"
#include "HeaderRuleFixture.h"
#include "RuleValues.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "marble/compiler/Report.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::compile::testing {
namespace {

class BracketComplementTest : public CompileFixture {};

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

mlir::LogicalResult exploreComplement(saturate::Seeded &seeded, compiler::Report &report) {
  const auto names = saturate::explorationRuleNames();
  std::set<std::string> excluded(names.begin(), names.end());
  excluded.erase("bracket complement");
  return saturate::explore(seeded, excluded, report);
}

// A program of one comprehension and its seeds; the module owns what the seeds read.
struct SeededEntry {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::unique_ptr<saturate::Seeded> seeds;
};

SeededEntry seeded(mlir::MLIRContext &context, std::string_view entry) {
  const std::string text = std::format(R"mb(marble.program "N >= 2" {{
      %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["N"], ["N"]>
      marble.return %0 : !marble.matrix<["N"], ["N"]>
    }})mb",
                                       entry);
  SeededEntry out{.module = mlir::parseSourceString<mlir::ModuleOp>(text, &context), .seeds = nullptr};
  if (out.module) {
    std::optional<std::unique_ptr<saturate::Seeded>> seeds =
        saturate::seed(*out.module->getOps<ProgramOp>().begin(), {});
    if (seeds) {
      out.seeds = std::move(*seeds);
    }
  }
  return out;
}

// rest·[c] gains the alternative ⟦rest⟧ + (−1)·⟦[not c]·rest⟧ in its own class, [not c] in the one spelling of the
// complement (a ≤ b's is b < a, a ≠ b's a = b).
TEST_F(BracketComplementTest, AddsTheSplitByTheComplementInTheEntrysClass) {
  struct Example {
    std::string_view entry;
    std::string_view rest;
    std::string_view complemented;
  };
  for (const auto &[entry, rest, complemented] : std::initializer_list<Example>{
           {.entry = "[not $i == $j]", .rest = "1", .complemented = "[$i == $j]"},
           {.entry = "[$i != $j]", .rest = "1", .complemented = "[$i == $j]"},
           {.entry = "1 - [$i == $j]", .rest = "1", .complemented = "[$i == $j]"},
           {.entry = "[$i < $j]", .rest = "1", .complemented = "[$j <= $i]"},
           {.entry = "[not $j <= $i]", .rest = "1", .complemented = "[$j <= $i]"},
           {.entry = "[not not $i < $j]", .rest = "1", .complemented = "[$j <= $i]"},
           {.entry = "[$i < $j] * ($i + 1)", .rest = "$i + 1", .complemented = "[$j <= $i] * ($i + 1)"}}) {
    SCOPED_TRACE(entry);
    const auto program = seeded(context_, entry);
    ASSERT_TRUE(program.seeds);
    auto *s = program.seeds.get();
    compiler::Report report;
    ASSERT_TRUE(mlir::succeeded(exploreComplement(*s, report)));
    const normalize::Term written = s->terms->at(s->written);
    const auto comp = [&](std::string_view formula) -> std::optional<normalize::TermId> {
      const auto parsed = math::parse_formula(s->queries->formulas(), formula);
      if (!parsed.has_value()) {
        return std::nullopt;
      }
      return s->build->comp(written.type, written.row, written.col, *parsed);
    };
    const auto kept = comp(rest);
    const auto complement = comp(complemented);
    ASSERT_TRUE(kept && complement);
    const auto keptClass = s->graph->classOf(*kept, {});
    const auto complementClass = s->graph->classOf(*complement, {});
    ASSERT_TRUE(keptClass && complementClass)
        << normalize::text(*s->terms, *kept) << ", " << normalize::text(*s->terms, *complement);
    // the entry's class holds a sum of the rest and a scale of the complemented rest
    const auto &graph = *s->graph;
    const auto holds = [&](saturate::ClassId cls, saturate::ClassId wanted) {
      return graph.find(cls) == graph.find(wanted);
    };
    const bool found = llvm::any_of(graph.nodes(s->root), [&](saturate::NodeId id) {
      const auto &node = graph.node(id);
      if (node.kind != normalize::Kind::add || node.children.size() != 2) {
        return false;
      }
      return llvm::any_of(node.children, [&](saturate::ClassId child) { return holds(child, *keptClass); }) &&
             llvm::any_of(node.children, [&](saturate::ClassId child) {
               return llvm::any_of(graph.nodes(child), [&](saturate::NodeId scaled) {
                 const auto &factor = graph.node(scaled);
                 return factor.kind == normalize::Kind::scale && holds(factor.children.front(), *complementClass);
               });
             });
    });
    EXPECT_TRUE(found);
  }
}

// No split where the entry has no bracket to complement as a factor, or two of them (each rest would hold the other
// and be complemented again, once per subset), or only an equality (a map's bracket, the sparsest form).
TEST_F(BracketComplementTest, LeavesAnEntryWithoutOneBracketToComplementAlone) {
  for (const std::string_view entry : {"[$i != $j] * [$i != $j + 1]", "[$i == $j]", "[$i == $j] * ($i + 1)",
                                       "3 / (2 + [not $i <= $j])", "[$i < $j] * [$j < $i + 3]", "($i + 1) * $j"}) {
    SCOPED_TRACE(entry);
    const auto program = seeded(context_, entry);
    ASSERT_TRUE(program.seeds);
    auto *s = program.seeds.get();
    const auto before = classMembers(*s->graph);
    compiler::Report report;
    ASSERT_TRUE(mlir::succeeded(exploreComplement(*s, report)));
    EXPECT_EQ(classMembers(*s->graph), before);
  }
}

// Two brackets to complement beside an equality's bracket, in every written order of the three: the written entry
// gains no split (its normal form's factors of one bracket each gain theirs), and the graph is the same size whichever
// order is written.
TEST_F(BracketComplementTest, TwoBracketsToComplementStayInEveryWrittenOrder) {
  std::array<std::string, 3> factors{"[($i >> 0 & 1) == ($j >> 0 & 1)]", "[($i >> 1 & 1) != ($j >> 1 & 1)]",
                                     "[($i >> 2 & 1) < ($j >> 2 & 1)]"};
  marble::sort(factors);
  std::set<std::size_t> sizes;
  do {
    const std::string entry = std::format("{} * {} * {}", factors[0], factors[1], factors[2]);
    SCOPED_TRACE(entry);
    const auto program = seeded(context_, entry);
    ASSERT_TRUE(program.seeds);
    auto *s = program.seeds.get();
    compiler::Report report;
    ASSERT_TRUE(mlir::succeeded(exploreComplement(*s, report)));
    const auto &graph = *s->graph;
    const auto written = graph.classOf(s->written, {});
    ASSERT_TRUE(written);
    EXPECT_TRUE(llvm::none_of(graph.nodes(*written),
                              [&](saturate::NodeId id) { return graph.node(id).kind == normalize::Kind::add; }));
    sizes.insert(graph.nodeCount());
  } while (std::ranges::next_permutation(factors).found);
  EXPECT_EQ(sizes.size(), 1U);
}

// The entry compares two polynomials, so that the attempt has a comparison of its own to read (the complement's) and
// spends a whole step, which an allowance of zero steps does not hold; what the entry's weights ask was answered when
// the program was normalized.
TEST_F(BracketComplementTest, ARecipeCutLeavesTheWrittenClassAvailable) {
  ASSERT_TRUE(mlir::succeeded(context_.getOrLoadDialect<MarbleDialect>()->setBudget(math::Budget{.attempt_steps = 0})));
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i * $i * $i + 7 * $i * $i + 3 != $j * $j + 5 * $j] * ($i + 1) * ($i + 2) * ($i + 3) * ($i + 4) * ($i + 5) * ($i + 6) * ($i + 7) * ($i + 8)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                                                        &context_);
  ASSERT_TRUE(module);
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded =
      saturate::seed(*module->getOps<ProgramOp>().begin(), {});
  ASSERT_TRUE(seeded.has_value());
  auto &s = **seeded;
  const auto written = classMembers(*s.graph);
  const auto rootMembers = [&] {
    std::set<std::uint32_t> members;
    for (const auto node : s.graph->nodes(s.root)) {
      members.insert(s.graph->node(node).term.value);
    }
    return members;
  };
  const auto writtenRoot = rootMembers();
  compiler::Report report;
  ASSERT_TRUE(mlir::succeeded(exploreComplement(s, report)));
  EXPECT_FALSE(report.explorationStopped);
  ASSERT_EQ(report.explorationNotFinished.size(), 1U);
  for (const auto &attempt : report.explorationNotFinished) {
    EXPECT_EQ(attempt.attempt, "bracket complement");
    EXPECT_EQ(attempt.reason, "attempt_steps");
  }
  // The cut entry's class is as written: the cut attempt published nothing into it. Every written class is still there,
  // whole; another comprehension (the normal form's comparison without the weights) can be split within the allowance.
  EXPECT_EQ(rootMembers(), writtenRoot);
  const auto after = classMembers(*s.graph);
  for (const auto &members : written) {
    EXPECT_TRUE(llvm::any_of(after, [&](const auto &grown) { return std::ranges::includes(grown, members); }));
  }
}

// The production rule's right side, in every written order of an entry holding an equality bracket, an ordered bracket
// and a weight: one complement, of the ordered bracket, written ⟦rest⟧ + (−1)·⟦[not c]·rest⟧ with the rest (the
// equality and the weight) kept in both branches and the scale −1 on the complemented one. Each branch is compared by
// value, so a right side that drops a factor of the rest from either branch fails here.
TEST(BracketComplementRightSide, KeepsTheRestInBothBranchesInEveryWrittenOrder) {
  using normalize::Kind;
  using normalize::TermId;
  for (const std::string_view size : {"2", "4"}) {
    SCOPED_TRACE(size);
    auto source = normalize::header_test::program(size);
    if (!source || !source->build.has_value()) {
      ADD_FAILURE() << "the program did not parse";
      return;
    }
    auto &build = *source->build;
    math::ExactExprs exact(build.queries().context(), build.queries().formulas());
    const auto rest = normalize::header_test::comprehension(build, source->type, "[$row == $column] * ($column + 1)");
    const auto complemented = normalize::header_test::comprehension(
        build, source->type, "-1 * [1 <= $row] * [$row == $column] * ($column + 1)");
    ASSERT_TRUE(rest && complemented);
    const normalize::Rule &rule = normalize::ruleFor<saturate::exploration::BracketComplement>;
    std::array<std::string_view, 3> factors{"($column + 1)", "[$row < 1]", "[$row == $column]"};
    std::size_t orders = 0;
    do {
      const std::string entry = std::format("{} * {} * {}", factors[0], factors[1], factors[2]);
      SCOPED_TRACE(entry);
      ++orders;
      const auto subject = normalize::header_test::comprehension(build, source->type, entry);
      ASSERT_TRUE(subject);
      const auto found = rule.match(build.queries(), *subject, {}, normalize::Operands::readAsTheyStand);
      if (mlir::failed(found)) {
        ADD_FAILURE() << "bracket complement does not match";
        return;
      }
      std::vector<TermId> rights;
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(found) is checked just above
      for (const normalize::Redex &redex : found->redexes) {
        const auto allowed = rule.condition(build.queries(), redex, {});
        if (mlir::failed(allowed)) {
          ADD_FAILURE() << "bracket complement has no condition";
          return;
        }
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(allowed) is checked just above
        if (redex.patternRefusal || !*allowed) {
          continue;
        }
        const auto built = rule.build(build, redex, {});
        // NOLINTBEGIN(bugprone-unchecked-optional-access): failed(built) is checked before each access
        if (mlir::failed(built) || !built->term.has_value()) {
          ADD_FAILURE() << "bracket complement writes no right side";
          return;
        }
        rights.push_back(*built->term);
        // NOLINTEND(bugprone-unchecked-optional-access)
      }
      ASSERT_EQ(rights.size(), 1U);
      const normalize::Term &sum = build.terms().at(rights.front());
      ASSERT_EQ(sum.kind, Kind::add) << normalize::text(build.terms(), rights.front());
      ASSERT_EQ(sum.operands.size(), 2U);
      const auto scaled =
          llvm::find_if(sum.operands, [&](TermId part) { return build.terms().at(part).kind == Kind::scale; });
      ASSERT_NE(scaled, sum.operands.end()) << normalize::text(build.terms(), rights.front());
      const TermId kept = sum.operands[scaled == sum.operands.begin() ? 1 : 0];
      EXPECT_TRUE(normalize::testing::sameRuleValue(build.terms(), kept, *rest, exact, {}));
      EXPECT_TRUE(normalize::testing::sameRuleValue(build.terms(), *scaled, *complemented, exact, {}));
      EXPECT_TRUE(normalize::testing::sameRuleValue(build.terms(), *subject, rights.front(), exact, {}));
    } while (std::ranges::next_permutation(factors).found);
    EXPECT_EQ(orders, 6U);
  }
}

} // namespace
} // namespace marble::compile::testing
