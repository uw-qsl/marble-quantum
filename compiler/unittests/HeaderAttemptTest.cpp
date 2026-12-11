// A header added beside the registered ones can only add candidates or decline (Queries.h, OptionalWorkScope): whatever
// goes wrong while it is tried ends its own attempt, and no other construction's or rule's result, and no diagnostic,
// changes. Checked with planted headers (PlantedHeaders.h) that apply an operation of a number to a coordinate, on
// sample programs whose coordinates have one axis or two (a tuple): each selected with and without each planted
// construction beside the catalogue, and explored with and without each planted rule beside the registered rules.
// Faults of the class: a diagonal parity header made the entry loader's match fail ("cannot normalize: parity: an
// argument is not a number"), and the shipped Walsh-Hadamard header refused phase($i.1 * $j.2, 2) on two axes the same
// way.

#include <algorithm>
#include <cctype>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "Entry/Compilation.h"
#include "PlantedHeaders.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "Select/Selection.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::compile::testing {
namespace {

constexpr std::string_view kSquare = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
constexpr std::string_view kPair = R"(!marble.matrix<["2 ^ n", "2"], ["2 ^ n", "2"]>)";

// The program of one comprehension with entry `entry` over `type`, for n >= 1.
std::string programOf(std::string_view entry, std::string_view type) {
  return std::format(R"mlir(module {{
  marble.program "n >= 1" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"{0}">) : {1}
    marble.return %0 : {1}
  }}
}})mlir",
                     entry, type);
}

// Coordinates of one axis and of two: a sign of the coordinates' product (loaded by the entry loader, whose diagonal
// joins the rows' and the columns' registers), the parity diagonal, a dense entry, and diagonals and a sign whose
// coordinates are tuples.
std::vector<std::string> samplePrograms() {
  return {programOf("phase($i * $j, 2)", kSquare),
          programOf("[$i == $j] * (-1)^parity($j)", kSquare),
          programOf("$i * $j + $i + 1", kSquare),
          programOf("[$i.1 == $j.1] * [$i.2 == $j.2] * phase($i.1 * $i.2, 2)", kPair),
          programOf("[$i.1 == $j.1] * [$i.2 == $j.2] * ($i.1 + 2)", kPair),
          programOf("phase($i.1 * $j.2, 2)", kPair)};
}

// What selection gave for a program at n = 2: each result of the root's frontier as its α, T, R, qubits and gates,
// and the diagnostics.
struct Selected {
  bool succeeded = false;
  std::set<std::vector<std::string>> frontier;
  std::string diagnostics;
};

Selected selected(const std::string &text, const construct::Construction *planted) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an EXPECT_TRUE and a return
  Selected out;
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(text);
  EXPECT_TRUE(program.has_value()) << (program ? "" : program.error());
  if (!program)
    return out;
  auto seeded = saturate::seed(*program, {});
  EXPECT_TRUE(mlir::succeeded(seeded)) << compilation.collected();
  if (mlir::failed(seeded))
    return out;
  auto &queries = *(*seeded)->queries;
  normalize::Build build(queries);
  math::ExactExprs exact(queries.context(), queries.formulas());
  auto &dialect = MarbleDialect::of(program->getContext());
  auto *previous = dialect.setExact(&exact);
  const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
  const TargetSet targets({{.params = {{"n", math::Integer(2)}}}}, {});
  const std::set<std::string, std::less<>> logParameters;
  select::Combine combine{.exact = exact, .queries = queries, .logParams = logParameters};
  construct::MatchContext match{.queries = queries, .build = build, .exact = exact, .fixed = targets.fixedNames()};
  select::Selector selector(**seeded, combine, match, targets);
  if (planted != nullptr)
    selector.addBesideCatalogueForTesting(*planted);
  selector.requestOffers();
  out.succeeded = mlir::succeeded(selector.run());
  if (out.succeeded) {
    for (const auto &result : selector.result()) {
      const auto values = selector.values(result);
      EXPECT_TRUE(mlir::succeeded(values)) << compilation.collected();
      if (mlir::failed(values))
        continue;
      const select::Values &at = **values;
      out.frontier.insert({exact.text(at.alpha.front()), at.t.front().text(), at.r.front().text(),
                           at.qubits.front().text(), at.gates.front().text()});
    }
  }
  out.diagnostics = compilation.collected();
  return out;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderAttempt, APlantedConstructionChangesNoSelection) {
  for (const auto &text : samplePrograms()) {
    SCOPED_TRACE(text);
    const Selected without = selected(text, nullptr);
    ASSERT_TRUE(without.succeeded) << without.diagnostics;
    ASSERT_FALSE(without.frontier.empty());
    for (const auto *planted : plantedConstructions()) {
      SCOPED_TRACE(std::string(planted->name()));
      const Selected with = selected(text, planted);
      EXPECT_TRUE(with.succeeded) << with.diagnostics;
      EXPECT_EQ(with.frontier, without.frontier);
      EXPECT_EQ(with.diagnostics, without.diagnostics);
    }
  }
}

// What exploration made of a program: its classes, each as its members' texts (term ids left out), and the
// diagnostics.
struct Explored {
  bool succeeded = false;
  std::set<std::vector<std::string>> classes;
  std::string diagnostics;
};

// A term's text with its term ids (t12) numbered in the order they appear: the same for two explorations that made
// their terms in another order.
std::string withoutTermIds(const std::string &text) {
  std::map<std::string, std::size_t> labels;
  std::string out;
  for (std::size_t at = 0; at < text.size();) {
    const bool starts = text[at] == 't' && at + 1 < text.size() &&
                        std::isdigit(static_cast<unsigned char>(text[at + 1])) != 0 &&
                        (at == 0 || std::isalnum(static_cast<unsigned char>(text[at - 1])) == 0);
    if (!starts) {
      out += text[at++];
      continue;
    }
    std::size_t end = at + 1;
    while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end])) != 0)
      ++end;
    const auto [label, inserted] = labels.try_emplace(text.substr(at, end - at), labels.size());
    out += std::format("t#{}", label->second);
    at = end;
  }
  return out;
}

Explored explored(const std::string &text, const saturate::exploration::ScheduledRule *planted) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an EXPECT_TRUE and a return
  Explored out;
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(text);
  EXPECT_TRUE(program.has_value()) << (program ? "" : program.error());
  if (!program)
    return out;
  auto seeded = saturate::seed(*program, {});
  EXPECT_TRUE(mlir::succeeded(seeded)) << compilation.collected();
  if (mlir::failed(seeded))
    return out;
  compiler::Report report;
  out.succeeded = mlir::succeeded(
      planted != nullptr ? saturate::exploration::exploreBesideRegisteredRulesForTesting(**seeded, report, *planted)
                         : saturate::explore(**seeded, {}, report));
  const auto &graph = *(*seeded)->graph;
  for (const auto id : graph.classes()) {
    std::vector<std::string> members;
    for (const auto node : graph.nodes(id))
      members.push_back(withoutTermIds(normalize::text(*(*seeded)->terms, graph.node(node).term)));
    marble::sort(members);
    out.classes.insert(std::move(members));
  }
  out.diagnostics = compilation.collected();
  return out;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

template <class Planted> void expectExplorationUnchanged() {
  const auto planted = saturate::exploration::scheduleHeader<Planted>();
  for (const auto &text : samplePrograms()) {
    SCOPED_TRACE(text);
    const Explored without = explored(text, nullptr);
    ASSERT_TRUE(without.succeeded) << without.diagnostics;
    const Explored with = explored(text, &planted);
    EXPECT_TRUE(with.succeeded) << with.diagnostics;
    EXPECT_EQ(with.classes, without.classes);
    EXPECT_EQ(with.diagnostics, without.diagnostics);
  }
}

TEST(HeaderAttempt, APlantedRuleWhoseConditionCannotBeWrittenChangesNoExploration) {
  expectExplorationUnchanged<declaration::PlantedRuleParityInTheCondition>();
}

// A rule's matcher compares the pattern's (-1)^parity(row) with the entry's factors by their form and writes no
// formula of it here (no rule reads phase(e, 2) as (-1)^e, as a construction's matcher does), so this one never
// declines on the samples; it must change nothing all the same.
TEST(HeaderAttempt, APlantedRuleWhosePatternCannotBeWrittenChangesNoExploration) {
  expectExplorationUnchanged<declaration::PlantedRuleParityInThePattern>();
}

// The attempt's scope: an error the attempt raises, or a refusal written in it, is its own (the attempt declines, as
// no match, and nothing is reported), and a refusal it kept is still written when met again outside any attempt; a
// header's own fault passes; the same error in a scope that is no attempt stays the compilation's.
TEST(HeaderAttempt, AnAttemptKeepsItsOwnErrorsAndAFaultPasses) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(programOf("[$i == $j]", kSquare));
  ASSERT_TRUE(program.has_value());
  auto seeded = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seeded)) << compilation.collected();
  auto &queries = *(*seeded)->queries;
  const mlir::Location here = queries.terms().here();
  const auto attempt = [&](llvm::function_ref<mlir::LogicalResult()> body) {
    math::MeterAllowance allowance(math::ScopeKind::attempt, queries.context().budget().attempt_steps);
    std::optional<math::Error> cut;
    const mlir::LogicalResult result = queries.optionalWork(allowance, body, cut);
    EXPECT_FALSE(cut.has_value());
    return result;
  };
  EXPECT_TRUE(mlir::succeeded(attempt([&] {
    queries.terms().writeRefusal("a refusal met twice");
    mlir::emitError(here) << "an error of the attempt";
    return mlir::failure();
  })));
  EXPECT_TRUE(mlir::succeeded(attempt([] { return mlir::failure(); }))); // a failure with no reason declines too
  EXPECT_EQ(compilation.collected(), "");
  queries.terms().writeRefusal("a refusal met twice");
  EXPECT_NE(compilation.collected().find("cannot normalize: a refusal met twice"), std::string::npos);
  EXPECT_TRUE(mlir::failed(attempt([&] {
    (void)reportHeaderFault(here, "a construct the matcher does not read");
    return mlir::failure();
  })));
  EXPECT_NE(compilation.collected().find("a construct the matcher does not read"), std::string::npos);
  {
    math::MeterAllowance pricing(math::ScopeKind::pricing);
    std::optional<math::Error> cut;
    EXPECT_TRUE(mlir::failed(queries.optionalWork(
        pricing,
        [&] {
          mlir::emitError(here) << "an error of pricing";
          return mlir::failure();
        },
        cut)));
  }
  EXPECT_NE(compilation.collected().find("an error of pricing"), std::string::npos);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::compile::testing
