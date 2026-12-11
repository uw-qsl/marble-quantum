#include "RuleClosure.h"

#include "Saturate/Explore.h"
#include "Saturate/ZeroClasses.h"
#include "Select/Selection.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Sorting.h"

#include <gtest/gtest.h>

#include <numeric>
#include <random>
#include <regex>

namespace marble::compile::testing {

std::vector<std::vector<std::string>> membersOf(const saturate::Seeded &seed) {
  std::vector<std::vector<std::string>> classes;
  for (const auto owner : seed.graph->classes()) {
    std::vector<std::string> terms;
    for (const auto member : seed.graph->nodesOnePerKey(owner)) {
      const auto &node = seed.graph->node(member);
      const auto text = normalize::text(*seed.terms, node.term);
      static const std::regex references(R"(\bt[0-9]+\b)");
      // The printer labels shared terms with their arena number. Compare the local references.
      std::map<std::string, std::size_t> numbers;
      std::string local;
      auto tail = text.begin();
      const auto last = std::sregex_iterator();
      for (auto at = std::sregex_iterator(text.begin(), text.end(), references); at != last; ++at) {
        local.append(tail, (*at)[0].first);
        const auto [number, inserted] = numbers.try_emplace(at->str(), numbers.size());
        local += std::format("t{}", number->second);
        tail = (*at)[0].second;
      }
      local.append(tail, text.end());
      terms.push_back(std::move(local));
    }
    marble::sort(terms);
    classes.push_back(std::move(terms));
  }
  marble::sort(classes);
  return classes;
}

std::vector<std::string> frontierOf(saturate::Seeded &seed, int exponent) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or an early exit on failure
  auto &queries = *seed.queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const compile::TargetSet sizes({math::Names{.params = {{"n", math::Integer(exponent)}}}}, {});
  const std::set<std::string, std::less<>> logParams{"n"};
  select::Combine combine{.exact = exact, .queries = queries, .logParams = logParams};
  construct::MatchContext match{.queries = queries, .build = *seed.build, .exact = exact, .fixed = sizes.fixedNames()};
  select::Selector selector(seed, combine, match, sizes);
  if (mlir::failed(saturate::markZeroClasses(seed)) || mlir::failed(selector.run())) {
    ADD_FAILURE() << "selection must finish";
    return {};
  }
  std::vector<std::string> result;
  for (const auto &candidate : selector.result()) {
    const auto values = selector.values(candidate);
    if (mlir::failed(values) || (*values)->past.front()) {
      ADD_FAILURE() << "Price every candidate at n = " << exponent;
      continue;
    }
    result.push_back(std::format("{} {} {} {} {} {} {}", candidate->efficient, exact.text((*values)->alpha.front()),
                                 (*values)->t.front().text(), (*values)->r.front().text(),
                                 (*values)->qubits.front().text(), (*values)->gates.front().text(),
                                 (*values)->countsAreExactAt(0)));
  }
  marble::sort(result);
  return result;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

namespace {

// Read each represented form in the other graph with insertion disabled. Congruent
// parents can retain different written children when priorities change.
::testing::AssertionResult includesClasses(saturate::Seeded &target, const saturate::Seeded &source) {
  std::vector<normalize::TermId> translated;
  for (std::uint32_t id = 0; id < source.terms->size(); ++id) {
    normalize::Term term = source.terms->at({id});
    for (auto &operand : term.operands)
      operand = translated.at(operand.value);
    const auto result = target.terms->make(std::move(term));
    if (mlir::failed(result))
      return ::testing::AssertionFailure() << "Could not read the generated term in the other run.";
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(result) returns just above
    translated.push_back(*result);
  }
  for (const auto owner : source.graph->classes()) {
    std::optional<saturate::ClassId> corresponding;
    for (const auto id : source.graph->nodes(owner)) {
      const auto &node = source.graph->node(id);
      const auto found = target.graph->addWithinLimit(translated.at(node.term.value), node.scope, [] { return false; });
      if (!found || (corresponding && *corresponding != *found) ||
          (owner == source.graph->find(source.root) && *found != target.graph->find(target.root))) {
        return ::testing::AssertionFailure() << "The other order lost this form or placed it in a different class: "
                                             << normalize::text(*source.terms, node.term);
      }
      corresponding = found;
    }
  }
  return ::testing::AssertionSuccess();
}

} // namespace

void checkGeneratedPriorities(ProgramOp program, std::string_view rule, bool onePass) {
  const auto names = saturate::explorationRuleNames();
  const auto position = std::ranges::find(names, rule);
  ASSERT_NE(position, names.end());
  std::vector<std::size_t> order(names.size());
  std::ranges::iota(order, std::size_t{0});
  const auto selected = static_cast<std::size_t>(position - names.begin());
  const auto explore = [&](ProgramOp input) -> std::unique_ptr<saturate::Seeded> {
    auto seeded = saturate::seed(input, {});
    if (mlir::failed(seeded))
      return {};
    compiler::Report report;
    if (onePass) {
      // Replay the stage-once schedule. A later publication
      // cannot wake an earlier stage. Each stage uses the real rule implementation.
      for (const auto stage : order) {
        if (mlir::failed(saturate::exploreInOrder(**seeded, {}, report, {stage})))
          return {};
      }
    } else if (mlir::failed(saturate::exploreInOrder(**seeded, {}, report, order))) {
      return {};
    }
    if (report.explorationStopped || !report.explorationNotFinished.empty())
      return {};
    return std::move(*seeded);
  };
  const mlir::OwningOpRef<ProgramOp> first = mlir::cast<ProgramOp>(program->clone());
  auto original = explore(*first);
  ASSERT_TRUE(original);
  const auto expected = frontierOf(*original, 1);
  ASSERT_FALSE(expected.empty());
  std::mt19937 random(::testing::UnitTest::GetInstance()->random_seed());
  std::uniform_int_distribution<std::size_t> priority(0, order.size() - 1);
  for (const auto rank : {std::size_t{0}, order.size() - 1, priority(random), priority(random)}) {
    std::erase(order, selected);
    order.insert(order.begin() + static_cast<std::ptrdiff_t>(rank), selected);
    SCOPED_TRACE(::testing::Message() << rule << " at priority " << rank);
    const mlir::OwningOpRef<ProgramOp> copy = mlir::cast<ProgramOp>(program->clone());
    auto other = explore(*copy);
    ASSERT_TRUE(other) << "Order independence failed. Complete exploration in every priority order.";
    const auto prices = frontierOf(*other, 1);
    EXPECT_EQ(prices, expected)
        << "Order independence failed. Preserve every priced alternative when another rule publishes first.";
    EXPECT_TRUE(includesClasses(*other, *original))
        << "Order independence failed. Revisit the affected classes after another rule publishes a form.";
    EXPECT_TRUE(includesClasses(*original, *other))
        << "Order independence failed. Revisit the affected classes after another rule publishes a form.";
  }
}

void checkGeneratedClosure(ProgramOp program, std::string_view rule) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or an early exit on failure
  auto seeded = saturate::seed(program, {});
  ASSERT_TRUE(mlir::succeeded(seeded));
  const auto names = saturate::explorationRuleNames();
  std::set<std::string> excluded(names.begin(), names.end());
  ASSERT_EQ(excluded.erase(std::string(rule)), 1U);
  auto &seed = **seeded;
  const auto close = [&] {
    compiler::Report report;
    ASSERT_TRUE(mlir::succeeded(saturate::explore(seed, excluded, report)));
    ASSERT_FALSE(report.explorationStopped)
        << "Self-application failed. Stop producing new alternatives on the rule's own output.";
    ASSERT_TRUE(report.explorationNotFinished.empty());
  };
  ASSERT_NO_FATAL_FAILURE(close());
  const auto nodes = seed.graph->nodeCount();
  const auto members = membersOf(seed);
  ASSERT_NO_FATAL_FAILURE(close());
  EXPECT_EQ(seed.graph->nodeCount(), nodes)
      << "Self-application failed. Reuse existing forms when matching a right side again.";
  EXPECT_EQ(membersOf(seed), members)
      << "Self-application failed. The second closure must preserve the equivalence classes.";
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace marble::compile::testing
