#include "Entry/Compilation.h"
#include "Select/ExactSelection.h"
#include "marble/math/Formula.h"

#include <format>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

using normalize::TermId;
using saturate::ClassId;

struct CycleFixture {
  saturate::Seeded &seeded;
  normalize::Terms &terms;
  math::Formulas &formulas;
  normalize::Term identity;

  mlir::FailureOr<TermId> diagonal(std::string_view scalar) {
    auto term = identity;
    const auto value =
        math::parse_formula(formulas, std::format("({}) * [${} == ${}]", scalar, identity.row, identity.col));
    if (!value) {
      return mlir::failure();
    }
    term.formula = *value;
    return terms.make(std::move(term));
  }

  mlir::FailureOr<TermId> operation(normalize::Kind kind, llvm::SmallVector<TermId, 2> operands,
                                    math::ExprId formula = {}) {
    return terms.make({.kind = kind, .type = identity.type, .operands = std::move(operands), .formula = formula});
  }
};

void withCycleGraph(llvm::function_ref<void(CycleFixture &)> check) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  compiler::detail::Compilation compilation(math::Budget{});
  const auto program = compilation.read(R"mlir(module {
    marble.program "N >= 4" {
      %identity = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
      marble.return %identity : !marble.matrix<["N"], ["N"]>
    }
  })mlir");
  ASSERT_TRUE(program);
  const auto seed = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seed));
  auto &seeded = **seed;
  auto &terms = *seeded.terms;
  seeded.graph = std::make_unique<saturate::EGraph>(terms);
  CycleFixture fixture{
      .seeded = seeded, .terms = terms, .formulas = seeded.queries->formulas(), .identity = terms.at(seeded.written)};
  check(fixture);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

void checkCycle(CycleFixture &fixture, TermId written, std::size_t classes, std::string_view least, bool reference,
                bool contractive = false) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto &seeded = fixture.seeded;
  auto &graph = *seeded.graph;
  seeded.normal = seeded.written = written;
  seeded.root = graph.find(graph.add(written, {}));
  seeded.writtenNodeCount = graph.nodeCount();
  seeded.firstExplorationClass = static_cast<std::uint32_t>(graph.classes().size());
  auto &queries = *seeded.queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const compile::TargetSet targets({{.params = {{"N", math::Integer(4)}}}}, {});
  const std::set<std::string, std::less<>> logs;
  Combine combine{.exact = exact, .queries = queries, .logParams = logs};
  construct::MatchContext match{
      .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
  Selector selector(seeded, combine, match, targets);
  selector.requestOffers();
  ASSERT_TRUE(mlir::succeeded(selector.run()));
  const auto plan = buildPlan(selector, seeded);
  ASSERT_TRUE(mlir::succeeded(plan));
  ASSERT_EQ(plan->componentStepLimits.size(), 1U);
  EXPECT_EQ(plan->componentStepLimits.front(), classes * classes - 1);
  using enum compiler::ExactSelection;
  compiler::ExactSelectionWork work;
  const math::Names resolved;
  TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
  const auto choices = select(*plan, combine, seeded, pricing, forward, false);
  ASSERT_TRUE(choices) << choices.error().message;
  for (const auto &ordinary : selector.result()) {
    const auto quoted = pricing.price(ordinary, {});
    ASSERT_TRUE(quoted && *quoted);
    const Price &wanted = (**quoted).price;
    EXPECT_TRUE(llvm::any_of(*choices, [&](const Label &label) {
      return (!wanted.efficient || label.price.efficient) &&
             pricing.comparePrices(label.price, wanted, Coordinate::alpha) <= 0 &&
             pricing.comparePrices(label.price, wanted, Coordinate::alphaTimesCost) <= 0 &&
             pricing.comparePrices(label.price, wanted, Coordinate::qubits) <= 0;
    }));
  }
  std::vector<compiler::ExactSelectionTarget> oracle;
  if (reference) {
    ASSERT_TRUE(mlir::succeeded(selector.runExact(everyCandidateConsidered, targets.listed(), oracle)));
    ASSERT_EQ(oracle.size(), 1U);
    ASSERT_FALSE(oracle.front().stopped) << oracle.front().stopped.value_or("");
    ASSERT_FALSE(oracle.front().headlines.empty());
    EXPECT_EQ(oracle.front().headlines.front().alpha, least);
  }
  for (const auto mode : {forward, reverse, shuffle}) {
    std::vector<compiler::ExactSelectionTarget> result;
    ASSERT_TRUE(mlir::succeeded(selector.runExact(mode, targets.listed(), result)));
    ASSERT_EQ(result.size(), 1U);
    ASSERT_FALSE(result.front().stopped) << result.front().stopped.value_or("");
    ASSERT_FALSE(result.front().headlines.empty());
    EXPECT_EQ(result.front().headlines.front().alpha, least);
    EXPECT_EQ(result.front().alphaInterval.has_value(), contractive);
    if (reference) {
      ASSERT_EQ(result.front().headlines.size(), oracle.front().headlines.size());
      for (const auto &[actual, wanted] : llvm::zip_equal(result.front().headlines, oracle.front().headlines)) {
        EXPECT_EQ(actual.alpha, wanted.alpha);
        EXPECT_EQ(actual.alphaCost, wanted.alphaCost);
        EXPECT_EQ(actual.qubits, wanted.qubits);
        EXPECT_EQ(actual.gates, wanted.gates);
      }
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(ExactSelectionCycleShapesTest, SingletonSelfEdge) {
  for (const auto op : {normalize::Kind::scale, normalize::Kind::matmul}) {
    ASSERT_NO_FATAL_FAILURE(withCycleGraph([&](CycleFixture &fixture) {
      auto &graph = *fixture.seeded.graph;
      const auto written = fixture.seeded.written;
      const auto one = math::parse_formula(fixture.formulas, "1");
      ASSERT_TRUE(one);
      const auto id = fixture.diagonal("1");
      ASSERT_TRUE(mlir::succeeded(id));
      const auto self =
          op == normalize::Kind::scale ? fixture.operation(op, {written}, *one) : fixture.operation(op, {written, *id});
      ASSERT_TRUE(mlir::succeeded(self));
      ASSERT_TRUE(graph.merge(graph.add(written, {}), graph.add(*self, {})));
      ASSERT_NO_FATAL_FAILURE(checkCycle(fixture, written, 1, "1", true));
    }));
  }
}

TEST(ExactSelectionCycleShapesTest, RingsThroughSumsAndProducts) {
  for (const auto op : {normalize::Kind::add, normalize::Kind::matmul}) {
    for (int classes = 2; classes <= 128; classes *= 2) {
      SCOPED_TRACE(classes);
      SCOPED_TRACE(static_cast<int>(op));
      ASSERT_NO_FATAL_FAILURE(withCycleGraph([&](CycleFixture &fixture) {
        auto &graph = *fixture.seeded.graph;
        llvm::SmallVector<TermId> members;
        llvm::SmallVector<ClassId> owners;
        for (int position = 0; position < classes; ++position) {
          const auto member = fixture.diagonal(std::format("{}/{}", 3 * classes - position, classes));
          ASSERT_TRUE(mlir::succeeded(member));
          members.push_back(*member);
          owners.push_back(graph.add(*member, {}));
        }
        for (int position = 0; position < classes; ++position) {
          const auto next = (position + 1) % classes;
          const int currentValue = 3 * classes - position;
          const int nextValue = 3 * classes - next;
          const auto side =
              fixture.diagonal(op == normalize::Kind::add ? std::format("{}/{}", currentValue - nextValue, classes)
                                                          : std::format("{}/{}", currentValue, nextValue));
          ASSERT_TRUE(mlir::succeeded(side));
          const auto alternative = fixture.operation(op, {members[static_cast<std::size_t>(next)], *side});
          ASSERT_TRUE(mlir::succeeded(alternative));
          ASSERT_TRUE(graph.merge(owners[static_cast<std::size_t>(position)], graph.add(*alternative, {})));
        }
        ASSERT_NO_FATAL_FAILURE(
            checkCycle(fixture, members.front(), static_cast<std::size_t>(classes), "3", classes == 2));
      }));
    }
  }
}

TEST(ExactSelectionCycleShapesTest, BalancedSumCanAddSeveralControlsOnOneClassEdge) {
  for (const int leaves : {2, 3, 4, 8, 16}) {
    SCOPED_TRACE(leaves);
    ASSERT_NO_FATAL_FAILURE(withCycleGraph([&](CycleFixture &fixture) {
      auto &graph = *fixture.seeded.graph;
      const auto left = fixture.diagonal(std::format("1 + [${} < 2]", fixture.identity.row));
      const auto right = fixture.diagonal(std::format("1 - [${} < 2]/2", fixture.identity.row));
      ASSERT_TRUE(mlir::succeeded(left) && mlir::succeeded(right));
      const auto exit = fixture.operation(normalize::Kind::matmul, {*left, *right});
      ASSERT_TRUE(mlir::succeeded(exit));
      const auto root = graph.add(*exit, {});
      const auto factor = math::parse_formula(fixture.formulas, "1/3");
      ASSERT_TRUE(factor);
      const auto fraction = fixture.operation(normalize::Kind::scale, {*exit}, *factor);
      const auto residual = fixture.diagonal(std::format("2/{}", 3 * (leaves - 1)));
      ASSERT_TRUE(mlir::succeeded(fraction) && mlir::succeeded(residual));
      llvm::SmallVector<TermId, 2> summands(static_cast<std::size_t>(leaves), *residual);
      summands.back() = *fraction;
      const auto sum = fixture.operation(normalize::Kind::add, std::move(summands));
      ASSERT_TRUE(mlir::succeeded(sum));
      ASSERT_TRUE(graph.merge(root, graph.add(*sum, {})));
      ASSERT_NO_FATAL_FAILURE(checkCycle(fixture, *exit, 2, "5/3", leaves <= 4, true));
    }));
  }
}

TEST(ExactSelectionCycleShapesTest, ComplementsWithExplicitNegations) {
  for (const int boundary : {1, 2, 3}) {
    SCOPED_TRACE(boundary);
    ASSERT_NO_FATAL_FAILURE(withCycleGraph([&](CycleFixture &fixture) {
      auto &graph = *fixture.seeded.graph;
      const auto whole = fixture.seeded.written;
      const auto row = fixture.identity.row;
      const auto first = fixture.diagonal(std::format("[${} < {}]", row, boundary));
      const auto second = fixture.diagonal(std::format("[{} <= ${}]", boundary, row));
      ASSERT_TRUE(mlir::succeeded(first) && mlir::succeeded(second));
      const auto negative = math::parse_formula(fixture.formulas, "-1");
      ASSERT_TRUE(negative);
      const auto install = [&](TermId side, TermId remainder) {
        const auto minus = fixture.operation(normalize::Kind::scale, {remainder}, *negative);
        ASSERT_TRUE(mlir::succeeded(minus));
        const auto other = fixture.operation(normalize::Kind::add, {whole, *minus});
        ASSERT_TRUE(mlir::succeeded(other));
        ASSERT_TRUE(graph.merge(graph.add(side, {}), graph.add(*other, {})));
      };
      ASSERT_NO_FATAL_FAILURE(install(*first, *second));
      ASSERT_NO_FATAL_FAILURE(install(*second, *first));
      ASSERT_NO_FATAL_FAILURE(checkCycle(fixture, *first, 4, "1", true));
    }));
  }
}

} // namespace
} // namespace marble::select::exact_selection
