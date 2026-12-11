#include "Compile/Frontier.h"
#include "Entry/Compilation.h"
#include "Lower/Lower.h"
#include "Select/ExactSelection.h"
#include "Select/ExactSelectionBounds.h"
#include "marble/Circuit/Simulate.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

TEST(ExactSelectionCycleTest, KeepsTheWrittenDerivationAndTheInPlacePasses) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  for (const auto [denominator, size] : {std::pair{3, 4}, std::pair{4, 8}, std::pair{5, 16}, std::pair{7, 32}}) {
    SCOPED_TRACE(denominator);
    struct Case {
      unsigned writtenTurns;
      bool targetAboveCycle;
      bool tightTarget;
    };
    for (const auto [writtenTurns, targetAboveCycle, tightTarget] :
         {Case{.writtenTurns = 0, .targetAboveCycle = false, .tightTarget = false},
          Case{.writtenTurns = 1, .targetAboveCycle = false, .tightTarget = false},
          Case{.writtenTurns = 2, .targetAboveCycle = false, .tightTarget = false},
          Case{.writtenTurns = 3, .targetAboveCycle = false, .tightTarget = false},
          Case{.writtenTurns = 0, .targetAboveCycle = true, .tightTarget = false},
          Case{.writtenTurns = 0, .targetAboveCycle = true, .tightTarget = true}}) {
      SCOPED_TRACE(writtenTurns);
      SCOPED_TRACE(targetAboveCycle);
      SCOPED_TRACE(tightTarget);
      compiler::detail::Compilation compilation(math::Budget{});
      auto program = compilation.read(R"mlir(module {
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
      auto &queries = *seeded.queries;
      auto &formulas = queries.formulas();
      const auto identity = terms.at(seeded.written);
      const auto diagonal = [&](std::string_view weight) -> mlir::FailureOr<normalize::TermId> {
        auto term = identity;
        const auto value =
            math::parse_formula(formulas, std::format("({}) * [${} == ${}]", weight, identity.row, identity.col));
        if (!value) {
          return mlir::failure();
        }
        term.formula = *value;
        return terms.make(std::move(term));
      };

      // Their product is I at every N, but every separate encoding of the
      // two factors has alpha at least 2 and 1, respectively.
      const std::string firstTwo = std::format("[${} < 2]", identity.row);
      const auto left = diagonal(std::format("1 + {}", firstTwo));
      const auto right = diagonal(std::format("1 - {}/2", firstTwo));
      const auto remainder = diagonal(std::format("{}/{}", denominator - 1, denominator));
      ASSERT_TRUE(mlir::succeeded(left) && mlir::succeeded(right) && mlir::succeeded(remainder));
      const auto product =
          terms.make({.kind = normalize::Kind::matmul, .type = identity.type, .operands = {*left, *right}});
      ASSERT_TRUE(mlir::succeeded(product));
      const auto factor = math::parse_formula(formulas, std::format("1/{}", denominator));
      ASSERT_TRUE(factor);
      const auto fraction = terms.make(
          {.kind = normalize::Kind::scale, .type = identity.type, .operands = {*product}, .formula = *factor});
      ASSERT_TRUE(mlir::succeeded(fraction));
      const auto sum =
          terms.make({.kind = normalize::Kind::add, .type = identity.type, .operands = {*fraction, *remainder}});
      ASSERT_TRUE(mlir::succeeded(sum));

      // Direct selection input. Only A = L @ R = B + D, B = A/d
      // and the three outside comprehensions are in this graph.
      seeded.graph = std::make_unique<saturate::EGraph>(terms);
      auto &graph = *seeded.graph;
      seeded.root = graph.add(*product, {});
      auto written = *product;
      for (unsigned turn = 0; turn < std::max(writtenTurns, 1U); ++turn) {
        const auto scaled = terms.make(
            {.kind = normalize::Kind::scale, .type = identity.type, .operands = {written}, .formula = *factor});
        ASSERT_TRUE(mlir::succeeded(scaled));
        const auto added =
            terms.make({.kind = normalize::Kind::add, .type = identity.type, .operands = {*scaled, *remainder}});
        ASSERT_TRUE(mlir::succeeded(added));
        ASSERT_TRUE(graph.merge(seeded.root, graph.add(*added, {})));
        if (turn < writtenTurns) {
          written = *added;
        }
      }
      const auto cyclicRoot = graph.find(seeded.root);
      if (targetAboveCycle) {
        const auto twice = diagonal("2");
        const auto half = diagonal("1/2");
        ASSERT_TRUE(mlir::succeeded(twice) && mlir::succeeded(half));
        const auto target =
            terms.make({.kind = normalize::Kind::matmul, .type = identity.type, .operands = {written, *twice, *half}});
        ASSERT_TRUE(mlir::succeeded(target));
        written = *target;
        seeded.root = graph.add(written, {});
        if (tightTarget) {
          ASSERT_TRUE(graph.merge(seeded.root, graph.add(seeded.written, {})));
        }
      }
      seeded.normal = seeded.written = written;
      seeded.writtenNodeCount = graph.nodeCount();
      seeded.root = graph.find(seeded.root);
      seeded.firstExplorationClass = static_cast<std::uint32_t>(graph.classes().size());
      const auto fractionClass = graph.classOf(*fraction, {});
      ASSERT_TRUE(fractionClass);
      const auto components = graph.components();
      const auto component =
          llvm::find_if(components, [&](const auto &classes) { return llvm::is_contained(classes, cyclicRoot); });
      ASSERT_NE(component, components.end());
      ASSERT_EQ(component->size(), 2U);
      ASSERT_EQ(component->front(), cyclicRoot);
      ASSERT_EQ(component->back(), *fractionClass);
      ASSERT_EQ(graph.nodes(*fractionClass).size(), 1U);

      math::ExactExprs exact(queries.context(), formulas);
      const compile::TargetSet targets({{.params = {{"N", math::Integer(size)}}}}, {});
      const std::set<std::string, std::less<>> logParams;
      const CostModel model;
      Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = model};
      construct::MatchContext match{
          .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
      Selector selector(seeded, combine, match, targets);
      selector.requestOffers();
      ASSERT_TRUE(mlir::succeeded(selector.run())) << compilation.collected();
      const auto headlines = selector.headlines();
      ASSERT_TRUE(mlir::succeeded(headlines) && headlines->alpha);
      const auto &defaultChoice = headlines->alpha;

      const math::Names resolved;
      compiler::ExactSelectionWork work;
      TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
      const auto defaultPrice = pricing.price(defaultChoice, {});
      ASSERT_TRUE(defaultPrice && *defaultPrice);
      const Label &baseline = **defaultPrice;
      const auto number = [&](int value) { return exact.number(math::Rational(value)); };
      ASSERT_TRUE(pricing.compare(baseline.price.alpha, number(2)) < 0);
      if (!targetAboveCycle) {
        ASSERT_EQ(baseline.realization->op, Op::add);
        const auto &recursivePart = baseline.realization->parts.front();
        ASSERT_EQ(recursivePart->op, Op::scale);
        ASSERT_EQ(recursivePart->parts.front()->cls, cyclicRoot);
        ASSERT_EQ(recursivePart->parts.front()->op, writtenTurns >= 2 ? Op::add : Op::matmul);
      }
      ASSERT_EQ(graph.nodes(cyclicRoot).size(), 2U);
      ASSERT_TRUE(mlir::succeeded(selector.checkPrices(defaultChoice, true))) << compilation.collected();

      program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
      auto &dialect = MarbleDialect::of(program->getContext());
      dialect.setExact(&exact);
      const auto resetExact = llvm::scope_exit([&] { dialect.setExact(nullptr); });
      auto builder = mlir::OpBuilder::atBlockEnd(program->getOperation()->getParentOfType<mlir::ModuleOp>().getBody());

      const auto checkWritten = [&](const Label &label) {
        std::optional<std::string> declined;
        math::MeterAllowance allowance(math::ScopeKind::circuit);
        const auto &names = selector.targets().front();
        auto written = lower::lower(
            builder, terms.here(), "written_cycle", exact, queries, names, *label.realization, allowance,
            [](circuit::CircuitBuilder &) { return mlir::success(); }, declined);
        ASSERT_TRUE(mlir::succeeded(written)) << compilation.collected();
        ASSERT_FALSE(declined);
        const auto block = circuit::simulate(*written);
        ASSERT_TRUE(block) << block.error();
        ASSERT_EQ(block->rows, static_cast<std::uint64_t>(size));
        ASSERT_EQ(block->cols, block->rows);
        const auto alpha = exact.rational_at(label.price.alpha, names, math::Powers::open);
        ASSERT_TRUE(alpha);
        for (std::uint64_t row = 0; row < block->rows; ++row) {
          for (std::uint64_t col = 0; col < block->cols; ++col) {
            EXPECT_LT(std::abs(alpha->to_double() * block->at(row, col) - (row == col ? 1.0 : 0.0)), 1e-9);
          }
        }
        (*written).erase();
      };
      ASSERT_NO_FATAL_FAILURE(checkWritten(baseline));

      ASSERT_TRUE(selector.offers(cyclicRoot).empty());
      ASSERT_TRUE(selector.offers(*fractionClass).empty());
      const auto minimumAlpha = [&](saturate::ClassId cls) -> std::optional<math::XId> {
        std::optional<math::XId> least;
        for (const auto &offer : selector.offers(cls)) {
          const auto label = pricing.price(offer, {});
          if (label && *label && (!least || pricing.compare((**label).price.alpha, *least) < 0)) {
            least = (**label).price.alpha;
          }
        }
        return least;
      };
      auto leastProduct = exact.number(math::Rational(1));
      for (const auto operand : {*left, *right}) {
        const auto cls = graph.classOf(operand, {});
        ASSERT_TRUE(cls);
        const auto least = minimumAlpha(*cls);
        ASSERT_TRUE(least);
        leastProduct = exact.mul(leastProduct, *least);
      }
      const auto remainderClass = graph.classOf(*remainder, {});
      ASSERT_TRUE(remainderClass);
      const auto leastRemainder = minimumAlpha(*remainderClass);
      ASSERT_TRUE(leastRemainder);
      const auto baselineTurns = std::max(writtenTurns, 1U);
      auto expected = leastProduct;
      for (unsigned turn = 0; turn < baselineTurns; ++turn) {
        expected = exact.add(exact.quotient(expected, number(denominator)), *leastRemainder);
      }
      if (tightTarget) {
        expected = number(1);
      }
      ASSERT_EQ(pricing.compare(expected, baseline.price.alpha), std::partial_ordering::equivalent);

      std::array<std::optional<math::XId>, 1> certifiedLower;
      if (targetAboveCycle) {
        compiler::Report report;
        report.leastRequestedSizes.emplace("N", std::to_string(size));
        ASSERT_TRUE(mlir::succeeded(compile::reportFrontier(selector, *headlines, logParams, false, exact, terms, false,
                                                            report, {}, certifiedLower)))
            << compilation.collected();
        ASSERT_TRUE(certifiedLower.front());
        EXPECT_EQ(pricing.compare(*certifiedLower.front(), number(1)), std::partial_ordering::equivalent);
      }
      using enum compiler::ExactSelection;
      std::vector<compiler::ExactSelectionTarget> reference;
      ASSERT_TRUE(
          mlir::succeeded(selector.runExact(everyCandidateConsidered, targets.listed(), reference, certifiedLower)));
      ASSERT_EQ(reference.size(), 1U);
      EXPECT_FALSE(reference.front().stopped) << reference.front().stopped.value_or("");
      ASSERT_FALSE(reference.front().headlines.empty());
      EXPECT_EQ(reference.front().headlines.front().alpha, exact.text(expected));
      if (targetAboveCycle && !tightTarget) {
        ASSERT_TRUE(reference.front().alphaInterval);
        EXPECT_EQ(reference.front().alphaInterval->lower, "1");
      } else if (tightTarget) {
        EXPECT_FALSE(reference.front().alphaInterval);
      }
      const auto plan = buildPlan(selector, seeded);
      ASSERT_TRUE(mlir::succeeded(plan));
      const auto labels = select(*plan, combine, seeded, pricing, forward, false);
      ASSERT_TRUE(labels) << labels.error().message;
      ASSERT_FALSE(labels->empty());
      for (const auto &defaultAnswer : selector.result()) {
        const auto quoted = pricing.price(defaultAnswer, {});
        ASSERT_TRUE(quoted && *quoted);
        const bool covered = llvm::any_of(*labels, [&](const Label &label) {
          const Price &wanted = (**quoted).price;
          return (!wanted.efficient || label.price.efficient) &&
                 pricing.comparePrices(label.price, wanted, Coordinate::alpha) <= 0 &&
                 pricing.comparePrices(label.price, wanted, Coordinate::alphaTimesCost) <= 0 &&
                 pricing.comparePrices(label.price, wanted, Coordinate::qubits) <= 0;
        });
        EXPECT_TRUE(covered);
      }
      const auto chosen =
          llvm::find_if(*labels, [&](const Label &label) { return pricing.compare(label.price.alpha, expected) == 0; });
      ASSERT_NE(chosen, labels->end());
      ASSERT_NO_FATAL_FAILURE(checkWritten(*chosen));
      for (const auto mode : {forward, reverse, shuffle}) {
        std::vector<compiler::ExactSelectionTarget> indexed;
        ASSERT_TRUE(mlir::succeeded(selector.runExact(mode, targets.listed(), indexed, certifiedLower)));
        ASSERT_EQ(indexed.size(), 1U);
        EXPECT_FALSE(indexed.front().stopped) << indexed.front().stopped.value_or("");
        if (indexed.front().headlines.empty()) {
          ADD_FAILURE() << "the shadow must price the class reached by the written program";
          continue;
        }
        EXPECT_EQ(indexed.front().headlines.front().alpha, exact.text(expected));
        if (targetAboveCycle && !tightTarget) {
          ASSERT_TRUE(indexed.front().alphaInterval);
          EXPECT_EQ(indexed.front().alphaInterval->lower, "1");
          EXPECT_EQ(indexed.front().alphaInterval->upper, exact.text(expected));
          EXPECT_TRUE(indexed.front().alphaInterval->message.starts_with("Least α not reached"));
        } else if (tightTarget) {
          EXPECT_FALSE(indexed.front().alphaInterval);
        }
        const auto samePoint = [](const auto &left, const auto &right) {
          return std::tie(left.alpha, left.alphaCost, left.qubits, left.efficient) ==
                 std::tie(right.alpha, right.alphaCost, right.qubits, right.efficient);
        };
        for (const auto &point : reference.front().frontier) {
          EXPECT_TRUE(
              llvm::any_of(indexed.front().frontier, [&](const auto &actual) { return samePoint(actual, point); }));
        }
        for (const auto &point : indexed.front().frontier) {
          EXPECT_TRUE(
              llvm::any_of(reference.front().frontier, [&](const auto &actual) { return samePoint(actual, point); }));
        }
        ASSERT_EQ(indexed.front().headlines.size(), reference.front().headlines.size());
        for (const auto [actual, wanted] : llvm::zip_equal(indexed.front().headlines, reference.front().headlines)) {
          EXPECT_EQ(actual.alpha, wanted.alpha);
          EXPECT_EQ(actual.alphaCost, wanted.alphaCost);
          EXPECT_EQ(actual.qubits, wanted.qubits);
          EXPECT_EQ(actual.gates, wanted.gates);
        }
      }
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::select::exact_selection

namespace marble::select::exact_selection {
namespace {

// A cycle's floors keep 53 significant bits, rounded down exactly (binary64Below): the result is the largest binary64
// value at most the given one, which a double oracle names (std::nextafter over the correctly rounded conversion),
// across the normal range, the subnormals, both signs, past DBL_MAX, and rationals with long numerators and
// denominators; and it is never above the value.
TEST(ExactSelectionCycleTest, AFloorKeepsTheLargestBinary64ValueBelowIt) {
  const auto largestDoubleBelow = [](const math::Rational &value) {
    double d = value.to_double();
    std::optional<math::Rational> exact = math::Rational::of_double(d);
    while (!exact || *exact > value) { // the oracle steps down from the nearest double
      d = std::nextafter(d, -std::numeric_limits<double>::infinity());
      exact = math::Rational::of_double(d);
    }
    return *exact;
  };
  std::vector<math::Rational> values;
  for (const std::int64_t n : {1, 3, 7, 1'000'003, -5, -999'999'937}) {
    for (const std::uint64_t k : {0U, 1U, 52U, 53U, 54U, 200U, 1'000U, 1'021U, 1'060U, 1'073U}) {
      values.push_back(*math::Rational::fraction(math::Integer(n), math::power2(k)));
      values.push_back(*math::Rational::fraction(math::Integer(n) * math::power2(k), math::Integer(3)));
    }
  }
  values.push_back(
      *math::Rational::fraction(math::power2(300) + math::Integer(1), math::power2(299) - math::Integer(7)));
  values.push_back(*math::Rational::fraction(math::Integer(10), math::Integer(3)));
  const std::optional<math::Rational> greatestDouble = math::Rational::of_double(std::numeric_limits<double>::max());
  ASSERT_TRUE(greatestDouble.has_value());
  const math::Rational &largest = *greatestDouble;
  for (const math::Rational &value : values) {
    const math::Rational below = binary64Below(value);
    EXPECT_LE(below, value) << value.text();
    if (value > -largest) { // the oracle needs a finite double at or below the value
      EXPECT_EQ(below, largestDoubleBelow(value)) << value.text();
    }
  }
  const math::Rational huge(math::power2(1'100));
  EXPECT_EQ(binary64Below(huge), largest);
  EXPECT_EQ(binary64Below(*math::Rational::fraction(math::Integer(1), math::power2(1'100))), math::Rational(0));
  EXPECT_LE(binary64Below(-huge), -huge);
  EXPECT_EQ(binary64Below(math::Rational(0)), math::Rational(0));
}

} // namespace
} // namespace marble::select::exact_selection
