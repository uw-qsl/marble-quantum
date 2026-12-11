#include "Entry/Compilation.h"
#include "Select/ExactSelectionBounds.h"

#include <cmath>
#include <format>
#include <string_view>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

std::string sharedJoinsProgram(std::string_view operation) {
  return std::format(R"mlir(module {{
    marble.program "" {{
      %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
      %b = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : !marble.matrix<["2"], ["2"]>
      %c = marble.comp "i", "j" (#marble.scalar<"[$i == 0]">) : !marble.matrix<["2"], ["2"]>
      %d = marble.comp "i", "j" (#marble.scalar<"[$i == 1]">) : !marble.matrix<["2"], ["2"]>
      %e = marble.comp "i", "j" (#marble.scalar<"[$j == 0]">) : !marble.matrix<["2"], ["2"]>
      %f = marble.comp "i", "j" (#marble.scalar<"[$j == 1]">) : !marble.matrix<["2"], ["2"]>
      %first = marble.{0} %a, %b, %c, %d : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>,
        !marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["2"], ["2"]>
      %second = marble.{0} %a, %b, %e, %f : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>,
        !marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["2"], ["2"]>
      %result = marble.{1} %first, %second : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>)
        -> !marble.matrix<["2"], ["2"]>
      marble.return %result : !marble.matrix<["2"], ["2"]>
    }}
  }})mlir",
                     operation, operation == "add" ? "matmul" : "add");
}

TEST(OptionRequestTest, SharesJoinsAcrossDifferentClasses) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  for (const std::string_view operation : {"add", "matmul"}) {
    SCOPED_TRACE(operation);
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(sharedJoinsProgram(operation));
    ASSERT_TRUE(program) << compilation.collected();
    auto seed = saturate::seed(*program, {});
    ASSERT_TRUE(mlir::succeeded(seed));
    auto &seeded = **seed;
    seeded.graph = std::make_unique<saturate::EGraph>(*seeded.terms);
    seeded.root = seeded.graph->add(seeded.written, {});
    auto &queries = *seeded.queries;
    math::ExactExprs exact(queries.context(), queries.formulas());
    const compile::TargetSet targets({math::Names{}}, {});
    const std::set<std::string, std::less<>> logParams;
    const CostModel model;
    Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = model};
    construct::MatchContext match{
        .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
    const Selector selector(seeded, combine, match, targets);
    auto plan = buildPlan(selector, seeded);
    ASSERT_TRUE(mlir::succeeded(plan));
    const auto &join = plan->stages[plan->stages[plan->root].operands.front()];
    ASSERT_EQ(join.operands.size(), 2U);
    const auto firstJoin = [&](StageId cls) { return plan->stages[cls].operands.front(); };
    const auto prefix = [&](StageId cls) {
      auto stage = plan->stages[firstJoin(cls)].operands.front();
      if (operation == "matmul") {
        stage = plan->stages[stage].operands.front();
      }
      return stage;
    };
    EXPECT_EQ(prefix(join.operands[0]), prefix(join.operands[1]));
    EXPECT_NE(firstJoin(join.operands[0]), firstJoin(join.operands[1]));
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(OptionRequestTest, UsesOnlyJudgedCoordinatesToRuleOutCover) {
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(sharedJoinsProgram("add"));
  ASSERT_TRUE(program) << compilation.collected();
  auto seed = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seed));
  auto &seeded = **seed;
  auto &queries = *seeded.queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const compile::TargetSet targets({math::Names{}}, {});
  const std::set<std::string, std::less<>> logParams;
  Combine combine{.exact = exact, .queries = queries, .logParams = logParams};
  construct::MatchContext match{
      .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
  Selector selector(seeded, combine, match, targets);
  compiler::ExactSelectionWork work;
  const math::Names resolved;
  TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
  const auto offer = [&](int alpha, int writtenGates) {
    const auto expression = exact.number(math::Rational(alpha));
    return Price{.alpha = expression,
                 .alphaBounds = pricing.boundsOf(expression),
                 .gates = math::Integer(writtenGates),
                 .efficient = true,
                 .countsAreExact = true,
                 .positive = true};
  };
  for (const int alpha : {1, 2, 3}) {
    const std::array offers{offer(alpha, 3), offer(alpha + 1, 1)};
    const auto read = [&](std::size_t index) -> const Price & { return offers[index]; };
    ASSERT_TRUE(pricing.covers(offers[0], offers[1], false, false));
    for (const bool reverse : {false, true}) {
      PriceIndex index(pricing, false, false);
      EXPECT_TRUE(index.kept().empty());
      // NOLINTBEGIN(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)index.offer(reverse ? 1 : 0, read);
      (void)index.offer(reverse ? 0 : 1, read);
      // NOLINTEND(bugprone-unused-return-value)
      EXPECT_EQ(index.kept(), llvm::SmallVector<std::size_t>{0});
    }
    PriceIndex gates(pricing, false, true);
    // NOLINTBEGIN(bugprone-unused-return-value): only kept() is under test, not the offers' results
    (void)gates.offer(0, read);
    (void)gates.offer(1, read);
    // NOLINTEND(bugprone-unused-return-value)
    EXPECT_EQ(gates.kept(), llvm::SmallVector<std::size_t>{1});
  }

  auto smaller = offer(1, 3);
  auto larger = offer(2, 3);
  smaller.cost = math::Integer(4);
  larger.cost = math::Integer(6);
  EXPECT_TRUE(pricing.covers(smaller, larger, false, false));
  EXPECT_FALSE(pricing.covers(smaller, larger, false, false, {.prepareSlack = pricing.prepareSlack(4)}));
  EXPECT_FALSE(pricing.covers(smaller, larger, false, false, {.readsAlpha = true}));
  EXPECT_TRUE(pricing.strictlyBeatsPartBound(smaller, larger, false, {}));
  EXPECT_FALSE(pricing.strictlyBeatsPartBound(smaller, larger, false, {.readsAlpha = true}));
  for (const auto count : {&Price::width, &Price::ancillas, &Price::peak}) {
    smaller.*count = math::Integer(1);
    EXPECT_FALSE(pricing.covers(smaller, larger, false, false));
    EXPECT_FALSE(pricing.strictlyBeatsPartBound(smaller, larger, false, {}));
    smaller.*count = {};
  }

  std::array<std::uint64_t, 2> visits{};
  for (const auto [rung, size] : llvm::enumerate(std::array{64U, 256U})) {
    PriceIndex spatial(pricing, false, false);
    llvm::SmallVector<Price, 0> prices;
    for (unsigned position = 0; position < size; ++position) {
      // Neither cost nor alpha groups these trade-offs. Alternate opposite
      // ends of the width range in insertion order.
      const unsigned width = position % 2 == 0 ? position / 2 : size - 1 - position / 2;
      auto entry = offer(2, 0);
      entry.width = math::Integer(width);
      entry.peak = math::Integer(size - width);
      prices.push_back(std::move(entry));
    }
    const auto read = [&](std::size_t index) -> const Price & { return prices[index]; };
    for (std::size_t label = 0; label < prices.size(); ++label) {
      // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)spatial.offer(label, read);
    }
    EXPECT_EQ(spatial.kept().size(), prices.size());
    auto query = offer(2, 0);
    query.width = math::Integer(size / 4);
    query.peak = math::Integer(size / 4);
    const auto before = work.indexVisits;
    EXPECT_FALSE(spatial.findDominator(
        query, [&](std::size_t index) { return pricing.strictlyBeatsPartBound(read(index), query, false, {}); }));
    visits[rung] = work.indexVisits - before;

    // This replacement removes precisely the part of the trade-off range
    // in its upper orthant.
    query.width = math::Integer(size / 4);
    query.peak = math::Integer(size / 2);
    query.alpha = exact.number(math::Rational(1));
    query.alphaBounds = pricing.boundsOf(query.alpha);
    const auto label = prices.size();
    prices.push_back(std::move(query));
    // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
    (void)spatial.offer(label, read);
    const auto kept = spatial.kept();
    for (std::size_t index = 0; index < label; ++index) {
      EXPECT_EQ(llvm::is_contained(kept, index), !pricing.covers(read(label), read(index), false, false));
    }
    EXPECT_TRUE(llvm::is_contained(kept, label));
  }
  ASSERT_GT(visits.front(), 0U);
  RecordProperty("spatial_visits_at_64", std::to_string(visits.front()));
  RecordProperty("spatial_visits_at_256", std::to_string(visits.back()));
  const auto growth = static_cast<double>(visits.back()) / static_cast<double>(visits.front());
  EXPECT_LE(std::log2(growth) / 2, 0.75) << visits.front() << " to " << visits.back();

  const Substitution mayLoseAlpha{.prepareSlack = pricing.prepareSlack(1), .alphaMayVanish = true};
  for (const bool reverse : {false, true}) {
    std::array<std::uint64_t, 2> insertionVisits{};
    for (const auto [rung, size] : llvm::enumerate(std::array{64U, 256U})) {
      PriceIndex spatial(pricing, false, false, mayLoseAlpha);
      llvm::SmallVector<Price, 0> prices;
      const auto read = [&](std::size_t index) -> const Price & { return prices[index]; };
      const auto before = work.indexVisits;
      for (unsigned position = 0; position < size; ++position) {
        const unsigned alpha = reverse ? size - position : position + 1;
        prices.push_back(offer(static_cast<int>(alpha), 2));
        // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
        (void)spatial.offer(position, read);
      }
      EXPECT_EQ(spatial.kept().size(), prices.size());
      // The equality route still finds a cheaper price at the same alpha.
      auto cheaper = prices.front();
      cheaper.gates = math::Integer(1);
      prices.push_back(std::move(cheaper));
      // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)spatial.offer(size, read);
      const auto kept = spatial.kept();
      EXPECT_EQ(kept.size(), size);
      EXPECT_FALSE(llvm::is_contained(kept, 0U));
      EXPECT_TRUE(llvm::is_contained(kept, size));
      insertionVisits[rung] = work.indexVisits - before;
    }
    ASSERT_GT(insertionVisits.front(), 0U);
    const auto ratio = static_cast<double>(insertionVisits.back()) / static_cast<double>(insertionVisits.front());
    EXPECT_LE(std::log2(ratio) / 2, 1.4) << insertionVisits.front() << " to " << insertionVisits.back();
  }

  // Equal-alpha candidates in different ranges must not cost a walk through
  // all the disjoint ranges. Widened enclosures still exercise both routes.
  std::array<std::uint64_t, 2> replacementVisits{};
  for (const auto [rung, size] : llvm::enumerate(std::array{64U, 1024U})) {
    PriceIndex spatial(pricing, false, false, mayLoseAlpha);
    llvm::SmallVector<Price, 0> prices;
    const auto read = [&](std::size_t label) -> const Price & { return prices[label]; };
    for (unsigned position = 0; position < size; ++position) {
      const unsigned alpha = position % 2 == 0 ? position / 2 + 1 : size - position / 2;
      prices.push_back(offer(static_cast<int>(alpha), 3));
      // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)spatial.offer(position, read);
    }
    const auto before = work.indexVisits;
    for (unsigned position = 0; position < size; ++position) {
      auto cheaper = prices[position];
      cheaper.gates = math::Integer(2);
      prices.push_back(std::move(cheaper));
      // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)spatial.offer(size + position, read);
    }
    replacementVisits[rung] = work.indexVisits - before;
    const auto kept = spatial.kept();
    ASSERT_EQ(kept.size(), size);
    EXPECT_TRUE(llvm::all_of(kept, [&](std::size_t label) { return label >= size; }));
    for (const bool unbounded : {false, true}) {
      const auto widerLabel = prices.size();
      auto wider = prices[kept.front()];
      const auto half = [](std::int64_t n) { // n/2, exactly
        return math::Dyadic::lower_end(
            math::RealBall::of(*math::Rational::fraction(math::Integer(n), math::Integer(2)), 64));
      };
      wider.alphaBounds = unbounded ? std::nullopt : std::optional(Enclosure(half(1), half(5)));
      wider.gates = math::Integer(unbounded ? 0 : 1);
      prices.push_back(std::move(wider));
      // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)spatial.offer(widerLabel, read);
      auto narrower = prices[kept.front()];
      // A point must find a covering interval stored outside its bucket.
      narrower.gates = math::Integer(3);
      prices.push_back(std::move(narrower));
      // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
      (void)spatial.offer(widerLabel + 1, read);
      const auto after = spatial.kept();
      EXPECT_EQ(after.size(), size);
      EXPECT_TRUE(llvm::is_contained(after, widerLabel));
      EXPECT_FALSE(llvm::is_contained(after, widerLabel + 1));
    }
  }
  ASSERT_GT(replacementVisits.front(), 0U);
  const auto ratio = static_cast<double>(replacementVisits.back()) / static_cast<double>(replacementVisits.front());
  EXPECT_LE(std::log2(ratio) / 4, 1.1) << replacementVisits.front() << " to " << replacementVisits.back();

  const std::array gateOffers{offer(1, 2), offer(2, 1)};
  PriceIndex byGates(pricing, false, true, mayLoseAlpha);
  const auto read = [&](std::size_t label) -> const Price & { return gateOffers[label]; };
  // NOLINTBEGIN(bugprone-unused-return-value): only kept() is under test, not the offers' results
  (void)byGates.offer(0, read);
  (void)byGates.offer(1, read);
  // NOLINTEND(bugprone-unused-return-value)
  EXPECT_EQ(byGates.kept(), llvm::SmallVector<std::size_t>{1});

  // Equal costs alone do not distinguish the two groups of operand prices.
  // A single bound can reject the high-alpha group if it is kept together.
  for (const auto size : {16U, 64U, 256U}) {
    SCOPED_TRACE(size);
    OptionRequest left{};
    OptionRequest right{};
    for (unsigned label = 0; label < size; ++label) {
      left.kept.push_back(label);
      left.options.push_back({.price = offer(label % 2 == 0 ? 1 : 3, 1), .ways = {}});
    }
    right.kept.push_back(0);
    right.options.push_back({.price = offer(1, 1), .ways = {}});
    const Stage join{.cls = seeded.root, .type = seeded.terms->at(seeded.written).type, .op = Op::add};
    const auto witness = offer(3, 1);
    unsigned boundsRead = 0;
    unsigned keptPairs = 0;
    const auto beaten = [&](const Price &floor) {
      ++boundsRead;
      return pricing.strictlyBeatsPartBound(witness, floor, false, {});
    };
    const auto keep = [&](std::size_t a, std::size_t b) -> std::expected<void, math::Error> {
      EXPECT_EQ(a % 2, 0U);
      EXPECT_EQ(b, 0U);
      ++keptPairs;
      return {};
    };
    ASSERT_TRUE(visitUncoveredPairs(pricing, left, right, join, beaten, keep));
    EXPECT_EQ(keptPairs, size / 2);
    EXPECT_LE(boundsRead, 3 * keptPairs);
  }
}

} // namespace
} // namespace marble::select::exact_selection
