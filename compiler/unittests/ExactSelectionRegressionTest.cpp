#include "ExactSelectionFixedOffers.h"
#include "Select/ExactSelectionSeeds.h"
#include "Select/ExactSelectionTargetBounds.h"

namespace marble::select::exact_selection {
namespace {

// Two equal projected gate counts can represent distinct exact integers.
TEST(ExactSelectionIndexTest, GateAdvantageAtTheLastConsecutiveInteger) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names resolved;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, resolved, work);
    const auto boundary = math::power2(53);
    for (const int offset : {-2, -1, 0, 1, 2, 4}) {
      const auto point = [&](int alpha, math::Integer gates) {
        const auto value = f.number(alpha);
        return Price{.alpha = value,
                     .alphaBounds = prices.boundsOf(value),
                     .gates = std::move(gates),
                     .efficient = true,
                     .countsAreExact = true,
                     .positive = true};
      };
      const std::array points{point(2, boundary + math::Integer(offset)),
                              point(1, boundary + math::Integer(offset + 1))};
      const auto read = [&](std::size_t index) -> const Price & { return points[index]; };
      ASSERT_TRUE(prices.covers(points[0], points[1], true, true));
      for (const bool reversed : {false, true}) {
        PriceIndex index(prices, true, true);
        // NOLINTBEGIN(bugprone-unused-return-value): only kept() is under test, not the offers' results
        (void)index.offer(reversed ? 1 : 0, read);
        (void)index.offer(reversed ? 0 : 1, read);
        // NOLINTEND(bugprone-unused-return-value)
        EXPECT_EQ(index.kept(), llvm::SmallVector<std::size_t>{0}) << offset << ' ' << reversed;
        EXPECT_TRUE(index.findDominator(
            points[1], [&](std::size_t other) { return prices.strictlyBeatsBound(points[other], points[1], true); }))
            << offset << ' ' << reversed;
      }
    }
  });
}

// This is one request and no joins. Width rises when ancillary use falls.
TEST(ExactSelectionIndexTest, ExactCountTradeoffsWithOverlappingProjections) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names resolved;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, resolved, work);
    const auto alpha = f.number(1);
    const auto middle = math::power2(80);
    std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
    for (const std::size_t size : {16, 32, 64, 128, 256, 512}) {
      const auto before = work.indexVisits;
      PriceIndex index(prices, false, false);
      std::vector<Price> points;
      for (std::size_t position = 0; position < size; ++position) {
        const auto tradeoff = math::Integer::from_natural(position);
        points.push_back(Price{.alpha = alpha,
                               .alphaBounds = prices.boundsOf(alpha),
                               .width = middle + tradeoff,
                               .ancillas = middle - tradeoff,
                               .efficient = true,
                               .countsAreExact = true,
                               .positive = true});
        // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
        (void)index.offer(position, [&](std::size_t label) -> const Price & { return points[label]; });
      }
      EXPECT_EQ(index.kept().size(), size);
      const auto visits = work.indexVisits - before;
      measurements.emplace_back(size, visits);
    }
    checkWorkGrowth(measurements, "countTradeoffs", 1);
  });
}

// I/2 times I is I/2 in either order. Y0 encodes I at alpha 3.
// X=Y0/2 encodes I/2 at alpha 3/2. Y1=X+I/2 encodes I at alpha 2.
// Replacing Y0 by Y1 in Y1 gives alpha 3/2 there and changes
// target alpha from (3/2)*2=3 to (3/2)*(3/2)=9/4.
TEST(ExactSelectionCycleReportTest, SharedOccurrenceDependsOnTheAncestor) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names resolved;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, resolved, work, f.fraction(1, 2));
    const auto original = f.offer(f.number(3), f.number(1));
    const auto remainder = f.offer(f.fraction(1, 2));
    const auto half = f.scaleTerm(1, 2);
    ASSERT_TRUE(mlir::succeeded(half));
    const auto shared = assemble(f.combine, f.seeded, f.scale(*half, 0), {original});
    ASSERT_TRUE(mlir::succeeded(shared));
    const auto improved = lcuWithBothOperands(f.combine, f.seeded.root, f.type, *shared, remainder);
    prices.noteCycleClass(*original, f.seeded.root);
    prices.noteCycleClass(*improved, f.seeded.root);
    for (const bool reversed : {true, false}) {
      const auto target =
          matmul(f.combine, f.seeded.root, f.type, reversed ? improved : *shared, reversed ? *shared : improved);
      ASSERT_TRUE(mlir::succeeded(target));
      auto priced = prices.price(*target, {});
      ASSERT_TRUE(priced && *priced);
      compiler::ExactSelectionTarget out;
      auto result = prices.publish({**priced}, {**priced}, out);
      ASSERT_TRUE(result) << result.error().message;
      EXPECT_EQ(out.headlines.front().alpha, "3");
      ASSERT_TRUE(out.alphaInterval.has_value()) << reversed;
      EXPECT_EQ(out.alphaInterval->lower, "1/2");
      EXPECT_EQ(out.alphaInterval->upper, "3");
      EXPECT_TRUE(out.alphaInterval->message.starts_with("Least α not reached"));
    }
  });
}

// A=2I, B=A/2=I, and A=I@(2B). The direct A=2I and the two-edge
// expansion each have alpha 2, one data qubit and no gates. Published
// content order compares Op::matmul before Op::scale.
TEST(ExactSelectionCycleTieTest, EqualPriceContentTieInTheBoundedSpace) {
  withFixedOffers([](FixedCycleOffers &f) {
    const auto identity = f.offer(f.number(1));
    const auto two = f.scaleTerm(2, 1);
    const auto half = f.scaleTerm(1, 2);
    ASSERT_TRUE(mlir::succeeded(two) && mlir::succeeded(half));
    const auto ordinaryA = assemble(f.combine, f.seeded, f.scale(*two, 2), {identity});
    ASSERT_TRUE(mlir::succeeded(ordinaryA));
    const auto derivedB = assemble(f.combine, f.seeded, f.scale(*half, 0), {*ordinaryA});
    ASSERT_TRUE(mlir::succeeded(derivedB));
    const auto doubledB = assemble(f.combine, f.seeded, f.scale(*two, 1), {*derivedB});
    ASSERT_TRUE(mlir::succeeded(doubledB));
    const auto longer = matmul(f.combine, f.seeded.root, f.type, identity, *doubledB);
    ASSERT_TRUE(mlir::succeeded(longer));

    Plan plan{.root = 0, .componentStepLimits = {3}};
    Stage a = f.stage();
    a.component = 0;
    a.offers.push_back(*ordinaryA);
    a.operands = {4};
    Stage b = f.stage();
    b.component = 0;
    b.operands = {5};
    Stage id = f.stage();
    id.offers.push_back(identity);
    Stage product = f.stage();
    product.component = 0;
    product.op = Op::matmul;
    product.operands = {2, 3};
    plan.stages = {a, b, id, f.scale(*two, 1, 0), product, f.scale(*half, 0, 0)};

    compiler::ExactSelectionWork work;
    const math::Names resolved;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, resolved, work);
    auto directPrice = prices.price(*ordinaryA, {});
    auto longerPrice = prices.price(*longer, {});
    ASSERT_TRUE(directPrice && *directPrice && longerPrice && *longerPrice);
    ASSERT_TRUE(prices.samePrice((**directPrice).price, (**longerPrice).price));
    ASSERT_TRUE(prices.compareAtRoot(**longerPrice, **directPrice, Coordinate::content) < 0);
    for (const auto mode :
         {compiler::ExactSelection::forward, compiler::ExactSelection::reverse, compiler::ExactSelection::shuffle}) {
      const auto result = select(plan, f.combine, f.seeded, prices, mode, false);
      ASSERT_TRUE(result) << result.error().message;
      ASSERT_EQ(result->size(), 1U);
      EXPECT_EQ(result->front().realization->op, Op::matmul);
    }
  });
}

TEST(ExactSelectionControlFloorTest, SharedFloorsStayBelowPreparedCircuitPrices) {
  withFixedOffers([](FixedCycleOffers &fixture) {
    Stage left = fixture.stage();
    left.offers = {fixture.offer(fixture.number(2), fixture.number(1)),
                   fixture.offer(fixture.number(3), fixture.number(1))};
    Stage right = fixture.stage();
    right.offers = {fixture.offer(fixture.number(4), fixture.number(1))};
    Stage sum = fixture.stage();
    sum.op = Op::add;
    sum.operands = {0, 1};
    const Plan plan{.stages = {left, right, sum}, .root = 2};
    compiler::ExactSelectionWork work;
    const math::Names resolved;
    TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
    const auto readings = readSelection(plan, fixture.combine, fixture.seeded);
    ASSERT_TRUE(readings) << readings.error().message;
    SelectionSeeds seeds(plan, *readings, prices, nullptr);
    const auto prepared = seeds.prepare();
    ASSERT_TRUE(prepared) << prepared.error().message;
    for (const unsigned extra : {0, 1, 2, 3, 4, 8, 16}) {
      for (const unsigned branches : llvm::seq(extra + 1)) {
        SCOPED_TRACE(extra);
        SCOPED_TRACE(branches);
        const Controls controls{.extra = extra, .branches = branches};
        const auto floor = seeds.floor(plan.root, controls);
        ASSERT_TRUE(floor);
        for (const auto &part : left.offers) {
          const auto realization =
              lcuWithBothOperands(fixture.combine, fixture.seeded.root, fixture.type, part, right.offers.front());
          const auto priced = prices.price(realization, controls);
          ASSERT_TRUE(priced && *priced);
          for (const auto count : {&Price::cost, &Price::gates, &Price::qubits, &Price::peak}) {
            EXPECT_TRUE(prices.compare((*floor).*count, (**priced).price.*count) <= 0);
          }
        }
      }
    }
    EXPECT_TRUE(
        prices.compare(seeds.floor(plan.root, {.extra = 2})->cost, seeds.floor(plan.root, {.extra = 16})->cost) < 0);
  });
}

TEST(ExactSelectionControlFloorTest, GateFreeSumsNeedPreparationOnlyWithDataQubits) {
  withFixedOffers([](FixedCycleOffers &fixture) {
    auto *context = fixture.type.getContext();
    const auto unit = math::parse_formula(fixture.seeded.queries->formulas(), "1");
    ASSERT_TRUE(unit);
    const auto scalar = ShapeType::get(context, {*unit});
    for (const auto type : {MatrixType::get(context, scalar, scalar), fixture.type}) {
      const int width = type == fixture.type ? 1 : 0;
      const auto offer = [&](int alpha) {
        return leaf(fixture.combine, fixture.seeded.root, fixture.seeded.written, type,
                    {.construction = &fixture.construction,
                     .alpha = fixture.number(alpha),
                     .inventory = {.width = fixture.number(width),
                                   .ancillas = fixture.number(0),
                                   .temporaries = fixture.number(0)},
                     .countClaim = ExactCount{}});
      };
      const Stage left{.cls = fixture.seeded.root, .type = type, .offers = {offer(1)}};
      const Stage right{.cls = fixture.seeded.root, .type = type, .offers = {offer(2)}};
      const Stage sum{.cls = fixture.seeded.root, .type = type, .op = Op::add, .operands = {0, 1}};
      const Plan plan{.stages = {left, right, sum}, .root = 2};
      compiler::ExactSelectionWork work;
      const math::Names resolved;
      TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
      const auto readings = readSelection(plan, fixture.combine, fixture.seeded);
      ASSERT_TRUE(readings) << readings.error().message;
      SelectionSeeds seeds(plan, *readings, prices, nullptr);
      const auto prepared = seeds.prepare();
      ASSERT_TRUE(prepared) << prepared.error().message;
      const llvm::SmallVector<bool, 3> mayBeZero(plan.stages.size(), false);
      const auto acrossControls = cycleFloors(prices, plan, mayBeZero);
      ASSERT_TRUE(acrossControls) << acrossControls.error().message;
      const auto realization =
          lcuWithBothOperands(fixture.combine, fixture.seeded.root, type, left.offers.front(), right.offers.front());
      for (const unsigned extra : {0U, 1U, 3U, 8U}) {
        SCOPED_TRACE(width);
        SCOPED_TRACE(extra);
        const Controls controls{.extra = extra};
        const auto floor = seeds.floor(plan.root, controls);
        const auto priced = prices.price(realization, controls);
        ASSERT_TRUE(floor && priced && *priced);
        const auto &price = (**priced).price;
        EXPECT_EQ(price.gates.is_zero(), width == 0);
        EXPECT_EQ(floor->gates.is_zero(), width == 0);
        EXPECT_EQ((*acrossControls)[plan.root].gates.is_zero(), width == 0);
        for (const auto count : {&Price::cost, &Price::gates, &Price::qubits, &Price::peak}) {
          EXPECT_TRUE(prices.compare((*floor).*count, price.*count) <= 0);
          EXPECT_TRUE(prices.compare((*acrossControls)[plan.root].*count, price.*count) <= 0);
        }
      }
    }
  });
}

TEST(ExactSelectionControlFloorTest, GatesConfinedToOneControlFormGiveNoUniversalFloor) {
  withFixedOffers([](FixedCycleOffers &fixture) {
    for (const auto occurs : {GatePresence::always, GatePresence::withOutsideControls,
                              GatePresence::withoutOutsideControls, GatePresence::never}) {
      const Inventory inventory{.groups = {{.kind = GateKind::x,
                                            .count = fixture.number(1),
                                            .cancels = true,
                                            .occurs = occurs,
                                            .keepsQubit = true}},
                                .width = fixture.number(1),
                                .ancillas = fixture.number(0),
                                .temporaries = fixture.number(0)};
      const auto offer = leaf(fixture.combine, fixture.seeded.root, fixture.seeded.written, fixture.type,
                              {.construction = &fixture.construction,
                               .alpha = fixture.number(1),
                               .inventory = inventory,
                               .countClaim = ExactCount{}});
      EXPECT_EQ(inventoryControlReadings(inventory).extra,
                occurs == GatePresence::withOutsideControls || occurs == GatePresence::withoutOutsideControls);
      compiler::ExactSelectionWork work;
      const math::Names resolved;
      TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
      const auto floor = prices.floorAcrossControls(*offer);
      ASSERT_TRUE(floor && *floor);
      EXPECT_EQ((**floor).gates.is_zero(), occurs != GatePresence::always);
      for (const unsigned extra : {0U, 1U, 3U}) {
        const auto priced = prices.price(offer, {.extra = extra});
        ASSERT_TRUE(priced && *priced);
        const auto &price = (**priced).price;
        EXPECT_TRUE(prices.compare((**floor).gates, price.gates) <= 0);
        EXPECT_TRUE(prices.compare((**floor).qubits, price.qubits) <= 0);
        EXPECT_EQ(price.ancillas, price.gates);
      }
    }
  });
}

TEST(ExactSelectionTargetBoundsTest, ScreensAndChargesIncomparableWitnesses) {
  withFixedOffers([](FixedCycleOffers &fixture) {
    const auto one = fixture.scaleTerm(1, 1);
    ASSERT_TRUE(mlir::succeeded(one));
    const Plan plan{.stages = {fixture.scale(*one, 1), fixture.stage()}, .root = 0};
    const math::Names resolved;
    compiler::ExactSelectionWork work;
    TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
    llvm::SmallVector<std::pair<std::size_t, std::uint64_t>> visits;
    for (const std::size_t size : {16, 32, 64, 128, 256, 512}) {
      SCOPED_TRACE(size);
      std::array<OptionRequest, 2> requests{{{.stage = 0}, {.stage = 1, .reachesRootUnchanged = false}}};
      auto &root = requests.front();
      root.floor = Price{.alpha = fixture.number(1), .width = math::Integer(1)};
      root.index = std::make_unique<PriceIndex>(prices, true, false);
      for (const auto position : llvm::seq(size)) {
        const auto alpha = fixture.exact.number(math::Rational(math::Integer::from_natural(position + 2)));
        const auto ancillas = math::Integer::from_natural(size - position);
        root.options.push_back({.price = {.alpha = alpha,
                                          .alphaBounds = prices.boundsOf(alpha),
                                          .width = math::Integer(1),
                                          .ancillas = ancillas,
                                          .qubits = ancillas + math::Integer(1),
                                          .efficient = true,
                                          .countsAreExact = true,
                                          .positive = true}});
        // NOLINTNEXTLINE(bugprone-unused-return-value): only kept() is under test, not the offers' results
        (void)root.index->offer(position,
                                [&](std::size_t label) -> const Price & { return root.options[label].price; });
      }
      ASSERT_EQ(root.index->kept().size(), size);
      TargetCompletionBounds completion(prices, plan);
      completion.begin(requests.size(), true, false);
      completion.recordWitnesses(root);
      auto &child = requests.back();
      child.useSources.push_back({.parent = 0});
      completion.addUse(requests, 1, child.useSources.front());
      const auto before = work.indexVisits;
      const auto spentBefore = fixture.exact.context().work_spent();
      // Repeat enough to observe the meter's whole-step accounting.
      for (const auto pass : llvm::seq(math::kStepOps)) {
        (void)pass;
        for (const auto &option : root.options) {
          auto floor = option.price;
          EXPECT_FALSE(completion.beaten(requests, 1, floor));
          floor.alpha = fixture.number(1);
          EXPECT_FALSE(completion.beaten(requests, 1, floor));
        }
      }
      const auto visited = work.indexVisits - before;
      EXPECT_GT(visited, 0U);
      EXPECT_GE(fixture.exact.context().work_spent() - spentBefore, visited / math::kStepOps);
      visits.emplace_back(size, visited);
    }
    checkWorkGrowth(visits, "completionWitnesses", 1);
  });
}

} // namespace
} // namespace marble::select::exact_selection
