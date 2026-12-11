#include "ExactSelectionFixedOffers.h"

namespace marble::select::exact_selection {
namespace {

TEST(ExactSelectionCycleTieTest, RecoveredEntryScalesKeepTheConstructionOrder) {
  withFixedOffers([](FixedCycleOffers &fixture) {
    compiler::ExactSelectionWork work;
    const math::Names resolved;
    TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
    const auto identity = fixture.offer(fixture.number(1));
    for (const int numerator : {-3, -1, 1, 3}) {
      SCOPED_TRACE(numerator);
      const auto term = fixture.scaleTerm(numerator, 2);
      ASSERT_TRUE(mlir::succeeded(term));
      const auto factor = fixture.seeded.terms->at(*term).formula;
      const auto recovered = scale(fixture.combine, fixture.seeded.root, fixture.type, factor, identity, true);
      const auto written = scale(fixture.combine, fixture.seeded.root, fixture.type, factor, identity);
      ASSERT_TRUE(mlir::succeeded(recovered) && mlir::succeeded(written));
      const auto product = matmul(fixture.combine, fixture.seeded.root, fixture.type, identity, *recovered);
      ASSERT_TRUE(mlir::succeeded(product));
      for (const unsigned extra : {0U, 1U, 3U}) {
        SCOPED_TRACE(extra);
        const auto direct = prices.price(*recovered, {.extra = extra});
        const auto scaled = prices.price(*written, {.extra = extra});
        const auto composed = prices.price(*product, {.extra = extra});
        ASSERT_TRUE(direct && *direct && scaled && *scaled && composed && *composed);
        ASSERT_TRUE(prices.samePrice((**direct).price, (**composed).price));
        ASSERT_TRUE(prices.samePrice((**scaled).price, (**composed).price));
        EXPECT_TRUE(prices.compareAtRoot(**direct, **composed, Coordinate::content) < 0);
        EXPECT_TRUE(prices.compareAtRoot(**composed, **scaled, Coordinate::content) < 0);
      }
    }
  });
}

TEST(ExactSelectionCycleGrowthTest, ContractiveRingRequestsFollowTheEmittedRows) {
  for (const int divisor : {2, 3, 4}) {
    llvm::SmallVector<std::pair<std::size_t, std::uint64_t>> workBySize;
    llvm::SmallVector<std::pair<std::size_t, std::uint64_t>> workByInputFrontiers;
    for (const auto classes : std::array<std::size_t, 6>{2, 4, 6, 8, 10, 12}) {
      SCOPED_TRACE(classes);
      SCOPED_TRACE(divisor);
      ASSERT_NO_FATAL_FAILURE(withFixedOffers([&](FixedCycleOffers &fixture) {
        const auto factor = fixture.scaleTerm(1, divisor);
        ASSERT_TRUE(mlir::succeeded(factor));
        const auto gain = fixture.fraction(1, divisor);
        const auto factors = classes / 2;
        const auto amplitude = [&](std::size_t member) {
          return fixture.fraction(static_cast<int>(8 * factors + member), static_cast<int>(16 * factors));
        };
        auto &exact = fixture.exact;
        Plan plan{.stages = {}, .root = 0, .componentStepLimits = {cycleStepLimit(classes)}};
        llvm::SmallVector<CycleEntry> entries;
        for (std::size_t member = 0; member < factors; ++member) {
          const StageId first = plan.stages.size();
          const auto next = (member + 1) % factors;
          auto exit = fixture.stage();
          exit.operands = {first + 2};
          exit.offers.push_back(fixture.offer(exact.add(amplitude(member), fixture.number(1)), amplitude(member)));
          exit.component = 0;
          auto recursiveScale = fixture.stage();
          recursiveScale.operands = {first + 3};
          recursiveScale.component = 0;
          auto sum = fixture.stage();
          sum.op = Op::add;
          sum.operands = {first + 1, first + 4};
          sum.component = 0;
          auto remainder = fixture.stage();
          remainder.offers.push_back(fixture.offer(exact.sub(amplitude(member), exact.mul(gain, amplitude(next)))));
          plan.stages.push_back(std::move(exit));
          plan.stages.push_back(std::move(recursiveScale));
          plan.stages.push_back(std::move(sum));
          plan.stages.push_back(fixture.scale(*factor, 5 * next, 0));
          plan.stages.push_back(std::move(remainder));
          entries.push_back({.stage = first, .controls = {}});
          entries.push_back({.stage = first + 1, .controls = {}});
        }
        compiler::ExactSelectionWork work;
        const math::Names resolved;
        TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
        const auto readings = readSelection(plan, fixture.combine, fixture.seeded);
        ASSERT_TRUE(readings) << readings.error().message;
        const auto facts = analyzeCycles(prices, plan);
        ASSERT_TRUE(facts) << facts.error().message;
        const auto parts = selectCyclic(plan, fixture.combine, prices, compiler::ExactSelection::forward, false,
                                        entries, *facts, *readings, false);
        ASSERT_TRUE(parts) << parts.error().message;
        std::size_t emitted = 0;
        for (const auto &part : *parts) {
          // Alpha strictly decreases while ancillas grow on every turn.
          EXPECT_GE(part.size(), plan.componentStepLimits.front() / 2);
          emitted += part.size();
        }
        const auto path = plan.componentStepLimits.front();
        workBySize.emplace_back(path + emitted, work.states);
        workByInputFrontiers.emplace_back(plan.stages.size() + path + emitted + work.pairCapacity,
                                          work.prices + work.indexVisits);
      }));
    }
    checkWorkGrowth(workBySize, "requests", divisor);
    checkWorkGrowth(workByInputFrontiers, "index_and_pricing", divisor);
  }
}

TEST(ExactSelectionCycleGrowthTest, SeriesRejectsDominatedPairsBeforePricing) {
  for (const int divisor : {2, 3}) {
    llvm::SmallVector<std::pair<std::size_t, std::uint64_t>> workBySize;
    llvm::SmallVector<std::pair<std::size_t, std::uint64_t>> workByInputFrontiers;
    for (const auto components : std::array<std::size_t, 4>{1, 2, 3, 4}) {
      SCOPED_TRACE(components);
      SCOPED_TRACE(divisor);
      ASSERT_NO_FATAL_FAILURE(withFixedOffers([&](FixedCycleOffers &fixture) {
        const auto gain = fixture.scaleTerm(1, divisor);
        const auto twice = fixture.scaleTerm(2, 1);
        const auto throughTwice = fixture.scaleTerm(1, 2 * divisor);
        const auto rest = fixture.scaleTerm(divisor - 1, divisor);
        ASSERT_TRUE(mlir::succeeded(gain) && mlir::succeeded(twice) && mlir::succeeded(throughTwice) &&
                    mlir::succeeded(rest));
        auto &exact = fixture.exact;
        const auto amplitude = fixture.fraction(1, 2);
        const auto remainder = exact.mul(amplitude, fixture.fraction(divisor - 1, divisor));
        auto tightExit = fixture.stage();
        tightExit.offers.push_back(fixture.offer(remainder));
        Plan plan{.stages = {std::move(tightExit)}, .root = 0};
        for (std::size_t component = 0; component < components; ++component) {
          const auto first = plan.stages.size();
          const auto next = plan.root;
          plan.root = first;
          plan.componentStepLimits.push_back(cycleStepLimit(3));
          auto exit = fixture.stage();
          exit.component = component;
          exit.offers.push_back(fixture.offer(fixture.number(1), amplitude));
          exit.operands = {first + 3};
          auto recursiveScale = fixture.stage();
          recursiveScale.component = component;
          recursiveScale.operands = {first + 4, first + 6};
          auto doubled = fixture.stage();
          doubled.component = component;
          doubled.operands = {first + 5};
          auto sum = fixture.stage();
          sum.op = Op::add;
          sum.operands = {first + 1, component == 0 ? next : first + 7};
          sum.component = component;
          plan.stages.push_back(std::move(exit));
          plan.stages.push_back(std::move(recursiveScale));
          plan.stages.push_back(std::move(doubled));
          plan.stages.push_back(std::move(sum));
          plan.stages.push_back(fixture.scale(*gain, first, component));
          plan.stages.push_back(fixture.scale(*twice, first, component));
          plan.stages.push_back(fixture.scale(*throughTwice, first + 2, component));
          if (component != 0) {
            plan.stages.push_back(fixture.scale(*rest, next));
          }
        }
        compiler::ExactSelectionWork work;
        const math::Names resolved;
        TargetPricing prices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, work);
        const auto answer =
            select(plan, fixture.combine, fixture.seeded, prices, compiler::ExactSelection::forward, false);
        ASSERT_TRUE(answer) << answer.error().message;
        ASSERT_FALSE(answer->empty());
        const auto paths = components * cycleStepLimit(3);
        workBySize.emplace_back(plan.stages.size() + paths + answer->size(), work.states);
        workByInputFrontiers.emplace_back(plan.stages.size() + paths + answer->size() + work.pairCapacity,
                                          work.prices + work.indexVisits);
        if (components == 2) {
          EXPECT_GT(work.bounds, 0U);
          fixture.combine.boundSums = false;
          compiler::ExactSelectionWork unboundedWork;
          TargetPricing unboundedPrices(fixture.selector, fixture.combine, fixture.seeded, 0, resolved, unboundedWork);
          const auto unbounded =
              select(plan, fixture.combine, fixture.seeded, unboundedPrices, compiler::ExactSelection::forward, false);
          ASSERT_TRUE(unbounded) << unbounded.error().message;
          ASSERT_EQ(answer->size(), unbounded->size());
          for (const auto &[bounded, complete] : llvm::zip_equal(*answer, *unbounded)) {
            EXPECT_TRUE(prices.samePrice(bounded.price, complete.price));
            EXPECT_TRUE(prices.content().compare(*bounded.realization, *complete.realization) == 0);
          }
          EXPECT_EQ(unboundedWork.bounds, 0U);
          // There are no zero bypasses. Every eligible live pair is priced.
          EXPECT_EQ(unboundedWork.pairCapacity, unboundedWork.pairOffers);
        }
        if (components >= 3) {
          EXPECT_LT(work.prices, 2 * work.labels) << work.prices << " prices, " << work.labels << " retained labels";
        }
      }));
    }
    checkWorkGrowth(workBySize, "requests", divisor);
    checkWorkGrowth(workByInputFrontiers, "index_and_pricing", divisor);
  }
}

} // namespace
} // namespace marble::select::exact_selection
