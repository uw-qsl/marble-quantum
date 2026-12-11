#include "ExactSelectionFixedOffers.h"

namespace marble::select::exact_selection {
namespace {

// A leaf of α `alpha` with T `t` and a data register `width` wide: at one α, more T and a narrower register trade off.
RealizationRef tradeoffLeaf(FixedCycleOffers &f, int alpha, int t, int width) {
  Inventory inventory{.width = f.number(width), .ancillas = f.number(0), .temporaries = f.number(0)};
  inventory.groups.push_back({.kind = GateKind::t, .count = f.number(t)});
  return leaf(f.combine, f.seeded.root, f.seeded.written, f.type,
              {.construction = &f.construction,
               .alpha = f.number(alpha),
               .inventory = std::move(inventory),
               .countClaim = ExactCount{}});
}

// Each frontier row is a sum of a leaf with itself, the row and its leaf both encodings of one cyclic class, so every
// row holds one repeated occurrence. A turn of it gives 2 + (2 - 1) = 3, no less than the least α held (2): no turn
// improves, and the report says nothing. The rows tie on α and trade T against register width, so none covers another.
// Each repeated occurrence is ruled out by one comparison with the least α held: the comparisons are linear in the
// rows.
TEST(CycleReportGrowthTest, AnOccurrenceThatCannotImproveIsRuledOutByTheLeastAlpha) {
  withFixedOffers([](FixedCycleOffers &f) {
    std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
    for (const int rows : {16, 32, 64, 128, 256}) {
      compiler::ExactSelectionWork work;
      const math::Names resolved;
      TargetPricing prices(f.selector, f.combine, f.seeded, 0, resolved, work);
      std::vector<Label> frontier;
      for (int k = 0; k < rows; ++k) {
        const auto part = tradeoffLeaf(f, 1, k, 1 + rows - k);
        const auto row = lcuWithBothOperands(f.combine, f.seeded.root, f.type, part, part);
        prices.noteCycleClass(*part, f.seeded.root);
        prices.noteCycleClass(*row, f.seeded.root);
        auto priced = prices.price(row, {});
        ASSERT_TRUE(priced && *priced);
        frontier.push_back(**priced);
      }
      compiler::ExactSelectionTarget out;
      auto result = prices.publish(frontier, frontier, out);
      ASSERT_TRUE(result) << result.error().message;
      EXPECT_EQ(out.headlines.front().alpha, "2");
      EXPECT_FALSE(out.alphaInterval.has_value()) << rows;
      measurements.emplace_back(static_cast<std::size_t>(rows), work.cycleComparisons);
    }
    checkWorkGrowth(measurements, "cycle report comparisons", 1);
  });
}

// A left-associated product of n leaves, each built by a fallback (n distinct ones, not efficient: T grows with N):
// each join carries the fact that a fallback lies below it in constant work, so carrying them through the whole product
// is linear in n, while every one stays below the product (it is not efficient).
TEST(FallbackCarryGrowthTest, AProductOfDistinctFallbacksCarriesThemInLinearWork) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  compiler::detail::Compilation compilation(math::Budget{});
  const auto program = compilation.read(R"mlir(module {
    marble.program "N >= 2" {
      %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
      marble.return %0 : !marble.matrix<["N"], ["N"]>
    }
  })mlir");
  ASSERT_TRUE(program) << program.error();
  auto seeds = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seeds));
  saturate::Seeded &seeded = **seeds;
  math::ExactExprs exact(seeded.queries->context(), seeded.queries->formulas());
  const std::set<std::string, std::less<>> logarithmic;
  Combine combine{.exact = exact, .queries = *seeded.queries, .logParams = logarithmic};
  const MatrixType type = seeded.terms->at(seeded.written).type;
  const auto extents = seeded.queries->extents(type.getRows());
  ASSERT_TRUE(mlir::succeeded(extents) && extents->size() == 1);
  const math::XId size = exact.size(extents->front());
  const PositiveScalarOffer construction;
  std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
  for (const int factors : {16, 32, 64, 128, 256}) {
    const auto before = combine.fallbackWork;
    RealizationRef product;
    std::vector<const Realization *> leaves;
    for (int k = 0; k < factors; ++k) {
      Inventory inventory{.width = exact.number(math::Rational(1)),
                          .ancillas = exact.number(math::Rational(0)),
                          .temporaries = exact.number(math::Rational(0))};
      inventory.groups.push_back({.kind = GateKind::t, .count = exact.add(size, exact.number(math::Rational(k)))});
      const auto made = leaf(combine, seeded.root, seeded.written, type,
                             {.construction = &construction,
                              .alpha = exact.number(math::Rational(1)),
                              .inventory = std::move(inventory),
                              .fallback = true,
                              .countClaim = ExactCount{}});
      ASSERT_FALSE(made->efficient);
      leaves.push_back(made.get());
      if (!product) {
        product = made;
        continue;
      }
      const auto joined = matmul(combine, seeded.root, type, product, made);
      ASSERT_TRUE(mlir::succeeded(joined));
      product = *joined;
    }
    EXPECT_FALSE(product->efficient);
    // The report names each fallback leaf once, from the left.
    std::uint64_t walked = 0;
    EXPECT_EQ(fallbacksOf(*product, &walked), leaves);
    measurements.emplace_back(static_cast<std::size_t>(factors), combine.fallbackWork - before + walked);
  }
  checkWorkGrowth(measurements, "fallback carry and report", 1);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::select::exact_selection
