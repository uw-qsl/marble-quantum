#include "Entry/Compilation.h"
#include "Select/ExactSelectionBounds.h"

#include <array>
#include <cmath>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

class IdentityOffer final : public construct::Construction {
public:
  [[nodiscard]] std::string_view name() const override { return "generated identity"; }

  mlir::LogicalResult lower(construct::LowerContext &, const construct::Leaf &, llvm::ArrayRef<circuit::Qubit>,
                            llvm::ArrayRef<circuit::Qubit>) const override {
    return mlir::success();
  }
};

class IdentityWithPhases final : public construct::Construction {
public:
  [[nodiscard]] std::string_view name() const override { return "identity with phases"; }

  mlir::LogicalResult lower(construct::LowerContext &context, const construct::Leaf &,
                            llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit>) const override {
    auto &exact = context.exact;
    const auto angle = exact.mul(exact.number(*math::Rational::fraction(1, 4)), exact.pi());
    context.builder.phase(in.front(), angle);
    context.builder.phase(in.front(), exact.neg(angle));
    return mlir::success();
  }
};

constexpr std::array sizes{16U, 32U, 64U, 128U, 256U};
void expectLinear(llvm::ArrayRef<std::uint64_t> counted) {
  ASSERT_EQ(counted.size(), sizes.size());
  const auto half = counted.size() / 2;
  ASSERT_GT(counted[half], 0U);
  const auto growth = static_cast<double>(counted.back()) / static_cast<double>(counted[half]);
  const auto input = static_cast<double>(sizes.back()) / static_cast<double>(sizes[half]);
  EXPECT_LE(std::log2(growth) / std::log2(input), 1.1) << counted[half] << " to " << counted.back();
}

TEST(SelectorGrowthTest, SharedProductAndEqualPriceWays) {
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(R"mlir(module {
    marble.program "" {
      %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
      marble.return %id : !marble.matrix<["2"], ["2"]>
    }
  })mlir");
  ASSERT_TRUE(program);
  auto seed = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seed));
  auto &seeded = **seed;
  auto &queries = *seeded.queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const math::XId zero = exact.number(math::Rational(0));
  const math::XId one = exact.number(math::Rational(1));
  const compile::TargetSet targets({math::Names{}}, {});
  const std::set<std::string, std::less<>> logarithmic;
  const CostModel model;
  Combine combine{.exact = exact, .queries = queries, .logParams = logarithmic, .model = model};
  construct::MatchContext match{
      .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
  Selector selector(seeded, combine, match, targets);
  const MatrixType type = seeded.terms->at(seeded.written).type;
  const IdentityOffer identity;
  const IdentityWithPhases phases;
  const auto makeIdentity = [&](std::string detail) {
    return leaf(combine, seeded.root, seeded.written, type,
                {.construction = &identity,
                 .alpha = one,
                 .inventory = {.width = one, .ancillas = zero, .temporaries = zero},
                 .detail = std::move(detail),
                 .countClaim = ExactCount{}});
  };
  const auto offered = makeIdentity("identity factor");
  const auto dominated =
      leaf(combine, seeded.root, seeded.written, type,
           {.construction = &phases,
            .alpha = one,
            .inventory = {.groups = {{.kind = GateKind::t, .count = exact.number(math::Rational(2))}},
                          .width = one,
                          .ancillas = zero,
                          .temporaries = zero},
            .countClaim = ExactCount{}});
  ASSERT_TRUE(mlir::succeeded(selector.values(offered)));
  const auto foundId = static_cast<std::uint32_t>(exact.size());
  const math::Names resolved{.found = {{foundId, one}}};
  const math::Names unbound;

  llvm::SmallVector<std::uint64_t> wayLookups;
  llvm::SmallVector<std::uint64_t> useSources;
  std::array<llvm::SmallVector<std::uint64_t>, 2> useCompletions;
  llvm::SmallVector<std::uint64_t> tallyCompositions;
  llvm::SmallVector<std::uint64_t> controlRequests;
  for (const unsigned size : sizes) {
    SCOPED_TRACE(size);
    compiler::ExactSelectionWork wayWork;
    TargetPricing wayPricing(selector, combine, seeded, 0, unbound, wayWork);
    Plan alternatives{.stages = {{.cls = seeded.root, .type = type}}, .root = 0};
    for (unsigned candidate = 0; candidate < size; ++candidate) {
      alternatives.stages.front().offers.push_back(makeIdentity(std::to_string(candidate)));
    }
    const auto kept = select(alternatives, combine, seeded, wayPricing, compiler::ExactSelection::forward, false);
    ASSERT_TRUE(kept) << kept.error().message;
    ASSERT_EQ(kept->size(), 1U);
    EXPECT_EQ(kept->front().realization->leaf->detail, "0");
    wayLookups.push_back(wayWork.wayLookups);

    for (const bool repeatsDominatedFactor : {false, true}) {
      compiler::ExactSelectionWork useWork;
      TargetPricing usePricing(selector, combine, seeded, 0, unbound, useWork);
      Plan product{.stages = {{.cls = seeded.root, .type = type, .offers = {offered}}}, .root = 0};
      if (!repeatsDominatedFactor) {
        product.stages.push_back({.cls = seeded.root, .type = type, .offers = {offered}});
      }
      const StageId tested = product.stages.size() - 1;
      product.stages[tested].offers.push_back(dominated);
      StageId prefix = tested;
      for (unsigned factor = 0; factor < size; ++factor) {
        const auto parent = product.stages.size();
        product.stages.push_back({.cls = seeded.root, .type = type, .op = Op::matmul, .operands = {prefix, 0}});
        prefix = parent;
      }
      Stage root{.cls = seeded.root, .type = type};
      for (unsigned asker = 0; asker < size; ++asker) {
        root.operands.push_back(product.stages.size());
        product.stages.push_back({.cls = seeded.root, .type = type, .operands = {prefix}});
      }
      product.root = product.stages.size();
      product.stages.push_back(std::move(root));
      const auto inspect = [&](llvm::ArrayRef<OptionRequest> requests, llvm::ArrayRef<RequestId>) {
        const auto factor = llvm::find_if(requests, [&](const OptionRequest &r) { return r.stage == tested; });
        ASSERT_NE(factor, requests.end());
        ASSERT_TRUE(factor->live);
        ASSERT_EQ(factor->options.size(), 2U);
        ASSERT_EQ(factor->index->kept().size(), 1U);
      };
      const auto answer = selectWithControls(product, combine, seeded, usePricing, compiler::ExactSelection::forward,
                                             false, {}, inspect);
      ASSERT_TRUE(answer) << answer.error().message;
      ASSERT_EQ(answer->size(), 1U);
      EXPECT_EQ(answer->front().price.alpha, one);
      if (repeatsDominatedFactor) {
        useSources.push_back(useWork.useSources);
      }
      useCompletions[repeatsDominatedFactor].push_back(useWork.useCompletions);
    }

    compiler::ExactSelectionWork controlWork;
    TargetPricing controlPricing(selector, combine, seeded, 0, unbound, controlWork);
    Plan controlPlan{.stages = {{.cls = seeded.root, .type = type, .offers = {offered}}}, .root = 0};
    StageId body = 0;
    for (unsigned factor = 0; factor < size; ++factor) {
      const StageId parent = controlPlan.stages.size();
      controlPlan.stages.push_back({.cls = seeded.root, .type = type, .op = Op::matmul, .operands = {body, 0}});
      body = parent;
    }
    StageId sum = 0;
    for (unsigned level = 0; level < size; ++level) {
      // Each level puts the same gate-free product under one more control.
      const StageId parent = controlPlan.stages.size();
      controlPlan.stages.push_back({.cls = seeded.root, .type = type, .op = Op::add, .operands = {body, sum}});
      sum = parent;
    }
    controlPlan.root = sum;
    const auto controlAnswer =
        select(controlPlan, combine, seeded, controlPricing, compiler::ExactSelection::forward, false);
    ASSERT_TRUE(controlAnswer) << controlAnswer.error().message;
    ASSERT_EQ(controlAnswer->size(), 1U);
    const auto scale = exact.number(math::Rational(static_cast<std::int64_t>(size) + 1));
    EXPECT_EQ(controlAnswer->front().price.alpha, scale);
    controlRequests.push_back(controlWork.states);

    compiler::ExactSelectionWork tallyWork;
    TargetPricing pricing(selector, combine, seeded, 0, resolved, tallyWork);
    auto prefix = offered;
    for (unsigned factor = 0; factor < size; ++factor) {
      auto joined = matmul(combine, seeded.root, type, prefix, offered);
      ASSERT_TRUE(mlir::succeeded(joined));
      prefix = *std::move(joined);
      const auto price = pricing.price(prefix, {});
      ASSERT_TRUE(price && *price);
      EXPECT_EQ((**price).price.alpha, one);
    }
    tallyCompositions.push_back(tallyWork.resolvedTallies);
  }
  expectLinear(wayLookups);
  expectLinear(useSources);
  for (const auto &completions : useCompletions) {
    expectLinear(completions);
  }
  expectLinear(tallyCompositions);
  expectLinear(controlRequests);
  RecordProperty("control_requests_at_64", std::to_string(controlRequests[2]));
  RecordProperty("control_requests_at_256", std::to_string(controlRequests.back()));
}

} // namespace
} // namespace marble::select::exact_selection
