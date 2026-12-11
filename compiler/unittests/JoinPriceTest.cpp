#include "Entry/Compilation.h"
#include "Select/ExactSelection.h"

#include <gtest/gtest.h>

#include <array>

#include "marble/math/Formula.h"

namespace marble::select::exact_selection {
namespace {

class OfferConstruction final : public construct::Construction {
public:
  [[nodiscard]] std::string_view name() const override { return "test offer"; }
  mlir::LogicalResult lower(construct::LowerContext &, const construct::Leaf &, llvm::ArrayRef<circuit::Qubit>,
                            llvm::ArrayRef<circuit::Qubit>) const override {
    return mlir::failure();
  }
};

void expectSamePrice(TargetPricing &pricing, const Price &joined, const Price &walked) {
  EXPECT_EQ(pricing.compare(joined.alpha, walked.alpha), std::partial_ordering::equivalent);
  for (const auto coordinate : {&Price::cost, &Price::t, &Price::r, &Price::cliffords, &Price::gates, &Price::width,
                                &Price::ancillas, &Price::peak, &Price::qubits}) {
    EXPECT_EQ(pricing.compare(joined.*coordinate, walked.*coordinate), std::partial_ordering::equivalent);
  }
  EXPECT_EQ(joined.efficient, walked.efficient);
  EXPECT_EQ(joined.countsAreExact, walked.countsAreExact);
  EXPECT_EQ(joined.zero, walked.zero);
  EXPECT_EQ(joined.positive, walked.positive);
  EXPECT_EQ(joined.alphaIsOpen, walked.alphaIsOpen);
}

TEST(JoinPriceTest, OperandPricesAgreeWithTheWalkAtEachSetting) {
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(R"mlir(module {
    marble.program "N >= 2" {
      %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
      marble.return %id : !marble.matrix<["N"], ["N"]>
    }
  })mlir");
  ASSERT_TRUE(program);
  const auto seeded = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seeded));
  auto &queries = *(*seeded)->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const compile::TargetSet targets({{.params = {{"N", math::Integer(2)}}}, {.params = {{"N", math::Integer(3)}}}}, {});
  const std::set<std::string, std::less<>> logParams;
  construct::MatchContext match{
      .queries = queries, .build = *(*seeded)->build, .exact = exact, .fixed = targets.fixedNames()};
  const OfferConstruction construction;
  const auto formula = [&](std::string_view text) { return math::parse_formula(queries.formulas(), text); };
  const auto narrowSize = formula("N");
  const auto wideSize = formula("2^4");
  const auto factor = formula("-2");
  const auto condition = formula("N-2");
  ASSERT_TRUE(narrowSize && wideSize && factor && condition);
  auto *context = program->getContext();
  const auto narrow = ShapeType::get(context, {*narrowSize});
  const auto wide = ShapeType::get(context, {*wideSize});
  const auto square = MatrixType::get(context, wide, wide);
  const auto intoNarrow = MatrixType::get(context, narrow, wide);
  const auto outOfNarrow = MatrixType::get(context, wide, narrow);
  const auto tensor = joinType(intoNarrow, outOfNarrow, Op::kron);
  const auto familyType = MatrixType::get(context, concat(narrow, wide), concat(narrow, wide));

  for (const std::string_view modelName : {"t+r", "t@1/100", "clifford+t@1/100"}) {
    const auto model = CostModel::parse(modelName);
    ASSERT_TRUE(model);
    Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = *model};
    Selector selector(**seeded, combine, match, targets);
    const auto number = [&](int n) { return exact.number(math::Rational(n)); };
    const auto makeOffer = [&](MatrixType type, math::XId alpha, int variation) {
      const auto gate = variation == 0 ? GateKind::h : GateKind::t;
      const auto gateCount = variation == 0 ? number(1) : exact.scalar(*narrowSize);
      const Inventory inventory{.groups = {{.kind = gate, .count = gateCount},
                                           {.kind = GateKind::x, .count = number(1), .tolerant = true},
                                           {.kind = GateKind::x,
                                            .count = number(1 + variation),
                                            .cancels = true,
                                            .occurs = variation == 0 ? GatePresence::withoutOutsideControls
                                                                     : GatePresence::withOutsideControls,
                                            .keepsQubit = true}},
                                .width = number(5 + variation),
                                .ancillas = number(variation),
                                .temporaries = number(2 - variation)};
      const auto cls = (*seeded)->root;
      const auto piece = (*seeded)->graph->node((*seeded)->graph->nodes(cls).front()).term;
      return leaf(combine, cls, piece, type,
                  {.construction = &construction,
                   .alpha = alpha,
                   .inventory = inventory,
                   .countClaim = variation == 0 ? CountClaim(ExactCount{})
                                                : CountClaim(ExactCountWhere{{exact.scalar(*condition)}})});
    };

    // Equal, T-angle, and generic branch ratios, plus an operand that is zero at one target.
    const math::XId halfRoot = exact.quotient(exact.sqrt(number(2)), number(2));
    const std::array alphaPairs{std::pair(number(1), number(1)),
                                std::pair(exact.add(number(1), halfRoot), exact.sub(number(1), halfRoot)),
                                std::pair(number(1), number(3)), std::pair(number(1), exact.scalar(*condition))};
    for (const auto &[leftAlpha, rightAlpha] : alphaPairs) {
      const auto left = makeOffer(square, leftAlpha, 0);
      const auto right = makeOffer(square, rightAlpha, 1);
      ASSERT_TRUE(left->efficient);
      ASSERT_FALSE(right->efficient);
      // Initialize the selector's per-size inventory readings via the ordinary pricing entry point.
      ASSERT_TRUE(mlir::succeeded(selector.values(left)));
      const auto rectangularLeft = makeOffer(outOfNarrow, leftAlpha, 0);
      const auto rectangularRight = makeOffer(intoNarrow, rightAlpha, 1);
      const auto makeJoins = [&]() -> std::array<mlir::FailureOr<RealizationRef>, 7> {
        const auto cls = (*seeded)->root;
        return {lcuWithBothOperands(combine, cls, square, left, right),
                lcuWithBothOperands(combine, cls, intoNarrow, rectangularRight, rectangularRight),
                matmul(combine, cls, square, rectangularLeft, rectangularRight),
                kron(combine, cls, tensor, {rectangularRight, rectangularLeft}),
                family(combine, cls, square, true, "i", narrow, left),
                family(combine, cls, familyType, false, "i", narrow, right),
                scale(combine, cls, square, *factor, right)};
      };
      const auto walkJoins = makeJoins();
      const auto labelJoins = makeJoins();
      for (std::size_t target = 0; target < targets.size(); ++target) {
        compiler::ExactSelectionWork work;
        const math::Names resolved;
        TargetPricing pricing(selector, combine, **seeded, target, resolved, work);
        for (const auto [walkJoin, labelJoin] : llvm::zip_equal(walkJoins, labelJoins)) {
          ASSERT_TRUE(mlir::succeeded(walkJoin) && mlir::succeeded(labelJoin));
          const auto &join = *labelJoin;
          for (const unsigned extra : {0U, 1U, 2U, 3U}) {
            for (unsigned branches = 0; branches <= extra; ++branches) {
              const Controls setting{.extra = extra, .branches = branches};
              const Stage stage{.cls = join->cls, .type = join->type, .op = join->op};
              SCOPED_TRACE(::testing::Message() << modelName << ", op " << static_cast<int>(join->op) << ", controls "
                                                << extra << ", branches " << branches << ", target " << target);
              llvm::SmallVector<Label, 2> operands;
              for (const auto [index, part] : llvm::enumerate(join->parts)) {
                auto label = pricing.price(part, controlsOf(stage, index, setting));
                ASSERT_TRUE(label && label->has_value());
                operands.push_back(std::move(**label));
              }
              // Walk a separately assembled realization so the join cannot use its cached price.
              const auto walked = pricing.price(*walkJoin, setting);
              ASSERT_TRUE(walked && walked->has_value());
              llvm::SmallVector<const Price *, 2> parts;
              for (const Label &label : operands) {
                parts.push_back(&label.price);
              }
              const auto composed = pricing.pricePair(*join, parts, setting);
              ASSERT_TRUE(composed);
              expectSamePrice(pricing, *composed, (**walked).price);
            }
          }
        }
      }
    }
  }
}

} // namespace
} // namespace marble::select::exact_selection
