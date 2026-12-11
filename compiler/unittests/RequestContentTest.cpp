#include "Entry/Compilation.h"
#include "Lower/Lower.h"
#include "Select/ExactSelection.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Simulate.h"
#include "llvm/ADT/ScopeExit.h"

#include <cmath>
#include <format>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

class OfferedCircuit final : public construct::Construction {
public:
  OfferedCircuit(std::string_view name, unsigned ancillas, unsigned workspace, bool flips = false)
      : name_(name), ancillas_(ancillas), workspace_(workspace), flips_(flips) {}

  [[nodiscard]] std::string_view name() const override { return name_; }

  mlir::LogicalResult lower(construct::LowerContext &context, const construct::Leaf &,
                            llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit>) const override {
    if (ancillas_ != 0) {
      context.builder.postselect(context.builder.alloc(ancillas_));
    }
    const auto temporary = context.builder.temporary(workspace_);
    if (flips_) {
      context.builder.x(in.front());
    }
    context.builder.free(temporary);
    return mlir::success();
  }

private:
  std::string_view name_;
  unsigned ancillas_;
  unsigned workspace_;
  bool flips_;
};

TEST(RequestContentTest, InteriorCoverPreservesTheResultingPrice) {
  const OfferedCircuit usesWorkspace("a", 0, 3);
  const OfferedCircuit keepsAncillas("z", 2, 1);
  const OfferedCircuit smallWorkspace("z", 0, 1);
  const OfferedCircuit flipWithWorkspace("b", 0, 3, true);

  for (const unsigned width : {1U, 2U, 3U, 4U}) {
    const unsigned size = 1U << width;
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(std::format(R"mlir(module {{
      marble.program "" {{
        %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["{0}"], ["{0}"]>
        %b = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : !marble.matrix<["{0}"], ["{0}"]>
        %s = marble.add %a, %b : (!marble.matrix<["{0}"], ["{0}"]>, !marble.matrix<["{0}"], ["{0}"]>)
             -> !marble.matrix<["{0}"], ["{0}"]>
        marble.return %s : !marble.matrix<["{0}"], ["{0}"]>
      }}
    }})mlir",
                                                size));
    ASSERT_TRUE(program) << compilation.collected();
    const auto seed = saturate::seed(*program, {});
    ASSERT_TRUE(mlir::succeeded(seed)) << compilation.collected();
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): succeeded(seed) is asserted just above
    auto &seeded = **seed;
    auto &queries = *seeded.queries;
    auto &terms = *seeded.terms;
    const auto written = terms.at(seeded.written);
    ASSERT_EQ(written.kind, normalize::Kind::add);
    seeded.graph = std::make_unique<saturate::EGraph>(terms);
    seeded.root = seeded.graph->add(seeded.written, {});
    const auto components = seeded.graph->components();
    ASSERT_EQ(components.size(), 3U);
    ASSERT_TRUE(llvm::all_of(components, [](const auto &component) { return component.size() == 1; }));

    math::ExactExprs exact(queries.context(), queries.formulas());
    const compile::TargetSet targets({math::Names{}}, {});
    const std::set<std::string, std::less<>> logParams;
    construct::MatchContext match{
        .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
    auto *context = program->getContext();
    context->getOrLoadDialect<circuit::CircuitDialect>();
    auto &dialect = MarbleDialect::of(context);
    dialect.setExact(&exact);
    const auto resetExact = llvm::scope_exit([&] { dialect.setExact(nullptr); });
    auto builder = mlir::OpBuilder::atBlockEnd(program->getOperation()->getParentOfType<mlir::ModuleOp>().getBody());
    for (const std::string_view modelName : {"t+r", "t@1/100", "clifford+t@1/100"}) {
      SCOPED_TRACE(::testing::Message() << size << ' ' << modelName);
      const auto model = CostModel::parse(modelName);
      ASSERT_TRUE(model);
      Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = *model};
      Selector selector(seeded, combine, match, targets);
      const auto plan = buildPlan(selector, seeded);
      ASSERT_TRUE(mlir::succeeded(plan));
      // NOLINTBEGIN(bugprone-unchecked-optional-access): succeeded(plan) is asserted just above
      const auto &root = plan->stages[plan->root];
      ASSERT_EQ(root.operands.size(), 1U);
      const auto &sum = plan->stages[root.operands.front()];
      ASSERT_EQ(sum.op, Op::add);
      const auto &left = plan->stages[sum.operands.front()];
      const auto &right = plan->stages[sum.operands.back()];
      // NOLINTEND(bugprone-unchecked-optional-access)
      const auto number = [&](unsigned value) { return exact.number(math::Rational(value)); };
      const auto make = [&](const Stage &stage, normalize::TermId term, const OfferedCircuit &construction,
                            unsigned ancillas, unsigned workspace, bool flips = false) {
        Inventory inventory{.width = number(width), .ancillas = number(ancillas), .temporaries = number(workspace)};
        if (flips) {
          inventory.groups.push_back({.kind = GateKind::x, .count = number(1)});
        }
        return leaf(combine, stage.cls, term, stage.type,
                    {.construction = &construction,
                     .alpha = number(1),
                     .inventory = std::move(inventory),
                     .countClaim = ExactCount{}});
      };
      const auto wide = make(left, written.operands.front(), usesWorkspace, 0, 3);
      const auto kept = make(left, written.operands.front(), keepsAncillas, 2, 1);
      const auto small = make(left, written.operands.front(), smallWorkspace, 0, 1);
      const auto flip = make(right, written.operands.back(), flipWithWorkspace, 0, 3, true);
      ASSERT_TRUE(mlir::succeeded(selector.values(wide)));
      compiler::ExactSelectionWork work;
      const math::Names resolved;
      TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
      math::OpenIntegers counts(exact);
      const auto isLadderTie = [&](const Label &first, const Label &second) {
        return everySelectionRung([&]<SelectionRung rung>() {
          if constexpr (rung.coordinate != Coordinate::content && rung.role != RungRole::objective) {
            return pricing.compareAtRoot(first, second, rung.coordinate) == 0;
          }
          return true;
        });
      };
      const auto checkWritten = [&](const Label &label, bool joined, unsigned matrixSize, bool tensor) {
        std::optional<std::string> declined;
        math::MeterAllowance allowance(math::ScopeKind::circuit);
        auto circuit = lower::lower(
            builder, terms.here(), "request_content_test", exact, queries, resolved, *label.realization, allowance,
            [](circuit::CircuitBuilder &) { return mlir::success(); }, declined);
        ASSERT_TRUE(mlir::succeeded(circuit)) << compilation.collected();
        ASSERT_FALSE(declined);
        const auto actual = circuit::count(*circuit);
        ASSERT_EQ(counts.text(label.price.qubits), std::to_string(actual.qubits));
        ASSERT_EQ(counts.text(label.price.gates), std::to_string(actual.gates));
        ASSERT_EQ(counts.text(label.price.t), std::to_string(actual.t));
        ASSERT_EQ(counts.text(label.price.r), std::to_string(actual.r));
        const auto block = circuit::simulate(*circuit);
        ASSERT_TRUE(block) << block.error();
        ASSERT_EQ(block->rows, matrixSize);
        ASSERT_EQ(block->cols, matrixSize);
        for (unsigned row = 0; row < matrixSize; ++row) {
          for (unsigned col = 0; col < matrixSize; ++col) {
            const double expected = joined ? static_cast<double>(row == (col ^ 1U)) : static_cast<double>(row == col);
            const double value =
                label.realization->op == Op::add ? static_cast<double>(row == col) + expected : expected;
            const double alpha = label.realization->op == Op::add ? 2.0 : 1.0;
            ASSERT_LT(std::abs(alpha * block->at(row, col) - value), 1e-9) << tensor;
          }
        }
        (*circuit).erase();
      };

      const auto wideAlone = pricing.price(wide, {});
      const auto keptAlone = pricing.price(kept, {});
      ASSERT_TRUE(wideAlone && *wideAlone && keptAlone && *keptAlone);
      // NOLINTBEGIN(bugprone-unchecked-optional-access): each read below follows the ASSERT_TRUE that checks it
      ASSERT_TRUE(isLadderTie(**wideAlone, **keptAlone));
      ASSERT_NE((**wideAlone).price.peak, (**keptAlone).price.peak);
      ASSERT_NE((**wideAlone).price.ancillas, (**keptAlone).price.ancillas);
      ASSERT_TRUE(pricing.content().compare(*wide, *kept) < 0);
      ASSERT_TRUE(pricing.covers(**wideAlone, **keptAlone, true, false));
      ASSERT_FALSE(pricing.covers(**keptAlone, **wideAlone, true, false));
      if (modelName == "t+r") {
        checkWritten(**wideAlone, false, size, false);
        checkWritten(**keptAlone, false, size, false);
      }

      for (const auto op : {Op::add, Op::matmul, Op::kron}) {
        SCOPED_TRACE(static_cast<int>(op));
        const MatrixType type = joinType(left.type, right.type, op);
        const Stage stage{.cls = sum.cls, .type = type, .op = op, .operands = sum.operands};
        const auto useSetting = controlsOf(stage, 0, {});
        const auto pricedWide = pricing.price(wide, useSetting);
        const auto pricedSmall = pricing.price(small, useSetting);
        ASSERT_TRUE(pricedWide && *pricedWide && pricedSmall && *pricedSmall);
        const Price &a = (**pricedWide).price;
        const Price &b = (**pricedSmall).price;
        ASSERT_TRUE(pricing.compare(b.peak, a.peak) < 0);
        ASSERT_EQ(b.width, a.width);
        ASSERT_EQ(b.ancillas, a.ancillas);
        ASSERT_EQ(b.alpha, a.alpha);
        ASSERT_EQ(b.cost, a.cost);
        ASSERT_EQ(b.gates, a.gates);
        ASSERT_EQ(b.t, a.t);
        ASSERT_EQ(b.r, a.r);
        ASSERT_EQ(b.cliffords, a.cliffords);
        ASSERT_EQ(b.efficient, a.efficient);
        ASSERT_EQ(b.countsAreExact, a.countsAreExact);
        ASSERT_EQ(b.positive, a.positive);
        ASSERT_EQ(b.zero, a.zero);
        ASSERT_EQ(b.alphaIsOpen, a.alphaIsOpen);

        // A lower peak covers inside the request even where the parent's peak erases it.
        ASSERT_TRUE(pricing.covers(**pricedSmall, **pricedWide, false, false));
        ASSERT_FALSE(pricing.covers(**pricedWide, **pricedSmall, false, false));
        const auto wholeWithWide = assemble(combine, seeded, stage, {wide, flip});
        const auto wholeWithSmall = assemble(combine, seeded, stage, {small, flip});
        ASSERT_TRUE(mlir::succeeded(wholeWithWide) && mlir::succeeded(wholeWithSmall));
        const auto first = pricing.price(*wholeWithWide, {});
        const auto second = pricing.price(*wholeWithSmall, {});
        ASSERT_TRUE(first && *first && second && *second);
        ASSERT_TRUE(isLadderTie(**first, **second));
        for (const auto coordinate : {&Price::width, &Price::ancillas, &Price::peak, &Price::r, &Price::cost}) {
          ASSERT_EQ((**first).price.*coordinate, (**second).price.*coordinate);
        }
        ASSERT_TRUE(pricing.covers(**first, **second, true, false));
        ASSERT_FALSE(pricing.covers(**second, **first, true, false));
        if (modelName == "t+r" && (op != Op::kron || width <= 2)) {
          const unsigned outputSize = op == Op::kron ? size * size : size;
          checkWritten(**first, true, outputSize, op == Op::kron);
          checkWritten(**second, true, outputSize, op == Op::kron);
        }

        for (const auto order : {compiler::ExactSelection::forward, compiler::ExactSelection::reverse,
                                 compiler::ExactSelection::shuffle}) {
          auto alternative = *plan;
          auto &whole = alternative.stages[alternative.root];
          whole.type = type;
          alternative.stages[whole.operands.front()] = stage;
          alternative.stages[stage.operands.front()].offers.assign({wide, small});
          alternative.stages[stage.operands.back()].offers.assign({flip});
          const auto selected = select(alternative, combine, seeded, pricing, order, false);
          ASSERT_TRUE(selected && selected->size() == 1U);
          EXPECT_TRUE(pricing.samePrice(selected->front().price, (**first).price));

          // Removing the locally covered offer may change content while keeping the whole price.
          alternative.stages[stage.operands.front()].offers.assign({small});
          const auto pruned = select(alternative, combine, seeded, pricing, order, false);
          ASSERT_TRUE(pruned && pruned->size() == 1U);
          ASSERT_EQ(pruned->front().realization->parts[0], small);
          EXPECT_TRUE(pricing.samePrice(pruned->front().price, (**first).price));
          EXPECT_FALSE(pricing.covers(pruned->front(), **first, true, false));
        }
      }
      EXPECT_NE((**wideAlone).price.peak, (**keptAlone).price.peak);
      // NOLINTEND(bugprone-unchecked-optional-access)
    }
  }
}

} // namespace
} // namespace marble::select::exact_selection
