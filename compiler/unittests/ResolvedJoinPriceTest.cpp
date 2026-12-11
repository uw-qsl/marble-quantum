#include "Entry/Compilation.h"
#include "Lower/Lower.h"
#include "Select/ExactSelectionBounds.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Passes.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Circuit/Simulate.h"
#include "llvm/ADT/ScopeExit.h"

#include <bit>
#include <cmath>
#include <format>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

class MatrixOffer final : public construct::Construction {
public:
  MatrixOffer(std::string_view name, bool flip) : name_(name), flip_(flip) {}
  [[nodiscard]] std::string_view name() const override { return name_; }

  mlir::LogicalResult lower(construct::LowerContext &context, const construct::Leaf &,
                            llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit>) const override {
    if (flip_) {
      context.builder.x(in.front());
    }
    return mlir::success();
  }

private:
  std::string_view name_;
  bool flip_;
};

TEST(ResolvedJoinPriceTest, ReplacingAnEqualPriceWayPreservesTheConsumersPrice) {
  const MatrixOffer discovered("a", false);
  const MatrixOffer explicitOffer("z", false);
  const MatrixOffer flip("x", true);
  for (const int size : {2, 4, 8, 16}) {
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
    auto seed = saturate::seed(*program, {});
    ASSERT_TRUE(mlir::succeeded(seed)) << compilation.collected();
    auto &seeded = **seed;
    auto &queries = *seeded.queries;
    auto &terms = *seeded.terms;
    const auto sum = terms.at(seeded.written);
    ASSERT_EQ(sum.kind, normalize::Kind::add);
    ASSERT_EQ(sum.operands.size(), 2U);
    seeded.graph = std::make_unique<saturate::EGraph>(terms);
    seeded.root = seeded.graph->add(seeded.written, {});
    const auto components = seeded.graph->components();
    ASSERT_TRUE(llvm::all_of(components, [](const auto &component) { return component.size() == 1; }));

    math::ExactExprs exact(queries.context(), queries.formulas());
    const compile::TargetSet targets({math::Names{}}, {});
    const auto number = [&](int n) { return exact.number(math::Rational(n)); };
    const auto foundId = static_cast<std::uint32_t>(exact.size());
    const math::XId found = exact.found(foundId);
    const math::Names resolved{.found = {{foundId, number(1)}}};
    const auto width = number(std::bit_width(static_cast<unsigned>(size)) - 1);
    const std::set<std::string, std::less<>> logParams;
    construct::MatchContext matching{
        .queries = queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
    for (const std::string_view modelName : {"t+r", "t@1/100", "clifford+t@1/100"}) {
      const auto model = CostModel::parse(modelName);
      ASSERT_TRUE(model);
      Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = *model};
      Selector selector(seeded, combine, matching, targets);
      auto plan = buildPlan(selector, seeded);
      ASSERT_TRUE(mlir::succeeded(plan));
      auto &root = plan->stages[plan->root];
      ASSERT_EQ(root.operands.size(), 1U);
      const auto &stage = plan->stages[root.operands.front()];
      ASSERT_EQ(stage.op, Op::add);
      const auto &left = plan->stages[stage.operands.front()];
      const auto &right = plan->stages[stage.operands.back()];
      const auto make = [&](const Stage &operand, normalize::TermId term, const MatrixOffer &construction,
                            math::XId alpha, bool writesFlip) {
        Inventory inventory{.width = width, .ancillas = number(0), .temporaries = number(0)};
        if (writesFlip) {
          inventory.groups.push_back({.kind = GateKind::x, .count = number(1)});
        }
        return leaf(combine, operand.cls, term, operand.type,
                    {.construction = &construction,
                     .alpha = alpha,
                     .inventory = std::move(inventory),
                     .countClaim = ExactCount{}});
      };
      const auto discoveredPart = make(left, sum.operands.front(), discovered, found, false);
      const auto explicitPart = make(left, sum.operands.front(), explicitOffer, number(1), false);
      const auto flipPart = make(right, sum.operands.back(), flip, number(1), true);
      plan->stages[stage.operands.front()].offers.assign({discoveredPart, explicitPart});
      plan->stages[stage.operands.back()].offers.assign({flipPart});
      ASSERT_TRUE(mlir::succeeded(selector.values(explicitPart)));
      compiler::ExactSelectionWork work;
      TargetPricing pricing(selector, combine, seeded, 0, resolved, work);
      for (unsigned extra = 0; extra <= 3; ++extra) {
        const Controls setting{.extra = extra, .branches = extra};
        SCOPED_TRACE(::testing::Message() << size << ' ' << extra << ' ' << modelName);
        const auto discoveredLabel = pricing.price(discoveredPart, controlsOf(stage, 0, setting));
        const auto explicitLabel = pricing.price(explicitPart, controlsOf(stage, 0, setting));
        ASSERT_TRUE(discoveredLabel && *discoveredLabel && explicitLabel && *explicitLabel);
        const auto &a = (**discoveredLabel).price;
        const auto &b = (**explicitLabel).price;
        ASSERT_EQ(pricing.compare(a.alpha, b.alpha), std::partial_ordering::equivalent);
        ASSERT_EQ(a.alphaBounds, b.alphaBounds);
        for (const auto coordinate : {&Price::cost, &Price::t, &Price::r, &Price::cliffords, &Price::gates,
                                      &Price::width, &Price::ancillas, &Price::peak, &Price::qubits}) {
          ASSERT_EQ(pricing.compare(a.*coordinate, b.*coordinate), std::partial_ordering::equivalent);
        }
        ASSERT_EQ(a.zero, b.zero);
        ASSERT_EQ(a.positive, b.positive);
        ASSERT_EQ(a.alphaIsOpen, b.alphaIsOpen);
        ASSERT_EQ(a.countsAreExact, b.countsAreExact);
        ASSERT_EQ(a.efficient, b.efficient);
        ASSERT_TRUE(pricing.content().compare(*discoveredPart, *explicitPart) < 0);
        ASSERT_TRUE(exact.reads_found(found));
        const auto viaDiscovered = assemble(combine, seeded, stage, {discoveredPart, flipPart});
        const auto viaExplicit = assemble(combine, seeded, stage, {explicitPart, flipPart});
        ASSERT_TRUE(mlir::succeeded(viaDiscovered) && mlir::succeeded(viaExplicit));
        const auto pricedDiscovered = pricing.price(*viaDiscovered, setting);
        const auto pricedExplicit = pricing.price(*viaExplicit, setting);
        ASSERT_TRUE(pricedDiscovered && *pricedDiscovered && pricedExplicit && *pricedExplicit)
            << (pricedDiscovered ? "" : pricedDiscovered.error().message) << ' '
            << (pricedExplicit ? "" : pricedExplicit.error().message);
        const auto pricedFlip = pricing.price(flipPart, controlsOf(stage, 1, setting));
        ASSERT_TRUE(pricedFlip && *pricedFlip);
        for (const auto &[operand, walked] :
             {std::pair(&**discoveredLabel, &**pricedDiscovered), std::pair(&**explicitLabel, &**pricedExplicit)}) {
          const auto joined = assemble(combine, seeded, stage, {operand->realization, flipPart});
          ASSERT_TRUE(mlir::succeeded(joined));
          const auto composed = pricing.pricePair(**joined, {&operand->price, &(**pricedFlip).price}, setting);
          ASSERT_TRUE(composed);
          const Price &got = *composed;
          const Price &want = walked->price;
          ASSERT_EQ(pricing.compare(got.alpha, want.alpha), std::partial_ordering::equivalent);
          for (const auto coordinate : {&Price::cost, &Price::t, &Price::r, &Price::cliffords, &Price::gates,
                                        &Price::width, &Price::ancillas, &Price::peak, &Price::qubits}) {
            ASSERT_EQ(pricing.compare(got.*coordinate, want.*coordinate), std::partial_ordering::equivalent);
          }
          ASSERT_EQ(got.countsAreExact, want.countsAreExact);
        }
        const auto &p = (**pricedDiscovered).price;
        const auto &q = (**pricedExplicit).price;
        EXPECT_EQ(pricing.compare(p.alpha, q.alpha), std::partial_ordering::equivalent);
        EXPECT_EQ(pricing.compare(p.qubits, q.qubits), std::partial_ordering::equivalent);
        EXPECT_EQ(pricing.compare(p.gates, q.gates), std::partial_ordering::equivalent);
        EXPECT_TRUE(pricing.samePrice(p, q));
        EXPECT_TRUE(pricing.covers(**pricedDiscovered, **pricedExplicit, true, false));
        EXPECT_FALSE(pricing.covers(**pricedExplicit, **pricedDiscovered, true, false));
        const auto selected =
            selectWithControls(*plan, combine, seeded, pricing, compiler::ExactSelection::forward, false, setting);
        ASSERT_TRUE(selected) << selected.error().message;
        ASSERT_EQ(selected->size(), 1U);
        const auto &chosen = selected->front();
        EXPECT_TRUE(pricing.samePrice(chosen.price, p));
        ASSERT_EQ(chosen.realization->parts.size(), 2U);
        EXPECT_EQ(chosen.realization->parts.front(), discoveredPart);
        compiler::ExactSelectionTarget published;
        ASSERT_TRUE(pricing.publish(*selected, *selected, published));
        ASSERT_EQ(published.frontier.size(), 1U);
        const auto &point = published.frontier.front();
        for (const auto *way : {&chosen, &**pricedExplicit}) {
          if (way != &chosen && (extra != 0 || modelName != "t+r")) {
            continue;
          }
          auto *context = program->getContext();
          context->getOrLoadDialect<circuit::CircuitDialect>();
          auto &dialect = MarbleDialect::of(context);
          dialect.setExact(&exact);
          const auto resetExact = llvm::scope_exit([&] { dialect.setExact(nullptr); });
          auto builder =
              mlir::OpBuilder::atBlockEnd(program->getOperation()->getParentOfType<mlir::ModuleOp>().getBody());
          circuit::CircuitBuilder circuit(builder, terms.here(), "resolved_controlled_sum");
          const auto dataWidth = static_cast<unsigned>(std::bit_width(static_cast<unsigned>(size)) - 1);
          const auto input = circuit::CircuitBuilder::qubits(circuit.input(dataWidth + extra));
          const auto data = llvm::ArrayRef(input).take_front(dataWidth);
          llvm::SmallVector<circuit::Control> controls;
          for (const auto qubit : llvm::ArrayRef(input).drop_front(dataWidth)) {
            controls.push_back({.qubit = qubit, .value = true});
          }
          {
            const circuit::CircuitBuilder::Controlled under(circuit, controls);
            construct::LowerContext lowering{.builder = circuit,
                                             .exact = exact,
                                             .queries = queries,
                                             .names = resolved,
                                             .model = modelName,
                                             .families = {},
                                             .branches = {}};
            llvm::append_range(lowering.branches, controls);
            ASSERT_TRUE(mlir::succeeded(lower::lowerInto(lowering, *way->realization, data, data)))
                << compilation.collected();
          }
          circuit.output(input);
          const auto actual = circuit::count(circuit.circuit());
          EXPECT_EQ(std::to_string(actual.gates), point.gates);
          EXPECT_EQ(std::to_string(actual.t), point.t);
          EXPECT_EQ(std::to_string(actual.r), point.r);
          EXPECT_EQ(std::to_string(actual.qubits - extra), point.qubits);
          if (model->countsCliffords()) {
            EXPECT_EQ(std::to_string(actual.cliffords), point.cliffords);
          }

          circuit::runPasses(circuit.circuit());
          const auto emitted = circuit::emitQasm(circuit.circuit());
          const auto counted = circuit::countWritten(circuit.circuit());
          ASSERT_TRUE(emitted) << emitted.error();
          ASSERT_TRUE(counted) << counted.error();
          llvm::SmallVector<llvm::StringRef> lines;
          llvm::StringRef(emitted->text).split(lines, '\n', -1, false);
          EXPECT_EQ(counted->gates, std::ranges::count_if(lines, [](llvm::StringRef line) {
                      line = line.split("//").first.trim();
                      return line.ends_with(";") && !line.starts_with("OPENQASM") && !line.starts_with("include") &&
                             !line.starts_with("qubit") && !line.starts_with("bit ") && !line.contains(" = measure ");
                    }));
          EXPECT_EQ(counted->qubits, emitted->qubits);
          const auto block = circuit::simulate(circuit.circuit());
          ASSERT_TRUE(block) << block.error();
          ASSERT_EQ(block->rows, static_cast<std::uint64_t>(size) << extra);
          ASSERT_EQ(block->cols, block->rows);
          const auto active = block->cols - static_cast<std::uint64_t>(size);
          for (std::uint64_t row = 0; row < block->rows; ++row) {
            for (std::uint64_t col = 0; col < block->cols; ++col) {
              const double expected =
                  col >= active ? (row == col || row == (col ^ 1U) ? 0.5 : 0.0) : (row == col ? 1.0 : 0.0);
              ASSERT_LT(std::abs(block->at(row, col) - expected), 1e-9);
            }
          }
          circuit.circuit().erase();
        }
        EXPECT_EQ(pricing.compare(p.cost, q.cost), std::partial_ordering::equivalent)
            << "One pair of label IDs gives two different prices for this sum.";
      }
    }
  }
}

} // namespace
} // namespace marble::select::exact_selection
