#include "ConstructionCircuitTest.h"

namespace marble::compile::testing {
namespace {

using namespace marble::declaration;

TEST(ConstructionFrameworkTest, DeclaredCircuitCancelsInsideSymbolicLoops) {
  namespace declared = construct::declaration;
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(kIdentityProgram);
  ASSERT_TRUE(program.has_value()) << program.error();
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
  ASSERT_TRUE(seeded.has_value());
  auto &queries = *(*seeded)->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  auto &dialect = MarbleDialect::of(program->getContext());
  auto *previous = dialect.setExact(&exact);
  const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
  const auto term = (*seeded)->written;
  const ShapeType shape = queries.terms().at(term).type.getRows();
  const std::optional<math::XId> width = select::widthOf(exact, queries, shape);
  ASSERT_TRUE(width.has_value());
  declared::Scope scope{.queries = queries, .term = term, .workReason = "testing a declared circuit"};
  const llvm::SaveAndRestore active(declared::FrameworkAccess::currentScope(), &scope);

  declared::Circuit counting(scope, exact, *width);
  placeTerm(scope, counting, exact, [] {
    const auto data = column.qubits();
    return repeat(Range(data.width()), [&](Index bit) {
      const auto wire = data[bit];
      return sequence(x(wire), h(wire), h(wire), x(wire), z(wire));
    });
  });
  ASSERT_FALSE(counting.failed());
  const auto inventory = counting.count();
  ASSERT_TRUE(inventory);
  EXPECT_EQ(counting.visitedGates(), 5U);
  const auto plan = std::move(counting).takePlan();
  ASSERT_EQ(inventory->groups.size(), 1U);
  EXPECT_EQ(inventory->groups.front().kind, select::GateKind::z);
  for (const unsigned exponent : {1U, 5U, 20U, 50U, 100U}) {
    const math::Names target{.params = {{"N", math::power2(exponent)}}};
    const auto copies = exact.count(inventory->groups.front().count, target);
    ASSERT_TRUE(copies.has_value()) << copies.error().message;
    EXPECT_EQ(*copies, math::Integer(exponent)) << exact.text(inventory->groups.front().count);
  }

  std::size_t previousWork = 0;
  for (const unsigned statements : {16U, 32U, 64U, 128U}) {
    declared::Circuit larger(scope, exact, *width);
    placeTerm(scope, larger, exact, [&] {
      const auto data = column.qubits();
      return repeat(Range(data.width()), [&](Index bit) {
        llvm::SmallVector<ReversibleCircuit> terms;
        const auto wire = data[bit];
        for (unsigned statement = 0; statement < statements; ++statement) {
          terms.push_back(h(wire));
          terms.push_back(z(wire));
        }
        return sequenceTerms(llvm::ArrayRef(terms));
      });
    });
    const auto tally = larger.count();
    ASSERT_TRUE(tally);
    ASSERT_FALSE(tally->groups.empty());
    if (previousWork != 0) {
      EXPECT_GT(larger.visitedGates(), previousWork);
      EXPECT_LE(larger.visitedGates(), 2 * previousWork + previousWork / 4);
    }
    previousWork = larger.visitedGates();
  }

  declared::Circuit repeated(scope, exact, *width);
  placeTerm(scope, repeated, exact, [] {
    const auto bit = column.qubits()[0];
    return repeat(row.range(), [&](Index) { return sequence(x(bit), z(bit), x(bit)); });
  });
  ASSERT_FALSE(repeated.failed());
  const auto repeatedInventory = repeated.count();
  ASSERT_TRUE(repeatedInventory);
  const auto repeatedPlan = std::move(repeated).takePlan();
  for (const std::int64_t extent : {2, 3, 4, 5}) {
    const math::Names target{.params = {{"N", math::Integer(extent)}}};
    select::CountMemo memo;
    const auto tally = select::tallyAt(exact, *repeatedInventory, 0, 0, target, memo, false);
    ASSERT_TRUE(tally.has_value()) << tally.error().message;
    const auto *gates = tally->gates.written();
    ASSERT_NE(gates, nullptr);
    EXPECT_EQ(*gates, math::Integer(extent % 2 == 0 ? 0 : 3));
  }

  program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
  auto insertion = mlir::OpBuilder::atBlockEnd((*program)->getParentOfType<mlir::ModuleOp>().getBody());
  std::uint64_t workPerSurvivingGate = 0;
  for (const unsigned bits : {1U, 2U, 4U, 8U}) {
    const math::Names target{.params = {{"N", math::power2(bits)}}};
    circuit::CircuitBuilder builder(insertion, program->getLoc(), "cancelled");
    const auto reg = builder.input(bits);
    builder.chargeWorkTo(queries.context());
    const auto qubits = circuit::CircuitBuilder::qubits(reg);
    construct::LowerContext lower{.builder = builder, .exact = exact, .queries = queries, .names = target};
    ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, qubits, qubits)));
    const auto writing = builder.workToVisit().atMost(std::numeric_limits<std::uint64_t>::max());
    ASSERT_TRUE(writing);
    if (bits == 1) {
      workPerSurvivingGate = *writing;
      EXPECT_GT(workPerSurvivingGate, 0U);
    }
    EXPECT_LE(*writing, workPerSurvivingGate * bits);
    builder.output(reg);
    ASSERT_FALSE(builder.failure());
    EXPECT_EQ(circuit::count(builder.circuit()).gates, bits);
  }
  for (const std::int64_t extent : {2, 3, 4, 5}) {
    const math::Names target{.params = {{"N", math::Integer(extent)}}};
    const auto bits = static_cast<unsigned>(math::register_width(math::Integer(extent)));
    circuit::CircuitBuilder builder(insertion, program->getLoc(), "fixed_repetition");
    const auto reg = builder.input(bits);
    const auto data = circuit::CircuitBuilder::qubits(reg);
    construct::LowerContext lower{.builder = builder, .exact = exact, .queries = queries, .names = target};
    builder.retainInversePairsForCount();
    ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(repeatedPlan, lower, data, data)));
    builder.output(reg);
    EXPECT_EQ(circuit::count(builder.circuit()).gates, extent % 2 == 0 ? 0U : 3U);
  }
}

TEST(ConstructionFrameworkTest, DeclaredComputeUseUncomputeControlsOnlyTheUse) {
  namespace declared = construct::declaration;
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(kIdentityProgram);
  ASSERT_TRUE(program.has_value()) << program.error();
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
  ASSERT_TRUE(seeded.has_value());
  auto &queries = *(*seeded)->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  auto &dialect = MarbleDialect::of(program->getContext());
  auto *previous = dialect.setExact(&exact);
  const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
  const auto term = (*seeded)->written;
  const ShapeType shape = queries.terms().at(term).type.getRows();
  const std::optional<math::XId> width = select::widthOf(exact, queries, shape);
  ASSERT_TRUE(width.has_value());
  declared::Scope scope{.queries = queries, .term = term, .workReason = "testing a declared circuit"};
  const llvm::SaveAndRestore active(declared::FrameworkAccess::currentScope(), &scope);
  const math::Names names{.params = {{"N", math::Integer(2)}}};

  for (const bool inverseSpelling : {false, true}) {
    declared::Circuit counting(scope, exact, *width);
    placeTerm(scope, counting, exact, [&] {
      const auto data = column.qubits()[0];
      return withTestRegisters(1, [&](Qubits control) {
        return controlled_by(control[0] == 0, compute_use_uncompute({
                                                  .temporary_qubits = 1,
                                                  .compute =
                                                      [&](Qubits temporary) {
                                                        const auto flip = x(temporary[0]);
                                                        return inverseSpelling ? inverse(flip) : flip;
                                                      },
                                                  .use = [&](Qubits temporary) { return cx(temporary[0], data); },
                                              }));
      });
    });
    ASSERT_FALSE(counting.failed());
    const auto inventory = counting.count();
    ASSERT_TRUE(inventory);
    ASSERT_EQ(inventory->groups.size(), 3U);
    EXPECT_TRUE(inventory->groups.front().cancels);
    EXPECT_EQ(inventory->groups[1].controls, 2U);
    EXPECT_TRUE(inventory->groups.back().cancels);

    program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    auto insertion = mlir::OpBuilder::atBlockEnd((*program)->getParentOfType<mlir::ModuleOp>().getBody());
    circuit::CircuitBuilder builder(insertion, program->getLoc(), "compute_use_uncompute");
    const auto input = builder.input(1);
    const auto data = circuit::CircuitBuilder::qubits(input);
    construct::LowerContext lower{.builder = builder, .exact = exact, .queries = queries, .names = names};
    const auto plan = std::move(counting).takePlan();
    ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
    builder.output(input);
    const auto block = circuit::simulate(builder.circuit());
    ASSERT_TRUE(block.has_value()) << block.error();
    EXPECT_NEAR(std::abs(block->at(0, 1) - std::complex<double>(1, 0)), 0, 1e-9);
    EXPECT_NEAR(std::abs(block->at(1, 0) - std::complex<double>(1, 0)), 0, 1e-9);
    const auto written = circuit::count(builder.circuit());
    select::CountMemo memo;
    const auto tally = select::tallyAt(exact, *inventory, 0, 0, names, memo, true);
    ASSERT_TRUE(tally.has_value()) << tally.error().message;
    const auto gates = tally->gates.written();
    ASSERT_NE(gates, nullptr);
    EXPECT_EQ(*gates, math::Integer::from_natural(written.gates));
  }
}

TEST(ConstructionFrameworkTest, ReversingNestedComputationsReopensTheirTemporaries) {
  namespace declared = construct::declaration;
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(kIdentityProgram);
  ASSERT_TRUE(program.has_value()) << program.error();
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
  ASSERT_TRUE(seeded.has_value());
  auto &queries = *(*seeded)->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  auto &dialect = MarbleDialect::of(program->getContext());
  auto *previous = dialect.setExact(&exact);
  const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
  declared::Scope scope{.queries = queries, .term = (*seeded)->written, .workReason = "testing nested computations"};
  const auto one = exact.number(math::Rational(1));
  const llvm::SaveAndRestore active(declared::FrameworkAccess::currentScope(), &scope);
  declared::Circuit counting(scope, exact, one);
  placeTerm(scope, counting, exact, [] {
    const auto data = column.qubits()[0];
    return compute_use_uncompute({
        .temporary_qubits = 1,
        .compute =
            [](Qubits outer) {
              return reversibleComputation(
                  1, [](Qubits inner) { return x(inner[0]); }, [&](Qubits inner) { return cx(inner[0], outer[0]); });
            },
        .use = [&](Qubits outer) { return cx(outer[0], data); },
    });
  });
  ASSERT_FALSE(counting.failed());
  const auto inventory = counting.count();
  ASSERT_TRUE(inventory);

  program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
  auto insertion = mlir::OpBuilder::atBlockEnd((*program)->getParentOfType<mlir::ModuleOp>().getBody());
  circuit::CircuitBuilder builder(insertion, program->getLoc(), "nested_compute");
  const auto input = builder.input(1);
  const auto data = circuit::CircuitBuilder::qubits(input);
  const math::Names names{.params = {{"N", math::Integer(2)}}};
  construct::LowerContext lower{.builder = builder, .exact = exact, .queries = queries, .names = names};
  const auto plan = std::move(counting).takePlan();
  ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
  builder.output(input);
  const auto block = circuit::simulate(builder.circuit());
  ASSERT_TRUE(block.has_value()) << block.error();
  EXPECT_NEAR(std::abs(block->at(0, 1) - std::complex<double>(1, 0)), 0, 1e-9);
  EXPECT_NEAR(std::abs(block->at(1, 0) - std::complex<double>(1, 0)), 0, 1e-9);
  select::CountMemo memo;
  const auto tally = select::tallyAt(exact, *inventory, 0, 0, names, memo, true);
  ASSERT_TRUE(tally.has_value()) << tally.error().message;
  const auto *gates = tally->gates.written();
  ASSERT_NE(gates, nullptr);
  const auto written = circuit::count(builder.circuit());
  EXPECT_EQ(*gates, math::Integer::from_natural(written.gates));
  const auto peak = exact.count(inventory->temporaries, names);
  ASSERT_TRUE(peak.has_value()) << peak.error().message;
  EXPECT_EQ(*peak + math::Integer(1), math::Integer::from_natural(written.qubits));
}

} // namespace
} // namespace marble::compile::testing
