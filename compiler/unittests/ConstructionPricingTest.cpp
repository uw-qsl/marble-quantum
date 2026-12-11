#include "ConstructionCircuitTest.h"
#include <functional>
#include <numbers>

namespace marble::compile::testing {
namespace {

using namespace marble::declaration;

TEST_F(CircuitClassTest, AConjugationUnderOneStablePredicateDropsThatControl) {
  for (const auto value : {0, 1}) {
    for (const bool reversed : {false, true}) {
      withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto loc) {
        SCOPED_TRACE(::testing::Message() << value << ", " << reversed);
        declared::Circuit recorder(scope, exact, width);
        placeTerm(scope, recorder, exact, [&] {
          const auto data = column.qubits()[0];
          const auto outside = reversed ? z(data) : h(data);
          const auto inside = reversed ? h(data) : z(data);
          return withTestRegisters(1, [&](Qubits workspace) {
            return controlled_by(workspace[0] == value, sequence(outside, inside, outside));
          });
        });
        const auto inventory = recorder.count();
        ASSERT_TRUE(inventory);
        const math::Names names{.params = {{"N", math::Integer(2)}}};
        const auto price = select::costOf(exact, *inventory, 0);
        const auto t = exact.count(price.t, names);
        const auto gates = exact.count(price.gates, names);
        ASSERT_TRUE(t && gates);
        EXPECT_EQ(*t, math::Integer(reversed ? 2 : 0));
        EXPECT_EQ(*gates, math::Integer(3));
        const auto plan = std::move(recorder).takePlan();
        circuit::CircuitBuilder builder(insertion, loc, "stable_predicate");
        const auto input = builder.input(1);
        const auto data = circuit::CircuitBuilder::qubits(input);
        construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
        ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
        builder.output(input);
        const auto written = circuit::count(builder.circuit());
        EXPECT_EQ(written.t, reversed ? 2U : 0U);
        EXPECT_EQ(written.gates, 3U);
        const auto block = circuit::simulate(builder.circuit());
        ASSERT_TRUE(block) << block.error();
        const auto top = value == 1 ? 1.0 : reversed ? -1.0 / std::numbers::sqrt2 : 0.0;
        const auto other = value == 1 ? 0.0 : reversed ? -1.0 / std::numbers::sqrt2 : 1.0;
        EXPECT_NEAR(std::abs(block->at(1, 1) - top), 0, 1e-12);
        EXPECT_NEAR(std::abs(block->at(1, 0) - other), 0, 1e-12);
      });
    }
  }
}

TEST_F(CircuitClassTest, AShiftedRangeBindsItsIndexAtEachTrip) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto loc) {
    for (const int first : {0, 1, 3}) {
      for (const int trips : {0, 1, 2, 5}) {
        SCOPED_TRACE(::testing::Message() << first << ", " << trips);
        declared::Circuit recorder(scope, exact, width);
        placeTerm(scope, recorder, exact, [&] {
          const auto bit = column.qubits()[0];
          return repeat(Range(first, first + trips),
                        [&](Index index) { return controlled_by(bit, apply_phase_of(phase(index, 16))); });
        });
        ASSERT_FALSE(recorder.failed());
        EXPECT_EQ(recorder.count().has_value(), trips == 0);
        const auto plan = std::move(recorder).takePlan();
        const math::Names names{.params = {{"N", math::Integer(2)}}};
        circuit::CircuitBuilder builder(insertion, loc, "shifted_range");
        const auto input = builder.input(1);
        const auto data = circuit::CircuitBuilder::qubits(input);
        construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
        ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
        builder.output(input);
        ASSERT_FALSE(builder.failure());
        const auto block = circuit::simulate(builder.circuit());
        ASSERT_TRUE(block) << block.error();
        const auto sum = first * trips + trips * (trips - 1) / 2;
        EXPECT_NEAR(std::abs(block->at(1, 1) - std::polar(1.0, std::numbers::pi * sum / 8.0)), 0, 1e-12);
        EXPECT_NEAR(std::abs(block->at(0, 0) - 1.0), 0, 1e-12);
      }
    }
  });
}

TEST_F(CircuitClassTest, RepeatedIdentityPhaseSeamsExposeTheirNeighbours) {
  for (const int copies : {0, 1, 2, 3, 6}) {
    checkGates(
        2, 3U * static_cast<unsigned>(copies % 2),
        [=] {
          const auto input = column.qubits()[0];
          return withTestRegisters(1, [&](Qubits workspace) {
            const auto phase = controlled_by(input, multiply_amplitude_by(-1));
            return repeat(Range(copies), [&](Index) { return sequence(phase, h(workspace[0]), phase); });
          });
        },
        [=](std::uint64_t) { return copies % 2 == 0 ? 1.0 : 1.0 / std::numbers::sqrt2; });
  }
}

TEST_F(CircuitClassTest, RepeatedPhaseBoundariesMerge) {
  for (const std::int64_t copies : {0, 1, 2, 3, 5}) {
    checkGates(
        4, copies == 0 ? 0 : 2 * copies + 1,
        [&] {
          const auto control = column.qubits()[0];
          return withTestRegisters(1, [&](Qubits workspace) {
            const auto turn = controlled_by(control, multiply_amplitude_by(phase(1, 8)));
            return repeat(Range(copies), [&](Index) { return sequence(turn, h(workspace[0]), turn); });
          });
        },
        [&](std::uint64_t code) {
          const auto factor = (copies % 2 == 0) ? 1.0 : 1.0 / std::numbers::sqrt2;
          return factor *
                 std::polar(1.0, static_cast<double>(code & 1U) * static_cast<double>(copies) * std::numbers::pi / 2);
        });
  }
}

TEST_F(CircuitClassTest, ComputeUseReductionAtEachOutsideDepth) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto loc) {
    const math::Names names{.params = {{"N", math::Integer(2)}}};
    declared::Circuit counter(scope, exact, width);
    placeTerm(scope, counter, exact, [] {
      const auto wire = column.qubits()[0];
      const auto flip = [&](Qubits) { return x(wire); };
      return compute_use_uncompute({.temporary_qubits = 0, .compute = flip, .use = flip});
    });
    const auto inventory = counter.count();
    ASSERT_TRUE(inventory);
    const auto plan = std::move(counter).takePlan();
    for (unsigned depth = 0; depth <= 3; ++depth) {
      SCOPED_TRACE(depth);
      select::CountMemo memo;
      auto tally = select::tallyAt(exact, *inventory, depth, 0, names, memo, true);
      ASSERT_TRUE(tally && tally->gates.written());
      circuit::CircuitBuilder b(insertion, loc, "compute_use_reduction");
      const auto input = b.input(depth + 1);
      auto data = circuit::CircuitBuilder::qubits(input);
      std::vector<circuit::Control> controls;
      for (unsigned i = 1; i <= depth; ++i)
        controls.push_back({.qubit = data[i], .value = true});
      construct::LowerContext lower{.builder = b, .exact = exact, .queries = scope.queries, .names = names};
      {
        const circuit::CircuitBuilder::Controlled outer(b, controls);
        const auto target = llvm::ArrayRef(data).take_front(1);
        ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, target, target)));
      }
      b.output(input);
      EXPECT_EQ(circuit::count(b.circuit()).gates, depth ? 3U : 1U);
      EXPECT_EQ(*tally->gates.written(), math::Integer(depth ? 3 : 1));
      const auto block = circuit::simulate(b.circuit());
      ASSERT_TRUE(block.has_value());
      for (unsigned col = 0; col < block->cols; ++col)
        for (unsigned row = 0; row < block->rows; ++row)
          EXPECT_NEAR(std::abs(block->at(row, col) - double(row == (col ^ unsigned((col >> 1U) == (1U << depth) - 1)))),
                      0, 1e-12);
    }
  });
}

TEST_F(CircuitClassTest, ControlledConjunctionThenItsDefaultUndo) {
  for (const unsigned extra : {0, 1, 2, 3}) {
    SCOPED_TRACE(extra);
    // f starts at zero. Compute AND into f then invert the exact same computation: I for all inputs.
    checkGates(
        32, 0,
        [=] {
          const auto data = column.qubits()[0];
          return withTestRegisters(5, [&](Qubits workspace) {
            return compute_use_uncompute({
                .temporary_qubits = 0,
                .compute =
                    [&](Qubits) {
                      std::optional gate(testAnd(workspace[1], data == 1, workspace[0] == 1));
                      for (unsigned index = 0; index < extra; ++index)
                        gate.emplace(controlled_by(workspace[index + 2], *gate));
                      return *gate;
                    },
                .use = [](Qubits) { return sequence(); },
            });
          });
        },
        [](std::uint64_t) { return std::complex<double>(1); });
  }
}

TEST_F(CircuitClassTest, AWorkspaceInAnEmptyRangeIsNeverLive) {
  // The body uses one clean temporary and no gates. It is reached n-1 times.
  // Peak = data width plus one if n>1, and the data block stays I.
  for (const int extent : {1, 2, 3, 5}) {
    checkGates(
        extent, 0,
        [] {
          return repeat(Range(row.range().size() - 1), [](Index) {
            return compute_use_uncompute({.temporary_qubits = 1,
                                          .compute = [](Qubits) { return sequence(); },
                                          .use = [](Qubits) { return sequence(); }});
          });
        },
        [](std::uint64_t) { return std::complex<double>(1); }, true);
  }
}

TEST_F(CircuitClassTest, RecordedWorkspaceIsKeptInTheQubitPrice) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto loc) {
    const math::Names names{.params = {{"N", math::Integer(2)}}};
    const auto zero = exact.number(math::Rational(0)), one = exact.number(math::Rational(1));
    const select::Inventory stated{.width = width, .ancillas = zero, .temporaries = zero, .beside = one};
    declared::Circuit counter(scope, exact, width);
    placeTerm(scope, counter, exact, [] {
      return compute_use_uncompute({.temporary_qubits = 1,
                                    .compute = [](Qubits) { return sequence(); },
                                    .use = [](Qubits) { return sequence(); }});
    });
    const auto derived = counter.count();
    ASSERT_TRUE(derived);
    circuit::CircuitBuilder b(insertion, loc, "one_workspace");
    const auto in = b.input(1);
    const auto data = circuit::CircuitBuilder::qubits(in);
    construct::LowerContext lower{.builder = b, .exact = exact, .queries = scope.queries, .names = names};
    const auto plan = std::move(counter).takePlan();
    ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
    b.output(in);
    EXPECT_EQ(circuit::count(b.circuit()).qubits, 2U);
    for (unsigned outside = 0; outside <= 3; ++outside) {
      auto want = exact.count(select::costOf(exact, stated, outside).qubits, names);
      auto got = exact.count(select::costOf(exact, *derived, outside).qubits, names);
      ASSERT_TRUE(want && got);
      EXPECT_EQ(*want, math::Integer(2));
      EXPECT_EQ(*got, *want);
    }
  });
}

TEST_F(CircuitClassTest, RotatedInversePowersTakeBoundedWork) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    const math::Names names{.params = {{"N", math::Integer(2)}}};
    std::uint64_t previousWork = 0;
    for (const std::int64_t copies : {8, 32, 128, 512, 2048, 8192}) {
      SCOPED_TRACE(copies);
      exact.context().settle_work();
      const auto before = exact.context().work_spent();
      declared::Circuit circuit(scope, exact, width);
      placeTerm(scope, circuit, exact, [&] {
        const auto bit = column.qubits()[0];
        const auto word = repeat(Range(copies), [&](Index) { return sequence(h(bit), z(bit)); });
        return sequence(word, h(bit), word);
      });
      select::CountMemo memo;
      const auto inventory = circuit.count();
      ASSERT_TRUE(inventory);
      const auto tally = select::tallyAt(exact, *inventory, 0, 0, names, memo, true);
      ASSERT_TRUE(tally.has_value());
      EXPECT_EQ(tally->gates, math::OpenInteger(math::Integer(1)));
      exact.context().settle_work();
      const auto work = exact.context().work_spent() - before;
      std::cout << "repeat copies=" << copies << " counted_work=" << work
                << " header_gate_visits=" << circuit.visitedGates() << '\n';
      if (copies >= 2048) {
        EXPECT_LE(work, 3 * previousWork + 1);
      }
      previousWork = work;
    }
  });
}

TEST_F(CircuitClassTest, EquivalentInverseRepeatWordsWithBoundQubits) {
  // A one-bit Qubits loop spells a fixed wire. Repeating H;Z, then repeating Z;H
  // on the same wire yields I for every N, with zero surviving gates and logarithmic work in N.
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    std::uint64_t middle = 0;
    for (const std::int64_t extent : {16, 32, 64, 128, 256, 512}) {
      exact.context().settle_work();
      const auto before = exact.context().work_spent();
      declared::Circuit c(scope, exact, width);
      placeTerm(scope, c, exact, [&] {
        return withTestRegisters(1, [&](Qubits workspace) {
          const auto range = Range(extent);
          const auto first = repeat(range, [&](Index) {
            return repeat(Range(workspace.width()),
                          [&](Index bit) { return sequence(h(workspace[bit]), z(workspace[bit])); });
          });
          const auto second = repeat(range, [&](Index) {
            return repeat(Range(workspace.width()),
                          [&](Index bit) { return sequence(z(workspace[bit]), h(workspace[bit])); });
          });
          return sequence(first, second);
        });
      });
      select::CountMemo memo;
      const math::Names names{.params = {{"N", math::Integer(2)}}};
      const auto inventory = c.count();
      ASSERT_TRUE(inventory);
      const auto tally = select::tallyAt(exact, *inventory, 0, 0, names, memo, true);
      ASSERT_TRUE(tally.has_value());
      EXPECT_EQ(tally->gates, math::OpenInteger());
      exact.context().settle_work();
      const auto work = exact.context().work_spent() - before;
      std::cout << "extent=" << extent << " charged_steps=" << work << " declaration_gates=" << c.visitedGates()
                << '\n';
      if (extent == 128)
        middle = work;
      if (extent == 512)
        EXPECT_LE(work, 2 * middle);
    }
  });
}

TEST_F(CircuitClassTest, EmptyUsesWithRealTemporaryRegistersDoNotExpand) {
  // C_d = allocate one clean temporary; C_(d-1); C_(d-1)^†; free.
  // C_0=H on data. C_d = I for d>=1, with zero gates, and peak <= d+1 qubits.
  // A straight nested identity need not replay the descendants' lifetimes on the reverse pass.
  withCircuit([&](declared::Scope &scope, math::ExactExprs &, math::XId width, auto &insertion, auto location) {
    std::size_t shallow = 0;
    for (const unsigned depth : {2, 4, 6, 8, 10, 12}) {
      const math::Names names{.params = {{"N", math::Integer(2)}}};
      circuit::CircuitBuilder builder(insertion, location, "temporary_ladder");
      const auto input = builder.input(1);
      const auto data = circuit::CircuitBuilder::qubits(input);
      auto &x = builder.exact();
      construct::LowerContext lower{.builder = builder, .exact = x, .queries = scope.queries, .names = names};
      declared::Circuit c(scope, x, width);
      placeTerm(scope, c, x, [&] {
        std::optional body(h(column.qubits()[0]));
        for (unsigned level = 0; level < depth; ++level)
          body.emplace(reversibleComputation(1, [&](Qubits) { return *body; }, [](Qubits) { return sequence(); }));
        return *body;
      });
      const auto visits = c.visitedGates();
      ASSERT_FALSE(c.failed());
      const auto plan = std::move(c).takePlan();
      ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
      builder.output(input);
      ASSERT_FALSE(builder.failure());
      const auto count = circuit::count(builder.circuit());
      EXPECT_EQ(count.gates, 0);
      EXPECT_LE(count.qubits, depth + 1);
      auto &body = builder.circuit().getBody().front();
      const auto instructions = static_cast<std::size_t>(std::distance(body.begin(), body.end()));
      std::cout << "depth=" << depth << " instructions=" << instructions << " declaration_gates=" << visits
                << " peak=" << count.qubits << '\n';
      if (depth == 6)
        shallow = instructions;
      if (depth == 12)
        EXPECT_LE(instructions, 2 * shallow);
      if (depth <= 4) {
        const auto block = circuit::simulate(builder.circuit());
        ASSERT_TRUE(block.has_value()) << block.error();
        for (unsigned i = 0; i < 2; ++i)
          for (unsigned j = 0; j < 2; ++j)
            EXPECT_NEAR(std::abs(block->at(i, j) - std::complex<double>(i == j)), 0, 1e-9);
      }
    }
  });
}

} // namespace
} // namespace marble::compile::testing
