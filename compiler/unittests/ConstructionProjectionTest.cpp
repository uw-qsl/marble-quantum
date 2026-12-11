#include "ConstructionCircuitTest.h"

#include "marble/Circuit/Passes.h"
#include <utility>

namespace marble::compile::testing {
namespace {

using namespace marble::declaration;

TEST_F(CircuitClassTest, ABitProjectionKeepsTheValueAtItsCall) {
  for (const int extent : {2, 3}) {
    for (const bool changed : {false, true}) {
      for (const bool controlled : {false, true}) {
        SCOPED_TRACE(::testing::Message() << changed << ", " << controlled);
        const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
        const auto copied = changed || controlled;
        checkGates(
            extent, copied ? 3U : 2U,
            [&] {
              const auto data = column.qubits()[0];
              return withTestRegisters(1, [&](Qubits workspace) {
                const auto flag = workspace[0];
                const auto keep = postselect(flag == 0);
                return sequence(cx(data, flag), controlled ? controlled_by(data, keep) : keep,
                                changed ? cx(data, flag) : cx(flag, data));
              });
            },
            [](std::uint64_t value) { return static_cast<double>(value % 2 == 0); }, true,
            width + 1 + static_cast<unsigned>(copied) + static_cast<unsigned>(controlled));
      }
    }
  }

  checkGates(
      2, 3,
      [] {
        const auto data = column.qubits()[0];
        return withTestRegisters(1, [&](Qubits workspace) {
          const auto source = workspace[0];
          return sequence(cx(data, source), postselect(source == 0), cx(data, source));
        });
      },
      [](std::uint64_t value) { return static_cast<double>(value == 0); }, true);
}

TEST_F(CircuitClassTest, AConditionalProjectionSnapshotsThePredicate) {
  for (const int extent : {3, 4}) {
    for (const bool bit : {false, true}) {
      for (const int active : {0, 1}) {
        for (const int trips : {0, 3}) {
          SCOPED_TRACE(::testing::Message()
                       << extent << ", bit=" << bit << ", active=" << active << ", trips=" << trips);
          checkGates(
              extent, std::nullopt,
              [&] {
                const auto data = row.qubits()[0];
                return withTestRegisters(1, [&](Qubits workspace) {
                  const auto keep = bit ? postselect(data == 0) : postselect(row.in(Range(1, 3)));
                  return sequence(
                      x(data), controlled_by(workspace[0] == active, repeat(Range(trips), [&](Index) { return keep; })),
                      x(data));
                });
              },
              [&](std::uint64_t column) {
                const auto sampled = column ^ 1U;
                return static_cast<double>(trips == 0 || active == 1 ||
                                           (bit ? sampled % 2 == 0 : sampled >= 1 && sampled < 3));
              },
              true);
        }
      }
    }
  }
}

TEST_F(CircuitClassTest, BuilderAndVerifierEnforceTheProjectionLifetime) {
  withCircuit([](auto &, auto &, auto, auto &insertion, auto location) {
    for (const bool temporary : {false, true}) {
      for (const bool dataOutput : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "temporary=" << temporary << ", output=" << dataOutput);
        circuit::CircuitBuilder builder(insertion, location, "projected_register");
        const auto input = builder.input(1);
        const auto flag = temporary ? builder.temporary(1) : builder.alloc(1);
        const auto output = dataOutput ? flag : input;
        builder.postselect(flag);
        if (temporary) {
          builder.free(flag);
        }
        builder.output(output);
        EXPECT_EQ(builder.failure().has_value(), temporary || dataOutput);

        // The verifier also sees raw IR from callers that bypass the builder.
        circuit::CircuitBuilder raw(insertion, location, "raw_projection");
        const auto rawInput = raw.input(1);
        const auto rawFlag = temporary ? raw.temporary(1) : raw.alloc(1);
        if (temporary) {
          raw.free(rawFlag);
        }
        raw.output(dataOutput ? rawFlag : rawInput);
        auto &body = raw.circuit().getBody().front();
        mlir::OpBuilder beforeEnd(&body.back());
        if (temporary) {
          beforeEnd.setInsertionPoint(body.back().getPrevNode());
        }
        circuit::PostselectOp::create(beforeEnd, location, rawFlag);
        EXPECT_EQ(mlir::failed(mlir::verify(raw.circuit())), temporary || dataOutput);
      }
    }
  });
}

TEST_F(CircuitClassTest, ConditionalRangeProjectionKeepsDisabledPadding) {
  // The fresh control is zero. On its false branch the projection must leave every code, including 3, alone.
  checkGates(
      3, std::nullopt,
      [] {
        return withTestRegisters(
            1, [](Qubits workspace) { return controlled_by(workspace[0], postselect(row.in(row.range()))); });
      },
      [](std::uint64_t) { return 1.0; });
}

TEST_F(CircuitClassTest, RepeatedPaddingInventoriesFollowIterationCount) {
  for (const int n : {0, 1, 2, 3, 5}) {
    SCOPED_TRACE(n);
    // The full comparator at extent 3 leaves a persistent flag and costs three
    // gates. m independent comparator calls project the same row for m>0.
    checkGates(
        3, 3 * n, [=] { return repeat(Range(n), [](Index) { return postselect(row.in(row.range())); }); },
        [=](std::uint64_t i) { return std::complex<double>(n == 0 || i < 3); }, true);
  }
}

TEST_F(CircuitClassTest, AnEmptyPaddingCheckDoesNotSeparateTwoInverseGates) {
  for (const int extent : {2, 4, 8}) {
    checkGates(
        extent, 0,
        [] {
          const auto data = column.qubits()[0];
          return sequence(x(data), postselect(row.in(row.range())), x(data));
        },
        [](std::uint64_t) { return 1.0; });
  }
}

TEST_F(CircuitClassTest, NestedControlsUseOneLiteralOrRemoveTheGate) {
  for (const int first : {0, 1}) {
    for (const int second : {0, 1}) {
      SCOPED_TRACE(::testing::Message() << first << ", " << second);
      checkGates(
          2, first == second ? 1U : 0U,
          [&] {
            const auto wire = column.qubits()[0];
            return controlled_by(wire == first, controlled_by(wire == second, multiply_amplitude_by(-1)));
          },
          [&](std::uint64_t column) { return first == second && std::cmp_equal(column, first) ? -1.0 : 1.0; });
    }
  }
}

TEST_F(CircuitClassTest, AndUncomputeAcceptsBothControlOrders) {
  withCircuit([&](auto &, auto &, auto, auto &insertion, auto loc) {
    for (unsigned depth = 0; depth <= 3; ++depth) {
      for (const bool swapOwn : {false, true}) {
        for (const bool swapOuter : {false, true}) {
          circuit::CircuitBuilder b(insertion, loc, "and_control_order");
          const auto in = b.input(2 + depth);
          const auto data = circuit::CircuitBuilder::qubits(in);
          const auto reg = b.temporary(1);
          const circuit::Qubit target{.reg = reg, .bit = 0};
          const circuit::Control a{.qubit = data[0], .value = true}, second{.qubit = data[1], .value = false};
          llvm::SmallVector<circuit::Control> outer;
          for (unsigned k = 0; k < depth; ++k)
            outer.push_back({.qubit = data[2 + k], .value = k % 2 == 0});
          {
            const circuit::CircuitBuilder::Controlled under(b, outer);
            b.andGate(target, a, second);
          }
          if (swapOuter)
            std::ranges::reverse(outer);
          {
            const circuit::CircuitBuilder::Controlled under(b, outer);
            b.unand(target, swapOwn ? second : a, swapOwn ? a : second);
          }
          SCOPED_TRACE(::testing::Message()
                       << "depth=" << depth << " reverse_own=" << swapOwn << " reverse_outer=" << swapOuter);
          EXPECT_FALSE(b.failure()) << "equivalent AND predicates";
          if (b.failure())
            continue;
          b.free(reg);
          b.output(in);
          ASSERT_TRUE(mlir::succeeded(mlir::verify(b.circuit())));
          const auto block = circuit::simulate(b.circuit());
          ASSERT_TRUE(block.has_value());
          for (unsigned col = 0; col < block->cols; ++col)
            for (unsigned row = 0; row < block->rows; ++row)
              EXPECT_NEAR(std::abs(block->at(row, col) - double(row == col)), 0, 1e-12);
        }
      }
    }
  });
}

TEST_F(CircuitClassTest, SwapTargetsAreAnUnorderedPair) {
  withCircuit([&](auto &, auto &, auto, auto &insertion, auto loc) {
    for (const bool deferred : {false, true}) {
      for (unsigned depth = 0; depth <= 3; ++depth) {
        circuit::CircuitBuilder b(insertion, loc, "swap_controls");
        const auto input = b.input(2 + depth);
        const auto data = circuit::CircuitBuilder::qubits(input);
        llvm::SmallVector<circuit::Control> controls;
        for (unsigned k = 0; k < depth; ++k)
          controls.push_back({.qubit = data[k + 2], .value = k % 2 == 0});
        if (deferred)
          b.retainInversePairsForCount();
        b.swap(data[0], data[1], controls);
        b.swap(data[1], data[0], controls);
        if (deferred)
          b.discardInversePairs();
        b.output(input);
        SCOPED_TRACE(::testing::Message() << "depth=" << depth << " retained=" << deferred);
        EXPECT_TRUE(mlir::succeeded(mlir::verify(b.circuit())));
        EXPECT_EQ(circuit::count(b.circuit()).gates, 0U);
        const auto block = circuit::simulate(b.circuit());
        ASSERT_TRUE(block.has_value());
        for (unsigned col = 0; col < block->cols; ++col)
          for (unsigned row = 0; row < block->rows; ++row)
            EXPECT_NEAR(std::abs(block->at(row, col) - double(row == col)), 0, 1e-12);
      }
    }
  });
}

} // namespace
} // namespace marble::compile::testing
