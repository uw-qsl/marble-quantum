#include "ConstructionCircuitTest.h"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>

#include "marble/Circuit/Qasm.h"
#include "llvm/Support/JSON.h"
#include <functional>
#include <numbers>

namespace marble::compile::testing {
namespace {

using namespace marble::declaration;

template <int Copies>
struct RepeatedPhaseDeclaration : author::Construction<{.family = "test", .name = "repeated phase"}> {
  author::Matched<author::Formula> unit;
  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(unit); }
  [[nodiscard]] author::Condition when() const { return true; }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const {
    using namespace marble::declaration;
    const Index copies = Copies == 100 ? Index(UINT64_C(1) << 50U) * Index(UINT64_C(1) << 50U) : Index(Copies);
    const Qubit bit = column.qubits()[0];
    return repeat(Range(copies), [&](Index) { return controlled_by(bit, multiply_amplitude_by(unit)); });
  }
};

TEST_F(CircuitClassTest, RepeatedPhasePresenceAtTheAdapter) {
  for (const auto &[name, unit] : {std::pair{"radians", "exp(im)"},
                                   {"irrational", "exp(im * pi * sqrt(2))"},
                                   {"symbolic", "exp(im * (N - 2))"},
                                   {"pi_third", "phase(1, 6)"},
                                   {"whole_turns", "phase(3, 1)"}}) {
    const auto source = std::format(R"mlir(module {{
      marble.program "N >= 1" {{
        %a = marble.comp "i", "j" (#marble.scalar<"{0}">) : !marble.matrix<["N"], ["N"]>
        marble.return %a : !marble.matrix<["N"], ["N"]>
      }}
    }})mlir",
                                    unit);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto location) {
          const bool symbolic = std::string_view(name) == "symbolic";
          const bool identity = std::string_view(name) == "whole_turns";
          const auto check = [&]<int Copies>() {
            SCOPED_TRACE(::testing::Message() << name << ", " << Copies);
            using Header = RepeatedPhaseDeclaration<Copies>;
            const auto &adapter = declared::constructionFor<Header>();
            const math::Names names{.params = {{"N", math::Integer(4)}}};
            normalize::Build build(scope.queries);
            select::SearchOutcome outcome;
            construct::MatchContext match{
                .queries = scope.queries, .build = build, .exact = exact, .fixed = names, .searchOutcome = &outcome};
            const auto offered = adapter.match(match, scope.entry(), {});
            ASSERT_TRUE(mlir::succeeded(offered));
            const bool open = symbolic && Copies != 0;
            // The adapter can also offer the separately extracted scale of the subject.
            const auto full = std::ranges::find_if(*offered, [](const auto &leaf) { return !leaf.outsideScale; });
            EXPECT_EQ(full == offered->end(), open);
            EXPECT_EQ(outcome.unfinished().empty(), !open);
            if (open && !outcome.unfinished().empty()) {
              EXPECT_NE(outcome.unfinished().begin()->reason.find("phase presence is undecided"), std::string::npos);
            }
            if (full != offered->end()) {
              const auto price = select::costOf(exact, full->inventory, 0);
              const auto cost = exact.count(price.gates, names);
              ASSERT_TRUE(cost) << cost.error().message;
              EXPECT_EQ(*cost, math::Integer(Copies != 0 && !identity));
            }
            if constexpr (Copies != 100) {
              circuit::CircuitBuilder builder(insertion, location, "repeated_phase_presence");
              const auto input = builder.input(2);
              const auto data = circuit::CircuitBuilder::qubits(input);
              construct::LowerContext lower{
                  .builder = builder, .exact = exact, .queries = scope.queries, .names = names};
              if (!open) {
                ASSERT_NE(full, offered->end());
                ASSERT_TRUE(mlir::succeeded(adapter.lower(lower, *full, data, data)));
              } else {
                declared::Circuit recorder(scope, exact, width);
                placeTerm(scope, recorder, exact, [] {
                  const auto bit = column.qubits()[0];
                  const auto unit = exp(phase(1, 4) * (row.range().size() - 2));
                  return repeat(Range(Copies), [&](Index) { return controlled_by(bit, multiply_amplitude_by(unit)); });
                });
                ASSERT_FALSE(recorder.failed());
                EXPECT_FALSE(recorder.count());
                const auto plan = std::move(recorder).takePlan();
                ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
              }
              builder.output(input);
              ASSERT_FALSE(builder.failure());
              const auto files = circuit::emitQasm(builder.circuit());
              ASSERT_TRUE(files) << files.error();
              llvm::json::Object description{{.K = "angle", .V = name},
                                             {.K = "copies", .V = Copies},
                                             {.K = "counted", .V = files->text},
                                             {.K = "unitary", .V = files->unitary}};
              llvm::outs() << "qasm-case " << llvm::json::Value(std::move(description)) << '\n';
              llvm::outs().flush();
            }
          };
          check.template operator()<0>();
          check.template operator()<1>();
          check.template operator()<2>();
          check.template operator()<100>();
        },
        source);
  }
}

TEST_F(CircuitClassTest, AnUnprovedControlAliasLeavesThePriceOpen) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto loc) {
    declared::Circuit recorder(scope, exact, width);
    placeTerm(scope, recorder, exact, [] {
      const auto data = column.qubits();
      return controlled_by(data[0], repeat(Range(data.width()), [&](Index bit) {
                             return controlled_by(data[bit] == 0, multiply_amplitude_by(-1));
                           }));
    });
    ASSERT_FALSE(recorder.failed());
    EXPECT_FALSE(recorder.count());
    const auto plan = std::move(recorder).takePlan();
    for (const unsigned bits : {1U, 2U, 3U}) {
      const math::Names names{.params = {{"N", math::power2(bits)}}};
      circuit::CircuitBuilder builder(insertion, loc, "aliased_controls");
      const auto input = builder.input(bits);
      const auto data = circuit::CircuitBuilder::qubits(input);
      construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
      ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
      builder.output(input);
      ASSERT_FALSE(builder.failure());
      const auto block = circuit::simulate(builder.circuit());
      ASSERT_TRUE(block) << block.error();
      for (unsigned row = 0; row < block->rows; ++row) {
        const bool negative = (row & 1U) && (bits - std::popcount(row)) % 2 != 0;
        EXPECT_NEAR(std::abs(block->at(row, row) - (negative ? -1.0 : 1.0)), 0, 1e-12);
      }
    }
  });
}

TEST_F(CircuitClassTest, GeneratedPlansWriteBothFiles) {
  const auto emit = [&](llvm::json::Object description, llvm::function_ref<Circuit()> declare, unsigned inWidth,
                        unsigned outWidth, std::string_view source) {
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &insertion, auto location) {
          const math::Names names{.params = {{"N", math::Integer(2)}}};
          const auto width = exact.number(math::Rational(std::max(inWidth, outWidth)));
          declared::Circuit recorder(scope, exact, width);
          placeTerm(scope, recorder, exact, declare);
          ASSERT_FALSE(recorder.failed());
          const auto inventory = recorder.count();
          ASSERT_TRUE(inventory);
          const auto price = select::costOf(exact, *inventory, 0);
          for (const auto &[field, quantity] :
               {std::pair{"t", price.t}, {"r", price.r}, {"qubits", price.qubits}, {"gates", price.gates}}) {
            const auto value = exact.count(quantity, names);
            ASSERT_TRUE(value) << value.error().message;
            const auto concrete = value->as_natural_at_most(std::numeric_limits<std::int64_t>::max());
            ASSERT_TRUE(concrete);
            description[field] = *concrete;
          }
          const auto plan = std::move(recorder).takePlan();
          circuit::CircuitBuilder builder(insertion, location, "generated_declaration");
          const auto input = circuit::CircuitBuilder::qubits(builder.input(inWidth));
          const auto output = construct::outOf(builder, input, outWidth);
          construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
          ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, input, output)));
          builder.output(output);
          ASSERT_FALSE(builder.failure());
          ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
          const auto qasm = circuit::emitQasm(builder.circuit());
          ASSERT_TRUE(qasm) << qasm.error();
          description["counted"] = qasm->text;
          description["unitary"] = qasm->unitary;
          llvm::outs() << "qasm-case " << llvm::json::Value(std::move(description)) << '\n';
          llvm::outs().flush();
        },
        source);
  };

  for (const int trips : {0, 1, 2, 3, 5}) {
    emit(
        llvm::json::Object{{.K = "family", .V = "repeat"}, {.K = "trips", .V = trips}},
        [=] {
          const auto bit = column.qubits()[0];
          return repeat(Range(3, 3 + trips), [&](Index) {
            return sequence(h(bit), h(bit), controlled_by(bit, multiply_amplitude_by(phase(1, 4))));
          });
        },
        1, 1, kIdentityProgram);
  }
  for (const int trips : {0, 1, 2, 5}) {
    emit(
        llvm::json::Object{{.K = "family", .V = "shifted_inverse"}, {.K = "trips", .V = trips}},
        [=] {
          const auto bit = column.qubits()[0];
          const auto run = [&](int first) {
            return repeat(Range(first, first + trips), [&](Index) { return sequence(h(bit), z(bit)); });
          };
          return sequence(run(1), h(bit), run(4));
        },
        1, 1, kIdentityProgram);
    emit(
        llvm::json::Object{{.K = "family", .V = "phase_seam"}, {.K = "trips", .V = trips}},
        [=] {
          const auto bit = column.qubits()[0];
          return withTestRegisters(1, [&](Qubits workspace) {
            const auto phase = controlled_by(bit, multiply_amplitude_by(-1));
            return repeat(Range(trips), [&](Index) { return sequence(phase, h(workspace[0]), phase); });
          });
        },
        1, 1, kIdentityProgram);
  }
  for (const unsigned depth : {0U, 1U, 2U, 3U}) {
    for (const bool enabled : {false, true}) {
      emit(
          llvm::json::Object{
              {.K = "family", .V = "compute"}, {.K = "depth", .V = depth}, {.K = "enabled", .V = enabled}},
          [=] {
            const auto bit = column.qubits()[0];
            return withTestRegisters(depth, [&](Qubits workspace) -> Circuit {
              const auto prepared = enabled ? x(workspace) : sequence();
              if (depth == 0)
                return z(bit);
              if (depth == 1)
                return sequence(prepared, controlled_by(workspace[0], z(bit)), inverse(prepared));
              const auto middle = compute_use_uncompute({
                  .temporary_qubits = 1,
                  .compute =
                      [&](Qubits temporary) {
                        const auto gate = testAnd(temporary[0], workspace[0] == 1, workspace[1] == 1);
                        return depth == 2 ? gate : controlled_by(workspace[2], gate);
                      },
                  .use = [&](Qubits temporary) { return controlled_by(temporary[0], z(bit)); },
              });
              return sequence(prepared, middle, inverse(prepared));
            });
          },
          1, 1, kIdentityProgram);
    }
  }
  for (const bool enabled : {false, true}) {
    emit(
        llvm::json::Object{{.K = "family", .V = "shared"}, {.K = "enabled", .V = enabled}},
        [=] {
          const auto bit = column.qubits()[0];
          return withTestRegisters(2, [&](Qubits workspace) {
            const auto prepared = enabled ? x(workspace) : sequence();
            const auto middle = compute_use_uncompute({
                .temporary_qubits = 1,
                .compute =
                    [&](Qubits temporary) {
                      return controlled_by(workspace[0],
                                           controlled_by(workspace[1], sequence(h(temporary[0]), z(temporary[0]))));
                    },
                .use = [&](Qubits) { return z(bit); },
            });
            return sequence(prepared, middle, inverse(prepared));
          });
        },
        1, 1, kIdentityProgram);
  }
  for (const bool changes : {false, true}) {
    emit(
        llvm::json::Object{{.K = "family", .V = "projection"}, {.K = "changes", .V = changes}},
        [=] {
          const auto bit = column.qubits()[0];
          return withTestRegisters(1, [&](Qubits workspace) {
            const auto copy = cx(bit, workspace[0]);
            return sequence(copy, postselect(workspace[0] == 0), changes ? copy : sequence());
          });
        },
        1, 1, kIdentityProgram);
  }
  for (const bool contracting : {false, true}) {
    const auto inWidth = contracting ? 1U : 0U;
    const auto outWidth = contracting ? 0U : 1U;
    const auto source = std::format(R"mlir(module {{
      marble.program "" {{
        %u = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["{0}"], ["{1}"]>
        marble.return %u : !marble.matrix<["{0}"], ["{1}"]>
      }}
    }})mlir",
                                    1U << outWidth, 1U << inWidth);
    emit(
        llvm::json::Object{{.K = "family", .V = "rectangle"}, {.K = "contracting", .V = contracting}},
        [=] { return h((contracting ? column.qubits() : row.qubits())[0]); }, inWidth, outWidth, source);
  }
}

} // namespace
} // namespace marble::compile::testing
