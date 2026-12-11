#include "../../tutorials/new_constructions/01_shifted_xor/ShiftedXor.h"
#include "ConstructionCircuitTest.h"

#include <format>

#include "Normalize/Declarations/DeclarationReading.h"
#include "marble/Support/InternalDiagnostic.h"

namespace marble::compile::testing {
namespace {
constexpr std::string_view kIdentityOnFourQubits = R"mlir(module {
  marble.program "" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["16"], ["16"]>
    marble.return %id : !marble.matrix<["16"], ["16"]>
  }
})mlir";

class TypedCircuitTest : public CircuitClassTest {
protected:
  template <class MakeCircuit, class Check> void withPlan(MakeCircuit &&make, Check &&check) {
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto location) {
          author::detail::Arena terms;
          const author::detail::DeclarationBuild building(terms);
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          normalize::declaration::DeclarationReading reading(scope, terms, match, exact);
          const author::Circuit term = std::forward<MakeCircuit>(make)(author::column.qubits());
          declared::Circuit placed(scope, exact, width);
          placed.interpret(reading, author::detail::Access::id(term));
          std::forward<Check>(check)(scope, placed, insertion, location);
        },
        kIdentityOnFourQubits);
  }

  template <class Build, class Permutation> void expectPermutation(Build &&make, Permutation &&outputForInput) {
    withPlan(std::forward<Build>(make), [&](declared::Scope &scope, declared::Circuit &placed, auto &insertion,
                                            auto location) {
      ASSERT_FALSE(scope.failed);
      ASSERT_FALSE(placed.failed());
      ASSERT_TRUE(placed.count());
      const auto plan = std::move(placed).takePlan();
      circuit::CircuitBuilder builder(insertion, location, "typed_circuit_test");
      const auto input = builder.input(4);
      const auto data = circuit::CircuitBuilder::qubits(input);
      const math::Names names;
      construct::LowerContext lower{
          .builder = builder, .exact = builder.exact(), .queries = scope.queries, .names = names};
      ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
      builder.output(input);
      ASSERT_FALSE(builder.failure());
      ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
      const auto matrix = circuit::simulate(builder.circuit());
      ASSERT_TRUE(matrix) << matrix.error();
      for (unsigned column = 0; column != 16; ++column)
        for (unsigned row = 0; row != 16; ++row)
          EXPECT_NEAR(std::abs(matrix->at(row, column) - (row == outputForInput(column) ? 1.0 : 0.0)), 0.0, 1e-9);
    });
  }
};

TEST_F(TypedCircuitTest, TwoVaryingControlsUseTheirFullPositions) {
  for (const unsigned trips : {0U, 1U, 2U}) {
    for (const bool reverse : {false, true}) {
      for (const int secondValue : {0, 1}) {
        SCOPED_TRACE(::testing::Message() << trips << ' ' << reverse << ' ' << secondValue);
        expectPermutation(
            [=](author::Qubits q) {
              return repeat(author::Range(trips), [&](author::Index k) {
                const auto first = q[k] == 1;
                const auto second = q[k + 1] == secondValue;
                return reverse ? controlled_by(second, controlled_by(first, x(q[3])))
                               : controlled_by(first, controlled_by(second, x(q[3])));
              });
            },
            [=](unsigned input) {
              unsigned output = input;
              for (unsigned k = 0; k < trips; ++k)
                if (((input >> k) & 1U) == 1 && ((input >> (k + 1U)) & 1U) == static_cast<unsigned>(secondValue))
                  output ^= 8U;
              return output;
            });
      }
    }
  }
}

TEST_F(TypedCircuitTest, IndexMustBeInsideTheSelectedRegister) {
  for (const int start : {0, 1}) {
    for (const int length : {0, 1, 2}) {
      for (const bool filtered : {false, true}) {
        for (const bool atEnd : {false, true}) {
          if (!atEnd && length == 0)
            continue;
          const int position = atEnd ? length : length - 1;
          SCOPED_TRACE(::testing::Message() << start << ' ' << length << ' ' << filtered << ' ' << position);
          withPlan(
              [=](author::Qubits q) {
                const auto slice = q.from(start).lowest(length);
                if (filtered)
                  return x(slice.where([](author::Index) { return true; })[position]);
                return x(slice[position]);
              },
              [&](declared::Scope &scope, declared::Circuit &placed, auto &, auto) {
                EXPECT_EQ(scope.failed || placed.failed(), atEnd);
              });
        }
      }
    }
  }
}

// A check of the placed circuit's own that fails after the meter in force refused is the stop's, never a fault
// (MatchContext::reportInternalError): the refusal is what is reported. With work left the same check, here a position
// past its slice, is the compiler's fault. The declaration reader's own checks (DeclarationReading::fault) follow the
// same rule.
TEST_F(TypedCircuitTest, AFailedCheckAfterTheMeterRefusedIsTheRefusal) {
  for (const bool afterARefusal : {true, false}) {
    SCOPED_TRACE(afterARefusal);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto location) {
          bool fault = false;
          std::string errors;
          const mlir::ScopedDiagnosticHandler observe(location.getContext(), [&](mlir::Diagnostic &diagnostic) {
            fault = fault || isCompilerFault(diagnostic);
            errors += diagnostic.str();
            return mlir::success();
          });
          author::detail::Arena terms;
          const author::detail::DeclarationBuild building(terms);
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          normalize::declaration::DeclarationReading reading(scope, terms, match, exact);
          const author::Circuit term = x(author::column.qubits().lowest(1)[1]);
          const math::MeterScope stop(scope.queries.context(), math::ScopeKind::circuit,
                                      afterARefusal ? 1 : math::Budget{}.compilation_steps);
          if (afterARefusal) {
            EXPECT_FALSE(scope.queries.context()
                             .spend_ops(math::SaturatingCount(2) * math::kStepOps, "work past the scope's")
                             .has_value());
          }
          declared::Circuit placed(scope, exact, width);
          placed.interpret(reading, author::detail::Access::id(term));
          EXPECT_TRUE(scope.failed || placed.failed());
          EXPECT_EQ(fault, !afterARefusal) << errors;
          fault = false;
          errors.clear();
          EXPECT_FALSE(reading.fault("A value the declaration reads must be known", std::source_location::current()));
          EXPECT_TRUE(scope.failed);
          EXPECT_EQ(fault, !afterARefusal) << errors;
          EXPECT_NE(errors.find("reading a construction declaration"), std::string::npos) << errors;
        },
        kIdentityOnFourQubits);
  }
}

TEST_F(TypedCircuitTest, ProofConditionCanChooseACircuit) {
  for (const int extent : {1, 2, 3, 4, 5}) {
    for (const bool negate : {false, true}) {
      const bool expectedX = (extent == 1 || extent == 2 || extent == 4) != negate;
      expectPermutation(
          [=](author::Qubits q) {
            const auto proof = author::is_power_of_two(author::Index(extent));
            return if_(negate ? !proof : proof, x(q[0]), author::sequence());
          },
          [=](unsigned input) { return expectedX ? input ^ 1U : input; });
    }
  }
}

TEST_F(TypedCircuitTest, SharedSubcircuitsUnderEmptyControlsAreVisitedOnce) {
  for (const bool asQubits : {false, true}) {
    std::size_t previousVisits = 0;
    for (const int depth : {2, 4, 6, 8, 10}) {
      withPlan(
          [=](author::Qubits q) {
            std::optional work(x(q[0]));
            for (int level = 0; level < depth; ++level) {
              const auto previous = *work;
              if (asQubits)
                work.emplace(sequence(controlled_by(q.lowest(0), previous), controlled_by(q.lowest(0), previous)));
              else
                work.emplace(sequence(controlled_by(author::Condition(true), previous),
                                      controlled_by(author::Condition(true), previous)));
            }
            return *work;
          },
          [&](declared::Scope &scope, declared::Circuit &placed, auto &, auto) {
            ASSERT_FALSE(scope.failed);
            ASSERT_FALSE(placed.failed());
            ASSERT_TRUE(placed.count());
            EXPECT_GT(placed.visitedGates(), 0U);
            if (depth >= 8)
              EXPECT_LE(placed.visitedGates(), 2 * previousVisits) << depth;
            previousVisits = placed.visitedGates();
          });
    }
  }
}
} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {
template <int Extent> struct DiagonalAtOneExtent : author::Construction<{.family = "test", .name = "sized diagonal"}> {
  author::Pattern lhs() const { return diagonal_with_entry(author::Formula(1), author::Range(Extent)); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const { return author::sequence(); }
};

TEST_F(CircuitClassTest, DiagonalPatternKeepsItsExplicitRange) {
  for (const int extent : {1, 2, 3, 4, 5}) {
    const std::string range = std::to_string(extent);
    const auto source = std::format(R"mlir(module {{
      marble.program "" {{
        %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["{}"], ["{}"]>
        marble.return %id : !marble.matrix<["{}"], ["{}"]>
      }}
    }})mlir",
                                    range, range, range, range);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          const auto check = [&]<int Expected>() {
            const auto &construction = declared::constructionFor<DiagonalAtOneExtent<Expected>>();
            const auto candidates = construction.match(context, scope.entry(), {});
            ASSERT_TRUE(mlir::succeeded(candidates));
            EXPECT_EQ(candidates->size(), static_cast<unsigned>(Expected == extent));
          };
          SCOPED_TRACE(extent);
          check.template operator()<2>();
          check.template operator()<3>();
          check.template operator()<4>();
        },
        source);
  }
}
} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {
TEST_F(TypedCircuitTest, ExactUnitKeepsItsMeaningInsideArithmetic) {
  for (const int magnitude : {1, 2, 7}) {
    for (const int spelling : {0, 1, 2, 3}) {
      SCOPED_TRACE(::testing::Message() << magnitude << ' ' << spelling);
      expectPermutation(
          [=](author::Qubits) {
            const auto unit = sign(author::Formula(magnitude));
            if (spelling == 1)
              return multiply_amplitude_by(author::Formula(1) * unit);
            if (spelling == 2)
              return multiply_amplitude_by(unit + 0);
            if (spelling == 3)
              return multiply_amplitude_by(abs(author::Formula(-1)));
            return multiply_amplitude_by(unit);
          },
          [](unsigned input) { return input; });
    }
  }
}
} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {
TEST_F(CircuitClassTest, ShiftedPermutationsKeepTheirExactMatrixFacts) {
  for (const int shift : {1, 2}) {
    for (const bool transpose : {false, true}) {
      const auto entry = transpose ? std::format("[$j == ($i xor ($i >> {}))]", shift)
                                   : std::format("[$i == ($j xor ($j >> {}))]", shift);
      const auto source = std::format(R"mlir(module {{
        marble.program "" {{
          %map = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["16"], ["16"]>
          marble.return %map : !marble.matrix<["16"], ["16"]>
        }}
      }})mlir",
                                      entry);
      SCOPED_TRACE(entry);
      withCircuit(
          [&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
            normalize::Build build(scope.queries);
            const math::Names names;
            construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
            const auto &construction = declared::constructionFor<author::ShiftedXor>();
            const auto candidates = construction.match(context, scope.entry(), {});
            ASSERT_TRUE(mlir::succeeded(candidates));
            ASSERT_EQ(candidates->size(), 1U);
            EXPECT_TRUE(candidates->front().sigma1);
            EXPECT_TRUE(candidates->front().isometry);
            EXPECT_TRUE(candidates->front().coisometry);
          },
          source);
    }
  }
}
} // namespace
} // namespace marble::compile::testing
