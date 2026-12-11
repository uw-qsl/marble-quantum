#pragma once

#include <gtest/gtest.h>

#include "Certify/Facts.h"
#include "Construct/CircuitPlacement.h"
#include "Construct/ConstructionAdapter.h"
#include "Entry/Compilation.h"
#include "Saturate/Seed.h"
#include "Select/Combinators.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::compile::testing {
constexpr std::string_view kIdentityProgram = R"mlir(module {
  marble.program "N >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %id : !marble.matrix<["N"], ["N"]>
  }
})mlir";

namespace declared = construct::declaration;
namespace author = marble::declaration;

inline void placeTerm(declared::Scope &scope, declared::Circuit &placement, math::ExactExprs &exact,
                      llvm::function_ref<author::Circuit()> buildTerm) {
  author::detail::Arena arena;
  const author::detail::DeclarationBuild frame(arena);
  normalize::Build build(scope.queries);
  const math::Names names;
  construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
  normalize::declaration::DeclarationReading reading(scope, arena, context, exact);
  placement.interpret(reading, author::detail::Access::id(buildTerm()));
}

template <author::detail::CircuitTerm Term> Term sequenceTerms(llvm::ArrayRef<Term> terms) {
  const auto children = llvm::map_to_vector(terms, [](Term term) { return author::detail::Access::id(term); });
  return author::detail::Access::value<Term>(author::detail::DeclarationBuild::append(
      author::detail::Operation::sequence, Term::sort, children, std::source_location::current()));
}

template <class Body> author::Circuit withTestRegisters(author::Index width, Body &&body) {
  using namespace author::detail;
  const auto source = std::source_location::current();
  const auto storage = make<author::Qubits>(Operation::temporary, {Access::id(width)}, source);
  return make<author::Circuit>(Operation::keptStorage,
                               {Access::id(storage), Access::id(std::forward<Body>(body)(storage))}, source);
}

inline author::ReversibleCircuit testAnd(author::Qubit target, author::Condition first, author::Condition second) {
  using namespace author::detail;
  return make<author::ReversibleCircuit>(Operation::relativePhaseAnd,
                                         {Access::id(target), Access::id(first), Access::id(second)},
                                         std::source_location::current());
}

template <class Compute, class Use>
author::ReversibleCircuit reversibleComputation(author::Index width, Compute &&compute, Use &&use) {
  using namespace author::detail;
  const auto source = std::source_location::current();
  const auto storage = make<author::Qubits>(Operation::temporary, {Access::id(width)}, source);
  const author::ReversibleCircuit computed = std::forward<Compute>(compute)(storage);
  const author::ReversibleCircuit used = std::forward<Use>(use)(storage);
  return make<author::ReversibleCircuit>(
      Operation::computeUseUncompute,
      {Access::id(storage), Access::id(computed), Access::id(used), Access::id(inverse(computed, source))}, source);
}

struct CircuitClassTest : ::testing::Test {
  template <class Check> void withCircuit(Check &&check, std::string_view source = kIdentityProgram) {
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(source);
    ASSERT_TRUE(program.has_value()) << program.error();
    const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
    ASSERT_TRUE(seeded.has_value());
    auto &queries = *(*seeded)->queries;
    math::ExactExprs exact(queries.context(), queries.formulas());
    auto &dialect = MarbleDialect::of(program->getContext());
    auto *previous = dialect.setExact(&exact);
    const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
    const auto term = (*seeded)->written;
    const std::optional<math::XId> width = select::widthOf(exact, queries, queries.terms().at(term).type.getRows());
    ASSERT_TRUE(width.has_value());
    declared::Scope scope{.queries = queries, .term = term, .workReason = "testing the declared circuit contract"};
    const llvm::SaveAndRestore active(declared::FrameworkAccess::currentScope(), &scope);
    program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    auto insertion = mlir::OpBuilder::atBlockEnd((*program)->getParentOfType<mlir::ModuleOp>().getBody());
    std::forward<Check>(check)(scope, exact, *width, insertion, program->getLoc());
  }

  void checkGates(std::int64_t extent, std::optional<unsigned> expected,
                  llvm::function_ref<author::Circuit()> buildTerm,
                  llvm::function_ref<std::complex<double>(std::uint64_t)> diagonal = nullptr, bool checkPeak = false,
                  std::optional<unsigned> expectedQubits = std::nullopt) {
    withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &insertion, auto location) {
      SCOPED_TRACE(extent);
      const math::Names names{.params = {{"N", math::Integer(extent)}}};
      declared::Circuit counting(scope, exact, width);
      placeTerm(scope, counting, exact, buildTerm);
      ASSERT_FALSE(counting.failed());
      select::CountMemo memo;
      const auto inventory = counting.count();
      ASSERT_TRUE(inventory);
      const auto tally = select::tallyAt(exact, *inventory, 0, 0, names, memo, true);
      ASSERT_TRUE(tally.has_value()) << tally.error().message;
      ASSERT_NE(tally->gates.written(), nullptr);
      const auto bits = static_cast<unsigned>(math::register_width(math::Integer(extent)));
      circuit::CircuitBuilder builder(insertion, location, "declared_circuit_class");
      const auto input = builder.input(bits);
      const auto data = circuit::CircuitBuilder::qubits(input);
      auto &writtenExact = builder.exact();
      construct::LowerContext lower{
          .builder = builder, .exact = writtenExact, .queries = scope.queries, .names = names};
      const auto plan = std::move(counting).takePlan();
      ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
      builder.output(input);
      ASSERT_FALSE(builder.failure());
      ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
      const auto written = circuit::count(builder.circuit());
      if (expected) {
        EXPECT_EQ(written.gates, *expected);
      }
      if (expectedQubits) {
        EXPECT_EQ(written.qubits, *expectedQubits);
      }
      EXPECT_EQ(*tally->gates.written(), math::Integer::from_natural(written.gates));
      const auto registers = select::registersAt(exact, *inventory, names, memo);
      ASSERT_TRUE(registers.has_value()) << registers.error().message;
      math::OpenIntegers counts(exact);
      const auto price = select::countsOf(counts, select::withPeak(counts, *tally, *registers), *registers);
      if (checkPeak) {
        ASSERT_NE(price.qubits.written(), nullptr);
        EXPECT_EQ(*price.qubits.written(), math::Integer::from_natural(written.qubits));
      }
      ASSERT_NE(price.t.written(), nullptr);
      ASSERT_NE(price.r.written(), nullptr);
      ASSERT_NE(price.cliffords.written(), nullptr);
      EXPECT_EQ(*price.t.written(), math::Integer::from_natural(written.t));
      EXPECT_EQ(*price.r.written(), math::Integer::from_natural(written.r));
      EXPECT_EQ(*price.cliffords.written(), math::Integer::from_natural(written.cliffords));
      if (diagonal) {
        const auto block = circuit::simulate(builder.circuit());
        ASSERT_TRUE(block.has_value()) << block.error();
        const std::uint64_t states = std::uint64_t{1} << bits;
        for (std::uint64_t row = 0; row < states; ++row) {
          for (std::uint64_t column = 0; column < states; ++column) {
            const auto entry = row == column ? diagonal(row) : std::complex<double>();
            EXPECT_NEAR(std::abs(block->at(row, column) - entry), 0, 1e-9);
          }
        }
      }
    });
  }
};

} // namespace marble::compile::testing
