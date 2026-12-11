// The constant adder under controls: its lemma (Construct/Arithmetic.h's adderUnderLemma) priced under each number of
// controls in force against its circuit (circuit::addConstantUnder) counted, for 0 to 3 controls split between those in
// force and its own: T, R, ANDs, gates, qubits and Cliffords alike, as an expression and at the target, and with the
// controls in force put on the inventory (select::controlled) as a combinator's branch does; every constant up to w
// = 6. The ANDs are one fold of the controls and one AND per carry, whatever k's popcount.

#include <format>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"

#include "Construct/Arithmetic.h"
#include "Select/Inventory.h"
#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::construct {
namespace {

using circuit::CircuitBuilder;
using circuit::Control;
using circuit::Qubit;

class ConstantAdderUnderTest : public ::testing::Test {
protected:
  ConstantAdderUnderTest() : module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
    context_.loadDialect<circuit::CircuitDialect, MarbleDialect>();
  }
  math::ExactExprs &x() { return MarbleDialect::of(&context_).exact(); }
  math::XId number(std::int64_t v) { return x().number(math::Rational(v)); }

  // The gadget on w qubits under `inForce` controls in force and `own` of its own (literals alternating 1, 0), counted.
  circuit::Counts written(unsigned w, std::int64_t k, unsigned inForce, unsigned own) {
    mlir::OpBuilder ops(&context_);
    ops.setInsertionPointToEnd(module_->getBody());
    CircuitBuilder b(ops, mlir::UnknownLoc::get(&context_), "g");
    const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(w + inForce + own));
    std::vector<Control> held;
    std::vector<Control> mine;
    for (unsigned j = 0; j < inForce + own; ++j) {
      (j < inForce ? held : mine).push_back(Control{.qubit = q[w + j], .value = j % 2 == 0});
    }
    {
      const CircuitBuilder::Controlled under(b, held);
      circuit::addConstantUnder(b, llvm::ArrayRef(q).take_front(w), math::Integer(k), mine);
    }
    b.output(q);
    return circuit::count(b.circuit());
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
};

TEST_F(ConstantAdderUnderTest, TheLemmaIsTheCircuitUnderEachNumberOfControls) {
  const math::Names none;
  for (unsigned w = 1; w <= 8; ++w) {
    const auto top = static_cast<std::int64_t>(std::uint64_t{1} << w);
    const auto half = static_cast<std::int64_t>(std::uint64_t{1} << (w / 2));
    // every constant up to w = 6; past it 0, 1, 2^w − 1, one with middle ones, one with trailing zeros, 2^(w − 1)
    std::vector<std::int64_t> constants{0, 1, top - 1, 5 % top, (3 * half) % top, top / 2};
    if (w <= 6) {
      constants.resize(static_cast<std::size_t>(top));
      std::ranges::iota(constants, std::int64_t{0});
    }
    for (const std::int64_t k : constants) {
      for (unsigned c = 0; c <= 3; ++c) {
        for (unsigned inForce = 0; inForce <= c; ++inForce) {
          const unsigned own = c - inForce;
          const circuit::Counts counts = written(w, k, inForce, own);
          select::Inventory inventory{.width = number(w + c), .ancillas = number(0), .temporaries = number(0)};
          inventory.beside = adderUnderLemma(x(), number(w), number(k), own, number(1), inventory);
          const std::string where = std::format("w={} k={} c={} in force={}", w, k, c, inForce);
          const auto at = [&](math::XId v) { return *x().count(v, none); };
          const auto as = [](std::uint64_t v) { return math::Integer(static_cast<std::int64_t>(v)); };
          // the controls in force priced as `extra`, and put on the groups as a branch puts them (none then extra)
          for (const auto &[priced, extra] :
               {std::pair(inventory, inForce), std::pair(select::controlled(inventory, inForce), 0U)}) {
            const select::GateCost cost = select::costOf(x(), priced, extra);
            EXPECT_EQ(at(cost.t), as(counts.t)) << where;
            EXPECT_EQ(at(cost.r), as(counts.r)) << where;
            EXPECT_EQ(at(cost.ands), as(counts.ands)) << where;
            EXPECT_EQ(at(cost.gates), as(counts.gates)) << where;
            EXPECT_EQ(at(cost.qubits), as(counts.qubits)) << where;
            EXPECT_EQ(at(select::cliffordsOf(x(), priced, extra)), as(counts.cliffords)) << where;
            select::CountMemo memo;
            const auto tally = select::tallyAt(x(), priced, extra, 0, none, memo, true);
            const auto registers = select::registersAt(x(), priced, none, memo);
            ASSERT_TRUE(tally.has_value() && registers.has_value()) << where;
            math::OpenIntegers arithmetic(x());
            const select::GateCounts numeric =
                select::countsOf(arithmetic, select::withPeak(arithmetic, *tally, *registers), *registers);
            EXPECT_EQ(numeric.ands, as(counts.ands)) << where;
            EXPECT_EQ(numeric.gates, as(counts.gates)) << where;
            EXPECT_EQ(numeric.qubits, as(counts.qubits)) << where;
            EXPECT_EQ(numeric.cliffords, as(counts.cliffords)) << where;
          }
          // one fold of the c controls, then one AND per carry
          const auto carries = static_cast<std::int64_t>(w) - 1 -
                               static_cast<std::int64_t>(math::trailing_zeros(math::Integer(k == 0 ? 1 : k)));
          const std::int64_t ands = k == 0   ? 0
                                    : c == 0 ? std::max<std::int64_t>(0, carries - 1)
                                             : (static_cast<std::int64_t>(c) - 1) + std::max<std::int64_t>(0, carries);
          EXPECT_EQ(as(counts.ands), math::Integer(ands)) << where;
        }
      }
    }
  }
}

} // namespace
} // namespace marble::construct
