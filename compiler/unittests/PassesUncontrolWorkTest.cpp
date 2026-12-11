// The counted work of the uncontrol pass (PassesUncontrol.cpp) on circuits where many gates read implication sets that
// share most of their literals: a carry forked in two and joined again, a chain of such forks, repeated writes under
// a forked carry, and repeated gates on a qubit whose implications have all gone stale. Each ladder doubles the
// circuit, and the work over the upper half of the ladder must grow linearly in the circuit's gates, up to one factor
// of the depth of a set's tree (logarithmic in the literals): never with the size of the shared part at every gate.

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Passes.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::circuit {
namespace {

// The rungs: each circuit is about twice the one before. The upper half starts at the middle rung.
constexpr std::array<unsigned, 7> rungs = {16, 32, 64, 128, 256, 512, 1024};

// Linear work in the gates, times at most the growth of a tree's depth (log2 of the literals, at least 8 at the
// middle rung, so at most (8 + 3) / 8 over the three doublings of the upper half: log2(11 / 8) / 3 = 0.15), with
// slack. A pass that reads the shared part of the sets at every gate grows with exponent 2.
constexpr double linearWithOneLogarithm = 1.25;

struct Rung {
  std::uint64_t gates = 0;
  std::uint64_t visits = 0;
};

double upperHalfExponent(const std::vector<Rung> &ladder) {
  const Rung &middle = ladder[ladder.size() / 2];
  const Rung &last = ladder.back();
  return std::log(static_cast<double>(last.visits) / static_cast<double>(middle.visits)) /
         std::log(static_cast<double>(last.gates) / static_cast<double>(middle.gates));
}

std::string describe(const std::vector<Rung> &ladder) {
  std::string out;
  for (const Rung &rung : ladder) {
    out += std::to_string(rung.gates) + " gates: " + std::to_string(rung.visits) + " visits; ";
  }
  return out;
}

class PassesUncontrolWorkTest : public ::testing::Test {
protected:
  PassesUncontrolWorkTest() : context_(registry()), module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
    context_.loadDialect<CircuitDialect, MarbleDialect>();
  }
  static mlir::DialectRegistry registry() {
    mlir::DialectRegistry out;
    registerCircuitDialect(out);
    return out;
  }
  CircuitBuilder make(llvm::StringRef name) {
    builder_ = std::make_unique<mlir::OpBuilder>(&context_);
    builder_->setInsertionPointToEnd(module_->getBody());
    return CircuitBuilder(*builder_, mlir::UnknownLoc::get(&context_), name);
  }
  // The pass's work on the circuit, which drops no control: no gate in these circuits has an inverse partner.
  static Rung measure(CircuitBuilder &b) {
    EXPECT_TRUE(mlir::succeeded(mlir::verify(b.circuit())));
    Rung rung{.gates = count(b.circuit()).gates};
    UncontrolWork work;
    EXPECT_EQ(uncontrolConjugationsWithWork(b.circuit(), work), 0U);
    rung.visits = work.literalVisits;
    return rung;
  }
  static Control on(Qubit q, bool value = true) { return Control{.qubit = q, .value = value}; }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<mlir::OpBuilder> builder_;
};

// A carry of k wires forks into two carries, each read by k further ANDs: every join reads two sets that share the
// carry's k literals and differ in two.
TEST_F(PassesUncontrolWorkTest, JoinsOfAForkedCarryReadOnlyWhereItsSetsDiffer) {
  std::vector<Rung> ladder;
  for (const unsigned k : rungs) {
    auto b = make("forked-carry");
    const auto wires = CircuitBuilder::qubits(b.input(k + 2));
    const auto carries = CircuitBuilder::qubits(b.alloc((2 * k) + 2));
    Qubit prefix = wires[0];
    for (unsigned i = 0; i < k; ++i) {
      b.andGate(carries[i], on(prefix), on(wires[i + 1]));
      prefix = carries[i];
    }
    const Qubit left = carries[k];
    const Qubit right = carries[k + 1];
    b.andGate(left, on(prefix), on(wires[k + 1]));
    b.andGate(right, on(prefix), on(wires[k + 1], false));
    for (unsigned i = 0; i < k; ++i) {
      b.andGate(carries[k + 2 + i], on(left), on(right));
    }
    b.postselect(carries.front().reg);
    b.output(wires);
    ladder.push_back(measure(b));
  }
  RecordProperty("ladder", describe(ladder));
  EXPECT_LE(upperHalfExponent(ladder), linearWithOneLogarithm) << describe(ladder);
}

// k forks in a row: a carry forks on a wire and its two branches join into the next carry. Each join reads two sets
// that share everything before the fork.
TEST_F(PassesUncontrolWorkTest, AChainOfForksAndJoinsReadsEachForkOnce) {
  std::vector<Rung> ladder;
  for (const unsigned k : rungs) {
    auto b = make("fork-chain");
    const auto wires = CircuitBuilder::qubits(b.input(k + 1));
    const auto carries = CircuitBuilder::qubits(b.alloc(3 * k));
    Qubit carry = wires[0];
    for (std::size_t i = 0; i < k; ++i) {
      const Qubit left = carries[3 * i];
      const Qubit right = carries[(3 * i) + 1];
      b.andGate(left, on(carry), on(wires[i + 1]));
      b.andGate(right, on(carry), on(wires[i + 1], false));
      carry = carries[(3 * i) + 2];
      b.andGate(carry, on(left), on(right));
    }
    b.postselect(carries.front().reg);
    b.output(wires);
    ladder.push_back(measure(b));
  }
  RecordProperty("ladder", describe(ladder));
  EXPECT_LE(upperHalfExponent(ladder), linearWithOneLogarithm) << describe(ladder);
}

// A carry of k wires forks into three carries a, c and b; then k rounds of an X on a and an X on c, both under b. Each
// write keeps of the target's set what the control's set shares with it: two sets that share the carry's k literals.
TEST_F(PassesUncontrolWorkTest, WritesUnderAForkedCarryReadOnlyWhereTheSetsDiffer) {
  std::vector<Rung> ladder;
  for (const unsigned k : rungs) {
    auto b = make("writes-under-a-fork");
    const auto wires = CircuitBuilder::qubits(b.input(k + 4));
    const auto carries = CircuitBuilder::qubits(b.alloc(k + 3));
    Qubit prefix = wires[0];
    for (unsigned i = 0; i < k; ++i) {
      b.andGate(carries[i], on(prefix), on(wires[i + 1]));
      prefix = carries[i];
    }
    const Qubit a = carries[k];
    const Qubit c = carries[k + 1];
    const Qubit under = carries[k + 2];
    b.andGate(a, on(prefix), on(wires[k + 1]));
    b.andGate(c, on(prefix), on(wires[k + 2]));
    b.andGate(under, on(prefix), on(wires[k + 3]));
    for (unsigned i = 0; i < k; ++i) {
      b.x(a, {on(under)});
      b.x(c, {on(under)});
    }
    b.postselect(carries.front().reg);
    b.output(wires);
    ladder.push_back(measure(b));
  }
  RecordProperty("ladder", describe(ladder));
  EXPECT_LE(upperHalfExponent(ladder), linearWithOneLogarithm) << describe(ladder);
}

// Two carries over k wires, every wire and every carry below them then written, so that nothing either carry implied
// holds any more; then k rounds of a Z on each. Whether a gate's target still implies a literal is asked at every
// gate: the stale literals are read once, not at each of the k gates.
TEST_F(PassesUncontrolWorkTest, StaleImplicationsAreReadOnce) {
  std::vector<Rung> ladder;
  for (const unsigned k : rungs) {
    auto b = make("stale-implications");
    const auto wires = CircuitBuilder::qubits(b.input(k + 2));
    const auto carries = CircuitBuilder::qubits(b.alloc(k + 1));
    Qubit prefix = wires[0];
    for (unsigned i = 0; i < k; ++i) {
      b.andGate(carries[i], on(prefix), on(wires[i + 1]));
      prefix = carries[i];
    }
    const Qubit first = carries[k - 1];
    const Qubit second = carries[k];
    b.andGate(second, on(carries[k - 2]), on(wires[k + 1]));
    for (const Qubit &wire : wires) {
      b.x(wire);
    }
    for (unsigned i = 0; i + 1 < k; ++i) {
      b.x(carries[i]);
    }
    for (unsigned i = 0; i < k; ++i) {
      b.z(first);
      b.z(second);
    }
    b.postselect(carries.front().reg);
    b.output(wires);
    ladder.push_back(measure(b));
  }
  RecordProperty("ladder", describe(ladder));
  EXPECT_LE(upperHalfExponent(ladder), linearWithOneLogarithm) << describe(ladder);
}

} // namespace
} // namespace marble::circuit
