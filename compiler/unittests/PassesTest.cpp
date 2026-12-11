// The circuit passes (Passes.h): each circuit simulated before and after a pass,
// its unitary unchanged on every input, and its T, R, ANDs and gates never more; the pairs and spans each move takes,
// and those it must leave, by hand; then random circuits of conjugations under controls.

#include <cmath>
#include <complex>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Passes.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::circuit {
namespace {

class PassesTest : public ::testing::Test {
protected:
  PassesTest() : context_(registry()), module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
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
  math::ExactExprs &exact() { return MarbleDialect::of(&context_).exact(); }
  math::XId angle(std::int64_t p, std::int64_t q) { // an R angle: (p/q)·arccos(1/3)
    math::ExactExprs &x = exact();
    return x.mul(x.number(*math::Rational::fraction(math::Integer(p), math::Integer(q))),
                 x.acos(x.number(*math::Rational::fraction(math::Integer(1), math::Integer(3)))));
  }

  // The pass applied to `circuit`, its block and counts compared with a copy's before it; the counts after.
  Counts expectPreserved(CircuitOp circuit, std::uint64_t (*pass)(CircuitOp), std::uint64_t *moved = nullptr) {
    mlir::OpBuilder at(&context_);
    at.setInsertionPointToEnd(module_->getBody());
    auto before = mlir::cast<CircuitOp>(at.clone(*circuit));
    const Counts was = count(before);
    const std::uint64_t made = pass(circuit);
    if (moved != nullptr) {
      *moved = made;
    }
    EXPECT_TRUE(mlir::succeeded(mlir::verify(circuit)));
    const std::expected<Block, std::string> a = simulate(before);
    const std::expected<Block, std::string> b = simulate(circuit);
    EXPECT_TRUE(a.has_value()) << (a.has_value() ? "" : a.error());
    EXPECT_TRUE(b.has_value()) << (b.has_value() ? "" : b.error());
    if (a.has_value() && b.has_value()) {
      EXPECT_EQ(a->rows, b->rows);
      for (std::size_t k = 0; k < a->entries.size(); ++k) {
        EXPECT_NEAR(std::abs(a->entries[k] - b->entries[k]), 0.0, 1e-12) << k;
      }
    }
    const Counts now = count(circuit);
    EXPECT_LE(now.t + now.r, was.t + was.r); // T alone may grow: a controlled T's three R as one T (Passes.h)
    EXPECT_LE(now.r, was.r);
    EXPECT_LE(now.ands, was.ands);
    if (pass ==
        uncontrolConjugations) { // fewer controls hold no more temporaries; a shared-controls ladder may hold more
      EXPECT_LE(now.qubits, was.qubits);
    }
    // a multi-controlled gate's implied ANDs and uncomputes are gates (Passes.h)
    EXPECT_LE(now.gates + 2 * now.ands, was.gates + 2 * was.ands);
    before.erase();
    return now;
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<mlir::OpBuilder> builder_;
};

Qubit q(mlir::Value reg, unsigned bit) { return Qubit{.reg = reg, .bit = bit}; }
Control on(mlir::Value reg, unsigned bit, bool value = true) { return Control{.qubit = q(reg, bit), .value = value}; }

// c(G)·c(M)·c(G⁻¹), G a rotation under its own control: G drops c, M keeps it.
TEST_F(PassesTest, AConjugationUnderABranchDropsTheBranch) {
  CircuitBuilder b = make("conjugation");
  const mlir::Value x = b.input(4); // bit 3 the branch
  const Control c = on(x, 3, false);
  b.ry(q(x, 0), angle(1, 1), {c, on(x, 1, false)});
  b.ry(q(x, 1), angle(1, 2), {c, on(x, 0)});
  b.x(q(x, 2), {c, on(x, 0)});
  b.ry(q(x, 0), exact().neg(angle(1, 1)), {c, on(x, 1, false)});
  b.output(x);
  const Counts was = count(b.circuit());
  std::uint64_t moved = 0;
  const Counts now = expectPreserved(b.circuit(), uncontrolConjugations, &moved);
  EXPECT_EQ(moved, 1U);
  EXPECT_EQ(now.ands + 2, was.ands); // the pair's two implied ANDs
  EXPECT_EQ(now.r, was.r);
}

TEST_F(PassesTest, AConjugationIsKeptWhereTheMiddleLeavesTheControl) {
  const auto build = [&](llvm::StringRef name, int variant) {
    CircuitBuilder b = make(name);
    const mlir::Value x = b.input(4);
    const Control c = on(x, 3);
    b.ry(q(x, 0), angle(1, 1), {c, on(x, 1)});
    if (variant == 0) {
      b.x(q(x, 1)); // writes G's control, not under c
    } else if (variant == 1) {
      b.x(q(x, 3)); // writes c
    } else if (variant == 2) {
      b.h(q(x, 0)); // writes G's target
    } else {
      b.ry(q(x, 0), angle(1, 3), {on(x, 3, false)}); // under the other branch, on G's target
    }
    b.ry(q(x, 0), exact().neg(angle(1, 1)), {c, on(x, 1)});
    b.output(x);
    return b.circuit();
  };
  for (int variant = 0; variant < 4; ++variant) {
    std::uint64_t moved = 1;
    expectPreserved(build("kept", variant), uncontrolConjugations, &moved);
    EXPECT_EQ(moved, 0U) << variant;
  }
}

// A middle gate not under c that commutes with G: disjoint qubits, or reading G's control where G reads it too, or a
// diagonal on a qubit G only reads. The middle commutes with G under neither control, so both drop, one a sweep.
TEST_F(PassesTest, AMiddleThatCommutesKeepsThePair) {
  const auto build = [&](llvm::StringRef name, int variant) {
    CircuitBuilder b = make(name);
    const mlir::Value x = b.input(5);
    const Control c = on(x, 4);
    b.ry(q(x, 0), angle(2, 3), {c, on(x, 1)});
    if (variant == 0) {
      b.h(q(x, 2)); // disjoint
    } else if (variant == 1) {
      b.x(q(x, 2), {on(x, 1)}); // reads G's control
    } else if (variant == 2) {
      b.z(q(x, 1)); // a diagonal on G's control
    } else {
      b.x(q(x, 2), {on(x, 4, false)}); // reads c's qubit, the other value
    }
    b.ry(q(x, 0), exact().neg(angle(2, 3)), {c, on(x, 1)});
    b.output(x);
    return b.circuit();
  };
  for (int variant = 0; variant < 4; ++variant) {
    std::uint64_t moved = 0;
    const Counts now = expectPreserved(build("commutes", variant), uncontrolConjugations, &moved);
    EXPECT_EQ(moved, 2U) << variant;
    EXPECT_EQ(now.ands, 0U) << variant;
  }
}

// An AND of c and a data bit is 0 wherever c is off: a gate under it is under c, though c is not among its controls.
TEST_F(PassesTest, AnAndOfTheBranchCarriesTheBranch) {
  CircuitBuilder b = make("implied");
  const mlir::Value x = b.input(4);
  const Control c = on(x, 3, false);
  b.ry(q(x, 0), angle(1, 1), {c, on(x, 1, false)});
  const mlir::Value t = b.temporary(1);
  {
    const CircuitBuilder::Uncontrolled none(b);
    b.andGate(q(t, 0), c, on(x, 0, false)); // reads G's target under c
    const mlir::Value u = b.temporary(1);
    b.andGate(q(u, 0), on(t, 0), on(x, 2)); // under c through t
    b.x(q(x, 1), {on(u, 0)});               // writes G's control, under c through u and t
    b.unand(q(u, 0), on(t, 0), on(x, 2));
    b.free(u);
    b.unand(q(t, 0), c, on(x, 0, false));
  }
  b.free(t);
  b.ry(q(x, 0), exact().neg(angle(1, 1)), {c, on(x, 1, false)});
  b.output(x);
  std::uint64_t moved = 0;
  expectPreserved(b.circuit(), uncontrolConjugations, &moved);
  EXPECT_EQ(moved, 1U);
}

// The inverse pairs: S and S†, T and T†, X, Z, H, SWAP, and a rotation at an angle whose negation is written another
// way; a rotation at the same angle twice is no pair.
TEST_F(PassesTest, TheInversePairs) {
  math::ExactExprs &x = exact();
  const math::XId theta = angle(1, 1);
  const math::XId minus = x.sub(x.mul(x.number(math::Rational(2)), x.pi()),
                                x.add(theta, x.mul(x.number(math::Rational(2)), x.pi()))); // −θ, another form
  struct Case {
    std::function<void(CircuitBuilder &, mlir::Value, llvm::ArrayRef<Control>)> first, second;
    bool pair;
  };
  const std::vector<Case> cases{
      {.first = [](auto &b, auto r, auto cs) { b.s(q(r, 0), cs); },
       .second = [](auto &b, auto r, auto cs) { b.sdg(q(r, 0), cs); },
       .pair = true},
      {.first = [](auto &b, auto r, auto cs) { b.sdg(q(r, 0), cs); },
       .second = [](auto &b, auto r, auto cs) { b.s(q(r, 0), cs); },
       .pair = true},
      {.first = [](auto &b, auto r, auto cs) { b.x(q(r, 0), cs); },
       .second = [](auto &b, auto r, auto cs) { b.x(q(r, 0), cs); },
       .pair = true},
      {.first = [](auto &b, auto r, auto cs) { b.z(q(r, 0), cs); },
       .second = [](auto &b, auto r, auto cs) { b.z(q(r, 0), cs); },
       .pair = true},
      {.first = [](auto &b, auto r, auto cs) { b.h(q(r, 0), cs); },
       .second = [](auto &b, auto r, auto cs) { b.h(q(r, 0), cs); },
       .pair = true},
      {.first = [](auto &b, auto r, auto cs) { b.swap(q(r, 0), q(r, 2), cs); },
       .second = [](auto &b, auto r, auto cs) { b.swap(q(r, 2), q(r, 0), cs); },
       .pair = true},
      {.first = [&](auto &b, auto r, auto cs) { b.ry(q(r, 0), theta, cs); },
       .second = [&](auto &b, auto r, auto cs) { b.ry(q(r, 0), minus, cs); },
       .pair = true},
      {.first = [&](auto &b, auto r, auto cs) { b.rz(q(r, 0), theta, cs); },
       .second = [&](auto &b, auto r, auto cs) { b.rz(q(r, 0), x.neg(theta), cs); },
       .pair = true},
      {.first = [&](auto &b, auto r, auto cs) { b.phase(q(r, 0), theta, cs); },
       .second = [&](auto &b, auto r, auto cs) { b.phase(q(r, 0), x.neg(theta), cs); },
       .pair = true},
      {.first = [&](auto &b, auto r, auto cs) { b.ry(q(r, 0), theta, cs); },
       .second = [&](auto &b, auto r, auto cs) { b.ry(q(r, 0), theta, cs); },
       .pair = false},
      {.first = [](auto &b, auto r, auto cs) { b.s(q(r, 0), cs); },
       .second = [](auto &b, auto r, auto cs) { b.s(q(r, 0), cs); },
       .pair = false},
      {.first = [&](auto &b, auto r, auto cs) { b.ry(q(r, 0), theta, cs); },
       .second = [&](auto &b, auto r, auto cs) { b.rz(q(r, 0), x.neg(theta), cs); },
       .pair = false},
  };
  for (std::size_t k = 0; k < cases.size(); ++k) {
    CircuitBuilder b = make("pair");
    const mlir::Value r = b.input(4);
    const llvm::SmallVector<Control> controls{on(r, 3), on(r, 1, false)};
    cases[k].first(b, r, controls);
    b.ry(q(r, 1), angle(1, 7), {on(r, 3)}); // a middle under c = r[3]
    cases[k].second(b, r, controls);
    b.output(r);
    std::uint64_t moved = 0;
    expectPreserved(b.circuit(), uncontrolConjugations, &moved);
    EXPECT_EQ(moved, cases[k].pair ? 1U : 0U) << k;
  }
}

// An AND's target implies its inputs only while they are not written: t = x3 ∧ x2, X on x3, then a
// gate under t is not under x3, and H on x0 under x3 around it keeps its control (for x3 = x2 = 1 the circuit applies
// X to x0; dropping the control would apply H·X·H = Z).
TEST_F(PassesTest, AnImpliedLiteralEndsWhereItsQubitIsWritten) {
  CircuitBuilder b = make("stale");
  const mlir::Value x = b.input(4);
  const mlir::Value t = b.temporary(1);
  {
    const CircuitBuilder::Uncontrolled none(b);
    b.andGate(q(t, 0), on(x, 3), on(x, 2));
    b.x(q(x, 3));
    b.h(q(x, 0), {on(x, 3)});
    b.x(q(x, 0), {on(t, 0)});
    b.h(q(x, 0), {on(x, 3)});
    b.x(q(x, 3));
    b.unand(q(t, 0), on(x, 3), on(x, 2));
  }
  b.free(t);
  b.output(x);
  std::uint64_t moved = 1;
  expectPreserved(b.circuit(), uncontrolConjugations, &moved);
  EXPECT_EQ(moved, 0U);
}

// A rotation's last control dropped: a controlled P(π/4), a T under a control (three R), becomes a T, so T grows while
// T + R falls.
TEST_F(PassesTest, TheLastControlOfAT) {
  CircuitBuilder b = make("t");
  const mlir::Value x = b.input(3);
  math::ExactExprs &e = exact();
  const math::XId quarter = e.mul(e.number(*math::Rational::fraction(math::Integer(1), math::Integer(4))), e.pi());
  b.phase(q(x, 0), quarter, {on(x, 2)});
  b.h(q(x, 1), {on(x, 2)});
  b.phase(q(x, 0), e.neg(quarter), {on(x, 2)});
  b.output(x);
  const Counts was = count(b.circuit());
  std::uint64_t moved = 0;
  const Counts now = expectPreserved(b.circuit(), uncontrolConjugations, &moved);
  EXPECT_EQ(moved, 1U);
  EXPECT_GT(now.t, was.t);
  EXPECT_LT(now.t + now.r, was.t + was.r);
}

// G₁ G₂ G₁⁻¹ G₂⁻¹ on one qubit under c: dropping c from both pairs would leave G₁G₂G₁⁻¹G₂⁻¹ ≠ I with c off; one pair
// at most.
TEST_F(PassesTest, CrossingPairsOnOneQubit) {
  CircuitBuilder b = make("crossing");
  const mlir::Value x = b.input(2);
  const Control c = on(x, 1);
  b.ry(q(x, 0), angle(1, 1), {c});
  b.rz(q(x, 0), angle(1, 2), {c});
  b.ry(q(x, 0), exact().neg(angle(1, 1)), {c});
  b.rz(q(x, 0), exact().neg(angle(1, 2)), {c});
  b.output(x);
  expectPreserved(b.circuit(), uncontrolConjugations);
}

// Gates under one set of controls, nothing between them changing a control: one AND ladder.
TEST_F(PassesTest, SharedControlsAreComputedOnce) {
  for (unsigned const width : {2U, 3U, 4U}) {
    CircuitBuilder b = make("shared");
    const mlir::Value x = b.input(width + 2);
    llvm::SmallVector<Control> set;
    for (unsigned k = 0; k < width; ++k) {
      set.push_back(on(x, 2 + k, k % 2 == 0));
    }
    b.ry(q(x, 0), angle(1, 1), set);
    b.z(q(x, 2)); // a diagonal on a control: its value stays
    b.h(q(x, 1), {on(x, 0)});
    b.x(q(x, 1), set);
    b.ry(q(x, 0), angle(1, 3), set);
    b.output(x);
    const Counts was = count(b.circuit());
    std::uint64_t moved = 0;
    const Counts now = expectPreserved(b.circuit(), shareControls, &moved);
    EXPECT_EQ(moved, 1U) << width;
    EXPECT_EQ(now.ands, was.ands - std::uint64_t{2} * (width - 1)) << width; // three gates' ANDs, now one ladder's
  }
}

TEST_F(PassesTest, SharedControlsStopWhereAControlChanges) {
  CircuitBuilder b = make("stopped");
  const mlir::Value x = b.input(4);
  const llvm::SmallVector<Control> set{on(x, 2), on(x, 3, false)};
  b.ry(q(x, 0), angle(1, 1), set);
  b.x(q(x, 3)); // changes a control
  b.ry(q(x, 0), angle(1, 3), set);
  b.output(x);
  std::uint64_t moved = 1;
  expectPreserved(b.circuit(), shareControls, &moved);
  EXPECT_EQ(moved, 0U);
}

// A control written between two gates of a set and restored by CNOTs, X's and SWAPs is the value it was (PassValues.h):
// they share. Each variant's middle on the controls 2 and 3 (bit 4 a third data qubit, bit 0 the gates' target).
TEST_F(PassesTest, SharedControlsAcrossWhatRestoresThem) {
  const auto build = [&](llvm::StringRef name, int variant) {
    CircuitBuilder b = make(name);
    const mlir::Value x = b.input(5);
    const llvm::SmallVector<Control> set{on(x, 2), on(x, 3, false)};
    b.ry(q(x, 0), angle(1, 1), set);
    if (variant == 0) { // a CNOT there and back, a gate between reading its control
      b.x(q(x, 3), {on(x, 1)});
      b.h(q(x, 4), {on(x, 1)});
      b.x(q(x, 3), {on(x, 1)});
    } else if (variant == 1) { // X twice, and a CNOT under a control on |0⟩ twice
      b.x(q(x, 2));
      b.x(q(x, 3), {on(x, 4, false)});
      b.x(q(x, 2));
      b.x(q(x, 3), {on(x, 4, false)});
    } else if (variant == 2) { // ¬c then c: one X more, which a third X undoes
      b.x(q(x, 3), {on(x, 1, false)});
      b.x(q(x, 3), {on(x, 1)});
      b.x(q(x, 3));
    } else if (variant == 3) { // a SWAP of the two controls, twice
      b.swap(q(x, 2), q(x, 3));
      b.swap(q(x, 2), q(x, 3));
    } else if (variant == 4) { // the CNOT's source changed before both: the same value XOR-ed twice
      b.h(q(x, 1));
      b.x(q(x, 3), {on(x, 1)});
      b.x(q(x, 3), {on(x, 1)});
    } else { // an in-place full adder on (2, 3, 4) and its inverse (the counting middle's): the carry an AND
      const mlir::Value t = b.temporary(1);
      b.x(q(x, 2), {on(x, 4)});
      b.x(q(x, 3), {on(x, 4)});
      b.andGate(q(t, 0), on(x, 2), on(x, 3));
      b.x(q(t, 0), {on(x, 4)});
      b.x(q(x, 4), {on(x, 2)});
      b.x(q(x, 4), {on(x, 3)});
      b.ry(q(x, 1), angle(1, 5), {on(t, 0)});
      b.x(q(x, 4), {on(x, 3)});
      b.x(q(x, 4), {on(x, 2)});
      b.x(q(t, 0), {on(x, 4)});
      b.unand(q(t, 0), on(x, 2), on(x, 3));
      b.x(q(x, 3), {on(x, 4)});
      b.x(q(x, 2), {on(x, 4)});
      b.free(t);
    }
    b.ry(q(x, 0), angle(1, 3), set);
    b.output(x);
    return b.circuit();
  };
  for (int variant = 0; variant < 6; ++variant) {
    const CircuitOp c = build("restored", variant);
    const Counts was = count(c);
    std::uint64_t moved = 0;
    const Counts now = expectPreserved(c, shareControls, &moved);
    EXPECT_EQ(moved, 1U) << variant;
    EXPECT_EQ(now.ands + 1, was.ands) << variant; // two gates' ANDs, now one ladder's
  }
}

// ... and stay apart where the value differs at the second gate, or where a gate other than X, CNOT and SWAP wrote it
// (H twice, a new value each: no claim is made of them).
TEST_F(PassesTest, SharedControlsStopWhereAValueIsNotRestored) {
  for (int variant = 0; variant < 5; ++variant) {
    CircuitBuilder b = make("apart");
    b.retainInversePairsForCount(); // shareControls sees both H operations in the raw sequence
    const mlir::Value x = b.input(5);
    const llvm::SmallVector<Control> set{on(x, 2), on(x, 3, false)};
    b.ry(q(x, 0), angle(1, 1), set);
    if (variant == 0) { // a CNOT there, not back
      b.x(q(x, 3), {on(x, 1)});
    } else if (variant == 1) { // ¬c then c: one X more
      b.x(q(x, 3), {on(x, 1, false)});
      b.x(q(x, 3), {on(x, 1)});
    } else if (variant == 2) { // restored from another qubit than the one that wrote it
      b.x(q(x, 3), {on(x, 1)});
      b.x(q(x, 3), {on(x, 4)});
    } else if (variant == 3) {
      b.h(q(x, 3));
      b.h(q(x, 3));
    } else { // the CNOT's source changed between it and its inverse: another value XOR-ed back
      b.x(q(x, 3), {on(x, 1)});
      b.h(q(x, 1));
      b.x(q(x, 3), {on(x, 1)});
    }
    b.ry(q(x, 0), angle(1, 3), set);
    b.output(x);
    std::uint64_t moved = 1;
    expectPreserved(b.circuit(), shareControls, &moved);
    EXPECT_EQ(moved, 0U) << variant;
  }
}

// Random networks of CNOTs, X's, SWAPs, H's and rotations on few qubits between gates under one set of controls, each
// network undone or not before the next gate: whatever shares, each circuit simulated before and after.
TEST_F(PassesTest, RandomNetworksBetweenSharedControls) {
  std::mt19937 random(16102026); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uint64_t shared = 0;
  std::uint64_t split = 0; // rounds whose four gates are not one span
  for (int round = 0; round < 150; ++round) {
    CircuitBuilder b = make("networks");
    const unsigned n = 5;
    const mlir::Value x = b.input(n);
    const auto pick = [&](unsigned bound) { return static_cast<unsigned>(random() % bound); };
    const llvm::SmallVector<Control> set{on(x, 1, pick(2) == 0), on(x, 2, pick(2) == 0)};
    struct Step {
      unsigned kind, target, other;
      bool value;
    };
    const auto write = [&](const Step &s) {
      if (s.kind == 0) {
        b.x(q(x, s.target));
      } else if (s.kind == 1) {
        b.x(q(x, s.target), {on(x, s.other, s.value)});
      } else if (s.kind == 2) {
        b.swap(q(x, s.target), q(x, s.other));
      } else if (s.kind == 3) { // a value no form follows (its own inverse, as the network's undo needs)
        b.h(q(x, s.target));
      } else {
        b.ry(q(x, s.target), angle(s.value ? 1 : -1, 5));
      }
    };
    for (int gate = 0; gate < 4; ++gate) {
      b.ry(q(x, 0), angle(1 + gate, 3), set);
      std::vector<Step> network;
      for (unsigned k = pick(4); k-- > 0;) {
        const unsigned target = 1 + pick(n - 1);
        const unsigned other = 1 + (target + pick(n - 2)) % (n - 1);
        network.push_back(Step{.kind = pick(5), .target = target, .other = other, .value = pick(2) == 0});
        write(network.back());
      }
      if (pick(3) != 0) {
        for (std::size_t k = network.size(); k-- > 0;) {
          Step undo = network[k];
          undo.value = undo.kind == 4 ? !undo.value : undo.value; // Ry's inverse at the negated angle
          write(undo);
        }
      }
    }
    b.output(x);
    std::uint64_t made = 0;
    const Counts now = expectPreserved(b.circuit(), shareControls, &made);
    shared += made;
    split += now.ands > 1 ? 1 : 0; // one span: its ladder's AND alone
  }
  EXPECT_GT(shared, 0U); // both kinds of round
  EXPECT_GT(split, 0U);
}

// Random circuits: inverse pairs under controls around random middles, some gates under the pair's control and some
// not, on few qubits so that they overlap often: rotations, H, S, X, phases at multiples of π/4 (T under a control),
// SWAPs and global phases, and an AND of two qubits no gate writes, its target a control like any other; both passes,
// each simulated before and after.
TEST_F(PassesTest, RandomConjugations) {
  std::mt19937 random(20261016); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uint64_t moved = 0;
  std::uint64_t shared = 0;
  math::ExactExprs &e = exact();
  for (int round = 0; round < 200; ++round) {
    CircuitBuilder b = make("random");
    const unsigned n = 4 + round % 2; // the data; its two highest only read, the inputs of the AND
    const mlir::Value x = b.input(n + 2);
    const mlir::Value t = b.temporary(1);
    const auto pick = [&](unsigned bound) { return static_cast<unsigned>(random() % bound); };
    {
      const CircuitBuilder::Uncontrolled none(b);
      b.andGate(q(t, 0), on(x, n), on(x, n + 1, false));
    }
    const auto controlsBut = [&](unsigned target, unsigned other, unsigned most) {
      llvm::SmallVector<Control> out;
      for (unsigned k = 0; k < n + 2 && out.size() < most; ++k) {
        if (k != target && k != other && pick(3) == 0) {
          out.push_back(on(x, k, pick(2) == 0));
        }
      }
      if (out.size() < most && pick(4) == 0) {
        out.push_back(on(t, 0));
      }
      return out;
    };
    struct Written {
      unsigned kind, target, other;
      llvm::SmallVector<Control> controls;
      std::int64_t p;
    };
    const auto write = [&](const Written &w, bool inverse) {
      const math::XId a = inverse ? e.neg(angle(w.p, 4)) : angle(w.p, 4);
      const math::XId quarter =
          e.mul(e.number(*math::Rational::fraction(math::Integer(inverse ? -w.p : w.p), math::Integer(4))), e.pi());
      switch (w.kind) {
      case 0:
        b.ry(q(x, w.target), a, w.controls);
        break;
      case 1:
        b.h(q(x, w.target), w.controls);
        break;
      case 2:
        inverse ? b.sdg(q(x, w.target), w.controls) : b.s(q(x, w.target), w.controls);
        break;
      case 3:
        b.phase(q(x, w.target), quarter, w.controls);
        break;
      case 4:
        b.swap(q(x, w.target), q(x, w.other), w.controls);
        break;
      case 5:
        b.gphase(quarter, w.controls);
        break;
      default:
        b.x(q(x, w.target), w.controls);
      }
    };
    std::vector<Written> open;
    for (int step = 0; step < 12; ++step) {
      if (!open.empty() && pick(3) == 0) {
        write(open.back(), true);
        open.pop_back();
        continue;
      }
      const unsigned target = pick(n);
      const unsigned other = (target + 1 + pick(n - 1)) % n;
      Written w{.kind = pick(7), .target = target, .other = other, .controls = {}, .p = 1 + pick(5)};
      w.controls = controlsBut(target, w.kind == 4 ? other : target, 1 + pick(3));
      write(w, false);
      if (pick(2) == 0) {
        open.push_back(w);
      }
    }
    while (!open.empty()) {
      write(open.back(), true);
      open.pop_back();
    }
    {
      const CircuitBuilder::Uncontrolled none(b);
      b.unand(q(t, 0), on(x, n), on(x, n + 1, false));
    }
    b.free(t);
    b.output(x);
    std::uint64_t made = 0;
    expectPreserved(b.circuit(), uncontrolConjugations, &made);
    moved += made;
    expectPreserved(b.circuit(), shareControls, &made);
    shared += made;
  }
  EXPECT_GT(moved, 0U); // the rounds exercise both moves
  EXPECT_GT(shared, 0U);
}

TEST_F(PassesTest, AnIncrementSharesTheImplicationsOfItsCarries) {
  llvm::SmallVector<std::uint64_t> visits;
  for (const unsigned width : {4U, 8U, 16U, 32U, 64U, 128U, 256U}) {
    auto b = make("increment");
    const auto wires = CircuitBuilder::qubits(b.input(width));
    addConstant(b, wires, math::Integer(1));
    b.output(wires);
    const auto built = count(b.circuit());
    UncontrolWork work;
    EXPECT_EQ(uncontrolConjugationsWithWork(b.circuit(), work), 0U);
    EXPECT_EQ(count(b.circuit()), built);
    visits.push_back(work.literalVisits);
    if (width <= 8) {
      const auto block = simulate(b.circuit());
      ASSERT_TRUE(block) << block.error();
      ASSERT_EQ(block->cols, std::uint64_t{1} << width);
      for (std::uint64_t input = 0; input < block->cols; ++input) {
        for (std::uint64_t output = 0; output < block->rows; ++output) {
          const auto next = (input + 1) % block->cols;
          EXPECT_NEAR(std::abs(block->at(output, input) - (output == next ? 1.0 : 0.0)), 0.0, 1e-12);
        }
      }
    }
  }
  const auto first = visits[visits.size() / 2];
  ASSERT_GT(first, 0U);
  EXPECT_LE(std::log2(static_cast<double>(visits.back()) / static_cast<double>(first)) / 3.0, 1.1)
      << first << " to " << visits.back();
}

} // namespace
} // namespace marble::circuit
