// The Clifford counts of Count.h (the cost models' C) derived, not posited: each gadget's
// Clifford+T expansion built gate by gate and simulated against the gate it expands, its Cliffords counted by the
// convention (a Pauli free, CNOT and CZ one each, a run of single-qubit Cliffords on one qubit one) equal to the
// constant; the normal form's bound on a rotation's Cliffords checked over the single-qubit Clifford group; and the
// counter's rows for each gate under 0 to 3 controls.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"

#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Passes.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"

namespace marble::circuit {
namespace {

// One step of an expansion: a gate on qubit `q` of the register, a CNOT or CZ from `control` where it is set.
enum class Step : std::uint8_t { h, s, sdg, t, tdg, x, z, rotation };
struct Gate {
  Step step;
  unsigned q;
  std::optional<unsigned> control = std::nullopt;
  std::optional<math::XId> angle = std::nullopt; // a rotation's (Ry), the slots the constants do not count
};

// The expansion's Cliffords by the convention, and its T.
struct Tally {
  std::uint64_t cliffords = 0;
  std::uint64_t t = 0;
};
Tally tallyOf(const std::vector<Gate> &gates, unsigned width) {
  Tally out;
  std::vector<bool> open(width, false); // a run of single-qubit Cliffords open on the qubit
  for (const Gate &g : gates) {
    if (g.control) { // CNOT or CZ: one gate, the runs on both its qubits end
      ++out.cliffords;
      open[g.q] = false;
      open[*g.control] = false;
      continue;
    }
    switch (g.step) {
    case Step::x:
    case Step::z:
      break; // a Pauli: the frame's
    case Step::h:
    case Step::s:
    case Step::sdg:
      out.cliffords += open[g.q] ? 0 : 1;
      open[g.q] = true;
      break;
    case Step::t:
    case Step::tdg:
      ++out.t;
      open[g.q] = false;
      break;
    case Step::rotation:
      open[g.q] = false;
      break;
    }
  }
  return out;
}

class CircuitCostTest : public ::testing::Test {
protected:
  CircuitCostTest() : module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
    context_.loadDialect<CircuitDialect, MarbleDialect>();
  }
  math::ExactExprs &x() { return MarbleDialect::of(&context_).exact(); }
  math::XId piTimes(std::int64_t p, std::int64_t q) {
    return x().mul(x().number(*math::Rational::fraction(math::Integer(p), math::Integer(q))), x().pi());
  }
  math::XId generic() { return x().acos(x().number(*math::Rational::fraction(1, 3))); } // no multiple of π/4
  CircuitBuilder make() {
    ops_ = std::make_unique<mlir::OpBuilder>(&context_);
    ops_->setInsertionPointToEnd(module_->getBody());
    return CircuitBuilder(*ops_, mlir::UnknownLoc::get(&context_), "c");
  }
  // The expansion as a circuit on `width` qubits, its block.
  Block expanded(const std::vector<Gate> &gates, unsigned width) {
    CircuitBuilder b = make();
    const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(width));
    for (const Gate &g : gates) {
      std::vector<Control> c;
      if (g.control) {
        c.push_back(Control{.qubit = q[*g.control], .value = true});
      }
      switch (g.step) {
      case Step::h:
        b.h(q[g.q], c);
        break;
      case Step::s:
        b.s(q[g.q], c);
        break;
      case Step::sdg:
        b.sdg(q[g.q], c);
        break;
      case Step::t:
        b.phase(q[g.q], piTimes(1, 4), c);
        break;
      case Step::tdg:
        b.phase(q[g.q], piTimes(-1, 4), c);
        break;
      case Step::x:
        b.x(q[g.q], c);
        break;
      case Step::z:
        b.z(q[g.q], c);
        break;
      case Step::rotation:
        b.ry(q[g.q], g.angle.value_or(x().number(math::Rational(0))), c);
        break;
      }
    }
    b.output(q);
    return *simulate(b.circuit());
  }
  // a = phase·b on every entry, for one unit-modulus phase
  static void expectEqualUpToPhase(const Block &a, const Block &b) {
    ASSERT_EQ(a.rows, b.rows);
    ASSERT_EQ(a.cols, b.cols);
    std::optional<std::complex<double>> phase;
    for (std::uint64_t r = 0; r < a.rows; ++r) {
      for (std::uint64_t c = 0; c < a.cols; ++c) {
        if (!phase && std::abs(b.at(r, c)) > 1e-6) {
          phase = a.at(r, c) / b.at(r, c);
        }
      }
    }
    ASSERT_TRUE(phase.has_value());
    EXPECT_NEAR(std::abs(*phase), 1.0, 1e-12);
    for (std::uint64_t r = 0; r < a.rows; ++r) {
      for (std::uint64_t c = 0; c < a.cols; ++c) {
        EXPECT_NEAR(std::abs(a.at(r, c) - (*phase * b.at(r, c))), 0.0, 1e-12) << r << ", " << c;
      }
    }
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<mlir::OpBuilder> ops_;
};

// The AND (a = 0, b = 1, its target 2, |0⟩): its 4 T and 6 Cliffords, and |a, b, 0⟩ ↦ |a, b, a·b⟩ exactly, phase 1.
std::vector<Gate> andExpansion() {
  return {{.step = Step::h, .q = 2},
          {.step = Step::t, .q = 2},
          {.step = Step::x, .q = 2, .control = 0},
          {.step = Step::tdg, .q = 2},
          {.step = Step::x, .q = 2, .control = 1},
          {.step = Step::t, .q = 2},
          {.step = Step::x, .q = 2, .control = 0},
          {.step = Step::tdg, .q = 2},
          {.step = Step::x, .q = 2, .control = 1},
          {.step = Step::h, .q = 2},
          {.step = Step::s, .q = 2}};
}

TEST_F(CircuitCostTest, TheAndExpansionIsTheAnd) {
  const std::vector<Gate> gates = andExpansion();
  const Tally tally = tallyOf(gates, 3);
  EXPECT_EQ(tally.t, kAndT);
  EXPECT_EQ(tally.cliffords, kAndCliffords);
  const Block block = expanded(gates, 3);
  for (std::uint64_t a = 0; a < 2; ++a) {
    for (std::uint64_t b = 0; b < 2; ++b) {
      const std::uint64_t column = a + (2 * b);
      EXPECT_NEAR(std::abs(block.at(column + (4 * (a & b)), column) - 1.0), 0.0, 1e-12) << a << b;
    }
  }
}

// The measured uncompute: H on the target holding a·b leaves (|0⟩ + (−1)^(a·b)|1⟩)/√2, so a 1 measured is corrected by
// the CZ of a and b alone: its Cliffords the H and the CZ.
TEST_F(CircuitCostTest, TheMeasuredUncomputeNeedsItsHAndACz) {
  std::vector<Gate> gates = andExpansion();
  gates.push_back({.step = Step::h, .q = 2});
  const Block block = expanded(gates, 3);
  const double h = 1 / std::numbers::sqrt2;
  for (std::uint64_t a = 0; a < 2; ++a) {
    for (std::uint64_t b = 0; b < 2; ++b) {
      const std::uint64_t column = a + (2 * b);
      EXPECT_NEAR(std::abs(block.at(column, column) - h), 0.0, 1e-12);
      const double sign = (a & b) != 0 ? -1.0 : 1.0; // the CZ's
      EXPECT_NEAR(std::abs(block.at(column + 4, column) - (sign * h)), 0.0, 1e-12);
    }
  }
  EXPECT_EQ(tallyOf({{.step = Step::h, .q = 2}, {.step = Step::z, .q = 1, .control = 0}}, 3).cliffords,
            kUnandCliffords);
}

// H under one control: S†·H, T†, the CNOT, T, H·S on the target.
TEST_F(CircuitCostTest, TheControlledHExpansionIsTheControlledH) {
  const std::vector<Gate> gates{{.step = Step::sdg, .q = 1}, {.step = Step::h, .q = 1},
                                {.step = Step::tdg, .q = 1}, {.step = Step::x, .q = 1, .control = 0},
                                {.step = Step::t, .q = 1},   {.step = Step::h, .q = 1},
                                {.step = Step::s, .q = 1}};
  const Tally tally = tallyOf(gates, 2);
  EXPECT_EQ(tally.t, 2U);
  EXPECT_EQ(tally.cliffords, kControlledHCliffords);
  CircuitBuilder b = make();
  const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(2));
  b.h(q[1], {Control{.qubit = q[0], .value = true}});
  b.output(q);
  expectEqualUpToPhase(expanded(gates, 2), *simulate(b.circuit()));
}

// A controlled Ry: Ry(θ/2), the CNOT, Ry(−θ/2), the CNOT: its two CNOTs beside its rotations.
TEST_F(CircuitCostTest, TheControlledRotationsSkeletonIsTwoCnots) {
  const math::XId theta = generic();
  const math::XId half = x().mul(x().number(*math::Rational::fraction(1, 2)), theta);
  const std::vector<Gate> gates{{.step = Step::rotation, .q = 1, .angle = half},
                                {.step = Step::x, .q = 1, .control = 0},
                                {.step = Step::rotation, .q = 1, .angle = x().neg(half)},
                                {.step = Step::x, .q = 1, .control = 0}};
  EXPECT_EQ(tallyOf(gates, 2).cliffords, kControlledRotationCliffords);
  CircuitBuilder b = make();
  const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(2));
  b.ry(q[1], theta, {Control{.qubit = q[0], .value = true}});
  b.output(q);
  expectEqualUpToPhase(expanded(gates, 2), *simulate(b.circuit()));
}

// A SWAP: three CNOTs.
TEST_F(CircuitCostTest, ASwapIsThreeCnots) {
  const std::vector<Gate> gates{{.step = Step::x, .q = 1, .control = 0},
                                {.step = Step::x, .q = 0, .control = 1},
                                {.step = Step::x, .q = 1, .control = 0}};
  EXPECT_EQ(tallyOf(gates, 2).cliffords, kSwapCliffords);
  CircuitBuilder b = make();
  const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(2));
  b.swap(q[0], q[1]);
  b.output(q);
  expectEqualUpToPhase(expanded(gates, 2), *simulate(b.circuit()));
}

// The single-qubit Clifford group (mod phase, 24 elements) from H and S; a rotation at a multiple of π/2 is in it (one
// gate), and one at an odd multiple of π/4 is C₁·T·C₂ for two of its elements (Count.h's rotationCliffords(1) = 2), on
// either axis: the normal form's bound for T-count 0 and 1; and about Z the exact count by the residue.
TEST(CliffordGroup, TheRotationsCliffordsByTheGroup) {
  using M = std::array<std::complex<double>, 4>;
  const auto mul = [](const M &a, const M &b) {
    return M{(a[0] * b[0]) + (a[1] * b[2]), (a[0] * b[1]) + (a[1] * b[3]), (a[2] * b[0]) + (a[3] * b[2]),
             (a[2] * b[1]) + (a[3] * b[3])};
  };
  const auto same = [](const M &a, const M &b) { // equal up to a phase
    std::complex<double> phase = 0;
    for (std::size_t k = 0; k < 4; ++k) {
      if (std::abs(b[k]) > 1e-9) {
        phase = a[k] / b[k];
        break;
      }
    }
    for (std::size_t k = 0; k < 4; ++k) {
      if (std::abs(a[k] - (phase * b[k])) > 1e-9) {
        return false;
      }
    }
    return std::abs(std::abs(phase) - 1) < 1e-9;
  };
  const double h = 1 / std::numbers::sqrt2;
  const std::complex<double> i(0, 1);
  const M hadamard{h, h, h, -h};
  const M s{1, 0, 0, i};
  std::vector<M> group{M{1, 0, 0, 1}};
  for (std::size_t k = 0; k < group.size(); ++k) { // closure under H and S
    for (const M &g : {hadamard, s}) {
      const M next = mul(g, group[k]);
      if (std::ranges::none_of(group, [&](const M &m) { return same(m, next); })) {
        group.push_back(next);
      }
    }
  }
  ASSERT_EQ(group.size(), 24U);
  const auto rz = [&](double theta) { return M{std::exp(-i * theta / 2.0), 0, 0, std::exp(i * theta / 2.0)}; };
  const auto ry = [](double theta) {
    return M{std::cos(theta / 2), -std::sin(theta / 2), std::sin(theta / 2), std::cos(theta / 2)};
  };
  const M t{1, 0, 0, std::exp(i * std::numbers::pi / 4.0)};
  for (int k = 0; k < 8; ++k) {
    const double theta = k * std::numbers::pi / 4;
    for (const M &rotation : {rz(theta), ry(theta)}) {
      if (k % 2 == 0) {
        EXPECT_TRUE(std::ranges::any_of(group, [&](const M &c) { return same(c, rotation); })) << k;
        continue;
      }
      bool found = false;
      for (const M &a : group) {
        for (const M &b : group) {
          found = found || same(mul(a, mul(t, b)), rotation);
        }
      }
      EXPECT_TRUE(found) << k;
    }
  }
  EXPECT_EQ(rotationCliffords<std::uint64_t>(0), 1U);
  EXPECT_EQ(rotationCliffords<std::uint64_t>(1), 2U);
  // about Z, by the residue (Count.h's zRotationCliffords): P(kπ/4) is a Pauli at k ≡ 0 mod 4 (none), a Clifford that
  // is no Pauli at k ≡ 2 (one), and a Pauli times T or T† at odd k (none)
  const M x{0, 1, 1, 0};
  const M z{1, 0, 0, -1};
  const std::vector<M> paulis{M{1, 0, 0, 1}, x, z, mul(x, z)};
  const M tdg{1, 0, 0, std::exp(-i * std::numbers::pi / 4.0)};
  const auto pauli = [&](const M &m) { return std::ranges::any_of(paulis, [&](const M &p) { return same(p, m); }); };
  for (std::uint64_t k = 0; k < 8; ++k) {
    const M p{1, 0, 0, std::exp(i * static_cast<double>(k) * std::numbers::pi / 4.0)};
    if (k % 2 == 0) {
      EXPECT_TRUE(std::ranges::any_of(group, [&](const M &c) { return same(c, p); })) << k;
      EXPECT_EQ(pauli(p) ? 0U : 1U, zRotationCliffords(k % 4)) << k;
    } else {
      EXPECT_TRUE(std::ranges::any_of(paulis, [&](const M &q) { return same(mul(q, t), p) || same(mul(q, tdg), p); }))
          << k;
      EXPECT_EQ(zRotationCliffords(k % 4), 0U) << k;
    }
  }
}

// The counter's rows (Count.h): each gate alone, under one control, and under two and three (the ladder's ANDs, each
// with its uncompute's Cliffords).
TEST_F(CircuitCostTest, TheCliffordRows) {
  const std::uint64_t ladder = kAndCliffords + kUnandCliffords;
  struct Row {
    const char *name;
    std::uint64_t alone, controlled; // Cliffords alone and under one control
  };
  const auto at = [&](unsigned controls, auto gate) {
    CircuitBuilder b = make();
    const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(5));
    std::vector<Control> c;
    c.reserve(controls);
    for (unsigned k = 0; k < controls; ++k) {
      c.push_back(Control{.qubit = q[2 + k], .value = k % 2 == 0}); // a control on |0⟩ costs nothing more
    }
    gate(b, q, c);
    b.output(q);
    return count(b.circuit()).cliffords;
  };
  const auto expectRow = [&](const char *name, std::uint64_t alone, std::uint64_t controlled, auto gate) {
    EXPECT_EQ(at(0, gate), alone) << name;
    EXPECT_EQ(at(1, gate), controlled) << name;
    EXPECT_EQ(at(2, gate), controlled + ladder) << name;
    EXPECT_EQ(at(3, gate), controlled + (2 * ladder)) << name;
  };
  const math::XId theta = generic();
  using V = std::vector<Qubit>;
  using C = std::vector<Control>;
  expectRow("x", 0, 1, [](CircuitBuilder &b, const V &q, const C &c) { b.x(q[0], c); });
  expectRow("z", 0, 1, [](CircuitBuilder &b, const V &q, const C &c) { b.z(q[0], c); });
  expectRow("h", 1, kControlledHCliffords, [](CircuitBuilder &b, const V &q, const C &c) { b.h(q[0], c); });
  // S: one gate alone; controlled, the phase π/2 as three phases at ±π/4, each a T and no Clifford
  expectRow("s", 1, kControlledRotationCliffords + (3 * zRotationCliffords(1)),
            [](CircuitBuilder &b, const V &q, const C &c) { b.s(q[0], c); });
  expectRow("sdg", 1, kControlledRotationCliffords, [](CircuitBuilder &b, const V &q, const C &c) { b.sdg(q[0], c); });
  expectRow("swap", kSwapCliffords, kSwapCliffords + ladder,
            [](CircuitBuilder &b, const V &q, const C &c) { b.swap(q[0], q[1], c); });
  // a rotation about another axis than Z: its normal form's bound, an R none; controlled, its two CNOTs and its
  // rotations at ±θ/2
  expectRow("ry(θ)", 0, kControlledRotationCliffords,
            [&](CircuitBuilder &b, const V &q, const C &c) { b.ry(q[0], theta, c); });
  expectRow("ry(π/2)", 1, kControlledRotationCliffords + (2 * rotationCliffords<std::uint64_t>(1)),
            [&](CircuitBuilder &b, const V &q, const C &c) { b.ry(q[0], piTimes(1, 2), c); });
  expectRow("ry(π/4)", 2, kControlledRotationCliffords,
            [&](CircuitBuilder &b, const V &q, const C &c) { b.ry(q[0], piTimes(1, 4), c); });
  expectRow("ry(π)", 1, kControlledRotationCliffords + (2 * rotationCliffords<std::uint64_t>(0)),
            [&](CircuitBuilder &b, const V &q, const C &c) { b.ry(q[0], piTimes(1, 1), c); });
  // a phase, about Z, by its residue: T and T† (up to Z) none, S and S† one, I and Z none; controlled, its CNOTs and
  // its three phases at ±θ/2
  expectRow("rz(π/4)", 2, kControlledRotationCliffords, // Rz is priced with Ry (one kind of the lemma's)
            [&](CircuitBuilder &b, const V &q, const C &c) { b.rz(q[0], piTimes(1, 4), c); });
  expectRow("p(θ)", 0, kControlledRotationCliffords,
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], theta, c); });
  expectRow("p(π/4)", 0, kControlledRotationCliffords,
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], piTimes(1, 4), c); });
  expectRow("p(3π/4)", 0, kControlledRotationCliffords,
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], piTimes(3, 4), c); });
  expectRow("p(π/2)", 1, kControlledRotationCliffords + (3 * zRotationCliffords(1)),
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], piTimes(1, 2), c); });
  expectRow("p(-π/2)", 1, kControlledRotationCliffords,
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], piTimes(-1, 2), c); });
  expectRow("p(π)", 0, kControlledRotationCliffords + (3 * zRotationCliffords(2)),
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], piTimes(1, 1), c); });
  expectRow("p(0)", 0, kControlledRotationCliffords + (3 * zRotationCliffords(0)),
            [&](CircuitBuilder &b, const V &q, const C &c) { b.phase(q[0], piTimes(0, 1), c); });
  expectRow("gphase(π/2)", 0, 1, [&](CircuitBuilder &b, const V &, const C &c) { b.gphase(piTimes(1, 2), c); });
  expectRow("gphase(π)", 0, 0, [&](CircuitBuilder &b, const V &, const C &c) { b.gphase(piTimes(1, 1), c); });
  expectRow("gphase(θ)", 0, 0, [&](CircuitBuilder &b, const V &, const C &c) { b.gphase(theta, c); });
  // the AND and its uncompute, written: theirs alone
  CircuitBuilder b = make();
  b.retainInversePairsForCount();
  const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(2));
  const mlir::Value t = b.temporary(1);
  const Control a{.qubit = q[0], .value = true};
  const Control na{.qubit = q[1], .value = false};
  b.andGate({.reg = t, .bit = 0}, a, na);
  b.unand({.reg = t, .bit = 0}, a, na);
  b.free(t);
  b.output(q);
  EXPECT_EQ(count(b.circuit()).cliffords, kAndCliffords + kUnandCliffords);
  b.discardInversePairs();
  EXPECT_EQ(count(b.circuit()).cliffords, 0U);
}

TEST_F(CircuitCostTest, WrittenFullTurnsUsePaulisAndKeepTheControls) {
  for (unsigned controls = 0; controls <= 3; ++controls) {
    for (const bool aboutZ : {false, true}) {
      for (const bool positive : {false, true}) {
        SCOPED_TRACE(::testing::Message() << controls << ' ' << aboutZ << ' ' << positive);
        CircuitBuilder builder = make();
        const auto wires = CircuitBuilder::qubits(builder.input(controls + 1));
        llvm::SmallVector<Control> controlWires;
        for (unsigned i = 0; i < controls; ++i) {
          controlWires.push_back({.qubit = wires[i], .value = positive});
        }
        if (aboutZ) {
          builder.rz(wires.back(), piTimes(2, 1), controlWires);
        } else {
          builder.ry(wires.back(), piTimes(-2, 1), controlWires);
        }
        builder.output(wires);
        const auto counted = countWritten(builder.circuit());
        const auto emitted = emitQasm(builder.circuit());
        ASSERT_TRUE(counted) << counted.error();
        ASSERT_TRUE(emitted) << emitted.error();
        const auto folds = controls > 1 ? controls - 1 : 0;
        const auto flips = positive ? 0 : 2 * controls;
        EXPECT_EQ(counted->gates, 1U + 4 * folds + flips);
        EXPECT_EQ(counted->qubits, emitted->qubits);
        EXPECT_EQ(counted->t, kAndT * folds);
        EXPECT_EQ(counted->r, 0U);
        EXPECT_EQ(counted->cliffords, (kAndCliffords + kUnandCliffords) * folds);
        EXPECT_EQ(emitted->measured, folds);
        EXPECT_EQ(emitted->text.contains("gphase(pi);"), controls == 0);
        EXPECT_EQ(emitted->text.contains("\nz "), controls != 0);
      }
    }
  }
}

TEST_F(CircuitCostTest, WrittenSharedControlsCountEachExplicitComputeAndUncompute) {
  for (unsigned controls = 0; controls <= 3; ++controls) {
    for (const unsigned targets : {1U, 2U, 3U}) {
      SCOPED_TRACE(::testing::Message() << controls << ' ' << targets);
      CircuitBuilder builder = make();
      const auto wires = CircuitBuilder::qubits(builder.input(controls + targets));
      llvm::SmallVector<Control> controlWires;
      for (unsigned i = 0; i < controls; ++i) {
        controlWires.push_back({.qubit = wires[i], .value = true});
      }
      for (const auto target : llvm::ArrayRef(wires).drop_front(controls)) {
        builder.x(target, controlWires);
      }
      builder.output(wires);
      runPasses(builder.circuit());
      const auto counted = countWritten(builder.circuit());
      const auto emitted = emitQasm(builder.circuit());
      ASSERT_TRUE(counted) << counted.error();
      ASSERT_TRUE(emitted) << emitted.error();
      const auto folds = controls > 1 ? controls - 1 : 0;
      EXPECT_EQ(counted->gates, targets + 4 * folds);
      EXPECT_EQ(counted->qubits, emitted->qubits);
      EXPECT_EQ(counted->t, kAndT * emitted->measured);
      EXPECT_EQ(counted->r, 0U);
      EXPECT_EQ(counted->cliffords,
                (kAndCliffords + kUnandCliffords) * emitted->measured + (controls == 0 ? 0 : targets));
    }
  }
}

} // namespace
} // namespace marble::circuit
