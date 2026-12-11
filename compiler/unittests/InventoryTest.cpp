// A gate group's price (Select/Inventory.h) against the circuit it stands for, counted (Circuit/Count.h): each kind of
// gate under 0 to 3 controls of its own and 0 to 2 in force, T, R, ANDs, qubits and the Clifford+T expansion's
// Cliffords (the cost models': as an expression and at the target) alike, so that a leaf's lemma priced under any
// number of controls is what lowering writes (a controlled SWAP's temporary counts in its peak, with the ladder's).

#include <format>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"

#include "Select/Combinators.h"
#include "Select/Inventory.h"
#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Count.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"

namespace marble::select {
namespace {

using circuit::CircuitBuilder;
using circuit::Control;
using circuit::Qubit;

class InventoryTest : public ::testing::Test {
protected:
  InventoryTest() : module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
    context_.loadDialect<circuit::CircuitDialect, MarbleDialect>();
  }
  math::ExactExprs &x() { return MarbleDialect::of(&context_).exact(); }
  math::XId number(std::int64_t p, std::int64_t q = 1) {
    return x().number(*math::Rational::fraction(math::Integer(p), math::Integer(q)));
  }

  // One gate of `kind` on a register of 2 + own + inForce qubits, its targets the first two, under its own controls
  // and those in force; and the group that prices it. The two compared.
  void expectPriced(GateKind kind, unsigned own, unsigned inForce, std::optional<math::XId> angle) {
    mlir::OpBuilder ops(&context_);
    ops.setInsertionPointToEnd(module_->getBody());
    CircuitBuilder b(ops, mlir::UnknownLoc::get(&context_), "g");
    const unsigned width = 2 + own + inForce;
    const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(width));
    std::vector<Control> mine;
    std::vector<Control> held;
    mine.reserve(own);
    for (unsigned k = 0; k < own; ++k) {
      mine.push_back(Control{.qubit = q[2 + k], .value = k % 2 == 0});
    }
    held.reserve(inForce);
    for (unsigned k = 0; k < inForce; ++k) {
      held.push_back(Control{.qubit = q[2 + own + k], .value = true});
    }
    {
      const CircuitBuilder::Controlled under(b, held);
      switch (kind) {
      case GateKind::x:
        b.x(q[0], mine);
        break;
      case GateKind::z:
        b.z(q[0], mine);
        break;
      case GateKind::h:
        b.h(q[0], mine);
        break;
      case GateKind::s:
        b.s(q[0], mine);
        break;
      case GateKind::t:
        b.phase(q[0], x().mul(number(1, 4), x().pi()), mine);
        break;
      case GateKind::swap:
        b.swap(q[0], q[1], mine);
        break;
      case GateKind::ry:
        ASSERT_TRUE(angle.has_value());
        b.ry(q[0], *angle, mine);
        break;
      case GateKind::phase:
        ASSERT_TRUE(angle.has_value());
        b.phase(q[0], *angle, mine);
        break;
      case GateKind::gphase:
        ASSERT_TRUE(angle.has_value());
        b.gphase(*angle, mine);
        break;
      case GateKind::andGate:
      case GateKind::computeAnd:
      case GateKind::uncomputeAnd:
        break;
      }
    }
    b.output(q);
    const circuit::Counts counts = circuit::count(b.circuit());
    const Inventory inventory{
        .groups = {GateGroup{.kind = kind, .controls = own, .inForce = inForce, .angle = angle, .count = number(1)}},
        .width = number(width),
        .ancillas = number(0),
        .temporaries = number(0)};
    const GateCost cost = costOf(x(), inventory, 0);
    const math::Names none;
    const auto at = [&](math::XId e) { return *x().count(e, none); };
    const std::string where = std::format("kind {}, {} own, {} in force", static_cast<int>(kind), own, inForce);
    EXPECT_EQ(at(cost.t), math::Integer(static_cast<std::int64_t>(counts.t))) << where;
    EXPECT_EQ(at(cost.r), math::Integer(static_cast<std::int64_t>(counts.r))) << where;
    EXPECT_EQ(at(cost.ands), math::Integer(static_cast<std::int64_t>(counts.ands))) << where;
    EXPECT_EQ(at(cost.qubits), math::Integer(static_cast<std::int64_t>(counts.qubits))) << where;
    expectCliffords(inventory, 0, counts, where);
  }
  // The inventory's Cliffords under `extra` controls, as an expression and from the tally, against the circuit's.
  void expectCliffords(const Inventory &inventory, unsigned extra, const circuit::Counts &counts,
                       const std::string &where) {
    const math::Names none;
    const math::Integer want(static_cast<std::int64_t>(counts.cliffords));
    EXPECT_EQ(*x().count(cliffordsOf(x(), inventory, extra), none), want) << where;
    CountMemo memo;
    const std::expected<Tally, math::Error> tally = tallyAt(x(), inventory, extra, 0, none, memo, true);
    const std::expected<Registers, math::Error> registers = registersAt(x(), inventory, none, memo);
    ASSERT_TRUE(tally.has_value() && registers.has_value()) << where;
    math::OpenIntegers arithmetic(x());
    EXPECT_EQ(countsOf(arithmetic, withPeak(arithmetic, *tally, *registers), *registers).cliffords, want) << where;
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
};

TEST_F(InventoryTest, EachGateUnderEachNumberOfControls) {
  const math::XId angle = x().mul(number(2), x().acos(number(1, 3))); // no multiple of π/4: R
  for (unsigned own = 0; own <= 3; ++own) {
    for (unsigned inForce = 0; inForce <= 2; ++inForce) {
      for (const GateKind kind : {GateKind::x, GateKind::z, GateKind::h, GateKind::s, GateKind::t, GateKind::swap}) {
        expectPriced(kind, own, inForce, std::nullopt);
      }
      expectPriced(GateKind::ry, own, inForce, angle);
      expectPriced(GateKind::phase, own, inForce, angle);
      expectPriced(GateKind::phase, own, inForce, x().mul(number(1, 2), x().pi())); // controlled: 3 T
      expectPriced(GateKind::gphase, own, inForce, angle);
      // each class of rotation alone and halved: a Clifford, a T, an R (their Cliffords 1, 2, 0)
      for (const math::XId turn : {x().mul(number(1, 2), x().pi()), x().mul(number(1, 4), x().pi()), x().pi()}) {
        expectPriced(GateKind::ry, own, inForce, turn);
        expectPriced(GateKind::phase, own, inForce, turn);
        expectPriced(GateKind::gphase, own, inForce, turn);
      }
    }
  }
}

// A SWAP under two controls on four qubits holds six (the ladder's temporary and the Fredkin's).
TEST_F(InventoryTest, AControlledSwapsPeak) {
  mlir::OpBuilder ops(&context_);
  ops.setInsertionPointToEnd(module_->getBody());
  CircuitBuilder b(ops, mlir::UnknownLoc::get(&context_), "swap");
  const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(4));
  b.swap(q[0], q[1], {Control{.qubit = q[2], .value = true}, Control{.qubit = q[3], .value = true}});
  b.output(q);
  EXPECT_EQ(circuit::count(b.circuit()).qubits, 6U);
}

// A group none of whose gates a size has holds no temporary there: an AND and a doubly controlled X, each under one
// control in force, a count that is 0 at the target (a padding flag's gates at n = 2), on two data qubits, are two
// qubits; with a count of 1, the ladder's temporary makes three.
TEST_F(InventoryTest, AGroupWithNoGatesHoldsNothing) {
  const auto qubits = [&](std::int64_t count) {
    const Inventory inventory{
        .groups = {GateGroup{.kind = GateKind::andGate, .inForce = 1, .count = number(count)},
                   GateGroup{.kind = GateKind::x, .controls = 1, .inForce = 1, .count = number(count)}},
        .width = number(2),
        .ancillas = number(0),
        .temporaries = number(0)};
    return *x().count(costOf(x(), inventory, 0).qubits, math::Names{});
  };
  EXPECT_EQ(qubits(0), math::Integer(2));
  EXPECT_EQ(qubits(1), math::Integer(3));
}

// A tolerant group (a padding flag on its piece's input) takes none of a square sum's branch controls, in every
// path alike: the inventory's controlled form with `branch`, and the leaf's costs and peak with the branches among the
// controls added; any other group, and the same group under another combinator's control, takes them.
TEST_F(InventoryTest, ATolerantGroupTakesNoBranch) {
  math::ExactExprs &e = x();
  const auto inventory = [&](bool tolerant) {
    return Inventory{
        .groups = {GateGroup{.kind = GateKind::andGate, .count = number(1), .tolerant = tolerant},
                   GateGroup{.kind = GateKind::x, .controls = 1, .count = number(1), .tolerant = tolerant}},
        .width = number(2),
        .ancillas = number(1),
        .temporaries = number(1)};
  };
  const auto t = [&](const Inventory &inv, unsigned extra, unsigned branches) {
    return e.rational(costOf(e, inv, extra, branches).t).value_or(math::Rational(-1));
  };
  const Inventory flag = inventory(true);
  const Inventory plain = inventory(false);
  EXPECT_EQ(t(flag, 0, 0), math::Rational(4));                        // the AND, the CNOT onto the flag free
  EXPECT_EQ(t(controlled(flag, 1, true), 0, 0), math::Rational(4));   // under a square sum's branch: the same
  EXPECT_EQ(t(controlled(flag, 1, false), 0, 0), math::Rational(12)); // under another control: laddered, CCX's AND
  EXPECT_EQ(t(controlled(plain, 1, true), 0, 0), math::Rational(12));
  EXPECT_EQ(t(flag, 1, 1), math::Rational(4)); // the per-part paths: one control added, it a branch
  EXPECT_EQ(t(flag, 1, 0), math::Rational(12));
  EXPECT_EQ(t(intolerant(controlled(flag, 1, false)), 0, 0), math::Rational(12));
  // the peak alike: the AND's ladder only where the control reaches it
  EXPECT_EQ(e.rational(peakOf(e, flag, 1, 1)), e.rational(peakOf(e, flag, 0, 0)));
  EXPECT_NE(e.rational(peakOf(e, flag, 1, 0)), e.rational(peakOf(e, flag, 0, 0)));
}

// A root folded with k controls in force (a sparse diagonal's): their conjunction by a ladder (k − 1
// ANDs), and each of `children` an AND of it and a literal; no gate under none. Its price, as an expression and at a
// target, against the circuit.
TEST_F(InventoryTest, AFoldedRootUnderEachNumberOfControls) {
  math::ExactExprs &e = x();
  for (unsigned children = 1; children <= 2; ++children) {
    for (unsigned k = 0; k <= 3; ++k) {
      mlir::OpBuilder ops(&context_);
      ops.setInsertionPointToEnd(module_->getBody());
      CircuitBuilder b(ops, mlir::UnknownLoc::get(&context_), "folded");
      b.retainInversePairsForCount(); // compare the legacy lemma to the gate stream it prices
      const std::vector<Qubit> q = CircuitBuilder::qubits(b.input(2 + k));
      std::vector<Control> held;
      held.reserve(k);
      for (unsigned c = 0; c < k; ++c) {
        held.push_back(Control{.qubit = q[2 + c], .value = c % 2 == 0});
      }
      if (k > 0) {
        std::vector<Qubit> ladder;
        Control conjunction = held.front();
        for (unsigned c = 1; c < k; ++c) {
          ladder.push_back(Qubit{.reg = b.temporary(1), .bit = 0});
          b.andGate(ladder.back(), conjunction, held[c]);
          conjunction = Control{.qubit = ladder.back(), .value = true};
        }
        std::vector<Qubit> nodes;
        for (unsigned c = 0; c < children; ++c) {
          nodes.push_back(Qubit{.reg = b.temporary(1), .bit = 0});
          b.andGate(nodes.back(), conjunction, Control{.qubit = q[0], .value = c == 0});
        }
        for (unsigned c = children; c-- > 0;) {
          b.unand(nodes[c], conjunction, Control{.qubit = q[0], .value = c == 0});
          b.free(nodes[c].reg);
        }
        for (unsigned c = k - 1; c-- > 0;) {
          b.unand(ladder[c], c == 0 ? held.front() : Control{.qubit = ladder[c - 1], .value = true}, held[c + 1]);
          b.free(ladder[c].reg);
        }
      }
      b.output(q);
      const circuit::Counts counts = circuit::count(b.circuit());
      const Inventory inventory{
          .groups = {GateGroup{.kind = GateKind::andGate, .count = number(1), .fold = Fold::conjunction},
                     GateGroup{.kind = GateKind::andGate, .count = number(children), .fold = Fold::child}},
          .width = number(2 + k),
          .ancillas = number(0),
          .temporaries = number(0)};
      const GateCost cost = costOf(e, inventory, k);
      const math::Names none;
      const auto at = [&](math::XId v) { return *e.count(v, none); };
      const std::string where = std::format("{} children, {} controls", children, k);
      EXPECT_EQ(at(cost.ands), math::Integer(static_cast<std::int64_t>(counts.ands))) << where;
      EXPECT_EQ(at(cost.ands), math::Integer(k == 0 ? 0 : k - 1 + children)) << where;
      EXPECT_EQ(at(cost.qubits), math::Integer(static_cast<std::int64_t>(counts.qubits))) << where;
      EXPECT_EQ(at(cost.gates), math::Integer(static_cast<std::int64_t>(counts.gates))) << where;
      CountMemo memo;
      const std::expected<Tally, math::Error> tally = tallyAt(e, inventory, k, 0, none, memo, true);
      const std::expected<Registers, math::Error> registers = registersAt(e, inventory, none, memo);
      ASSERT_TRUE(tally.has_value() && registers.has_value());
      math::OpenIntegers arithmetic(e);
      const GateCounts numeric = countsOf(arithmetic, withPeak(arithmetic, *tally, *registers), *registers);
      EXPECT_EQ(numeric.ands, math::Integer(static_cast<std::int64_t>(counts.ands))) << where;
      EXPECT_EQ(numeric.qubits, math::Integer(static_cast<std::int64_t>(counts.qubits))) << where;
      expectCliffords(inventory, k, counts, where);
    }
  }
}

// A phased inventory flattened (its phases dropped, its groups and registers kept, as a realization's inventory over a
// leaf keeps them: Realization.h's inventoryOf) still bounds its peak: phase one's ANDs under a ladder and temporaries
// held beside, phase two's stand-in (a controlled swap's peak, no gate) under each number of controls (a flattened
// inventory that drops `beside` and the phases' stand-ins fails it); the stand-in costs no T.
TEST_F(InventoryTest, AFlattenedPhasedInventoryBoundsItsPeak) {
  math::ExactExprs &e = x();
  Inventory one{.groups = {GateGroup{.kind = GateKind::andGate, .inForce = 1, .count = number(2)}},
                .width = number(0),
                .ancillas = number(0),
                .temporaries = number(2)};
  one.beside = number(3);
  const Inventory two{
      .groups = {GateGroup{.kind = GateKind::swap, .controls = 2, .count = number(1), .holdsOnly = true}},
      .width = number(0),
      .ancillas = number(0),
      .temporaries = number(1)};
  const Inventory whole = phased(e, {one, two}, {}, number(2), number(0));
  Inventory flat = whole;
  flat.phases.clear();
  ASSERT_TRUE(flat.phases.empty() && flat.beside.has_value());
  const math::Names names;
  for (unsigned extra = 0; extra <= 2; ++extra) {
    const math::Integer exact = *e.count(peakOf(e, whole, extra), names);
    const math::Integer bound = *e.count(peakOf(e, flat, extra), names);
    EXPECT_GE(bound, exact) << extra;
    EXPECT_GE(exact, math::Integer(2 * (1 + 1 + extra) + 3)) << extra; // phase one: 2 ANDs' ladders and the 3 beside
  }
  EXPECT_EQ(*e.count(costOf(e, whole, 0).t, names), math::Integer(16)); // phase one's two ANDs, each a ladder's two
}

TEST_F(InventoryTest, NestingPhasesKeepsSiblingPeaksAndCopiesIndependent) {
  auto &exact = x();
  const auto phase = [&](GateKind kind, std::int64_t count, std::int64_t held) {
    return Inventory{.groups = {{.kind = kind, .count = number(count)}},
                     .width = number(1),
                     .ancillas = number(0),
                     .temporaries = number(held)};
  };
  const auto together = [&](std::vector<Inventory> parts) {
    return phased(exact, std::move(parts), {}, number(1), number(0));
  };
  const Inventory a = phase(GateKind::h, 1, 2);
  const Inventory b = phase(GateKind::andGate, 3, 4);
  const Inventory c = phase(GateKind::swap, 2, 1);
  const Inventory flat = together({a, b, c});
  for (const Inventory &nested : {together({together({a, b}), c}), together({a, together({b, c})})}) {
    for (unsigned extra = 0; extra <= 2; ++extra) {
      const Inventory under = controlled(nested, extra);
      const auto expected = costOf(exact, flat, extra);
      const auto found = costOf(exact, under, 0);
      EXPECT_EQ(*exact.count(found.t, {}), *exact.count(expected.t, {}));
      EXPECT_EQ(*exact.count(found.r, {}), *exact.count(expected.r, {}));
      EXPECT_EQ(*exact.count(found.ands, {}), *exact.count(expected.ands, {}));
      EXPECT_EQ(*exact.count(found.qubits, {}), *exact.count(expected.qubits, {}));
      CountMemo memo;
      const auto tally = tallyAt(exact, under, 0, 0, {}, memo, false);
      ASSERT_TRUE(tally.has_value());
      EXPECT_EQ(tally->peak, *exact.count(peakOf(exact, flat, extra), {}));
      EXPECT_EQ(*exact.count(costOf(exact, nested, extra).qubits, {}), *exact.count(expected.qubits, {}));
    }
  }
}

// A lemma's counts from a host function at the size, as the multiplier's (Construct/Arithmetic.cpp): a gadget's ANDs,
// its CNOTs and its carries, three calls each charged as it runs, the carries read last (the phase's registers). At
// every allowance of the size's scope, from none to one that prices them all (found by the sweep), the tally and the
// registers are values or a refusal of the budget, with the setting that raises it: never a compiler fault, whichever
// call the meter stops (the last one stopped left a call open that read "a count not rational"). A count whose function
// declines with room is no value and no budget's: a compiler fault, which a later count past the meter does not hide.
class HostCountTest : public ::testing::Test {
protected:
  static constexpr std::uint64_t kStepsPerCall = 30; // what the function charges at any argument, in steps
  static constexpr std::int64_t kSlots = 3;          // the ANDs, the CNOTs and the carries; a slot past them declined

  HostCountTest() {
    n_ = x_.size(*ctx_.parse("N", math::Sort::index));
    gates_ = x_.function(
        "gadgetGates", [](std::span<const math::Integer> args, const math::Context &c) -> std::optional<math::Integer> {
          if (args[1] >= math::Integer(kSlots)) {
            return std::nullopt; // declined
          }
          if (!c.spend_ops(math::SaturatingCount(kStepsPerCall) * math::kStepOps, "a gadget's gates").has_value()) {
            return std::nullopt; // past the meter
          }
          return args[0] * (args[1] + math::Integer(1));
        });
  }
  math::XId number(std::int64_t v) { return x_.number(math::Rational(v)); }
  math::XId slot(std::int64_t s) { return *x_.call(gates_, std::vector{n_, number(s)}); }
  // The gadget's stretch (MapLemma's held: its gates, its carries the temporaries) as the inventory's one phase.
  Inventory gadget(std::int64_t ands, std::int64_t cnots, std::int64_t carries) {
    const Inventory stretch{.groups = {GateGroup{.kind = GateKind::andGate, .count = slot(ands)},
                                       GateGroup{.kind = GateKind::x, .controls = 1, .count = slot(cnots)}},
                            .width = number(0),
                            .ancillas = number(0),
                            .temporaries = slot(carries)};
    return phased(x_, {stretch}, {}, n_, number(0));
  }
  static math::Names namesAt(std::int64_t size) {
    math::Names names;
    names.params.emplace("N", math::Integer(size));
    return names;
  }

  math::Context ctx_;
  math::Formulas formulas_;
  math::ExactExprs x_{ctx_, formulas_};
  math::XId n_{};
  std::uint32_t gates_ = 0;
};

TEST_F(HostCountTest, ACountTheMeterStopsIsTheBudgetsRefusal) {
  const Inventory inventory = gadget(0, 1, 2);
  std::optional<std::uint64_t> priced; // the least allowance at which the tally and the registers had their values
  for (std::uint64_t allowance = 0; !priced.has_value(); ++allowance) {
    ASSERT_LE(allowance, (2 * kSlots) * kStepsPerCall) << "the counts were never priced within their scope";
    const std::int64_t size = 100 + static_cast<std::int64_t>(allowance); // a size of its own: no call kept yet
    const math::Names names = namesAt(size);
    const math::MeterScope scope(ctx_, math::ScopeKind::pricing, allowance);
    CountMemo memo;
    const std::expected<Tally, math::Error> tally = tallyAt(x_, inventory, 0, 0, names, memo, false);
    const std::expected<Registers, math::Error> registers = registersAt(x_, inventory, names, memo);
    if (tally.has_value() && registers.has_value()) {
      EXPECT_EQ(tally->ands, math::Integer(size)); // slot 0: N
      ASSERT_NE(tally->peak.written(), nullptr);
      EXPECT_GE(*tally->peak.written(), math::Integer(3 * size)); // slot 2's carries: 3N
      math::OpenIntegers arithmetic(x_);
      // the AND pairs' 2N and the CNOTs' 2N
      EXPECT_EQ(countsOf(arithmetic, *tally, *registers).gates, math::Integer(4 * size));
      priced = allowance;
      continue;
    }
    for (const math::Error *refused : {tally ? nullptr : &tally.error(), registers ? nullptr : &registers.error()}) {
      if (refused != nullptr) {
        EXPECT_EQ(refused->code, math::ErrorCode::budget_exceeded)
            << "allowance " << allowance << ": " << refused->message;
        EXPECT_NE(refused->message.find("Raise "), std::string::npos) << refused->message;
      }
    }
  }
  EXPECT_GE(*priced, kSlots * kStepsPerCall); // every call charged within the scope: the sweep crossed each refusal
}

TEST_F(HostCountTest, ADeclinedCountIsAFaultThatALaterRefusalDoesNotHide) {
  // the ANDs' count declined (slot kSlots, no charge), read before the CNOTs', which the meter stops (half a call's
  // steps allowed)
  const Inventory inventory = gadget(kSlots, 0, 1);
  const math::MeterScope scope(ctx_, math::ScopeKind::pricing, kStepsPerCall / 2);
  CountMemo memo;
  const std::expected<Tally, math::Error> tally = tallyAt(x_, inventory, 0, 0, namesAt(7), memo, false);
  ASSERT_FALSE(tally.has_value());
  EXPECT_EQ(tally.error().code, math::ErrorCode::internal) << tally.error().message;
}

// An LCU's branch rotations priced without θ (Combinators.h's genericBranch): the five
// ratios α_a/S = cos²(jπ/8) where θ = 2·arccos(√(α_a/S)) is a multiple of π/4 are not generic (0, (2 − √2)/4, 1/2,
// (2 + √2)/4, 1). An enclosure may overlap these points, where exact properties of the weights decide some
// cases. The tally of a proved generic angle is that of the angle-less groups under 0, 1 and 2 controls.
class BranchTest : public InventoryTest {};

TEST_F(BranchTest, OnlyOffTheFivePointsIsARotationGeneric) {
  math::ExactExprs &e = x();
  const math::XId root = e.sqrt(number(2));
  const std::vector<std::pair<math::XId, math::XId>> special{{number(0), number(3)},
                                                             {e.sub(number(2), root), number(4)},
                                                             {number(1), number(2)},
                                                             {e.add(number(2), root), number(4)},
                                                             {number(5), number(5)}};
  const std::vector<std::pair<math::XId, math::XId>> generic{
      {number(1), number(3)}, {number(3), number(20)}, {number(9), number(10)}, {e.sqrt(number(3)), number(7)}};
  const math::Names none;
  const auto tally = [&](std::optional<math::XId> theta, unsigned controls) {
    CountMemo memo;
    const Inventory branch{.groups = branchRotations(e, theta, number(1)),
                           .width = number(0),
                           .ancillas = number(0),
                           .temporaries = number(0)};
    const std::expected<Tally, math::Error> t = tallyAt(e, branch, controls, 0, none, memo, true);
    EXPECT_TRUE(t.has_value());
    // the Cliffords too: an angle-less generic rotation is an R exactly, none (not the most a rotation takes)
    return t.has_value() ? std::tuple{*t->t.written(), *t->r.written(), *t->cliffords.written()}
                         : std::tuple{math::Integer(-1), math::Integer(-1), math::Integer(-1)};
  };
  for (const auto &[a, s] : special) {
    EXPECT_FALSE(genericBranch(e, a, e.sub(s, a), s)) << e.text(a) << " / " << e.text(s);
  }
  // The enclosure includes 1/2. The two exact weights differ, so the angle is generic.
  const math::XId half = e.add(number(1), e.pow(number(2), number(-60)));
  EXPECT_TRUE(genericBranch(e, half, e.sub(number(2), half), number(2)));
  for (const unsigned controls : {0U, 1U, 2U}) {
    EXPECT_EQ(tally(std::nullopt, controls), tally(branchAngle(e, half, number(2)), controls)) << controls;
  }
  for (const auto &[a, s] : generic) {
    EXPECT_TRUE(genericBranch(e, a, e.sub(s, a), s)) << e.text(a) << " / " << e.text(s);
    for (const unsigned controls : {0U, 1U, 2U}) {
      EXPECT_EQ(tally(std::nullopt, controls), tally(branchAngle(e, a, s), controls)) << controls;
    }
  }
  // the ends 0 and 1 within any enclosure's precision, of two positive parts: θ in (0, π), no multiple of π/4 that the
  // ratio's ball holds, generic; with the part decided 0, special (above)
  const math::XId tiny = e.pow(number(2), number(-60));
  for (const auto &[a, b] : {std::pair{number(1), tiny}, std::pair{tiny, number(1)}}) {
    const math::XId s = e.add(a, b);
    EXPECT_TRUE(genericBranch(e, a, b, s)) << e.text(a) << " / " << e.text(s);
    for (const unsigned controls : {0U, 1U, 2U}) { // θ, near 0 or π, decided an R as the angle-less group counts it
      EXPECT_EQ(tally(std::nullopt, controls), tally(branchAngle(e, a, s), controls)) << controls;
    }
  }
  // a part's α past a double (8^1024 / 3, a number of 3072 bits) beside a constant one, ratio 1 − 2^(−3070): generic,
  // its θ never built (R00 built it for each partial sum at n = 2^16, each decision's work growing with n)
  const math::XId huge =
      e.add(e.quotient(e.pow(number(8), number(1024)), number(3)), e.mul(number(5, 4), e.sqrt(number(6))));
  const math::XId constant = e.mul(number(15, 4), e.sqrt(number(6)));
  EXPECT_TRUE(genericBranch(e, huge, constant, e.add(huge, constant)));
  EXPECT_TRUE(genericBranch(e, constant, huge, e.add(huge, constant)));
  EXPECT_FALSE(genericBranch(e, huge, number(0), huge)); // the other part 0: a ratio of 1, a Clifford
  // at the five points θ is built: at 0, 1/2 and 1 a Clifford, decided (no R under no control); at (2 ± √2)/4, θ is
  // 3π/4 or π/4, which the decider does not prove (arccos of √((2 ∓ √2)/4), sin π/8's denesting), so counted R, the
  // safe branch, as an angle-less group would have
  for (const std::size_t j : {0U, 2U, 4U}) {
    EXPECT_EQ(std::get<1>(tally(branchAngle(e, special[j].first, special[j].second), 0)), math::Integer(0)) << j;
  }
}

TEST_F(BranchTest, NearlyEqualPositiveWeightsAreClassifiedByValue) {
  math::ExactExprs &exact = x();
  for (const unsigned width : {12U, 32U, 64U, 100U}) {
    const auto exponent = exact.number(math::Rational(math::power2(width)));
    const auto common = exact.pow_open(number(2), exponent);
    for (const auto change : {-1, 1}) {
      const auto other = exact.add(common, number(change));
      const auto combined = exact.add(common, other);
      EXPECT_TRUE(genericBranch(exact, common, other, combined)) << width << ", " << change;
      EXPECT_TRUE(genericBranch(exact, other, common, combined)) << width << ", " << change;
    }
    EXPECT_FALSE(genericBranch(exact, common, common, exact.add(common, common))) << width;
    const auto reciprocal = exact.quotient(number(1), exact.pow_open(number(1, 2), exponent));
    EXPECT_FALSE(genericBranch(exact, common, reciprocal, exact.add(common, reciprocal))) << width;
  }
}

// A peak over phases that repeat (a gadget run once for each of many alike components) is one copy's: each distinct
// phase is read once, so the peak's expression and its value at a size are those of the phases taken once each, at the
// work of the distinct phases however many times they repeat. Each count is built afresh, in a Context of its own.
// The measure sees phases that are read: as many different ones cost more than one.
TEST(RepeatedPhasesTest, APeakReadsEachDistinctPhaseOnce) {
  struct Read {
    std::vector<std::string> peaks;   // peakOf's under 0 to 2 controls
    std::vector<math::Integer> sized; // the tally's peaks at N = 1000
    std::uint64_t work = 0;           // peakOf's steps
  };
  const auto readWith = [](std::size_t repeats, bool alike = true) {
    math::Context ctx;
    math::Formulas formulas;
    math::ExactExprs x(ctx, formulas);
    const math::XId n = x.size(*ctx.parse("N", math::Sort::index));
    const auto number = [&](std::int64_t v) { return x.number(math::Rational(v)); };
    const Inventory flag{.groups = {GateGroup{.kind = GateKind::andGate, .inForce = 1, .count = x.sub(n, number(1))},
                                    GateGroup{.kind = GateKind::x, .controls = 1, .count = n}},
                         .width = number(0),
                         .ancillas = number(0),
                         .temporaries = x.max(number(0), x.sub(n, number(2)))};
    const Inventory adder{.groups = {GateGroup{.kind = GateKind::andGate, .count = n}},
                          .width = number(0),
                          .ancillas = number(0),
                          .temporaries = number(1)};
    std::vector<Inventory> phases;
    for (std::size_t k = 0; k < repeats; ++k) {
      phases.push_back(flag);
      if (!alike) { // each its own count of gates
        phases.back().groups.front().count = x.add(n, number(static_cast<std::int64_t>(k)));
      }
      if (k % 2 == 0) {
        phases.push_back(adder);
      }
    }
    const Inventory whole = phased(x, std::move(phases), {}, n, number(0));
    Read out;
    const std::uint64_t before = ctx.work_spent();
    for (unsigned extra = 0; extra <= 2; ++extra) {
      out.peaks.push_back(x.text(peakOf(x, whole, extra)));
    }
    out.work = ctx.work_spent() - before;
    math::Names names;
    names.params.emplace("N", math::Integer(1000));
    for (unsigned extra = 0; extra <= 2; ++extra) {
      CountMemo memo;
      const std::expected<Tally, math::Error> tally = tallyAt(x, whole, extra, 0, names, memo, false);
      out.sized.push_back(tally.has_value() ? *tally->peak.written() : math::Integer(-1));
    }
    return out;
  };
  const Read once = readWith(1);
  EXPECT_GT(readWith(4096, false).work, once.work);
  EXPECT_EQ(readWith(4096).work, once.work);
  for (const std::size_t repeats : {2U, 16U, 64U}) {
    const Read many = readWith(repeats);
    EXPECT_EQ(many.peaks, once.peaks) << repeats;
    EXPECT_EQ(many.sized, once.sized) << repeats;
    EXPECT_EQ(many.work, once.work) << repeats;
  }
}

// A product with the number 1 is the other factor as it is, and makes no expression: a number, a size, a sum, a product
// with a root and a number, a power past a product, a maximum. So a product with 1 that is skipped (construct::
// multiplyUnlessOne) leaves every later expression's place, and the order its sums print their terms in, as they were.
TEST(ProductWithOneTest, IsTheOtherFactorAsItIs) {
  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x(ctx, formulas);
  const math::XId n = x.size(*ctx.parse("N", math::Sort::index));
  const math::XId one = x.number(math::Rational(1));
  const math::XId three = x.number(math::Rational(3));
  const std::vector<math::XId> factors{three,
                                       n,
                                       x.add(n, three),
                                       x.mul(std::vector<math::XId>{three, x.sqrt(x.number(math::Rational(2))), n}),
                                       x.pow(x.add(n, one), three),
                                       x.max(n, three)};
  for (const math::XId b : factors) {
    const std::size_t before = x.size();
    EXPECT_EQ(x.mul(one, b), b) << x.text(b);
    EXPECT_EQ(x.mul(b, one), b) << x.text(b);
    EXPECT_EQ(x.size(), before) << x.text(b);
  }
}

// The tallies of many parts are added at once: with counts kept open that no two merge (p^(2000 + t) for the odd
// numbers p), twice the parts take about twice the steps, where a part at a time rebuilt a growing sum for each.
TEST_F(InventoryTest, ManyPartsTalliesAreAddedOnce) {
  math::ExactExprs &e = x();
  const auto steps = [&](int parts, int from) {
    math::OpenIntegers counts(e);
    std::vector<Tally> tallies;
    for (int t = 0; t < parts; ++t) {
      Tally part;
      part.t = counts.of(e.pow_open(number(2 * (from + t) + 3), number(2000 + from + t)));
      part.gates = part.t;
      tallies.push_back(std::move(part));
    }
    const std::uint64_t before = e.context().work_spent();
    Tally all;
    add(counts, all, tallies);
    EXPECT_FALSE(counts.failure().has_value());
    EXPECT_EQ(all.t.written(), nullptr);
    return e.context().work_spent() - before;
  };
  const std::uint64_t few = steps(128, 0);
  const std::uint64_t many = steps(256, 1000);
  EXPECT_LE(2 * many, 5 * std::max<std::uint64_t>(few, 1)) << few << " steps for 128 parts, " << many << " for 256";
}

} // namespace
} // namespace marble::select
