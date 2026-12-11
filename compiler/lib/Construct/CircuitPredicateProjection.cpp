#include "Construct/CircuitPlacement.h"

#include "Construct/PredicatePlan.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::construct::declaration {

void Circuit::recordPredicateProjection(Axis axis, std::shared_ptr<const construct::PredicatePlan> plan) {
  const auto shape = axis == Axis::row ? type_.getRows() : type_.getCols();
  const auto extents = scope_->answer(scope_->queries.extents(shape));
  if (!extents)
    return;
  const auto zero = integer(0);
  const auto natural = [&](std::size_t value) {
    return exact_.number(math::Rational(math::Integer::from_natural(value)));
  };
  const select::Inventory empty{.width = zero, .ancillas = zero, .temporaries = zero, .phases = {}};
  auto padding = empty;
  scope_->failed |= mlir::failed(paddingLemma(exact_, scope_->queries, shape, padding));
  if (scope_->failed)
    return;
  auto checks = empty;
  llvm::SmallVector<math::XId> ladders{zero};
  llvm::SmallVector<math::XId> parityOperations;
  std::size_t conjunctions = 0;
  for (const auto &factor : plan->factors) {
    if (factor.parity) {
      parityOperations.push_back(factor.parity->operations(exact_, *extents));
      continue;
    }
    for (const auto &literal : factor.literals) {
      const auto width = exact_.width(exact_.size((*extents)[literal.component]));
      ladders.push_back(comparatorLemma(exact_, width, literal.threshold, integer(2), checks));
    }
    conjunctions += factor.conjunctions.size();
  }
  if (!parityOperations.empty()) {
    checks.groups.push_back(
        {.kind = select::GateKind::x, .controls = 1, .count = exact_.mul(integer(2), exact_.add(parityOperations))});
  }
  if (conjunctions != 0)
    checks.groups.push_back({.kind = select::GateKind::andGate, .count = natural(conjunctions)});
  for (auto &group : checks.groups)
    group.cancels = true;
  checks.temporaries = exact_.max(ladders);
  auto flags = empty;
  if (!plan->factors.empty())
    flags.groups.push_back({.kind = select::GateKind::x, .controls = 1, .count = natural(plan->factors.size())});
  const auto kept = exact_.add(padding.ancillas, natural(plan->held + plan->factors.size()));
  auto price = select::phased(exact_, {std::move(padding), std::move(checks), std::move(flags)}, {},
                              registers_[coordinateRegister(axis)].width, kept);
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back(
      {.contents =
           PredicateProjection{.axis = axis, .shape = shape, .plan = std::move(plan), .price = std::move(price)},
       .reversible = false});
  appendSequence(view);
}

void Circuit::countPredicateProjection(const PredicateProjection &projection, math::XId copies) {
  // The comparisons and the copies of their answers use separate workspace
  // peaks. Keep those phases when adding the projection to its surrounding circuit.
  if (inventory_.phases.empty() && !inventory_.groups.empty()) {
    select::appendPhase(inventory_, select::Inventory{.groups = inventory_.groups,
                                                      .width = inventory_.width,
                                                      .ancillas = inventory_.ancillas,
                                                      .temporaries = inventory_.temporaries});
  }
  const auto scale = [&](select::GateGroup &group) { group.count = multiplyUnlessOne(exact_, group.count, copies); };
  auto price = projection.price;
  llvm::for_each(price.groups, scale);
  llvm::append_range(inventory_.groups, price.groups);
  for (auto &phase : select::takePhases(price)) {
    llvm::for_each(phase.groups, scale);
    select::appendPhase(inventory_, std::move(phase));
  }
}

void Circuit::writePredicateProjection(const PredicateProjection &projection) {
  auto &lower = *lower_;
  auto &builder = lower.builder;
  const auto extents = extentsAt(lower, projection.shape);
  if (mlir::failed(extents)) {
    failed_ = true;
    return;
  }
  const auto &data = registers_[coordinateRegister(projection.axis)].qubits;
  const auto parts = components(data, *extents);
  const auto &plan = *projection.plan;
  std::vector<std::vector<math::Integer>> thresholds;
  for (const auto &factor : plan.factors) {
    auto &owned = thresholds.emplace_back();
    for (const auto &literal : factor.literals) {
      const auto threshold = countAt(lower, literal.threshold, "a predicate's bound");
      if (mlir::failed(threshold)) {
        failed_ = true;
        return;
      }
      owned.push_back(*threshold);
    }
  }
  paddingFlags(lower, data, *extents);
  const auto heldReg = plan.held > 0 ? builder.alloc(static_cast<unsigned>(plan.held)) : mlir::Value();
  const auto flagsReg =
      !plan.factors.empty() ? builder.alloc(static_cast<unsigned>(plan.factors.size())) : mlir::Value();
  const auto held = heldReg ? circuit::CircuitBuilder::qubits(heldReg) : std::vector<circuit::Qubit>();
  const auto flags = flagsReg ? circuit::CircuitBuilder::qubits(flagsReg) : std::vector<circuit::Qubit>();
  const auto control = [&](PredicatePlan::Answer answer) {
    return circuit::Control{.qubit = held[answer.bit], .value = answer.value};
  };
  for (const auto [factorIndex, factor] : llvm::enumerate(plan.factors)) {
    const auto compare = [&] {
      for (const auto [index, literal] : llvm::enumerate(factor.literals))
        circuit::compareAtLeast(builder, parts[literal.component], thresholds[factorIndex][index], held[index]);
    };
    const auto toggleParity = [&] { factor.parity->toggle(builder, held.front(), parts); };
    {
      const circuit::CircuitBuilder::Uncontrolled none(builder);
      if (factor.parity) {
        toggleParity();
      } else {
        compare();
        for (const auto [index, step] : llvm::enumerate(factor.conjunctions)) {
          builder.andGate(held[factor.literals.size() + index], control(step.left), control(step.right));
        }
      }
    }
    const auto rejects = factor.parity ? circuit::Control{.qubit = held.front(), .value = factor.parity->failsOnOdd}
                                       : control({.bit = factor.answer.bit, .value = !factor.answer.value});
    builder.x(flags[factorIndex], {rejects});
    {
      const circuit::CircuitBuilder::Uncontrolled none(builder);
      if (factor.parity) {
        toggleParity();
      } else {
        for (auto index = factor.conjunctions.size(); index-- > 0;) {
          const auto &step = factor.conjunctions[index];
          builder.unand(held[factor.literals.size() + index], control(step.left), control(step.right));
        }
        compare();
      }
    }
  }
  if (heldReg)
    builder.postselect(heldReg);
  if (flagsReg)
    builder.postselect(flagsReg);
}

} // namespace marble::construct::declaration
