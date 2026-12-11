// The shifts of an anchored family's index registers between the sweeps (IndexedOperatorRegisters.h): a constant by
// the modular adder, a table by one iteration over its index or, in its form (TableForm), by one controlled adder
// between two complements.

#include "marble/Support/Check.h"
#include <bit>
#include <ranges>

#include "Construct/IndexedOperatorRegisters.h"
#include "Construct/Registers.h"

namespace marble::construct {

using circuit::Control;
using circuit::Qubit;
using math::Integer;

// A table's shift by its form (TableForm): the complement where the sign bit says, the controlled adder under the cube,
// the complement again.
void IndexedOperatorRegisters::structuredShift(const ShiftEvent &e, const TableForm &form) {
  const std::vector<Qubit> &d = index_[e.shift.by];
  const std::vector<Qubit> &reg = index_[e.slot];
  const std::int64_t k = form.amount % static_cast<std::int64_t>(std::uint64_t{1} << reg.size());
  if (k == 0) {
    return;
  }
  struct Step {
    Qubit target;
    Control a;
    Control b;
    mlir::Value temporary;
  };
  std::vector<Step> cubeAnds;
  std::optional<Control> enable;
  for (const auto &[bit, value] : form.cube) {
    const Control literal{.qubit = d[bit], .value = value};
    if (!enable) {
      enable = literal;
      continue;
    }
    const mlir::Value t = b_.temporary(1);
    const Qubit target{.reg = t, .bit = 0};
    b_.andGate(target, *enable, literal);
    cubeAnds.push_back(Step{.target = target, .a = *enable, .b = literal, .temporary = t});
    enable = Control{.qubit = target, .value = true};
  }
  const auto complement = [&] {
    if (form.sign) {
      for (const Qubit q : reg) {
        b_.x(q, {Control{.qubit = d[*form.sign], .value = form.negativeWhen}});
      }
    }
  };
  complement();
  if (enable) {
    circuit::addConstantControlled(b_, reg, Integer(k), *enable);
  } else {
    circuit::addConstant(b_, reg, Integer(k));
  }
  complement();
  for (const Step &step : std::views::reverse(cubeAnds)) {
    b_.unand(step.target, step.a, step.b);
    b_.free(step.temporary);
  }
}

// register ← register ± shift mod extent, a table's by one iteration over its index
mlir::LogicalResult IndexedOperatorRegisters::shifts(const std::vector<ShiftEvent> &events) {
  const auto add = [&](std::size_t slot, const Integer &amount) { // reduced mod the extent by the adder
    if (extents_[slot] >= 2) {
      circuit::addConstantModulus(b_, index_[slot], amount, Integer(static_cast<std::int64_t>(extents_[slot])));
    }
  };
  for (const ShiftEvent &e : events) {
    if (e.shift.kind == ShiftKind::constant) {
      MARBLE_CHECK(v, countAt(lx_, x_.size(e.shift.constant), "an anchored shift"));
      add(e.slot, e.subtract ? -*v : *v);
      continue;
    }
    const std::vector<std::int64_t> amounts = shiftAmounts(e);
    const std::optional<TableForm> form = writtenForm(e);
    if (form && std::has_single_bit(extents_[e.slot])) {
      structuredShift(e, *form);
      continue;
    }
    llvm::SmallVector<std::uint64_t> activeValues;
    if (extents_[e.slot] >= 2) {
      const auto modulus = static_cast<std::int64_t>(extents_[e.slot]);
      for (const auto [index, amount] : llvm::enumerate(amounts)) {
        if (amount % modulus != 0) {
          activeValues.push_back(index);
        }
      }
    }
    const circuit::Digit by{
        .reg = index_[e.shift.by], .extent = extents_[e.shift.by], .activeValues = llvm::ArrayRef(activeValues)};
    circuit::iterate(b_, {by}, Control{.qubit = root_, .value = true}, [&](std::uint64_t u, Control flag) {
      const circuit::CircuitBuilder::Controlled under(b_, {flag});
      add(e.slot, Integer(amounts[u]));
    });
  }
  return mlir::success();
}

} // namespace marble::construct
