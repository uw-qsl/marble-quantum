// The shifts of the index registers in an anchored family's lemma (AnchoredLemma.h): a constant by the modular adder, a
// table by one iteration over its index or, in its form, by one controlled adder between two complements.

#include <bit>

#include "Construct/AnchoredLemma.h"
#include "Construct/Arithmetic.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"

namespace marble::construct {

using math::XId;
using select::GateKind;
using select::Inventory;

void AnchoredLemma::adder(XId amount, XId modulus, unsigned forced, Inventory &into, XId &peak, XId times) {
  Inventory inner = phase();
  const XId w = x_.width(modulus);
  const XId k = x_.mod(amount, modulus);
  const Temporaries held = modularAdderLemma(x_, w, k, modulus, zero_, times, inner);
  shield(std::move(inner.groups), forced, into);
  peak = x_.max(peak, x_.add(held.laddered, held.beside)); // a bound: the flag with the carries
}

// A table read at its index. Generic: one iteration over the index, an adder under each flag. Where the register has
// 2^w values and the table has a form (TableForm): the complement, one controlled adder, the complement; the lemma
// holds both, each counted by the indicator of its size.
void AnchoredLemma::tableShift(const ShiftEvent &e, Inventory &out, XId &peak) {
  const XId m = extent(e.slot);
  const std::vector<std::int64_t> values = shiftAmounts(e);
  const std::optional<TableForm> form = writtenForm(e);
  const XId pow2 = form ? x_.sub(one_, x_.positive(x_.sub(x_.popcount(m), one_))) : zero_;
  const XId generic = x_.sub(one_, pow2);
  // The table has one explicit entry for every input position. Fold the same high-bit splits as the
  // writer's digit iteration. Empty branches need no flag, and only an active low child needs the two toggles.
  struct Branch {
    unsigned level;
    XId active, flags, lowChildren, peak;
  };
  const auto joined = [&](const Branch &low, const Branch &high) -> Branch {
    const auto active = x_.max(low.active, high.active);
    return {.level = low.level + 1,
            .active = active,
            .flags = x_.add(active, x_.add(low.flags, high.flags)),
            .lowChildren = x_.add(low.active, x_.add(low.lowChildren, high.lowChildren)),
            .peak = x_.add(active, x_.max(low.peak, high.peak))};
  };
  llvm::SmallVector<Branch> branches;
  for (const std::int64_t v : values) {
    auto held = zero_;
    const auto active = v == 0 ? zero_ : x_.positive(x_.mod(n(v), m));
    if (active != zero_) {
      adder(n(v), m, 1, out, held, generic);
    }
    Branch branch{.level = 0, .active = active, .flags = zero_, .lowChildren = zero_, .peak = held};
    while (!branches.empty() && branches.back().level == branch.level) {
      branch = joined(branches.pop_back_val(), branch);
    }
    branches.push_back(branch);
  }
  auto tree = branches.empty()
                  ? Branch{.level = 0, .active = zero_, .flags = zero_, .lowChildren = zero_, .peak = zero_}
                  : branches.pop_back_val();
  while (!branches.empty()) {
    tree = joined(branches.pop_back_val(), tree);
  }
  out.groups.push_back(own(GateKind::andGate, 0, x_.mul(generic, tree.flags)));
  out.groups.push_back(own(GateKind::x, 1, x_.mul(x_.mul(two_, generic), tree.lowChildren)));
  XId live = x_.mul(generic, tree.peak);
  if (form) {
    const XId k = x_.mod(n(form->amount), m);
    const XId written = x_.mul(pow2, x_.positive(k));
    const XId w = x_.width(m);
    if (form->sign) {
      out.groups.push_back(own(GateKind::x, 1, x_.mul(x_.mul(two_, w), written)));
    }
    XId cubeAnds = zero_;
    if (form->cube.size() >= 2) {
      cubeAnds = n(static_cast<std::int64_t>(form->cube.size()) - 1);
      out.groups.push_back(own(GateKind::andGate, 0, x_.mul(cubeAnds, written)));
    }
    Inventory inner = phase();
    const XId carries =
        form->cube.empty() ? adderLemma(x_, w, k, written, inner) : controlledAdderLemma(x_, w, k, written, inner);
    shield(std::move(inner.groups), 0, out);
    live = x_.add(live, x_.mul(written, x_.add(cubeAnds, carries)));
  }
  peak = x_.max(peak, live);
}

Inventory AnchoredLemma::shifts(const std::vector<ShiftEvent> &events) {
  Inventory out = phase();
  XId peak = zero_;
  for (const ShiftEvent &e : events) {
    if (e.shift.kind == ShiftKind::constant) {
      const XId c = x_.size(e.shift.constant);
      adder(e.subtract ? x_.neg(c) : c, extent(e.slot), 0, out, peak, one_);
    } else {
      tableShift(e, out, peak);
    }
  }
  out.temporaries = peak;
  return out;
}

} // namespace marble::construct
