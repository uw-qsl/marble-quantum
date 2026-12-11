// The words route's passes (AnchoredPlan.h, FusedPlan): one unary iteration over the pass's registers as they are, and
// at each leaf every gate on the qubit its anchor names there, computed from the registers' values and the shifts they
// hold.

#include "marble/Support/Check.h"
#include <ranges>

#include "Construct/IndexedOperatorRegisters.h"
#include "Construct/Registers.h"
#include "marble/math/Denotation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct {

using circuit::Control;
using math::Integer;

namespace {

// A shift as a leaf reads it: a constant, reduced mod its register's extent, or a table's entry at the value of the
// index at a place of the pass.
struct Amount {
  std::uint64_t constant = 0;
  std::size_t place = 0;
  const std::vector<std::int64_t> *table = nullptr;
};

// One digit of a gate's qubit: the place of its index in the pass, its weight and extent, and its shift; none where
// the digit is its register's value (its shift is the one the register holds).
struct QubitDigit {
  std::size_t place = 0;
  std::uint64_t weight = 0;
  std::uint64_t extent = 1;
  std::optional<Amount> shift;
};

// A gate and its qubit: base + Σ weight·digit, at its depth of the nested iteration, before or after the deeper nodes.
struct GateOnQubit {
  std::uint64_t base = 0;
  std::vector<QubitDigit> digits;
  circuit::Mono gate = circuit::Mono::I;
  std::size_t depth = 0;
  bool after = false;
};

// The digits at one node: the values of the registers above it (the first slot highest) and, from them, the indices'
// own values where a digit needs one (fusedStep checks that those its shifts read are known there).
class LeafDigits {
public:
  LeafDigits(const std::vector<std::optional<Amount>> &held, const std::vector<std::uint64_t> &extents)
      : held_(held), extents_(extents), registers_(extents.size()), indices_(extents.size()) {}

  // the node of the first `depth` registers' values `prefix`
  void at(std::uint64_t prefix, std::size_t depth) {
    for (std::size_t i = depth; i-- > 0;) {
      registers_[i] = prefix % extents_[i];
      prefix /= extents_[i];
      indices_[i].reset();
    }
  }
  [[nodiscard]] std::uint64_t digit(const QubitDigit &d) {
    return d.shift ? (index(d.place) + shift(*d.shift, d.extent)) % d.extent : registers_[d.place];
  }

private:
  // the register's value less the shift it holds (whose tables lead to no cycle: AnchoredPlan.h): the registers whose
  // shifts read another's index are followed to one known or shifted by a constant, then valued back, at any length
  std::uint64_t index(std::size_t i) {
    llvm::SmallVector<std::size_t, 8> unknown;
    for (std::size_t at = i; !indices_[at];) {
      unknown.push_back(at);
      if (held_[at]->table == nullptr) {
        break;
      }
      at = held_[at]->place;
    }
    for (const std::size_t at : llvm::reverse(unknown)) {
      const Amount &a = *held_[at];
      const std::uint64_t e = extents_[at];
      const std::uint64_t held = a.table == nullptr ? a.constant : tableShift(a, *indices_[a.place], e);
      indices_[at] = (registers_[at] + e - held) % e;
    }
    return *indices_[i];
  }
  // in [0, e), e a register's extent: a table's entries are safe to add (the reader's tableAmounts), so an entry's
  // magnitude is one, and its residue is taken in uint64 for every e
  std::uint64_t shift(const Amount &a, std::uint64_t e) {
    return a.table == nullptr ? a.constant : tableShift(a, index(a.place), e);
  }
  // a table's shift at the index `place` of the register it reads
  static std::uint64_t tableShift(const Amount &a, std::uint64_t place, std::uint64_t e) {
    const std::int64_t amount = (*a.table)[place];
    const std::uint64_t below = static_cast<std::uint64_t>(amount < 0 ? -amount : amount) % e;
    return amount < 0 && below != 0 ? e - below : below;
  }

  const std::vector<std::optional<Amount>> &held_;
  const std::vector<std::uint64_t> &extents_;
  std::vector<std::uint64_t> registers_;
  std::vector<std::optional<std::uint64_t>> indices_;
};

} // namespace

mlir::LogicalResult IndexedOperatorRegisters::fusedStep(const FusedPlan &p, Control ctl) {
  MARBLE_CHECK_OK(shifts(p.shifts));
  const auto internal = [&](llvm::StringRef what) {
    return lx_.reportInternalError("lowering an anchored family's pass",
                                   std::format("An anchored family's pass {}", std::string_view(what)));
  };
  const auto place = [&](std::size_t slot) -> std::optional<std::size_t> {
    const auto at = std::ranges::find(p.slots, slot);
    return at == p.slots.end() ? std::nullopt : std::optional(static_cast<std::size_t>(at - p.slots.begin()));
  };
  // a shift as a leaf reads it; none for a table read at an index the pass does not iterate
  const auto amount = [&](const Shift &s, std::uint64_t extent) -> mlir::FailureOr<std::optional<Amount>> {
    if (s.kind == ShiftKind::constant) {
      MARBLE_CHECK(v, countAt(lx_, x_.size(s.constant), "an anchored shift"));
      const std::optional<std::uint64_t> r =
          math::denotation::mod(*v, Integer(static_cast<std::int64_t>(extent))).as_natural_at_most(extent - 1);
      if (!r) {
        return lx_.reportInternalError(
            "lowering an anchored family's pass",
            std::format("An anchored shift by {} must reduce below its extent {}", v->text(), extent));
      }
      return std::optional(Amount{.constant = *r, .place = 0, .table = nullptr});
    }
    if (s.kind == ShiftKind::none) {
      return std::optional(Amount{});
    }
    const std::optional<std::size_t> at = place(s.by);
    return at ? std::optional(Amount{.constant = 0, .place = *at, .table = &s.amounts}) : std::nullopt;
  };
  std::vector<circuit::Digit> ds;
  std::vector<std::uint64_t> extents;
  std::vector<std::optional<Amount>> held;
  for (std::size_t i = 0; i < p.slots.size(); ++i) {
    const std::uint64_t e = extents_[p.slots[i]];
    ds.push_back(circuit::Digit{.reg = index_[p.slots[i]], .extent = e});
    extents.push_back(e);
    MARBLE_CHECK(a, amount(p.held[i], e));
    held.push_back(*a);
  }
  // whether a node at `depth` knows the index at place i: its register is above the node and its shift is known
  // there, a table's read at an index the node knows (the tables lead to no cycle: AnchoredPlan.h; one that did would
  // be refused here, not followed)
  const auto known = [&](std::size_t i, std::size_t depth) {
    for (std::size_t steps = 0; steps <= held.size(); ++steps) {
      if (i >= depth || !held[i]) {
        return false;
      }
      if (held[i]->table == nullptr) {
        return true;
      }
      i = held[i]->place;
    }
    return false;
  };
  std::vector<GateOnQubit> gatesOnQubits;
  for (const FusedPlan::Op &op : p.ops) {
    MARBLE_CHECK(base, count(op.anchor.base));
    GateOnQubit gateOnQubit{.base = *base, .digits = {}, .gate = op.gate, .depth = op.depth, .after = op.after};
    auto weight = static_cast<std::uint64_t>(op.anchor.stride);
    std::uint64_t last = *base;
    for (const AnchorDigit &d : std::views::reverse(op.anchor.digits)) {
      const std::optional<std::size_t> at = place(d.slot);
      if (!at || *at >= op.depth) {
        return internal("reads an index its node does not know");
      }
      const std::uint64_t e = extents_[d.slot];
      QubitDigit digit{.place = *at, .weight = weight, .extent = e, .shift = std::nullopt};
      if (!(d.shift == p.held[*at])) { // read from the index: it and the index its table reads must be known
        MARBLE_CHECK(a, amount(d.shift, e));
        if (!*a || !known(*at, op.depth) || ((*a)->table != nullptr && !known((*a)->place, op.depth))) {
          return internal("reads a digit its leaves do not know");
        }
        digit.shift = **a;
      }
      gateOnQubit.digits.push_back(digit);
      last += weight * (e - 1);
      weight *= e;
    }
    if (last >= system_.size()) { // the reader decided every position inside
      return internal("leaves the system");
    }
    gatesOnQubits.push_back(std::move(gateOnQubit));
  }
  LeafDigits values(held, extents);
  const auto node = [&](std::size_t depth, std::uint64_t prefix, Control flag, bool after) {
    values.at(prefix, depth);
    for (const GateOnQubit &gateOnQubit : gatesOnQubits) {
      if (gateOnQubit.depth != depth || gateOnQubit.after != after) {
        continue;
      }
      std::uint64_t q = gateOnQubit.base;
      for (const QubitDigit &d : gateOnQubit.digits) {
        q += d.weight * values.digit(d);
      }
      circuit::apply(b_, gateOnQubit.gate, system_[q], {flag});
    }
  };
  circuit::iterate(b_, ds, ctl, node, [&](std::uint64_t leaf, Control flag) { node(ds.size(), leaf, flag, false); });
  return mlir::success();
}

} // namespace marble::construct
