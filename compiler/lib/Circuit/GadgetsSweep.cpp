// Unary iteration and anchored sweeps. Unary iteration visits each value of a position register with a flag that
// holds exactly when the register reads it and the control holds; a sweep uses one such pass to apply an anchored
// family's selection, however many digits the anchor has.

#include <algorithm>
#include <bit>
#include <format>
#include <variant>

#include "marble/Circuit/Gadgets.h"

namespace marble::circuit {
namespace {

using Leaf = llvm::function_ref<void(std::uint64_t, Control)>;
using Node = llvm::function_ref<void(std::size_t, std::uint64_t, Control, bool)>;

// Visits each active value with its flag. A node splits at its highest bit: ctl ∧ top costs one AND,
// and toggling it onto ctl gives ctl ∧ ¬top. Empty children need neither traversal nor toggles.
void digits(CircuitBuilder &builder, llvm::ArrayRef<Digit> digits, Control control, Leaf body, Node node) {
  if (!node &&
      llvm::any_of(digits, [](const Digit &digit) { return digit.activeValues && digit.activeValues->empty(); })) {
    return;
  }
  struct VisitDigit {
    std::size_t depth;
    std::uint64_t prefix;
    Control control;
    bool after = false;
  };
  struct VisitBranch {
    VisitDigit digit;
    std::uint64_t first;
    std::uint64_t extent;
    std::optional<llvm::ArrayRef<std::uint64_t>> active;
  };
  struct ToggleLow {
    Control parent;
    Control high;
  };
  struct CloseBranch {
    Control high;
    Control parent;
    Control top;
  };
  using Step = std::variant<VisitDigit, VisitBranch, ToggleLow, CloseBranch>;
  llvm::SmallVector<Step> next{VisitDigit{.depth = 0, .prefix = 0, .control = control}};
  while (!next.empty()) {
    const auto step = next.pop_back_val();
    if (const auto *visit = std::get_if<VisitDigit>(&step)) {
      if (visit->depth == digits.size()) {
        body(visit->prefix, visit->control);
        continue;
      }
      const auto &digit = digits[visit->depth];
      if (node) {
        node(visit->depth, visit->prefix, visit->control, visit->after);
        if (visit->after) {
          continue;
        }
        next.emplace_back(
            VisitDigit{.depth = visit->depth, .prefix = visit->prefix, .control = visit->control, .after = true});
      }
      next.emplace_back(VisitBranch{.digit = *visit, .first = 0, .extent = digit.extent, .active = digit.activeValues});
    } else if (const auto *branch = std::get_if<VisitBranch>(&step)) {
      if (branch->active && branch->active->empty()) {
        continue;
      }
      const auto &digitVisit = branch->digit;
      const auto &digit = digits[digitVisit.depth];
      if (branch->extent == 1) {
        next.emplace_back(VisitDigit{.depth = digitVisit.depth + 1,
                                     .prefix = (digitVisit.prefix * digit.extent) + branch->first,
                                     .control = digitVisit.control});
        continue;
      }
      const unsigned width = std::bit_width(branch->extent - 1);
      const std::uint64_t lowExtent = std::bit_floor(branch->extent - 1);
      const std::uint64_t split = branch->first + lowExtent;
      const auto [lowValues, highValues] = [&] {
        if (!branch->active) {
          return std::pair(branch->active, branch->active);
        }
        const auto values = *branch->active;
        const auto lowSize = static_cast<std::size_t>(llvm::lower_bound(values, split) - values.begin());
        return std::pair(std::optional(values.take_front(lowSize)), std::optional(values.drop_front(lowSize)));
      }();
      const Control top{.qubit = digit.reg[width - 1], .value = true};
      const auto temporary = builder.temporary(1);
      const Control high{.qubit = {.reg = temporary, .bit = 0}, .value = true};
      builder.andGate(high.qubit, digitVisit.control, top);
      next.emplace_back(CloseBranch{.high = high, .parent = digitVisit.control, .top = top});
      if (!highValues || !highValues->empty()) {
        next.emplace_back(
            VisitBranch{.digit = {.depth = digitVisit.depth, .prefix = digitVisit.prefix, .control = high},
                        .first = split,
                        .extent = branch->extent - lowExtent,
                        .active = highValues});
      }
      if (!lowValues || !lowValues->empty()) {
        builder.x(digitVisit.control.qubit, {high});
        next.emplace_back(ToggleLow{.parent = digitVisit.control, .high = high});
        next.emplace_back(
            VisitBranch{.digit = digitVisit, .first = branch->first, .extent = lowExtent, .active = lowValues});
      }
    } else if (const auto *toggle = std::get_if<ToggleLow>(&step)) {
      builder.x(toggle->parent.qubit, {toggle->high});
    } else if (const auto *close = std::get_if<CloseBranch>(&step)) {
      builder.unand(close->high.qubit, close->parent, close->top);
      builder.free(close->high.qubit.reg);
    }
  }
}

// Whether `what` (a digit iteration or a sweep) may run on `ds`: no controls in force, each digit nonempty and as wide
// as its extent; else the builder rejects it before any gate.
bool check(CircuitBuilder &b, std::string_view what, llvm::ArrayRef<Digit> ds) {
  if (!b.inForce().empty()) {
    b.reject(
        math::internal_error(std::format("{} needs 0 outer controls, received {}", what, b.inForce().size())).error());
    return false;
  }
  for (const Digit &d : ds) {
    if (d.extent == 0 || static_cast<std::size_t>(std::bit_width(d.extent - 1)) > d.reg.size()) {
      b.reject(math::internal_error(
                   std::format("A digit with extent {} must be nonempty and fit its {} qubits", d.extent, d.reg.size()))
                   .error());
      return false;
    }
  }
  return true;
}

} // namespace

void iterate(CircuitBuilder &b, llvm::ArrayRef<Digit> ds, Control ctl,
             llvm::function_ref<void(std::uint64_t, Control)> body) {
  if (!check(b, "A digit iteration", ds)) {
    return;
  }
  digits(b, ds, ctl, body, nullptr);
}

void iterate(CircuitBuilder &b, llvm::ArrayRef<Digit> ds, Control ctl,
             llvm::function_ref<void(std::size_t, std::uint64_t, Control, bool)> node,
             llvm::function_ref<void(std::uint64_t, Control)> body) {
  if (!check(b, "A digit iteration", ds)) {
    return;
  }
  digits(b, ds, ctl, body, node);
}

Mono inverse(Mono g) {
  if (g == Mono::S) {
    return Mono::Sd;
  }
  return g == Mono::Sd ? Mono::S : g;
}

void apply(CircuitBuilder &b, Mono g, Qubit q, llvm::ArrayRef<Control> own) {
  switch (g) {
  case Mono::I:
    return;
  case Mono::X:
    b.x(q, own);
    return;
  case Mono::Z:
    b.z(q, own);
    return;
  case Mono::S:
    b.s(q, own);
    return;
  case Mono::Sd:
    b.sdg(q, own);
    return;
  case Mono::Y: // S·X·S†, so that only the X is controlled
    b.sdg(q);
    b.x(q, own);
    b.s(q);
    return;
  }
}

void sweep(CircuitBuilder &b, llvm::ArrayRef<Qubit> system, Control ctl, const Sweep &s) {
  if (!check(b, "A sweep", s.anchor)) {
    return;
  }
  if (s.stride == 0) {
    b.reject(math::internal_error("A sweep needs a stride of at least 1, received 0").error());
    return;
  }
  // the positions and the window checked before they are formed, so that no product or sum wraps around
  const std::uint64_t qubits = system.size();
  std::uint64_t positions = 1;
  for (const Digit &d : s.anchor) {
    if (positions > qubits / d.extent) {
      b.reject(math::internal_error(std::format("A sweep's positions must fit its {} system qubits, received {} so far "
                                                "times an extent of {}",
                                                qubits, positions, d.extent))
                   .error());
      return;
    }
    positions *= d.extent;
  }
  std::uint64_t reach = 0;
  for (const SweepOp &op : s.core) {
    reach = std::max(reach, op.offset);
  }
  // the last position's anchor, base + stride·(positions − 1), and `reach` qubits past it, on the system
  if (s.base >= qubits || positions - 1 > (qubits - 1 - s.base) / s.stride ||
      reach > qubits - 1 - s.base - (s.stride * (positions - 1))) {
    b.reject(math::internal_error(std::format("A sweep from qubit {} with stride {} over {} positions, reaching {} "
                                              "qubits past each, needs more than its {} system qubits",
                                              s.base, s.stride, positions, reach, qubits))
                 .error());
    return;
  }
  const bool tails = s.before != Mono::I || s.after != Mono::I;
  mlir::Value accReg;
  mlir::Value aftReg;
  Qubit acc;
  Qubit aft;
  if (tails) {
    accReg = b.temporary(1);
    aftReg = b.temporary(1);
    acc = Qubit{.reg = accReg, .bit = 0};
    aft = Qubit{.reg = aftReg, .bit = 0};
    b.x(acc, {ctl}); // acc = ctl: every qubit before the anchor takes `before`
  }
  const Control onAcc{.qubit = acc, .value = true};
  const Control onAft{.qubit = aft, .value = true};
  const auto tail = [&](std::uint64_t k) {
    if (s.before != Mono::I) {
      apply(b, s.before, system[k], {onAcc});
    }
    if (s.after != Mono::I) {
      apply(b, s.after, system[k], {onAft});
    }
  };
  for (std::uint64_t k = 0; tails && k < s.base; ++k) {
    tail(k);
  }
  const Mono repair = s.correct ? inverse(s.after) : Mono::I;
  iterate(b, s.anchor, ctl, [&](std::uint64_t p, Control flag) {
    const std::uint64_t a = s.base + (s.stride * p);
    for (std::size_t o = 0; o < s.core.size(); ++o) {
      const SweepOp &op = s.core[o];
      apply(b, op.gate, system[a + op.offset], {flag});
      // R⁻¹ once on each window qubit, after its last gate: the tail later applies R to it exactly once, leaving W
      // (a correction after every gate would leave W₂·R⁻¹·W₁·R⁻¹)
      if (std::none_of(s.core.begin() + static_cast<std::ptrdiff_t>(o) + 1, s.core.end(),
                       [&](const SweepOp &later) { return later.offset == op.offset; })) {
        apply(b, repair, system[a + op.offset], {flag});
      }
    }
    if (tails) {
      b.x(acc, {flag});
      b.x(aft, {flag});
      // the anchor's qubit, and those up to the next position (or the system's end)
      for (std::uint64_t k = a; k < std::min<std::uint64_t>(a + s.stride, system.size()); ++k) {
        tail(k);
      }
    }
  });
  for (std::uint64_t k = s.base + (s.stride * positions); tails && k < system.size(); ++k) {
    tail(k);
  }
  if (tails) {
    b.x(aft, {ctl}); // aft was toggled on once where ctl holds
    b.free(accReg);
    b.free(aftReg);
  }
}

} // namespace marble::circuit
