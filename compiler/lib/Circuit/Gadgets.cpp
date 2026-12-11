// The basic reversible gadgets: the register-width functions, the comparator x ≥ k and the constant adder x + k. Both
// build a chain of flags bit by bit (the comparator's running [x ≥ k] on the low bits, the adder's carries), one
// temporary AND each, use it, and uncompute it in reverse, so every temporary returns to |0⟩. The other arithmetic is
// in GadgetsArith.cpp, the rotations in GadgetsRotations.cpp.

#include <ranges>

#include "ComparisonBits.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Predicate.h"

#include <format>

namespace marble::circuit {
namespace {

using math::Integer;

using math::bit;

} // namespace

unsigned tz(const Integer &k) { return static_cast<unsigned>(math::trailing_zeros(k)); }

namespace {

void withComparison(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k,
                    llvm::function_ref<void(Control)> body) {
  const auto w = static_cast<unsigned>(reg.size());
  const auto comparison = comparisonBits(w, k);
  if (!comparison) {
    b.reject(math::internal_error(
                 std::format("A comparison on {} qubits needs a positive threshold fitting those qubits, received {}",
                             w, k.text()))
                 .error());
    return;
  }
  const auto start = static_cast<unsigned>(comparison->first);
  Control acc{.qubit = reg[start], .value = true};
  struct Step {
    Control a;
    Control g;
    mlir::Value temp;
    bool one;
  };
  std::vector<Step> steps;
  for (unsigned i = start + 1; i < w; ++i) {
    const bool one = bit(k, i);
    const mlir::Value t = b.temporary(1);
    const Qubit tq{.reg = t, .bit = 0};
    if (one) { // g ← x_i ∧ g
      b.andGate(tq, Control{.qubit = reg[i], .value = true}, acc);
    } else { // g ← x_i ∨ g, by De Morgan
      b.andGate(tq, Control{.qubit = reg[i], .value = false}, Control{.qubit = acc.qubit, .value = !acc.value});
      b.x(tq);
    }
    steps.push_back(Step{.a = Control{.qubit = reg[i], .value = true}, .g = acc, .temp = t, .one = one});
    acc = Control{.qubit = tq, .value = true};
  }
  body(acc);
  for (const auto &step : std::views::reverse(steps)) {
    const Qubit tq{.reg = step.temp, .bit = 0};
    if (step.one) {
      b.unand(tq, step.a, step.g);
    } else {
      b.x(tq);
      b.unand(tq, Control{.qubit = step.a.qubit, .value = false},
              Control{.qubit = step.g.qubit, .value = !step.g.value});
    }
    b.free(step.temp);
  }
}

} // namespace

void withAtLeast(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k,
                 llvm::function_ref<void(Control)> body) {
  const llvm::SmallVector<Control> outer(b.inForce());
  const CircuitBuilder::Uncontrolled computeOutsideBranch(b);
  withComparison(b, reg, k, [&](Control predicate) {
    const CircuitBuilder::Controlled restoreBranch(b, outer);
    body(predicate);
  });
}

void compareAtLeast(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k, Qubit flag) {
  withComparison(b, reg, k, [&](Control predicate) { b.x(flag, {predicate}); });
}

// x ← x + k mod 2^w. Bits below tz(k) never change, and above it each carry is x_i ∧ c_i or x_i ∨ c_i as k_i is 0 or
// 1, one AND each. Writing x_i ⊕= k_i ⊕ c_i top down leaves the lower bits a carry was computed from intact until it
// is uncomputed.
void addConstant(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &kIn) {
  const auto w = static_cast<unsigned>(reg.size());
  const Integer k = math::modulo_power2(kIn, w);
  if (k.is_zero()) {
    return;
  }
  const unsigned start = tz(k);
  std::vector<Control> carry(w + 1);
  std::vector<std::optional<std::pair<mlir::Value, bool>>> made(w + 1);
  if (start + 1 < w) {
    carry[start + 1] = Control{.qubit = reg[start], .value = true};
  }
  for (unsigned i = start + 1; i + 1 < w; ++i) {
    const bool one = bit(k, i);
    const mlir::Value t = b.temporary(1);
    const Qubit tq{.reg = t, .bit = 0};
    if (one) { // c ← x_i ∨ c
      b.andGate(tq, Control{.qubit = reg[i], .value = false},
                Control{.qubit = carry[i].qubit, .value = !carry[i].value});
      b.x(tq);
    } else { // c ← x_i ∧ c
      b.andGate(tq, Control{.qubit = reg[i], .value = true}, carry[i]);
    }
    carry[i + 1] = Control{.qubit = tq, .value = true};
    made[i + 1] = {t, one};
  }
  for (unsigned i = w; i-- > start;) {
    if (i > start) {
      b.x(reg[i], {carry[i]});
    }
    if (bit(k, i)) {
      b.x(reg[i]);
    }
    if (const auto &m = made[i]) {
      const auto [t, one] = *m;
      const Qubit tq{.reg = t, .bit = 0};
      if (one) {
        b.x(tq);
        b.unand(tq, Control{.qubit = reg[i - 1], .value = false},
                Control{.qubit = carry[i - 1].qubit, .value = !carry[i - 1].value});
      } else {
        b.unand(tq, Control{.qubit = reg[i - 1], .value = true}, carry[i - 1]);
      }
      b.free(t);
    }
  }
}

} // namespace marble::circuit
