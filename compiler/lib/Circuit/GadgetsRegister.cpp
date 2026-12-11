// Gadgets that read a whole register as a value: equality with a constant, used directly as a control, and the
// ripple-carry adder of two registers.

#include "marble/Circuit/Gadgets.h"

#include <format>

namespace marble::circuit {

using math::bit;
using math::Integer;

// The chain's last AND is the control rather than copied to a flag, and the chain is uncomputed after by measurement,
// at no T cost.
AllControlsHeld::AllControlsHeld(CircuitBuilder &b, llvm::ArrayRef<Control> controls)
    : b_(b), controls_(controls.begin(), controls.end()) {
  if (controls_.empty()) {
    return;
  }
  Control acc = controls_.front();
  for (std::size_t i = 1; i < controls_.size(); ++i) {
    const mlir::Value t = b_.temporary(1);
    b_.andGate({.reg = t, .bit = 0}, acc, controls_[i]);
    steps_.emplace_back(acc, t);
    acc = Control{.qubit = {.reg = t, .bit = 0}, .value = true};
  }
  control_ = acc;
}

AllControlsHeld::~AllControlsHeld() {
  for (std::size_t i = steps_.size(); i >= 1; --i) {
    const auto &[before, t] = steps_[i - 1];
    b_.unand({.reg = t, .bit = 0}, before, controls_[i]);
    b_.free(t);
  }
}

void whenAll(CircuitBuilder &b, llvm::ArrayRef<Control> controls,
             llvm::function_ref<void(std::optional<Control>)> body) {
  const AllControlsHeld all(b, controls);
  body(all.control());
}

std::optional<std::vector<Control>> equalityLiterals(llvm::ArrayRef<Qubit> reg, const Integer &k) {
  const auto w = static_cast<unsigned>(reg.size());
  if (k.sign() < 0 || k.bits() > w) {
    return std::nullopt;
  }
  std::vector<Control> literals;
  literals.reserve(w);
  for (unsigned i = 0; i < w; ++i) {
    literals.push_back(Control{.qubit = reg[i], .value = bit(k, i)});
  }
  return literals;
}

void whenEquals(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k,
                llvm::function_ref<void(std::optional<Control>)> body) {
  if (const std::optional<std::vector<Control>> literals = equalityLiterals(reg, k)) {
    whenAll(b, *literals, body);
  }
}

// Each carry is the majority c_(i+1) = c_i ⊕ ((x_i ⊕ c_i) ∧ (v_i ⊕ c_i)), one AND, with x_i and v_i toggled by c_i
// only around it. The sum bits are written top down, so each carry's uncompute still reads the old x_(i−1).
void addRegister(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Qubit> v) {
  if (x.size() != v.size()) {
    b.reject(math::internal_error(
                 std::format("Register addition needs equal widths, received {} and {}", x.size(), v.size()))
                 .error());
    return;
  }
  const std::size_t w = x.size();
  if (w == 0) {
    return;
  }
  const auto one = [](Qubit q) { return Control{.qubit = q, .value = true}; };
  std::vector<Qubit> carry(w);             // carry[i] = c_i, for 1 ≤ i < w
  const auto toggle = [&](std::size_t i) { // x_i and v_i ⊕= c_i
    b.x(x[i], {one(carry[i])});
    b.x(v[i], {one(carry[i])});
  };
  for (std::size_t i = 0; i + 1 < w; ++i) { // c_(i+1)
    carry[i + 1] = Qubit{.reg = b.temporary(1), .bit = 0};
    if (i == 0) {
      b.andGate(carry[1], one(x[0]), one(v[0]));
      continue;
    }
    toggle(i);
    b.andGate(carry[i + 1], one(x[i]), one(v[i]));
    b.x(carry[i + 1], {one(carry[i])});
    toggle(i);
  }
  for (std::size_t i = w; i-- > 0;) {
    b.x(x[i], {one(v[i])});
    if (i > 0) {
      b.x(x[i], {one(carry[i])});
    }
    if (i > 0) { // c_i is uncomputed from the old x_(i−1), v_(i−1), c_(i−1)
      const std::size_t j = i - 1;
      if (j == 0) {
        b.unand(carry[1], one(x[0]), one(v[0]));
      } else {
        b.x(carry[i], {one(carry[j])});
        toggle(j);
        b.unand(carry[i], one(x[j]), one(v[j]));
        toggle(j);
      }
      b.free(carry[i].reg);
    }
  }
}

} // namespace marble::circuit
