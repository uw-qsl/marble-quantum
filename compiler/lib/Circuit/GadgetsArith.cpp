// Arithmetic gadgets beyond the constant comparator and adder: the controlled constant adder (the constant adder under
// any controls, and multiplication by an odd constant, built from it), the modular constant adder, equality with a
// constant, and the comparator of two registers. A carry that depends on a control or a second register is a majority,
// still one AND.

#include "marble/Circuit/Gadgets.h"

#include <format>

namespace marble::circuit {
namespace {

using math::Integer;

using math::bit;

// The CNOTs of addConstantControlled that depend on k in (0, 2^w): one from the control per 1 bit, and each middle
// one's majority, five computed and five uncomputed (a middle one: a 1 bit strictly between tz(k) and bit w − 1).
std::int64_t constantCnots(const Integer &k, unsigned w) {
  const auto ones = static_cast<std::int64_t>(math::popcount(k));
  return ones + (10 * (ones - 1 - (bit(k, w - 1) ? 1 : 0)));
}

} // namespace

// x ← x + [ctl]·k mod 2^w. The addend's bit i is ctl where k_i = 1, else 0, so each carry is x_i ∧ c or the majority
// c ⊕ ((x_i ⊕ c) ∧ (ctl ⊕ c)), one AND either way; as in addConstant, the top-down writes keep its inputs intact.
void addConstantControlled(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &kIn, Control ctl) {
  const auto w = static_cast<unsigned>(reg.size());
  const Integer k = math::modulo_power2(kIn, w);
  if (k.is_zero()) {
    return;
  }
  const unsigned start = tz(k);
  struct Made {
    mlir::Value temp;
    bool majority;
  };
  std::vector<Control> carry(w + 1);
  std::vector<std::optional<Made>> made(w + 1);
  if (start + 1 < w) {
    const mlir::Value t = b.temporary(1);
    b.andGate({.reg = t, .bit = 0}, Control{.qubit = reg[start], .value = true}, ctl);
    carry[start + 1] = Control{.qubit = {.reg = t, .bit = 0}, .value = true};
    made[start + 1] = Made{.temp = t, .majority = false};
  }
  for (unsigned i = start + 1; i + 1 < w; ++i) {
    const mlir::Value t = b.temporary(1);
    const Qubit tq{.reg = t, .bit = 0};
    const Qubit c = carry[i].qubit;
    if (bit(k, i)) {
      b.x(reg[i], {Control{.qubit = c, .value = true}});
      b.x(ctl.qubit, {Control{.qubit = c, .value = true}});
      b.andGate(tq, Control{.qubit = reg[i], .value = true}, ctl);
      b.x(tq, {Control{.qubit = c, .value = true}});
      b.x(ctl.qubit, {Control{.qubit = c, .value = true}});
      b.x(reg[i], {Control{.qubit = c, .value = true}});
      made[i + 1] = Made{.temp = t, .majority = true};
    } else {
      b.andGate(tq, Control{.qubit = reg[i], .value = true}, Control{.qubit = c, .value = true});
      made[i + 1] = Made{.temp = t, .majority = false};
    }
    carry[i + 1] = Control{.qubit = tq, .value = true};
  }
  for (unsigned i = w; i-- > start;) {
    if (i > start) {
      b.x(reg[i], {carry[i]});
    }
    if (bit(k, i)) {
      b.x(reg[i], {ctl});
    }
    if (const auto &m = made[i]) {
      const Qubit tq{.reg = m->temp, .bit = 0};
      const Qubit a = reg[i - 1];
      if (!m->majority) {
        b.unand(tq, Control{.qubit = a, .value = true}, i - 1 == start ? ctl : carry[i - 1]);
      } else { // t = c ⊕ ((a ⊕ c) ∧ (ctl ⊕ c)), a still the old bit
        const Qubit c = carry[i - 1].qubit;
        b.x(tq, {Control{.qubit = c, .value = true}});
        b.x(a, {Control{.qubit = c, .value = true}});
        b.x(ctl.qubit, {Control{.qubit = c, .value = true}});
        b.unand(tq, Control{.qubit = a, .value = true}, ctl);
        b.x(ctl.qubit, {Control{.qubit = c, .value = true}});
        b.x(a, {Control{.qubit = c, .value = true}});
      }
      b.free(m->temp);
    }
  }
}

// The fold's ANDs and the controlled adder run under no control in force: their conjunction holds those controls, and
// fold, adder and unfold multiply to the identity wherever one of them is off. So do the complements of the bits from
// tz(k) up, X before and after, by which x + k = ¬(¬x + (2^w − k)) there: written where they and the CNOTs of 2^w − k
// are fewer than k's (k = 2^w − 1, every bit a middle one, becomes + 1), at the same ANDs, tz(2^w − k) being tz(k).
void addConstantUnder(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k, llvm::ArrayRef<Control> own) {
  const auto w = static_cast<unsigned>(reg.size());
  const Integer reduced = math::modulo_power2(k, w);
  if (reduced.is_zero()) {
    return;
  }
  const unsigned low = tz(reduced);
  // The form with fewer ANDs, and at equal ANDs the one with fewer gates: the adder under the controls where there is
  // no control, no carry (a bit flip: the same c − 1 ANDs, fewer gates), or one carry under one control (one AND
  // either way); else the fold (c − 1 ANDs and one per carry, where the adder's every gate would take the c controls).
  const unsigned carries = w - 1 - low;
  const std::size_t controls = b.inForce().size() + own.size();
  if (controls == 0 || carries == 0 || (carries == 1 && controls == 1)) {
    const CircuitBuilder::Controlled under(b, own);
    addConstant(b, reg, reduced);
    return;
  }
  const Integer negated = math::power2(w) - reduced;
  const bool complement =
      constantCnots(negated, w) + (2 * static_cast<std::int64_t>(w - low)) < constantCnots(reduced, w);
  std::vector<Control> all(b.inForce().begin(), b.inForce().end());
  all.insert(all.end(), own.begin(), own.end());
  const CircuitBuilder::Uncontrolled none(b);
  whenAll(b, all, [&](std::optional<Control> fold) {
    const auto flip = [&] {
      for (const Qubit q : reg.drop_front(low)) {
        b.x(q);
      }
    };
    if (complement) {
      flip();
    }
    addConstantControlled(b, reg, complement ? negated : reduced, *fold);
    if (complement) {
      flip();
    }
  });
}

void multiplyOdd(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, const Integer &u) {
  const Integer d = math::modulo_power2(u - Integer(1), static_cast<unsigned>(x.size()));
  if (bit(d, 0)) {
    b.reject(math::internal_error(std::format("Register multiplication needs an odd multiplier, received {}", u.text()))
                 .error());
    return;
  }
  for (std::size_t j = x.size(); j-- > 0;) {
    addConstantControlled(b, x, d * math::power2(j), Control{.qubit = x[j], .value = true});
  }
}

std::optional<mlir::Value> addConstantModulo(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k,
                                             const Integer &modulus, bool padded) {
  if (k.sign() <= 0 || k >= modulus || math::popcount(modulus) <= 1) {
    b.reject(math::internal_error(
                 std::format("Modular addition needs 0 < k < M and a non-power-of-two modulus, received k={} and M={}",
                             k.text(), modulus.text()))
                 .error());
    return std::nullopt;
  }
  const auto w = static_cast<unsigned>(reg.size());
  const mlir::Value f = padded ? b.alloc(1) : b.temporary(1);
  const Qubit fq{.reg = f, .bit = 0};
  compareAtLeast(b, reg, modulus - k, fq); // f = [x ≥ M − k]
  addConstant(b, reg, k);                  // x += k
  addConstantControlled(b, reg, math::power2(w) - modulus,
                        Control{.qubit = fq, .value = true}); // x −= M where f, mod 2^w
  compareAtLeast(b, reg, k, fq);                              // f ⊕= [x ≥ k]
  b.x(fq);                                                    // f ⊕= [x < k]: x < k exactly where f was set
  if (padded) {
    return f;
  }
  b.free(f);
  return std::nullopt;
}

// flag ⊕= [x = k]: x = k is the AND of the w literals x_i = k_i, a chain of w − 1 temporary ANDs whose last is copied
// to the flag. A k outside [0, 2^w) equals no x; on no qubit, x is 0.
void equals(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &k, Qubit flag) {
  const auto w = static_cast<unsigned>(reg.size());
  if (k.sign() < 0 || k.bits() > w) {
    return;
  }
  if (w == 0) {
    b.x(flag); // k is 0
    return;
  }
  if (w == 1) {
    b.x(flag, {Control{.qubit = reg[0], .value = bit(k, 0)}});
    return;
  }
  Control acc{.qubit = reg[0], .value = bit(k, 0)};
  std::vector<std::pair<Control, mlir::Value>> steps; // the earlier accumulator and each temporary
  for (unsigned i = 1; i < w; ++i) {
    const mlir::Value t = b.temporary(1);
    b.andGate({.reg = t, .bit = 0}, acc, Control{.qubit = reg[i], .value = bit(k, i)});
    steps.emplace_back(acc, t);
    acc = Control{.qubit = {.reg = t, .bit = 0}, .value = true};
  }
  b.x(flag, {acc});
  for (unsigned i = w - 1; i >= 1; --i) {
    const auto &[before, t] = steps[i - 1];
    b.unand({.reg = t, .bit = 0}, before, Control{.qubit = reg[i], .value = bit(k, i)});
    b.free(t);
  }
}

// flag ⊕= [a ≥ b]: a ≥ b exactly when a + ¬b + 1 carries out of w bits, so the flag takes that carry. Past the first,
// each carry is a majority, c ⊕ ((a_i ⊕ c) ∧ (¬b_i ⊕ c)), one AND; its CNOTs from c are undone at once and redone to
// uncompute, so a and b hold their values between steps.
void compareAtLeast(CircuitBuilder &b, llvm::ArrayRef<Qubit> a, llvm::ArrayRef<Qubit> bReg, Qubit flag) {
  if (a.size() != bReg.size()) {
    b.reject(math::internal_error(
                 std::format("Register comparison needs equal widths, received {} and {}", a.size(), bReg.size()))
                 .error());
    return;
  }
  const std::size_t w = a.size();
  if (w == 0) {
    b.x(flag); // 0 ≥ 0
    return;
  }
  std::vector<Qubit> carry;
  carry.reserve(w);
  const auto literals = [&](std::size_t i) { // a_i ⊕ c_i and ¬b_i ⊕ c_i, after the CNOTs from c_i
    return std::pair(Control{.qubit = a[i], .value = true}, Control{.qubit = bReg[i], .value = false});
  };
  const auto toggle = [&](std::size_t i) { // a_i and b_i ⊕= c_i
    b.x(a[i], {Control{.qubit = carry[i - 1], .value = true}});
    b.x(bReg[i], {Control{.qubit = carry[i - 1], .value = true}});
  };
  carry.push_back(Qubit{.reg = b.temporary(1), .bit = 0});
  b.andGate(carry[0], Control{.qubit = a[0], .value = false}, Control{.qubit = bReg[0], .value = true});
  b.x(carry[0]); // c_1 = ¬(¬a_0 ∧ b_0)
  for (std::size_t i = 1; i < w; ++i) {
    carry.push_back(Qubit{.reg = b.temporary(1), .bit = 0});
    toggle(i);
    const auto [x, y] = literals(i);
    b.andGate(carry[i], x, y);
    b.x(carry[i], {Control{.qubit = carry[i - 1], .value = true}});
    toggle(i);
  }
  b.x(flag, {Control{.qubit = carry[w - 1], .value = true}});
  for (std::size_t i = w; i-- > 1;) {
    b.x(carry[i], {Control{.qubit = carry[i - 1], .value = true}});
    toggle(i);
    const auto [x, y] = literals(i);
    b.unand(carry[i], x, y);
    toggle(i);
    b.free(carry[i].reg);
  }
  b.x(carry[0]);
  b.unand(carry[0], Control{.qubit = a[0], .value = false}, Control{.qubit = bReg[0], .value = true});
  b.free(carry[0].reg);
}

} // namespace marble::circuit
