// The odd transform of the exact Fourier transform on Z_N (Fourier.h): |x⟩ ↦ Ψ_x = K^(−1/2)·Σ_y ω^(xy)|y⟩ for K odd,
// by preparing Ψ_x beside x and erasing x with a clean estimator of x from Ψ_x, run backwards. The estimator is an
// attempt (phase estimation of the shift on Ψ_x, randomized by a uniform register R, so that its success probability
// does not depend on x) made certain by one round of amplitude amplification; its angles are exact.

#include <array>
#include <format>
#include <functional>

#include "Construct/Fourier.h"

#include "Construct/Characters.h"

#include "Construct/Registers.h"
#include "Construct/Uniform.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/Denotation.h"

namespace marble::construct {
namespace {

using circuit::Control;
using circuit::Qubit;
using math::Integer;
using math::Rational;
using math::XId;

class Odd {
public:
  Odd(circuit::CircuitBuilder &b, math::ExactExprs &x, llvm::ArrayRef<Qubit> a, Integer k, XId rotation)
      : b_(b), x_(x), k_(std::move(k)), n_(static_cast<unsigned>(a.size())), a_(a.begin(), a.end()),
        rotation_(rotation) {
    const auto fresh = [&](unsigned w) {
      const mlir::Value reg = b_.alloc(w);
      registers_.push_back(reg);
      return circuit::CircuitBuilder::qubits(reg);
    };
    b_reg_ = fresh(n_);
    r_ = fresh(n_);
    e_ = fresh(n_);
    xr_ = fresh(n_);
    f_ = fresh(1)[0];
    acc_ = fresh(2 * n_);
  }

  void run() {
    circuit::uniform(b_, b_reg_, k_);
    rephase(a_, b_reg_, +1); // B = Ψ_x
    amplified(false);
    circuit::addRegisterModulus(b_, a_, xr_, k_, true); // A′ − X: 0 where X = x
    amplified(true);
    for (std::size_t i = 0; i < a_.size(); ++i) { // A′ = |0⟩, B = Ψ_x: swapped, so that A′ holds the rows
      b_.swap(a_[i], b_reg_[i]);
    }
    for (const mlir::Value reg : registers_) {
      b_.postselect(reg);
    }
  }

private:
  // B ← ω^(sign·l·m)·B for the values l and m of two registers: a controlled phase on each pair of bits at
  // 2π·2^(i+j)/K (the angle 2^(i+j+1) mod 2K over K, in π: never 0, K odd and at least 3)
  void rephase(llvm::ArrayRef<Qubit> lhs, llvm::ArrayRef<Qubit> rhs, int sign) {
    for (std::size_t i = 0; i < lhs.size(); ++i) {
      for (std::size_t j = 0; j < rhs.size(); ++j) {
        const Integer turns = math::denotation::mod(math::power2(i + j + 1), Integer(2) * k_);
        const Rational angle = *Rational::fraction(Integer(sign) * turns, k_);
        b_.phase(rhs[j], x_.mul(x_.number(angle), x_.pi()), {Control{.qubit = lhs[i], .value = true}});
      }
    }
  }

  // The sign −1 where every one of `controls` holds: the others' AND (a ladder of temporaries) on the last one's phase.
  void phaseFlip(std::vector<Control> controls) {
    if (controls.empty()) {
      b_.gphase(x_.pi());
      return;
    }
    const Control target = controls.back();
    controls.pop_back();
    if (!target.value) {
      b_.x(target.qubit);
    }
    std::vector<std::pair<Control, mlir::Value>> steps; // the accumulator before, and each temporary
    Control acc = controls.empty() ? Control{} : controls[0];
    for (std::size_t i = 1; i < controls.size(); ++i) {
      const mlir::Value t = b_.temporary(1);
      b_.andGate({.reg = t, .bit = 0}, acc, controls[i]);
      steps.emplace_back(acc, t);
      acc = Control{.qubit = {.reg = t, .bit = 0}, .value = true};
    }
    if (controls.empty()) {
      b_.z(target.qubit);
    } else {
      b_.z(target.qubit, {acc});
    }
    for (std::size_t i = controls.size(); i-- > 1;) {
      const auto &[before, t] = steps[i - 1];
      b_.unand({.reg = t, .bit = 0}, before, controls[i]);
      b_.free(t);
    }
    if (!target.value) {
      b_.x(target.qubit);
    }
  }

  static std::vector<Control> zeros(llvm::ArrayRef<Qubit> reg) {
    std::vector<Control> out;
    for (const Qubit &q : reg) {
      out.push_back(Control{.qubit = q, .value = false});
    }
    return out;
  }

  // Phase estimation of the shift on B, into E: H on E; B ← B − 2^j mod K under E_j; the inverse QFT on E. Its inverse
  // backwards.
  void estimate(bool inverse) {
    if (!inverse) {
      for (const Qubit &q : e_) {
        b_.h(q);
      }
    } else {
      qft(b_, x_, e_, math::Integer(1));
    }
    for (std::size_t step = 0; step < e_.size(); ++step) {
      const std::size_t j = inverse ? e_.size() - 1 - step : step;
      const circuit::CircuitBuilder::Controlled under(b_, {Control{.qubit = e_[j], .value = true}});
      circuit::addConstantModulus(b_, b_reg_, inverse ? math::power2(j) : -math::power2(j), k_);
    }
    if (!inverse) {
      qft(b_, x_, e_, math::Integer(-1));
    } else {
      for (const Qubit &q : e_) {
        b_.h(q);
      }
    }
  }

  // ACC ← e·K + M/2 (the controlled constant additions of K·2^j, an X on the bit M/2), and back.
  void accumulate(bool undo) {
    const Integer wrap = math::power2(acc_.size());
    if (!undo) {
      b_.x(acc_[n_ - 1]);
    }
    for (std::size_t step = 0; step < e_.size(); ++step) {
      const std::size_t j = undo ? e_.size() - 1 - step : step;
      const Integer add = k_ * math::power2(j);
      circuit::addConstantControlled(b_, acc_, undo ? wrap - add : add, Control{.qubit = e_[j], .value = true});
    }
    if (undo) {
      b_.x(acc_[n_ - 1]);
    }
  }

  // X ← X + d(e) − r mod K, d(e) = ⌊(e·K + M/2)/M⌋ (ACC's top n bits), ACC returned to |0⟩; backwards when `inverse`.
  void decode(bool inverse) {
    const llvm::ArrayRef<Qubit> d = llvm::ArrayRef<Qubit>(acc_).drop_front(n_);
    accumulate(false);
    if (!inverse) {
      circuit::addRegisterModulus(b_, xr_, d, k_, false);
      circuit::addRegisterModulus(b_, xr_, r_, k_, true);
    } else {
      circuit::addRegisterModulus(b_, xr_, r_, k_, false);
      circuit::addRegisterModulus(b_, xr_, d, k_, true);
    }
    accumulate(true);
  }

  // One attempt, or its inverse: R ← U_K|0⟩; B ← ω^(r·y)·B; the estimate into E; X ← X + d(e) − r; B ← ω^(−r·y)·B;
  // F ← cos φ|0⟩ + sin φ|1⟩.
  void attempt(bool inverse) {
    const auto steps =
        std::array<std::function<void(bool)>, 6>{[&](bool inv) { circuit::uniform(b_, r_, k_, inv); },
                                                 [&](bool inv) { rephase(r_, b_reg_, inv ? -1 : 1); },
                                                 [&](bool inv) { estimate(inv); },
                                                 [&](bool inv) { decode(inv); },
                                                 [&](bool inv) { rephase(r_, b_reg_, inv ? 1 : -1); },
                                                 [&](bool inv) { b_.ry(f_, inv ? x_.neg(rotation_) : rotation_); }};
    for (std::size_t i = 0; i < steps.size(); ++i) {
      steps[inverse ? steps.size() - 1 - i : i](inverse);
    }
  }

  // Sign −1 where B is Ψ_X and F = 1, whatever x is: B ← ω^(−X·y)·B, U_K⁻¹ on B (|0⟩ where X = x), the sign where B = 0
  // and F = 1, U_K, the phases back.
  void checkReflection() {
    rephase(xr_, b_reg_, -1);
    circuit::uniform(b_, b_reg_, k_, true);
    std::vector<Control> where = zeros(b_reg_);
    where.push_back(Control{.qubit = f_, .value = true});
    phaseFlip(where);
    circuit::uniform(b_, b_reg_, k_);
    rephase(xr_, b_reg_, +1);
  }

  // I − 2|0⟩⟨0| on (R, E, X, F).
  void reflectZero() {
    std::vector<Control> where = zeros(r_);
    for (const std::vector<Qubit> *reg : {&e_, &xr_}) {
      const std::vector<Control> more = zeros(*reg);
      where.insert(where.end(), more.begin(), more.end());
    }
    where.push_back(Control{.qubit = f_, .value = false});
    phaseFlip(where);
  }

  // G = Att·S₀·Att⁻¹·Schi·Att in operator order, one round of amplitude amplification (its sign −1 dropped: it cancels
  // in G⁻¹·copy·G); or its inverse.
  void amplified(bool inverse) {
    attempt(inverse);
    inverse ? reflectZero() : checkReflection();
    attempt(!inverse);
    inverse ? checkReflection() : reflectZero();
    attempt(inverse);
  }

  circuit::CircuitBuilder &b_;
  math::ExactExprs &x_;
  Integer k_;
  unsigned n_;
  std::vector<Qubit> a_;
  XId rotation_;
  std::vector<mlir::Value> registers_;
  std::vector<Qubit> b_reg_, r_, e_, xr_, acc_;
  Qubit f_;
};

} // namespace

void fourierOddCircuit(circuit::CircuitBuilder &b, math::ExactExprs &x, llvm::ArrayRef<Qubit> a, const Integer &k,
                       XId rotation) {
  Odd(b, x, a, k, rotation).run();
}

std::expected<XId, math::Error> fourierSuccess(math::ExactExprs &x, const Integer &k) {
  const XId at = x.number(Rational(k));
  const std::optional<std::uint32_t> defined = x.registered("fourier_success"); // built in (math's ExactFourier.cpp)
  if (!defined) {
    return math::internal_error("The Fourier transform's success probability fourier_success is not registered");
  }
  return x.call(*defined, std::span(&at, 1));
}

// sin²φ = 1/(4p̄); Ry(2φ) puts sin φ on |1⟩
XId fourierRotation(math::ExactExprs &x, XId success) {
  const XId one = x.number(Rational(1));
  const XId cosine = x.sqrt(x.sub(one, x.quotient(one, x.mul(x.number(Rational(4)), success))));
  return x.mul(x.number(Rational(2)), x.acos(cosine));
}

} // namespace marble::construct
