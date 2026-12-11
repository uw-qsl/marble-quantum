// Modular arithmetic for the exact Fourier transform on Z_N: adding a constant or a second register mod M, and
// multiplying in place by a unit of Z_M. Each gadget is correct on values below M, where every temporary returns to
// |0⟩. Inputs at or above M are the caller's to exclude, so a padded flag is handed back for postselection.

#include "marble/Circuit/Gadgets.h"

#include "marble/Circuit/ModularInverse.h"
#include "marble/math/Denotation.h"
#include "marble/math/Rational.h"
#include <format>

namespace marble::circuit {

using math::Integer;

std::expected<Integer, math::Error> inverseModuloIfUnit(const Integer &c, const Integer &m) {
  if (m < Integer(2)) {
    return math::internal_error(
        std::format("The inverse of {} modulo {} needs a modulus of at least 2", c.text(), m.text()));
  }
  // extended Euclid, keeping r_i ≡ t_i·c (mod m) on both rows, so the row that reaches gcd = 1 holds c⁻¹
  Integer r0 = m;
  Integer r1 = math::denotation::mod(c, m);
  Integer t0(0);
  Integer t1(1);
  while (!r1.is_zero()) {
    const Integer q = math::denotation::div(r0, r1);
    Integer r2 = r0 - q * r1;
    Integer t2 = t0 - q * t1;
    r0 = std::move(r1);
    r1 = std::move(r2);
    t0 = std::move(t1);
    t1 = std::move(t2);
  }
  if (r0 != Integer(1)) {
    return math::internal_error(
        std::format("The inverse of {} modulo {} needs gcd 1, found {}", c.text(), m.text(), r0.text()));
  }
  return math::denotation::mod(t0, m);
}

void addConstantModulus(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &kIn, const Integer &modulus) {
  if (modulus < Integer(2)) {
    b.reject(
        math::internal_error(std::format("Adding a constant modulo {} needs a modulus of at least 2", modulus.text()))
            .error());
    return;
  }
  const Integer k = math::denotation::mod(kIn, modulus);
  if (k.is_zero()) {
    return;
  }
  if (math::popcount(modulus) == 1) {
    if (reg.size() != math::trailing_zeros(modulus)) {
      b.reject(math::internal_error(std::format("Addition modulo {} needs {} qubits, received {}", modulus.text(),
                                                math::trailing_zeros(modulus), reg.size()))
                   .error());
      return;
    }
    addConstant(b, reg, k);
    return;
  }
  if (reg.size() < math::register_width(modulus)) {
    b.reject(math::internal_error(std::format("Addition modulo {} needs at least {} qubits, received {}",
                                              modulus.text(), math::register_width(modulus), reg.size()))
                 .error());
    return;
  }
  addConstantModulo(b, reg, k, modulus, false);
}

std::optional<mlir::Value> addRegisterModulus(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Qubit> v,
                                              const Integer &modulus, bool inverse, bool padded) {
  const std::size_t w = x.size();
  if (modulus < Integer(2) || v.size() != w || w != math::register_width(modulus) || math::popcount(modulus) <= 1) {
    b.reject(math::internal_error(std::format("Modular addition received widths {} and {} for modulus {}. Both must "
                                              "have width ceil(log2 M), and M must exceed 1 and not be a power of two",
                                              w, v.size(), modulus.text()))
                 .error());
    return std::nullopt;
  }
  const mlir::Value carry = b.temporary(1);                      // the sum's bit w
  const mlir::Value zero = b.temporary(1);                       // v's bit w, always 0
  const mlir::Value flag = padded ? b.alloc(1) : b.temporary(1); // kept where a padding input reaches it
  std::vector<Qubit> sum(x.begin(), x.end());
  sum.push_back(Qubit{.reg = carry, .bit = 0});
  std::vector<Qubit> addend(v.begin(), v.end());
  addend.push_back(Qubit{.reg = zero, .bit = 0});
  const Qubit f{.reg = flag, .bit = 0};
  const Control set{.qubit = f, .value = true};
  const Integer wrap = math::power2(w + 1) - modulus; // adding it is subtracting M on w + 1 bits
  if (!inverse) {
    addRegister(b, sum, addend);
    compareAtLeast(b, sum, modulus, f);
    addConstantControlled(b, sum, wrap, set);
    compareAtLeast(b, x, v, f);
    b.x(f);
  } else {
    compareAtLeast(b, x, v, f);
    b.x(f);
    addConstantControlled(b, sum, modulus, set);
    compareAtLeast(b, sum, modulus, f);
    for (const Qubit &q : sum) { // x − v = ¬(¬x + v)
      b.x(q);
    }
    addRegister(b, sum, addend);
    for (const Qubit &q : sum) {
      b.x(q);
    }
  }
  b.free(zero);
  b.free(carry);
  if (padded) {
    return flag; // 1 on an input past M: the caller postselects it
  }
  b.free(flag);
  return std::nullopt;
}

void multiplyInPlace(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, const Integer &cIn, const Integer &modulus) {
  if (modulus < Integer(2)) {
    b.reject(math::internal_error(std::format("Multiplication by {} modulo {} needs a modulus of at least 2",
                                              cIn.text(), modulus.text()))
                 .error());
    return;
  }
  const Integer c = math::denotation::mod(cIn, modulus);
  if (c == Integer(1)) {
    return;
  }
  const bool power = math::popcount(modulus) == 1;
  const std::size_t w = x.size();
  if (w < math::register_width(modulus) || (power && w != math::trailing_zeros(modulus))) {
    b.reject(
        math::internal_error(std::format("Multiplication modulo {} needs {} qubits{} and received {}", modulus.text(),
                                         math::register_width(modulus), power ? " exactly" : " or more", w))
            .error());
    return;
  }
  const auto inverse = inverseModuloIfUnit(c, modulus);
  if (!inverse) {
    b.reject(inverse.error());
    return;
  }
  const mlir::Value y = b.temporary(static_cast<unsigned>(w));
  const std::vector<Qubit> product = CircuitBuilder::qubits(y);
  // target ← target + [control]·k mod M
  const auto addUnder = [&](llvm::ArrayRef<Qubit> target, const Integer &k, Qubit control) {
    const Integer reduced = math::denotation::mod(k, modulus);
    if (reduced.is_zero()) {
      return;
    }
    if (power) {
      addConstantControlled(b, target, reduced, Control{.qubit = control, .value = true});
      return;
    }
    const CircuitBuilder::Controlled under(b, {Control{.qubit = control, .value = true}});
    addConstantModulus(b, target, reduced, modulus);
  };
  for (std::size_t j = 0; j < w; ++j) { // y = c·x
    addUnder(product, c * math::power2(j), x[j]);
  }
  for (std::size_t j = 0; j < w; ++j) { // x = x − c⁻¹·y = 0
    addUnder(x, -(*inverse * math::power2(j)), product[j]);
  }
  for (std::size_t j = 0; j < w; ++j) {
    b.swap(x[j], product[j]);
  }
  b.free(y);
}

} // namespace marble::circuit
