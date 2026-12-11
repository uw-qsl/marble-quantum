// Decompose one bit's 2 × 2 matrix into rotation and reflection parameters and apply it to the bit.
//
// The lemma. Per bit: an Ry for each basis rotation, a Z for the reflection, a P for the diagonal phase; the
// multiplexed Ry's two Walsh angles and two CNOTs (bitLemma) with a scaling qubit; or the LCU's Ry at
// ±θ, its CNOT, its P where there is one, and a scaling qubit. All counted by their angles, so exact.

#include "Construct/BitMatrix.h"

#include "Construct/BitAmplitudeRotations.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {
namespace {

using circuit::Qubit;
using math::Rational;
using math::Truth;
using math::XId;
using Reflection = BitDecomposition::Reflection;

// The angle where it is not decided 0: a gate there.
std::optional<XId> gate(math::ExactExprs &x, XId angle) {
  return x.is_zero(angle) == Truth::yes ? std::nullopt : std::optional(angle);
}

// (e, h) = W·(cos a, sin a), e and h real: a = atan(h/e) and the signed W = e·√(1 + (h/e)²) where e ≠ 0 is decided,
// a = π/2 and W = h where e = 0 is, else a = arg(e + ih) and W = |e + ih|.
std::pair<XId, XId> polar(math::ExactExprs &x, XId e, XId h) {
  const Truth zero = x.is_zero(e);
  if (zero == Truth::no) {
    const XId t = x.quotient(h, e);
    return {x.atan(t), x.mul(e, x.sqrt(x.add(x.number(Rational(1)), x.mul(t, t))))};
  }
  if (zero == Truth::yes) {
    return {x.mul(x.number(*Rational::fraction(1, 2)), x.pi()), h};
  }
  const XId z = x.add(e, x.mul(x.imag(), h));
  return {x.arg(z), x.abs(z)};
}

} // namespace

std::optional<BitDecomposition> decomposeBitMatrix(math::ExactExprs &x, const BitTable &q) {
  const auto zero = [&](XId e) { return x.is_zero(e) == Truth::yes; };
  const auto real = [&](XId e) { return x.is_real(e) == Truth::yes; };
  BitDecomposition matrix{.alpha = x.number(Rational(0)), .global = x.number(Rational(0))};
  if (zero(q[1]) && zero(q[2])) { // diag(g₀, g₁)
    const XId g0 = q[0];
    const XId g1 = q[3];
    if (zero(g0) && zero(g1)) {
      return std::nullopt;
    }
    matrix.diagonal = true;
    const XId m0 = x.abs(g0);
    const XId m1 = x.abs(g1);
    matrix.alpha = x.max(m0, m1);
    if (x.equals(m0, m1) != Truth::yes && real(g0) && real(g1)) { // the signed values: no phase
      matrix.diagonalAngles = bitThetas(x, g0, g1);
      return matrix;
    }
    if (x.equals(m0, m1) != Truth::yes) {
      matrix.diagonalAngles = bitThetas(x, m0, m1);
    }
    matrix.diagonalPhase = gate(x, x.sub(x.arg(g1), x.arg(g0)));
    matrix.global = x.arg(g0);
    return matrix;
  }
  if (!std::ranges::all_of(q, real)) {
    return std::nullopt;
  }
  const XId half = x.number(*Rational::fraction(1, 2));
  const XId quarter = x.mul(half, x.pi());
  const auto [a2, w2] = polar(x, x.mul(half, x.add(q[0], q[3])), x.mul(half, x.sub(q[2], q[1]))); // E, H
  const auto [a1, w1] = polar(x, x.mul(half, x.sub(q[0], q[3])), x.mul(half, x.add(q[2], q[1]))); // F, G
  const XId two = x.number(Rational(2));
  if (zero(w1)) { // W₂·R(a₂)
    matrix.alpha = x.abs(w2);
    matrix.leftRotation = gate(x, x.mul(two, a2));
    matrix.global = x.arg(w2);
  } else if (zero(w2)) { // W₁·R(a₁)·Z
    matrix.alpha = x.abs(w1);
    matrix.global = x.arg(w1);
    const XId turn = x.mul(two, a1);
    for (const auto &[reflection, angle] : {std::pair(Reflection::sum_and_difference, half),
                                            std::pair(Reflection::coordinate_exchange, x.number(Rational(1)))}) {
      if (x.equals(turn, x.mul(angle, x.pi())) == Truth::yes) { // Ry(π/2)·Z = H, Ry(π)·Z = X
        matrix.reflection = reflection;
        return matrix;
      }
    }
    matrix.reflection = Reflection::coordinate_sign;
    matrix.leftRotation = gate(x, turn);
  } else { // R(β)·(W₂·I + W₁·X)·R(a₂ − β)
    const XId s = x.add(x.abs(w1), x.abs(w2));
    matrix.alpha = s;
    matrix.rightRotation = gate(x, x.add(x.sub(a2, a1), quarter));
    matrix.leftRotation = gate(x, x.sub(x.add(a1, a2), quarter));
    matrix.mixtureAngle = x.mul(two, x.acos(x.sqrt(x.quotient(x.abs(w2), s))));
    matrix.mixturePhase = gate(x, x.sub(x.arg(w1), x.arg(w2)));
    matrix.global = x.arg(w2);
  }
  return matrix;
}

void bitDecompositionLemma(math::ExactExprs &x, const BitDecomposition &matrix, XId bits,
                           select::Inventory &inventory) {
  const auto add = [&](select::GateKind kind, unsigned controls, std::optional<XId> angle) {
    inventory.groups.push_back(select::GateGroup{.kind = kind, .controls = controls, .angle = angle, .count = bits});
  };
  if (matrix.rightRotation) {
    add(select::GateKind::ry, 0, matrix.rightRotation);
  }
  switch (matrix.reflection) {
  case Reflection::none:
    break;
  case Reflection::coordinate_sign:
    add(select::GateKind::z, 0, std::nullopt);
    break;
  case Reflection::coordinate_exchange:
    add(select::GateKind::x, 0, std::nullopt);
    break;
  case Reflection::sum_and_difference:
    add(select::GateKind::h, 0, std::nullopt);
    break;
  }
  if (!matrix.diagonalAngles.empty()) {
    bitLemma(x, matrix.diagonalAngles, bits, true, inventory);
  }
  if (matrix.mixtureAngle) {
    add(select::GateKind::ry, 0, matrix.mixtureAngle);
    add(select::GateKind::ry, 0, x.neg(*matrix.mixtureAngle));
    add(select::GateKind::x, 1, std::nullopt);
    if (matrix.mixturePhase) {
      add(select::GateKind::phase, 0, matrix.mixturePhase);
    }
  }
  if (!matrix.diagonalAngles.empty() || matrix.mixtureAngle) {
    inventory.ancillas = x.add(inventory.ancillas, bits);
  }
  if (matrix.diagonalPhase) {
    add(select::GateKind::phase, 0, matrix.diagonalPhase);
  }
  if (matrix.leftRotation) {
    add(select::GateKind::ry, 0, matrix.leftRotation);
  }
}

mlir::FailureOr<BitDecomposition> bitDecompositionAt(LowerContext &lx, const BitDecomposition &matrix) {
  BitDecomposition out = matrix;
  bool ok = true;
  const auto at = [&](std::optional<XId> &e) {
    if (e) {
      const std::optional<XId> v = valueAt(lx, *e, "a product over bits");
      ok = ok && v.has_value();
      e = v;
    }
  };
  at(out.rightRotation);
  at(out.mixtureAngle);
  at(out.mixturePhase);
  at(out.diagonalPhase);
  at(out.leftRotation);
  for (XId &theta : out.diagonalAngles) {
    std::optional<XId> v = theta;
    at(v);
    theta = v.value_or(theta);
  }
  if (!ok) {
    return mlir::failure();
  }
  return out;
}

void writeBitDecomposition(LowerContext &lx, const BitDecomposition &matrix, Qubit bit) {
  circuit::CircuitBuilder &b = lx.builder;
  if (matrix.rightRotation) {
    b.ry(bit, *matrix.rightRotation);
  }
  switch (matrix.reflection) {
  case Reflection::none:
    break;
  case Reflection::coordinate_sign:
    b.z(bit);
    break;
  case Reflection::coordinate_exchange:
    b.x(bit);
    break;
  case Reflection::sum_and_difference:
    b.h(bit);
    break;
  }
  if (!matrix.diagonalAngles.empty()) {
    const Qubit scaling{.reg = b.alloc(1), .bit = 0};
    circuit::multiplexedRy(b, {bit}, scaling, matrix.diagonalAngles);
    b.postselect(scaling.reg);
  }
  if (matrix.mixtureAngle) {
    const Qubit scaling{.reg = b.alloc(1), .bit = 0};
    b.ry(scaling, *matrix.mixtureAngle);
    b.x(bit, {circuit::Control{.qubit = scaling, .value = true}});
    if (matrix.mixturePhase) {
      b.phase(scaling, *matrix.mixturePhase);
    }
    b.ry(scaling, lx.exact.neg(*matrix.mixtureAngle));
    b.postselect(scaling.reg);
  }
  if (matrix.diagonalPhase) {
    b.phase(bit, *matrix.diagonalPhase);
  }
  if (matrix.leftRotation) {
    b.ry(bit, *matrix.leftRotation);
  }
}

} // namespace marble::construct
