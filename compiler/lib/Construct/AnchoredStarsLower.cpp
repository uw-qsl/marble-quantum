// The stars' local action (StarsConstruction.h writes the circuit around it in the verbs: the root, the uniform anchor,
// the network forward (StarsNetwork.cpp) and back), at the target sites in the lane-0 frame. The local action is V =
// (−iγ0(C))·W′·P·W′†: the cascade W′ of rotations e^((θ/2)·P_b P_a) that turns the carrier P into the members'
// normalized sum; only the head and the carrier take the root's control (where it is off, W′W′† and the network's two
// passes cancel).

#include "marble/Support/Check.h"
#include <bit>
#include <ranges>

#include "Construct/TranslatedPauliRegisters.h"

namespace marble::construct {

using circuit::Control;
using math::XId;

void TranslatedPauliFrame::rotation(const Pauli &q, XId phi) {
  std::vector<std::size_t> support;
  for (std::size_t k = 0; k < q.ops.size(); ++k) {
    if (q.ops[k] != 0) {
      support.push_back(k);
    }
  }
  if (support.empty()) {
    return;
  }
  const XId angle =
      q.phase == 2 ? x_.mul(x_.number(math::Rational(2)), phi) : x_.mul(x_.number(math::Rational(-2)), phi);
  const auto toZ = [&](bool back) {
    for (const std::size_t k : support) {
      if (q.ops[k] == 1) {
        b_.h(system_[k]);
      } else if (q.ops[k] == 2) { // Y → Z by S† then H; back by H then S
        if (back) {
          b_.h(system_[k]);
          b_.s(system_[k]);
        } else {
          b_.sdg(system_[k]);
          b_.h(system_[k]);
        }
      }
    }
  };
  toZ(false);
  for (std::size_t i = 0; i + 1 < support.size(); ++i) {
    b_.x(system_[support[i + 1]], {Control{.qubit = system_[support[i]], .value = true}});
  }
  b_.rz(system_[support.back()], angle);
  for (std::size_t i = support.size() - 1; i-- > 0;) {
    b_.x(system_[support[i + 1]], {Control{.qubit = system_[support[i]], .value = true}});
  }
  toZ(true);
}

void TranslatedPauliFrame::pauli(const Pauli &p, llvm::ArrayRef<Control> own) {
  for (std::size_t k = 0; k < p.ops.size(); ++k) {
    switch (p.ops[k]) {
    case 1:
      b_.x(system_[k], own);
      break;
    case 2:
      circuit::apply(b_, circuit::Mono::Y, system_[k], own);
      break;
    case 3:
      b_.z(system_[k], own);
      break;
    default:
      break;
    }
  }
  if (p.phase != 0) { // i^phase: a phase of phase·π/2
    b_.gphase(x_.mul(x_.number(*math::Rational::fraction(math::Integer(p.phase), math::Integer(2))), x_.pi()), own);
  }
}

std::uint64_t TranslatedPauliFrame::mode(std::uint64_t lane, std::uint64_t sx, std::uint64_t sy) const {
  std::array<std::uint64_t, 3> digit{};
  digit[kLaneDigit] = lane;
  digit[kXDigit] = sx;
  digit[kYDigit] = sy;
  return (digit[0] * strides_[0]) + (digit[1] * strides_[1]) + (digit[2] * strides_[2]);
}

Pauli TranslatedPauliFrame::member(std::size_t j) const {
  Pauli out{.ops = std::vector<std::uint8_t>(system_.size(), 0), .phase = 0};
  for (const GateWithEarlierQubitSignInWindow &gate : memberGatesInWindow(data_, j)) {
    out = times(out, majorana(system_.size(), mode(gate.lane, gate.x, gate.y), gate.isY));
  }
  out.phase = memberPhase(data_, j, out.phase);
  return out;
}

// e^((θ/2)K), K = P_b P_a = ±i·Q, is e^(±i(θ/2)Q): Q = K/i, of phase 0 or 2.
void TranslatedPauliFrame::pair_rotation(std::size_t index, std::int64_t sign, XId theta) {
  const auto &r = data_.balanced.rotations[index];
  Pauli q = times(member(r.b), member(r.a));
  q.phase = (q.phase + 3) % 4;
  rotation(q, x_.mul(x_.number(*math::Rational::fraction(math::Integer(sign), math::Integer(2))), theta));
}

void TranslatedPauliFrame::carrier(llvm::ArrayRef<Control> own) { pauli(member(data_.balanced.carrier), own); }

void TranslatedPauliFrame::head(llvm::ArrayRef<Control> own) {
  Pauli head = majorana(system_.size(), mode(0, data_.head.x, data_.head.y), false);
  head.phase = 3; // −i·γ0(C)
  pauli(head, own);
}

} // namespace marble::construct
