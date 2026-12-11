// Rotation gadgets with exact angles: the uniform state U_m and the geometric state G_n(r), both one binary tree of
// decisions, and the multiplexed rotations in Gray-code form, whose CNOTs need no branch control.

#include <algorithm>
#include <bit>
#include <format>
#include <utility>

#include "marble/Circuit/Gadgets.h"

namespace marble::circuit {
namespace {

using math::Integer;
using math::Rational;
using math::XId;

using math::bit;
using math::power2;

} // namespace

namespace {

// A uniformly controlled rotation: the Walsh angles in Gray-code order, each followed by a CNOT from the control whose
// bit flips next (controls[0] the most significant). The Gray code is a cycle, so each control's CNOTs are even in
// number and multiply to the identity; under a branch only the rotations need its control (Uncontrolled).
template <class Rotate>
void multiplexedWalsh(CircuitBuilder &b, llvm::ArrayRef<Qubit> controls, Qubit target, llvm::ArrayRef<XId> angles,
                      bool inverse, Rotate &&rotate) {
  math::ExactExprs &x = b.exact();
  const auto k = static_cast<unsigned>(controls.size());
  if (k >= std::numeric_limits<std::uint64_t>::digits || angles.size() != (std::uint64_t{1} << k)) {
    b.reject(math::internal_error(std::format("A multiplexed rotation with {} controls needs 2^{} angles, received {}",
                                              k, k, angles.size()))
                 .error());
    return;
  }
  if (k == 0) {
    rotate(target, inverse ? x.neg(angles[0]) : angles[0]);
    return;
  }
  const std::uint64_t n = angles.size();
  struct Step {
    XId angle;
    Qubit control;
  };
  std::vector<Step> steps;
  for (std::uint64_t i = 0; i < n; ++i) {
    const std::uint64_t gray = i ^ (i >> 1U);
    const std::uint64_t next = ((i + 1) % n) ^ (((i + 1) % n) >> 1U);
    const auto changed = static_cast<unsigned>(std::countr_zero(gray ^ next));
    steps.push_back(Step{angles[i], controls[k - 1 - changed]});
  }
  if (!inverse) {
    for (const Step &s : steps) {
      rotate(target, s.angle);
      const CircuitBuilder::Uncontrolled free(b);
      b.x(target, {Control{s.control, true}});
    }
    return;
  }
  for (auto s = steps.rbegin(); s != steps.rend(); ++s) {
    {
      const CircuitBuilder::Uncontrolled free(b);
      b.x(target, {Control{s->control, true}});
    }
    rotate(target, x.neg(s->angle));
  }
}

template <class Rotate>
void multiplexed(CircuitBuilder &b, llvm::ArrayRef<Qubit> controls, Qubit target, llvm::ArrayRef<XId> thetas,
                 bool inverse, Rotate &&rotate) {
  math::ExactExprs &x = b.exact();
  const auto k = static_cast<unsigned>(controls.size());
  if (k >= std::numeric_limits<std::uint64_t>::digits || thetas.size() != (std::uint64_t{1} << k)) {
    b.reject(math::internal_error(std::format("A multiplexed rotation with {} controls needs 2^{} angles, received {}",
                                              k, k, thetas.size()))
                 .error());
    return;
  }
  if (k == 0) {
    rotate(target, inverse ? x.neg(thetas[0]) : thetas[0]);
    return;
  }
  const std::vector<XId> angles = walshAngles(x, thetas);
  if (!angles.empty()) {
    multiplexedWalsh(b, controls, target, angles, inverse, std::forward<Rotate>(rotate));
  }
}

} // namespace

namespace {

// θ = 2·arccos(√s) for s = cos²(θ/2), given also u = tan²(θ/2) = (1 − s)/s computed without cancellation. The arccos
// form is kept when its enclosure settles what the file needs (a multiple of π, or θ > 0 by its ball, with a nearest
// double).
// Otherwise θ = 2·arctan(√u) = arg(1 − u + 2i√u), whose imaginary part keeps its relative precision however small u
// is, while an s indistinguishable from 1 leaves the arccos with no precision at all. Both forms denote one value.
XId halfTurn(math::ExactExprs &x, XId share, XId u) {
  const XId plain = x.mul(x.number(Rational(2)), x.acos(x.sqrt(share)));
  if (x.multiple_of_pi(plain).has_value()) {
    return plain;
  }
  if (x.is_real(plain) == math::Truth::yes) {
    if (const std::optional<math::RealBall> b = x.real_ball(plain); b && b->sign() == 1 && x.nearest(plain)) {
      return plain;
    }
  }
  const XId root = x.sqrt(u);
  const XId point = x.add(std::vector<XId>{x.sub(x.number(Rational(1)), u),
                                           x.mul(std::vector<XId>{x.number(Rational(2)), x.imag(), root})});
  return x.arg(point);
}

// U_m (`ratio` empty) or G_m(r), by one binary tree. Each set bit b_s of m but the lowest decides, on its own qubit,
// between the next block of 2^b_s values and the rest, with weight cos²(θ_s/2) = 2^b_s/rest_s; the bits below a chosen
// block are free, each an H. G_m(r) weights x by r^x instead, which factors over the bits: a free bit is
// Ry(φ_i) with cos²(φ_i/2) = 1/(1 + r^(2^i)), and a decision's weight is (1 − r^(2^b_s))/(1 − r^(rest_s)).
void loadingTree(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &m, bool inverse,
                 const std::optional<XId> &ratio) {
  if (m <= Integer(1)) {
    return;
  }
  if (math::register_width(m) > reg.size()) {
    b.reject(math::internal_error(std::format("Loading {} values needs {} qubits, received {}", m.text(),
                                              math::register_width(m), reg.size()))
                 .error());
    return;
  }
  // The gates are collected first so that the inverse can run them backwards with negated angles.
  struct Gate {
    enum Kind : std::uint8_t { h, ry, cry, ch0, cry0 } kind;
    unsigned target = 0;
    unsigned control = 0;
    XId angle;
  };
  std::vector<Gate> gates;
  math::ExactExprs &x = b.exact();
  const XId one = x.number(Rational(1));
  // free bit i: H, or the Ry that loads r^(2^i), under the same control on a 0 where there is one
  const auto freeBit = [&](unsigned i, std::optional<unsigned> control) {
    if (!ratio) {
      return control ? Gate{.kind = Gate::ch0, .target = i, .control = *control} : Gate{.kind = Gate::h, .target = i};
    }
    const XId r = x.pow_open(*ratio, x.number(Rational(power2(i))));
    const XId angle = halfTurn(x, x.quotient(one, x.add(one, r)), r);
    return control ? Gate{.kind = Gate::cry0, .target = i, .control = *control, .angle = angle}
                   : Gate{.kind = Gate::ry, .target = i, .angle = angle};
  };
  if (math::popcount(m) == 1) {
    for (unsigned i = 0; i + 1 <= tz(m); ++i) {
      gates.push_back(freeBit(i, std::nullopt));
    }
  } else {
    std::vector<unsigned> bits; // b_0 > b_1 > … > b_k, the set bits of m
    for (auto i = static_cast<unsigned>(m.bits()); i-- > 0;) {
      if (bit(m, i)) {
        bits.push_back(i);
      }
    }
    const std::size_t k = bits.size() - 1;
    Integer rest = m;
    for (std::size_t s = 0; s < k; ++s) { // cos²(θ_s/2) = 2^{b_s} / r_s
      XId angle;
      if (ratio) { // tan²(θ/2) = (1 − share)/share = (A − B)/(1 − A), A = r^(2^b), B = r^rest
        const XId a = x.pow_open(*ratio, x.number(Rational(power2(bits[s]))));
        const XId bb = x.pow_open(*ratio, x.number(Rational(rest)));
        angle = halfTurn(x, x.quotient(x.sub(one, a), x.sub(one, bb)), x.quotient(x.sub(a, bb), x.sub(one, a)));
      } else { // tan²(θ/2) = (r_s − 2^b_s)/2^b_s exactly: a share near 1 (m = 2^N + 1) would cancel
        angle = halfTurn(x, x.number(*Rational::fraction(power2(bits[s]), rest)),
                         x.number(*Rational::fraction(rest - power2(bits[s]), power2(bits[s]))));
      }
      gates.push_back(s == 0 ? Gate{.kind = Gate::ry, .target = bits[0], .angle = angle}
                             : Gate{.kind = Gate::cry, .target = bits[s], .control = bits[s - 1], .angle = angle});
      rest -= power2(bits[s]);
    }
    for (unsigned i = 0; i < bits.back(); ++i) {
      gates.push_back(freeBit(i, std::nullopt));
    }
    for (unsigned i = bits.back(); i < bits.front(); ++i) { // bit i is free where the lowest decision above chose 0
      unsigned above = bits.front();
      for (std::size_t s = 0; s < k; ++s) {
        if (bits[s] > i) {
          above = bits[s];
        }
      }
      gates.push_back(freeBit(i, above));
    }
  }
  if (inverse) {
    std::ranges::reverse(gates);
  }
  for (const Gate &g : gates) {
    const bool rotates = g.kind == Gate::ry || g.kind == Gate::cry || g.kind == Gate::cry0;
    const XId angle = rotates ? (inverse ? x.neg(g.angle) : g.angle) : XId{};
    switch (g.kind) {
    case Gate::h:
      b.h(reg[g.target]);
      break;
    case Gate::ry:
      b.ry(reg[g.target], angle);
      break;
    case Gate::cry:
      b.ry(reg[g.target], angle, {Control{.qubit = reg[g.control], .value = true}});
      break;
    case Gate::ch0:
      b.h(reg[g.target], {Control{.qubit = reg[g.control], .value = false}});
      break;
    case Gate::cry0:
      b.ry(reg[g.target], angle, {Control{.qubit = reg[g.control], .value = false}});
      break;
    }
  }
}

} // namespace

void uniform(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &m, bool inverse) {
  loadingTree(b, reg, m, inverse, std::nullopt);
}

void geometric(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &n, XId ratio, bool inverse) {
  loadingTree(b, reg, n, inverse, ratio);
}

void multiplexedRy(CircuitBuilder &b, llvm::ArrayRef<Qubit> controls, Qubit target, llvm::ArrayRef<XId> thetas,
                   bool inverse) {
  multiplexed(b, controls, target, thetas, inverse, [&](Qubit q, XId a) { b.ry(q, a); });
}

void multiplexedRz(CircuitBuilder &b, llvm::ArrayRef<Qubit> controls, Qubit target, llvm::ArrayRef<XId> thetas,
                   bool inverse) {
  multiplexed(b, controls, target, thetas, inverse, [&](Qubit q, XId a) { b.rz(q, a); });
}

} // namespace marble::circuit
