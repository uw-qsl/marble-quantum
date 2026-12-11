#pragma once

#include "marble/Circuit/Count.h"
#include "marble/math/ExactExpr.h"

namespace marble::circuit {

enum class GateCode : std::uint8_t { x, z, cz, h, s, sdg, t, tdg, swap, ry, rz, phase, globalPhase };

// The Clifford+T conventions are the same for a priced operation and a file instruction.
class GateCosts {
public:
  explicit GateCosts(math::ExactExprs &exact) : exact_(exact) {}

  Counts counts;

  void add(GateCode gate, std::size_t controls, math::XId angle = {}) {
    const bool controlled = controls != 0;
    switch (gate) {
    case GateCode::x:
    case GateCode::z:
      counts.cliffords += controlled ? 1 : 0;
      break;
    case GateCode::cz:
      ++counts.cliffords;
      break;
    case GateCode::h:
      counts.t += controlled ? 2 : 0;
      counts.cliffords += controlled ? kControlledHCliffords : 1;
      break;
    case GateCode::s:
    case GateCode::sdg:
    case GateCode::t:
    case GateCode::tdg: {
      const auto sign = gate == GateCode::sdg || gate == GateCode::tdg ? -1 : 1;
      const auto denominator = gate == GateCode::s || gate == GateCode::sdg ? 2 : 4;
      const auto fraction = math::Rational::fraction(math::Integer(sign), math::Integer(denominator));
      phase(exact_.mul(exact_.number(*fraction), exact_.pi()), controlled);
      break;
    }
    case GateCode::swap:
      counts.cliffords += kSwapCliffords;
      break;
    case GateCode::ry:
    case GateCode::rz:
      if (controlled) {
        counts.cliffords += kControlledRotationCliffords;
        rotation(half(angle, 1), false);
        rotation(half(angle, -1), false);
      } else {
        rotation(angle, false);
      }
      break;
    case GateCode::phase:
      phase(angle, controlled);
      break;
    case GateCode::globalPhase:
      if (controlled) {
        rotation(angle, true);
      }
      break;
    }
  }

  // k ANDs computed. An `implied` ladder (a multi-controlled gate's) has no uncompute op of its own, as it is undone
  // right after the gate, so its uncomputes' Cliffords are counted here too.
  void ands(std::uint64_t k, bool implied) {
    counts.ands += k;
    counts.t += kAndT * k;
    counts.cliffords += k * (kAndCliffords + (implied ? kUnandCliffords : 0));
  }

private:
  void phase(math::XId angle, bool controlled) {
    if (!controlled) {
      rotation(angle, true);
      return;
    }
    counts.cliffords += kControlledRotationCliffords;
    rotation(half(angle, 1), true);
    rotation(half(angle, -1), true);
    rotation(half(angle, 1), true);
  }

  // Counts a rotation by its angle's class: a Clifford, a T or an R. An R counted only because the angle's class was
  // not decided (the safe branch) is also tallied as undecided.
  math::RotationClass classify(math::XId angle) {
    const math::RotationClass c = exact_.rotation(angle);
    switch (c.rotation) {
    case math::Rotation::clifford:
      ++counts.cliffordRotations;
      break;
    case math::Rotation::t:
      ++counts.t;
      break;
    case math::Rotation::r:
      ++counts.r;
      counts.undecided += c.decided ? 0 : 1;
      break;
    }
    return c;
  }
  // A single-qubit rotation's class and Clifford gates: about Z exactly, from its multiple of π/4; about another axis,
  // the normal form's bound. An R adds no Cliffords here: they come from its synthesis, which a cost model prices.
  void rotation(math::XId angle, bool aboutZ) {
    const math::RotationClass c = classify(angle);
    if (c.rotation == math::Rotation::r) {
      return;
    }
    if (!aboutZ) {
      counts.cliffords += rotationCliffords<std::uint64_t>(c.rotation == math::Rotation::t ? 1 : 0);
      return;
    }
    // the multiple of π/4 (mod 4) the class was proved at; a class that carries none counts the most it can cost
    std::uint64_t residue = c.rotation == math::Rotation::clifford ? 2 : 1;
    if (c.quarters) {
      residue = fmpz_fdiv_ui(c.quarters->raw(), 4); // the quarters mod 4
    }
    counts.cliffords += zRotationCliffords(residue);
  }
  math::XId half(math::XId angle, std::int64_t sign) {
    return exact_.mul(exact_.number(*math::Rational::fraction(math::Integer(sign), math::Integer(2))), angle);
  }

  math::ExactExprs &exact_;
};

} // namespace marble::circuit
