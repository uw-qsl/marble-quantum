#pragma once

// The stars' Pauli algebra (Stars.h): Pauli strings over the modes times i^phase, Jordan–Wigner's Majorana operators
// and their products, for the circuit (AnchoredStarsLower.cpp); and a product read on its gates' positions alone,
// for the lemma (AnchoredStars.cpp): between two positions it has only Z's, which multiply with no phase, so the
// product over the positions and the runs between them has the full product's operators and phase, each run's Z's a
// form in L.

#include <cstdint>
#include <vector>

#include "marble/math/ExactExpr.h"

namespace marble::construct {

// A Pauli string, times i^phase: 0 I, 1 X, 2 Y, 3 Z.
struct Pauli {
  std::vector<std::uint8_t> ops;
  int phase = 0;
};

// γ0(m) = Z below m · X on m, γ1(m) the same with Y (`isY`).
Pauli majorana(std::uint64_t modes, std::uint64_t m, bool isY);
Pauli times(const Pauli &a, const Pauli &b);

// a·L² + b·L + c.
struct Form {
  std::int64_t a = 0;
  std::int64_t b = 0;
  std::int64_t c = 0;
  [[nodiscard]] math::XId at(math::ExactExprs &x, math::XId L) const;
};

// An X or a Y times the sign of the qubits below it (GateWithEarlierQubitSign; physicists: a Majorana operator), at a
// site of the window in the lane-0 frame (x, y < 4 ≤ L), on the mode lane·L² + x·L + y: so the modes are ordered as the
// triples are.
struct GateWithEarlierQubitSignInWindow {
  std::uint64_t lane = 0;
  std::uint64_t x = 0;
  std::uint64_t y = 0;
  bool isY = false; // a Y (γ1), else an X (γ0)
};

// The gates' product, in operator order: its X's and Y's, its Z's (a form in L) and its phase.
struct Product {
  std::int64_t xs = 0;
  std::int64_t ys = 0;
  Form zs;
  int phase = 0;
};
Product product(const std::vector<GateWithEarlierQubitSignInWindow> &gates);

} // namespace marble::construct
