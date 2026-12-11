#pragma once

// Free boundaries' middle: Σ_c P_c ⊗ B_c over the classes of the elements, a class being the sides of the grid an
// element touches, P_c the projector on its elements and B_c = k + Z_c with one zero summand Z_c per class
// (ZeroSummand.h's class_zero_summand). An element's class is read by two flags per free component, first = [e_d < 1]
// and last = [e_d ≥ m_d − 1]. The circuit computes the flags, applies each class's dense core of B_c/A under its flags'
// values, all at the common A, and uncomputes the flags; α = A.

#include <optional>
#include <vector>

#include "Construct/Construction.h"
#include "Construct/Dense.h"

namespace marble::construct {

// A class: per free component of the element its first and last flags' values (both 1 where m_d = 1).
struct BoundaryClass {
  std::vector<std::pair<bool, bool>> sides;
  std::optional<DenseCore> core; // none: B_c = 0
};

// The regime the classes were solved at: each free component's extent at most `reduced` there, exactly it where
// `exact` (a size below the threshold m₀), at least m₀ = reduced otherwise.
struct BoundaryRegime {
  std::vector<math::PolyId> extents; // the free components' m_d
  std::vector<math::Integer> reduced;
  std::vector<bool> exact;
};

// The middle's leaf on `type`: its first `elements` components the element's (`free` of them, in order, the grid's),
// then the local block's, square; each class's dense core of d₀ + 1 qubits on the block's register at the common α
// (Dense.h's denseCoreAt at the bound A its caller certifies). Inapplicable where a target's extents are outside the
// regime (the construction's condition on the sizes).
mlir::FailureOr<Leaf> boundaryLeaf(MatchContext &cx, MatrixType type, std::size_t elements,
                                   std::vector<std::size_t> free, BoundaryRegime regime,
                                   std::vector<BoundaryClass> classes, const math::Rational &bound);

} // namespace marble::construct

namespace marble::declaration {

using construct::BoundaryClass;
using construct::BoundaryRegime;

} // namespace marble::declaration
