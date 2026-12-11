#pragma once

// A product state against windows' matrices: for ψ a
// one-qubit state, |⟨ψ^⊗n|M|ψ^⊗n⟩| ≤ σ₁(M) (the Rayleigh quotient, a unit vector), and for a family H = Σ_v M_v of
// windows of c distinct qubits each, a product state's expectation is the sum of the windows': (the family's
// size)·⟨ψ^⊗c|M|ψ^⊗c⟩ (a sum of families: the sum of those, in the one state). ψ = (cos θ/2, sin θ/2) is real; with its
// Bloch vector (x, 0, z), cos² θ/2 = (1 + z)/2, sin² θ/2 = (1 − z)/2 and cos θ/2·sin θ/2 = x/2, so the value is a
// polynomial in x and z, exact at x = a/2^bits and z = ±√(1 − x²): no angle is ever formed. The state is chosen by a
// search in balls over that grid (a state replaces the best only where its modulus is certainly greater); the bound is
// the exact value there.

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "Construct/StateTerm.h"
#include "marble/math/RealBall.h"

namespace marble::certify {

// The grid of Bloch x: multiples of 2^−8, which holds simple states such as x = 1/2 and x = 1/4 exactly.
inline constexpr unsigned kStateGridBits = 8;

struct ProductState {
  math::XId value;  // |Σ_i multiplicity_i·⟨ψ^⊗c_i|M_i|ψ^⊗c_i⟩|, exact
  std::string rule; // "the product state with Bloch vector (1/2, 0, 1/2 * sqrt(3))"
};

// The expectation at every point of the Bloch coordinates' balls (x, 0, z), enclosed, each term weighted by every point
// of its multiplicity's ball (a term with none is left out).
math::RealBall productStateExpectation(const std::vector<construct::StateTerm> &terms,
                                       const std::vector<std::optional<math::RealBall>> &weights,
                                       const math::RealBall &x, const math::RealBall &z);

// The state of the grid x = a/2^bits (−2^bits ≤ a ≤ 2^bits), z = ±√(1 − x²), that makes the sum's modulus the largest
// when each multiplicity is its `measure` (a ball; none: the term is left out): of states whose moduli the balls do
// not order, the first; none where no state's modulus is certainly positive.
std::optional<ProductState> productState(math::ExactExprs &x, const std::vector<construct::StateTerm> &terms,
                                         const std::function<std::optional<math::RealBall>(math::XId)> &measure,
                                         unsigned gridBits = kStateGridBits);

} // namespace marble::certify
