#pragma once

// What a construction states about its matrix's expectation in a product state, for Certify/ProductState.h. The
// matrix is a sum over `multiplicity` windows of c = `width` distinct qubits each, every window the same 2^c × 2^c
// matrix M, so a product state ψ^⊗n has ⟨M⟩ = multiplicity·⟨ψ^⊗c|M|ψ^⊗c⟩. κ_A is the sum of M's entries between
// basis states with A zero bits in all, which is the coefficient of cos^A·sin^(2c − A) in the expectation at
// ψ = (cos θ/2, sin θ/2).

#include <optional>
#include <vector>

#include "marble/math/ExactExpr.h"

namespace marble::construct {

struct StateTerm {
  math::XId multiplicity;
  unsigned width = 0;
  std::vector<math::Rational> kappa; // by A = 0 … 2·width

  friend bool operator==(const StateTerm &, const StateTerm &) = default;

  // κ of the 2^c × 2^c window matrix m (bit k of an index is qubit k, and a 0 bit takes the state's first amplitude);
  // none where m is not that size.
  static std::optional<std::vector<math::Rational>> kappaOf(const std::vector<std::vector<math::Rational>> &m,
                                                            unsigned c);
};

} // namespace marble::construct
