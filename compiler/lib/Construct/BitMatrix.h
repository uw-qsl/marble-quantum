#pragma once

// One bit's 2 × 2 matrix Q, closed values, as a circuit on the bit and, where it needs one, a scaling qubit,
// encoding Q at α = σ₁(Q) exactly (BitMatrix.cpp): the product over bits' tensor factor (BitProductTerms.cpp).
//
// A diagonal Q = diag(g₀, g₁): a phase P(arg g₁ − arg g₀) on the bit where |g₀| = |g₁|; else an Ry multiplexed on
// the bit at 2·arccos(g_v / A), A = max |g_v| (the signed values where both are real, else the moduli and the phase).
// A real Q = [[E + F, G − H], [G + H, E − F]], with (E, H) = W₂·(cos a₂, sin a₂) and (F, G) = W₁·(cos a₁, sin a₁):
// Q = W₂·R(a₂) + W₁·R(a₁)·Z (R(a) = Ry(2a)), a rotation and a reflection, whose singular values are |W₁| + |W₂| and
// ||W₁| − |W₂|| (Q = R((a₁ + a₂)/2)·diag(|W₂| + |W₁|, |W₂| − |W₁|)·R((a₂ − a₁)/2) for W's at least 0), so σ₁ =
// |W₁| + |W₂|. Where W₁ = 0 it is the rotation Ry(2a₂), where W₂ = 0 the reflection Ry(2a₁)·Z, both on the bit
// alone; else Q = R(β)·(W₂·I + W₁·X)·R(a₂ − β), β = (a₁ + a₂)/2 − π/4, the middle an LCU of I and X on a scaling
// qubit (Ry(θ), CNOT, P at the weights' phase, Ry(−θ), cos²(θ/2) = |W₂| / (|W₁| + |W₂|)). The angles are taken by
// atan where the sign they need is decided (a = atan(H/E) for E ≠ 0, π/2 for E = 0, W the signed E·√(1 + (H/E)²)),
// and by arg otherwise, so that a Clifford Q (the Hadamard: F = G = 1/√2, a₁ = π/4) is written by its Clifford angles.
// A gate whose angle is decided 0 is left out, in the lemma and the circuit alike, and a reflection decided to be H or
// X is that one gate.

#include <optional>
#include <string_view>
#include <vector>

#include "Construct/BitFactors.h"

namespace marble::construct {

// Parameters of a normalized 2 × 2 factor, for example a reflection about the sum of the two basis vectors.
struct BitDecomposition {
  enum class Reflection : std::uint8_t { none, coordinate_sign, coordinate_exchange, sum_and_difference };
  math::XId alpha; // σ₁(Q)
  bool diagonal = false;
  Reflection reflection = Reflection::none;
  std::optional<math::XId> rightRotation;
  std::optional<math::XId> leftRotation;
  std::vector<math::XId> diagonalAngles;  // encodes the two diagonal magnitudes
  std::optional<math::XId> mixtureAngle;  // encodes the relative magnitudes of I and X
  std::optional<math::XId> mixturePhase;  // relative phase of X with respect to I
  std::optional<math::XId> diagonalPhase; // phase of the second coordinate relative to the first
  math::XId global;

  [[nodiscard]] std::string_view description() const {
    if (diagonal)
      return "bit product";
    return mixtureAngle ? "LCU per bit" : "rotation per bit";
  }

  friend bool operator==(const BitDecomposition &, const BitDecomposition &) = default;
};

// Q's norm and rotation decomposition; nullopt where Q is decided 0 or is neither diagonal nor real by decision.
std::optional<BitDecomposition> decomposeBitMatrix(math::ExactExprs &x, const BitTable &q);
// Its gates on `bits` bits, and their scaling qubits.
void bitDecompositionLemma(math::ExactExprs &x, const BitDecomposition &matrix, math::XId bits,
                           select::Inventory &inventory);
// Evaluate the decomposition's angles at the target size.
mlir::FailureOr<BitDecomposition> bitDecompositionAt(LowerContext &lx, const BitDecomposition &matrix);
// Apply the decomposition to one bit with angles evaluated at the target size.
void writeBitDecomposition(LowerContext &lx, const BitDecomposition &matrix, circuit::Qubit bit);

} // namespace marble::construct
