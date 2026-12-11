#pragma once

// The Fourier constructions' pieces: the QFT and the character block (Characters.cpp), Walsh–Hadamard,
// ⟦c·(−1)^parity(x & y)⟧ by H^⊗n (Walsh.cpp); the characters ⟦c·phase(a·x·y, N)⟧ themselves are Fourier.h's.

#include "Construct/Construction.h"

namespace marble::construct {

// The QFT on `q` (q[0] the lowest bit) with its phases multiplied by the odd `unit`: |y⟩ ↦ 2^(−m/2)·Σ_z
// ω^(unit·y·z)|z⟩, ω = e^(2πi/2^m), the QFT after y ↦ unit·y mod 2^m (−1 the inverse transform). Per bit from the top,
// H and the controlled phases from the bits below it at π·unit/2^d, d their distance, then the bits reversed by swaps:
// each phase an odd multiple of π/2^d, of the class of π/2^d, so qftLemma prices it for any unit.
void qft(circuit::CircuitBuilder &b, math::ExactExprs &x, llvm::ArrayRef<circuit::Qubit> q, const math::Integer &unit);
// Its lemma on m qubits, `times` (an indicator) over: m H, the m − 1 controlled phases at π/2 (controlled S, 3 T each)
// and the (m − 1)(m − 2)/2 at π/2^d, d ≥ 2, priced by π/4 (3 R each), ⌊m/2⌋ swaps.
void qftLemma(math::ExactExprs &x, math::XId m, math::XId times, select::Inventory &inventory);
// The character block on `q` (Characters.cpp): ⟨+| and |+⟩ on its top s bits, the QFT with `unit` on the others; the
// register to postselect at the end, where s > 0. Its lemma on m qubits, `times` over, its s qubits among the ancillas.
std::optional<mlir::Value> characterBlock(circuit::CircuitBuilder &b, math::ExactExprs &x,
                                          llvm::ArrayRef<circuit::Qubit> q, std::size_t s, const math::Integer &unit);
void characterLemma(math::ExactExprs &x, math::XId m, math::XId s, math::XId times, select::Inventory &inventory);

// The closed factors of comp's formula and its one factor that reads the row and the column, where that is its shape:
// none otherwise; failure() after a diagnostic.
struct Wave {
  std::vector<math::ExprId> constants;
  math::ExprId wave;
};
mlir::FailureOr<std::optional<Wave>> waveOf(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env);

} // namespace marble::construct
