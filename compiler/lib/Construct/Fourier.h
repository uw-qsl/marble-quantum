#pragma once

// The characters ⟦c·phase(a·x·y, N)⟧ on Range N × Range N, or on Range N and a narrower side Range K, K ≤ N (the
// transform's first K columns or rows), c closed, a = 2^s·u a nonzero integer with u odd (FourierRead.cpp reads them;
// StepFormsTransformsBases.cpp builds them). They are built by the character block (Characters.h) where N is 2^n by its
// form, `characters⟨QFT⟩`, and by the exact transform on Z_N for any other N, `fourier⟨Z_N⟩`, u a unit mod N. α =
// |c|·√(g·N), g = gcd(a, N) = 2^min(s, tz(N)) (u a unit), σ₁ on the square.

#include "Construct/Construction.h"

namespace marble::construct {

// A comprehension read as characters: its closed factors, a, N, and the narrower side's extent K where the sides
// differ (`narrowRows` where it is the rows'), K ≤ N decided; nullopt where it is not so (a phase that is no integer
// one, a coefficient that is no nonzero integer, a modulus other than the larger side's extent).
struct CharacterForm {
  std::vector<math::ExprId> constants;
  math::Integer a;
  math::PolyId modulus;
  std::optional<math::PolyId> narrow;
  bool narrowRows = false;
};
mlir::FailureOr<std::optional<CharacterForm>> characterOf(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env);

// s ≤ n everywhere in comp's scope, n a size's exponent (powerOf2's): a number, or a polynomial decided by its range.
mlir::FailureOr<bool> atMost(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::XId n,
                             std::uint64_t s);
// u a unit mod N on the domain: ±1, or N a number prime to it.
bool unitModulo(const math::ExactExprs &x, math::XId n, const math::Integer &u);

// The lemma of the transform on Z_N with a = 2^s·u, u a unit mod N (an expression; s and u numbers): its gates as
// bounds and its registers (FourierLemma.cpp); the error of a tally of its constants that found a fault.
std::expected<select::Inventory, math::Error> fourierInventory(math::ExactExprs &x, math::XId modulus, std::uint64_t s,
                                                               const math::Integer &unit);

// The odd transform on `a`, n qubits holding x < K (K odd, at least 3, n = w(K)): |x⟩ ↦ K^(−1/2)·Σ_(y<K) ω^(xy)|y⟩ on
// the same qubits, every ancilla it allocates left in |0⟩ and postselected (FourierOdd.cpp). `rotation` is the
// attempt's Ry angle, 2φ with sin²φ = 1/(4p̄): a parameter so that a wrong one can be tried (the tests' negative
// controls).
void fourierOddCircuit(circuit::CircuitBuilder &b, math::ExactExprs &x, llvm::ArrayRef<circuit::Qubit> a,
                       const math::Integer &k, math::XId rotation);

// p̄ for K and M = 2^w(K): the attempt's success probability before its rotation, a sum over the M outcomes that no
// closed form gives, as one exact value defined by its certified enclosures (ExactExprs::defined, `fourier_success(K)`:
// math's ExactFourier.cpp), or the error of a call that found a fault (ExactExprs::call); and the rotation
// 2·arccos √(1 − 1/(4p̄)) that makes it 1/4.
std::expected<math::XId, math::Error> fourierSuccess(math::ExactExprs &x, const math::Integer &k);
math::XId fourierRotation(math::ExactExprs &x, math::XId success);

} // namespace marble::construct
