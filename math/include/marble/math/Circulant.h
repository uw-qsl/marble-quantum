#pragma once

// The symbol route for a periodic stencil. A circulant M = Σ_d c_d S^d on Z_N (S the cyclic shift, the c_d rational,
// the offsets d integers) is F†·diag(ĉ(2πk/N))·F, with ĉ(θ) = Σ_d c_d e^(idθ), so it has a block encoding at
// α = A = sup_θ |ĉ(θ)|, a number of the stencil alone (never of N): the QFT, a diagonal ĉ/A by generalized quantum
// signal processing on the phase gradient e^(iθ), and the QFT back. This file is the exact mathematics of the
// diagonal: A, and the rotations of the signal processing, as closed expressions.
//
// Every step is charged to the Context's meter before it runs; a budget's refusal is the error returned, and the
// candidate that asked is declined. `nullopt` is a decline with no refusal: a case the procedure does not resolve
// (two touching points of one value, a quantity it cannot prove positive).

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "marble/math/ExactExpr.h"

namespace marble::math {

// A real periodic stencil: its offsets ascending, each with its rational coefficient (none 0).
struct Stencil {
  std::vector<std::pair<std::int64_t, Rational>> terms;
};

// A = sup over θ of |ĉ(θ)|, exactly (a SymbolRoute's `supremum`): max of the real trigonometric polynomial |ĉ|² in x =
// cos θ is at ±1 or at a root of its derivative. `squared` is A² (a number, a radical or an algebraic node),
// `alpha` is A. At a finite size N the largest singular value of M is the maximum of |ĉ| over the N-th roots of unity,
// at most A.
struct SymbolSupremum {
  XId alpha;
  XId squared;
};

// The squared supremum enclosed by rationals, outward at the requested relative precision, under the active meter.
// An empty stencil has supremum zero.
std::expected<std::pair<Rational, Rational>, Error> symbol_supremum_bounds(const ExactExprs &x, const Stencil &stencil,
                                                                           std::uint64_t bits);

// The circuit of the diagonal ĉ/A: with L the span of the offsets, the signal processing is L + 1
// rotations of one qubit, Ry(rotations[k]) for k = 0..L, and L controlled signal operators between them (the signal
// operator is `diag(e^(iθ_k))` applied where the qubit is |0⟩):
//   Ry(rotations[0]), then for k = 1..L: signal, Ry(rotations[k]).
// Its ⟨0|·|0⟩ block is P(W), P(z) = Σ_j c_(dmin + j)/A · z^j, W the signal operator; the diagonal ĉ(θ)/A is
// W^dmin·P(W) (`shift` = dmin). The alpha is the supremum's.
struct SymbolRoute {
  SymbolSupremum supremum;
  std::int64_t shift = 0;
  std::vector<XId> rotations;
};
// nullopt for a stencil of one offset (the scale of a shift), or one the procedure declines.
std::expected<std::optional<SymbolRoute>, Error> symbol_route(ExactExprs &x, const Stencil &stencil);

} // namespace marble::math
