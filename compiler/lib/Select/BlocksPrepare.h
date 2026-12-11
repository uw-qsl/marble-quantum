#pragma once

// The weighted blocks' term-register preparations: the multiplexed angles of the states on the term register, and
// their rotations counted as a node's gates.

#include "Combinators.h"

namespace marble::select {

// The state at each level value of the level register (2^w_L of them) on the term register, the right one when `slack`
// is the slack code K, the left when K + 1: the entries `squares` (their roots) of the terms whose level (`levelOf`) is
// the value, the slack's √(1 − Σ squares) past them (all of it at a level no term has, and at padding). Its
// multiplexed angles: level ℓ of the table state over the w_T bits of T, multiplexed on the level register as well:
// 2^(w_L + ℓ) of them.
mlir::FailureOr<std::vector<std::vector<math::XId>>> preparation(Combine &c, unsigned levelWidth, unsigned termWidth,
                                                                 llvm::ArrayRef<unsigned> levelOf,
                                                                 llvm::ArrayRef<math::XId> squares, std::size_t slack);

// Level by level the multiplexed rotations at the Walsh angles (negated for the inverse), each followed by a CNOT.
void rotations(math::ExactExprs &x, const std::vector<std::vector<math::XId>> &thetas, bool inverse, Inventory &own);

} // namespace marble::select
