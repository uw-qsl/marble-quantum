#pragma once

// The Schur test's certificate for the weighted blocks. For the nonnegative matrix U of the blocks' α
// (U[r_k][s_k] = U_k, an upper bound on part k's α), it finds positive rationals p (rows) and q (columns) and a
// rational A with, for every level, Σ_{k : r_k = r} U_k q_{s_k} ≤ A p_r and Σ_{k : s_k = s} U_k p_{r_k} ≤ A q_s,
// which proves ‖U‖₂ ≤ A. Rational arithmetic throughout: no tolerance decides anything.

#include <expected>
#include <span>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Rational.h"

namespace marble::select {

struct Schur {
  math::Rational alpha;          // A
  std::vector<math::Rational> p; // per row level; 0 for a level no pair has
  std::vector<math::Rational> q; // per column level; 0 for a level no pair has
  bool exact = false;            // A = ‖U‖₂ exactly (a rational σ₁ with rational Perron vectors)
};

// The certificate for levels 0 … `levels` − 1 and distinct pairs (rows[k], cols[k]) with bounds `bounds[k]` > 0,
// which are the blocks' α exactly unless `bounded` (then upper bounds, and A = ‖U‖₂ exactly is not tried). Where A is
// not exact, it is Spectral.h's certified bound raised by its own relative width 2^−τ, the room the rounded weights
// need to meet the test (A at most ‖U‖₂(1 + 2^−τ)²). The work (the Gram matrices' largest eigenvalues) is charged to
// ctx's meter; its refusals are returned.
std::expected<Schur, math::Error> schur(const math::Context &ctx, unsigned levels, std::span<const unsigned> rows,
                                        std::span<const unsigned> cols, std::span<const math::Rational> bounds,
                                        bool bounded);

// Whether the two inequalities hold for (A, p, q) and the bounds: the test itself, in rational arithmetic.
bool schurHolds(unsigned levels, std::span<const unsigned> rows, std::span<const unsigned> cols,
                std::span<const math::Rational> bounds, const Schur &weights);

} // namespace marble::select
