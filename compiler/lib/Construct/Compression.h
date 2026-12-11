#pragma once

// Compression and the symmetry split: a matrix Ā = A₀ + c·P on a parameter-free register is written as
// Kᵀ·F·(⊕ blocks ⊕ c·I)·Fᵀ·K, K the change to the symmetry sectors and F a frame onto the space A₀ acts in, so that
// only that space is encoded densely, one block per sector (the dense construction of its core). The plan is the
// exact algebra (CompressionPlan.cpp); the leaf is the construction (Compression.cpp).

#include <optional>
#include <vector>

#include "Construct/Construction.h"
#include "Construct/Symmetry.h"

namespace marble::construct {

// One sector's block: orthogonal bases of the space it acts on and the space it reaches, and its core in them.
struct Block {
  std::uint32_t sector = 0;
  Orthogonal left;  // an orthogonal basis of Π_s·S (S = ran A₀ + ran A₀ᵀ), or of Π_s·ran Ā when c = 0
  Orthogonal right; // the same, or Π_s·ran Āᵀ when c = 0
  RMatrix m;        // m[i][j] = left_iᵀ·Ā·right_j, so the core is diag(1/√n_i)·m·diag(1/√n′_j)
};

struct Plan {
  Group group;
  math::Rational c;
  bool twoSided = false;     // c = 0: the left and right bases differ
  std::vector<Block> blocks; // the nonempty ones, by dimension decreasing, ties by sector
  std::size_t dimension = 0; // Σ of their dimensions
};

// The plan of Ā (N × N on the stored values of `extents`) with the scalar part c: the symmetries Ā has, the sectors'
// bases, each core, checked exactly (Ā rebuilt from the blocks and c); none where S is all the valid space (nothing
// to compress), Ā = 0, the symmetries' work past `budget`, or the bases' Gram–Schmidt past the meter of `ctx` (each
// vector charged before its reduction, by the basis it meets: Rationals.h's extend).
std::optional<Plan> planOf(const math::Context &ctx, const std::vector<std::uint64_t> &extents, const RMatrix &a,
                           const math::Rational &c, std::uint64_t budget, select::SearchOutcome *outcome = nullptr);

// The leaf for Ā: the plan's exact blocks as dense cores in windows, the frame's and K's reductions, α, the lemma.
// `extents` are the matrix's rows' and columns' (the same shape). none where the plan is, or a dense core or a
// reduction is not built (the sign it needs not decided, its angles' text past the budget), or the windows pass the
// register or the budget. failure() after a diagnostic.
mlir::FailureOr<std::optional<Leaf>> compress(MatchContext &cx, MatrixType type,
                                              const std::vector<math::Integer> &extents, const RMatrix &a,
                                              const math::Rational &c);

} // namespace marble::construct
