#pragma once

// The fused sum: Σ_k λ_k·u_k·v_kᵀ, rank-one summands whose sides are products over the shapes' components, built as
// one construction rather than an LCU of its summands: at max_k ‖T_k‖ in the orthogonal case (OrthogonalSum.h), else at
// σ₁ of the sum through a dense core (FusedCore.h).

#include <optional>
#include <span>
#include <vector>

#include "Construct/Construction.h"
#include "Construct/Dense.h"
#include "Construct/Rationals.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct {

// A summand seen as rank one, λ·u(x)·v(y): its scale (closed scalar formulas, multiplied), and per component of the
// rows' and the columns' shapes a diagonal piece whose weight is that component's factor of u or v (none: 1).
struct RankOneSummand {
  std::vector<math::ExprId> scale;
  std::vector<std::optional<normalize::TermId>> rows;
  std::vector<std::optional<normalize::TermId>> cols;
  friend bool operator==(const RankOneSummand &, const RankOneSummand &) = default;
};

// A component's list in an orthogonal basis, by Gram–Schmidt over Q: list[i] = Σ_j mu[i][j]·g[j], each g[j] nonzero
// and the g mutually orthogonal (a vector in the span of the earlier ones adds none); a one-value component's basis
// is +1 (basisOf's at width 0), its values the coefficients. none where an entry is not rational.
struct Basis {
  std::vector<std::vector<math::Rational>> g;
  std::vector<std::vector<math::Rational>> mu;
  std::vector<math::Rational> squaredNorms;
};
// Fixed-data diagonal vectors can be read by several offers in the same selection. A term fixes
// its shape and its vector. Callers supply this cache only outside any enclosing family.
struct FusedDataCache {
  struct Values {
    std::vector<math::XId> entries;
    math::XId norm;
  };
  struct BasisRotations {
    unsigned width;
    std::vector<std::vector<math::XId>> columns;
    std::vector<TwoLevel> rotations;
  };
  llvm::DenseMap<std::uint32_t, Values> byPiece;
  llvm::DenseMap<llvm::hash_code, llvm::SmallVector<BasisRotations, 1>> rotationsByBasis;
  struct ProjectedVector {
    std::size_t before;
    std::size_t after;
    std::vector<math::XId> column;
    Reduction projection;
  };
  llvm::DenseMap<llvm::hash_code, llvm::SmallVector<ProjectedVector, 1>> projectedVectors;
  std::size_t nextBasis = 1; // the empty basis is 0
  struct Core {
    unsigned width;
    ScaledBlock block;
    DenseCore circuit;
  };
  llvm::DenseMap<llvm::hash_code, llvm::SmallVector<Core, 1>> coresByBlock;
};

// The fused sum of `summands`, all of type `type`, on shapes of parameter-free components, their scales and vectors
// fixed data: the orthogonal case's leaves where every list is orthogonal and the keys are a diagonal's (one per
// middle: the loader's, and the sparse diagonal's where it is built), else the general core's (rational values; its
// support and core within Budget::value_size); none otherwise, and the summands stay an LCU. failure() after a
// diagnostic.
mlir::FailureOr<std::vector<Leaf>> fuse(MatchContext &cx, MatrixType type, std::span<const RankOneSummand> summands,
                                        const normalize::Env &env, FusedDataCache *vectors);

} // namespace marble::construct
