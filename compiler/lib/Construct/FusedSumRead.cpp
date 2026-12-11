// The fused sum's orthogonal case: Σ_k λ_k·u_k·v_kᵀ on a square shape of parameter-free components,
// u_k = ⊗_c u_{k,c} and v_k = ⊗_c v_{k,c}, their values real or complex. At each component the distinct vectors each
// side uses are listed, and a summand's key is its vectors' places. Premises, each checked (orthogonalCase): each
// list orthogonal (Hermitian: ⟨a, b⟩ = Σ conj(a_i)·b_i = 0), a summand's two keys equal, and no two summands on one
// key. Then U_u·e_key(k) = u_k/‖u_k‖ and W·e_key(k) =
// conj(v_k)/‖v_k‖ for the changes of basis U_u = ⊗_c U_{u,c} and W = ⊗_c W_c (a unitary per component, its first
// columns the list normalized, the columns' side's conjugated, by DenseReduce.cpp's exact two-level rotations: Ry,
// and Rz where a vector is complex). Lemma: Σ_k T_k = U_u·D·W† with D the diagonal of D(key_k) = λ_k‖u_k‖‖v_k‖, 0
// elsewhere, since U_u·D·W† = Σ_k D(key_k)·(u_k/‖u_k‖)·(conj(v_k)/‖v_k‖)† and conj(v)† = vᵀ. For real vectors W = U_v
// and W† = U_vᵀ. A vector that is one phase φ times a real vector r is taken by its direction (FusedSides.h): its
// basis's column r/‖r‖, real, and φ a factor of D(key_k) (u = φ·r, so (u/‖u‖) = φ·(r/‖r‖)), as a real vector's. A
// one-value component (width 0) has the basis 1 and its value, real or complex, is carried in ‖u_k‖'s place, a factor
// of D(key_k) (Side::norms), not a positive norm. α =
// max_k |D(key_k)| = max_k ‖T_k‖ = σ₁ (the keys' columns orthonormal on both sides), exact; the norms are Hermitian, so
// (1, i/2, 1) takes 3/2, never √(1 − 1/4 + 1). The values are fixed and few (parameter-free components), so the match
// evaluates them, as the table class does. Padding: the vectors are 0 on a component's padding codes, so W† sends none
// to a key and U_u writes none: no flag.
//
// Both reductions can begin with the same rotations (a vector both lists
// share, reduced first: DenseReduce.cpp's sparsest column), are a factor A of U_u⁻¹ and W⁻¹ alike, and
// c(A⁻¹·X·A) = A⁻¹·c(X)·A for any control c, X the rest of the leaf: they take no control in force. And D, nonzero
// on the K keys, is the loader's 2^W rotations or the sparse diagonal (SparseDiagonal.h): a leaf each, which selection
// weighs.

#include "Construct/ConstructionAdapter.h"
#include "Construct/FusedSum.h"
#include "Construct/OrthogonalSum.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <limits>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"

#include "Construct/FusedSides.h"

#include "Construct/Dense.h"
#include "Construct/Diagonal.h"
#include "Construct/Loader.h"
#include "Construct/Registers.h"
#include "Construct/SparseDiagonal.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/Vectors.h"

namespace marble::construct {
namespace {

using math::Rational;
using math::Truth;
using math::XId;

// The extents of a parameter-free shape; none for a parametric one, which the fused sum does not take.
mlir::FailureOr<std::optional<std::vector<math::Integer>>> fixedExtents(MatchContext &cx, ShapeType shape) {
  std::optional<std::vector<math::PolyId>> polys = cx.queries.extents(shape);
  if (!polys) {
    return mlir::failure();
  }
  std::vector<math::Integer> out;
  for (const math::PolyId p : *polys) {
    const std::optional<Rational> m = cx.queries.context().constant_value(p);
    if (!m) {
      return std::optional<std::vector<math::Integer>>();
    }
    out.push_back(m->numerator());
  }
  return std::optional(std::move(out));
}

// The components' values are evaluated code by code, and the codes are 64-bit words (FusedSupport.cpp): a register
// within their 63 bits and Σ_c 2^w(c) codes within Budget::construction_plan_size, as Dense's n³ is.
bool enumerable(const MatchContext &cx, const std::vector<math::Integer> &extents, bool usesTupleCodes) {
  constexpr auto codeBits = std::numeric_limits<std::uint64_t>::digits;
  const bool codesFit = usesTupleCodes
                            ? unnarrowedWidthOf(extents) < codeBits
                            : llvm::all_of(extents, [](const auto &m) { return math::register_width(m) < codeBits; });
  if (!cx.permits(codesFit, "fused vectors", select::UnfinishedReason::numberLimit)) {
    return false;
  }
  math::SaturatingCount codes(0);
  for (const math::Integer &m : extents) {
    codes = codes + (std::uint64_t{1} << math::register_width(m));
  }
  return cx.permitsNodes(codes, "fused vectors");
}

// The orthogonal case: every list orthogonal and each summand on one key, the same on both sides, no two on one.
bool orthogonalCase(const Side &u, const Side &v, bool square) {
  if (!square || !u.orthogonal || !v.orthogonal || u.keys != v.keys) {
    return false;
  }
  llvm::DenseMap<llvm::hash_code, llvm::SmallVector<llvm::ArrayRef<std::size_t>, 1>> seen;
  for (const llvm::ArrayRef<std::size_t> key : u.keys) {
    auto &sameHash = seen[llvm::hash_combine_range(key.begin(), key.end())];
    if (llvm::is_contained(sameHash, key)) {
      return false;
    }
    sameHash.push_back(key);
  }
  return true;
}

} // namespace

mlir::FailureOr<std::vector<Leaf>> fuse(MatchContext &cx, MatrixType type, std::span<const RankOneSummand> summands,
                                        const normalize::Env &env, FusedDataCache *vectors) {
  const auto none = [] { return std::vector<Leaf>{}; };
  if (summands.empty()) {
    return none();
  }
  mlir::FailureOr<std::optional<std::vector<math::Integer>>> rows = fixedExtents(cx, type.getRows());
  mlir::FailureOr<std::optional<std::vector<math::Integer>>> cols = fixedExtents(cx, type.getCols());
  if (mlir::failed(rows) || mlir::failed(cols)) {
    return mlir::failure();
  }
  if (!rows->has_value() || !cols->has_value()) {
    return none(); // a parametric component: not fused
  }
  std::vector<XId> lambdas;
  for (const RankOneSummand &s : summands) {
    std::optional<XId> lambda = lambdaOf(cx, s);
    if (s.rows.size() != (*rows)->size() || s.cols.size() != (*cols)->size() || !lambda) {
      return none(); // a scale not fixed data
    }
    lambdas.push_back(*lambda);
  }
  const bool usesTupleCodes = summands.size() > 1;
  if (!enumerable(cx, **rows, usesTupleCodes) || !enumerable(cx, **cols, usesTupleCodes)) {
    return none(); // the vectors' values past the budget
  }
  std::optional<std::optional<Side>> u = sideOf(cx, summands, true, **rows, env, vectors);
  std::optional<std::optional<Side>> v = sideOf(cx, summands, false, **cols, env, vectors);
  if (!u || !v) {
    return mlir::failure();
  }
  if (!u->has_value() || !v->has_value()) {
    return none(); // a vector 0 or not fixed data
  }
  MARBLE_CHECK(rowsWidth, widthOrReportedFault(cx.queries.terms().here(), "pricing a fused sum", **rows));
  if (!usesTupleCodes || !orthogonalCase(**u, **v, **rows == **cols) ||
      !cx.permitsNodes(math::SaturatingCount(std::uint64_t{1} << *rowsWidth),
                       "fused middle")) { // middleAt scans the stored keys per code, outside the arithmetic meter
    MARBLE_CHECK(core, fuseCore(cx, type, lambdas, **u, **v, **rows, **cols, vectors));
    return core->has_value() ? std::vector<Leaf>{**std::move(core)} : none();
  }
  select::SearchOutcome::Attempt attempt(cx.searchOutcome, cx.queries.context(), "fused frame");
  marble::declaration::FusedSum::FromSelection frame{};
  frame.extents = **rows;
  math::ExactExprs &x = cx.exact;
  frame.diagonal.keys = (*u)->keys;
  std::vector<std::vector<Direction>> rowDirections; // per component: the lists as the bases take them
  std::vector<std::vector<Direction>> colDirections;
  for (std::size_t c = 0; c < frame.extents.size(); ++c) {
    rowDirections.push_back(
        directionsOf(x, (*u)->lists[c], static_cast<unsigned>(math::register_width(frame.extents[c]))));
    colDirections.push_back(
        directionsOf(x, (*v)->lists[c], static_cast<unsigned>(math::register_width(frame.extents[c]))));
  }
  std::vector<XId> magnitudes;
  for (std::size_t k = 0; k < summands.size(); ++k) {
    std::vector<XId> factors{lambdas[k], (*u)->norms[k], (*v)->norms[k]};
    for (std::size_t c = 0; c < frame.extents.size(); ++c) { // the phases the directions leave
      for (const Direction *direction : {&rowDirections[c][(*u)->keys[k][c]], &colDirections[c][(*v)->keys[k][c]]}) {
        if (direction->phased.has_value()) {
          factors.push_back(direction->phased->phase);
        }
      }
    }
    frame.diagonal.values.push_back(x.mul(factors));
    magnitudes.push_back(x.abs(frame.diagonal.values.back()));
    frame.diagonal.complex = frame.diagonal.complex || x.is_real(frame.diagonal.values.back()) != Truth::yes;
  }
  frame.maximum = x.max(magnitudes);
  for (std::size_t c = 0; c < frame.extents.size(); ++c) {
    const auto w = static_cast<unsigned>(math::register_width(frame.extents[c]));
    const std::optional<std::vector<Vector>> rowVectors = basisVectors(x, (*u)->lists[c], rowDirections[c], false);
    // W's columns: the columns' side's directions conjugated
    const std::optional<std::vector<Vector>> colVectors = basisVectors(x, (*v)->lists[c], colDirections[c], true);
    ScaledReduction left = basisOf(x, rowVectors ? *rowVectors : (*u)->lists[c], w, vectors);
    ScaledReduction right = basisOf(x, colVectors ? *colVectors : (*v)->lists[c], w, vectors);
    MARBLE_CHECK_OK(checkReduction(cx.queries.terms().here(), left));
    MARBLE_CHECK_OK(checkReduction(cx.queries.terms().here(), right));
    if (!left || !right) {
      if (!left)
        attempt.notFinished(std::get<select::UnfinishedReason>(left.error()));
      if (!right)
        attempt.notFinished(std::get<select::UnfinishedReason>(right.error()));
      return none(); // a sign not decided
    }
    std::size_t shared = 0;
    while (shared < left->size() && shared < right->size() && (*left)[shared].at == (*right)[shared].at &&
           (*left)[shared].bit == (*right)[shared].bit && (*left)[shared].gate == (*right)[shared].gate &&
           x.equals((*left)[shared].angle, (*right)[shared].angle) == Truth::yes) {
      ++shared;
    }
    frame.left.push_back(*std::move(left));
    frame.right.push_back(*std::move(right));
    frame.sharedPrefix.push_back(shared);
  }
  attempt.finished();
  return declaration::selectedLeaves<marble::declaration::FusedSum>(cx, normalize::Term{.type = type}, env, frame);
}

} // namespace marble::construct
