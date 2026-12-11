// Whole-matrix candidates at a class. Compression: the class's matrix on a parameter-free square shape is evaluated
// over its stored values and, with the scalar part c of its sums, compressed to the sectors' cores (Compression.h).
// Dense: the class's matrix built by dense, for a block that merging makes a class of its own (in I_G ⊗ B, B may be
// a sum, which dense's match, working on comprehensions, does not see). Each leaf is a candidate of the class like
// any other.

#include "Selection.h"
#include "marble/Support/Check.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>

#include "Construct/Compression.h"
#include "Construct/Dense.h"
#include "Construct/FixedStateBounds.h"
#include "Construct/Registers.h"
#include "marble/math/ExactEval.h"

namespace marble::select {

using math::Rational;

std::optional<std::optional<std::vector<math::Integer>>> Selector::fixedExtents(ShapeType shape) {
  std::optional<std::vector<math::PolyId>> polys = seeded_.queries->extents(shape);
  if (!polys) {
    return std::nullopt;
  }
  std::vector<math::Integer> fixed;
  for (const math::PolyId p : *polys) {
    const std::optional<Rational> m = match_.queries.context().constant_value(p);
    if (!m.has_value() || !m->is_integer()) {
      return std::optional<std::vector<math::Integer>>(); // a parametric shape
    }
    fixed.push_back(m->numerator());
  }
  return std::optional(std::move(fixed));
}

mlir::LogicalResult Selector::findSiteBlocks() {
  // the parameter-free classes that are a factor of a Kronecker product with a parametric one: I_G ⊗ block, the
  // per-site block of a lattice
  const saturate::EGraph &graph = *seeded_.graph;
  for (const saturate::ClassId c : graph.classes()) {
    for (const saturate::NodeId n : graph.nodes(c)) {
      const saturate::ENode &e = graph.node(n);
      if (e.kind != normalize::Kind::kron) {
        continue;
      }
      std::vector<bool> free;
      for (const saturate::ClassId k : e.children) {
        const MatrixType type = seeded_.terms->at(graph.node(graph.nodes(k).front()).term).type;
        std::optional<std::optional<std::vector<math::Integer>>> rows = fixedExtents(type.getRows());
        std::optional<std::optional<std::vector<math::Integer>>> cols = fixedExtents(type.getCols());
        if (!rows || !cols) {
          return mlir::failure();
        }
        free.push_back(rows->has_value() && cols->has_value());
      }
      if (std::ranges::all_of(free, [](bool f) { return f; })) {
        continue;
      }
      for (std::size_t k = 0; k < free.size(); ++k) {
        if (free[k]) {
          siteBlocks_.insert(graph.find(e.children[k]).value);
        }
      }
    }
  }
  return mlir::success();
}

std::optional<std::optional<std::vector<math::Integer>>> Selector::squareExtents(saturate::ClassId c) {
  const saturate::EGraph &graph = *seeded_.graph;
  using Extents = std::optional<std::vector<math::Integer>>;
  const auto nonmatch = [&] {
    squareNonmatches_.insert(graph.find(c).value);
    return Extents();
  };
  if (!graph.env(c).empty()) {
    return nonmatch(); // under a family: this construction needs a whole parameter-free matrix
  }
  const saturate::ENode &e = graph.node(graph.nodes(c).front());
  const MatrixType type = seeded_.terms->at(e.term).type;
  // the shape: parameter-free, the rows' and the columns' the same
  std::vector<math::Integer> extents;
  for (const ShapeType shape : {type.getRows(), type.getCols()}) {
    std::optional<std::optional<std::vector<math::Integer>>> fixed = fixedExtents(shape);
    if (!fixed) {
      return std::nullopt;
    }
    if (!fixed->has_value()) {
      return nonmatch();
    }
    if (shape == type.getRows()) {
      extents = **std::move(fixed);
    } else if (**fixed != extents) {
      return nonmatch();
    }
  }
  SearchOutcome::Attempt attempt(outcome_, "square matrix");
  // A successful read may allocate a square of rational entries before any entry's arithmetic is charged.
  const std::uint64_t budget = match_.queries.context().budget().construction_plan_size;
  math::SaturatingCount side(1);
  for (const math::Integer &extent : extents) {
    const auto value = extent.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
    if (!value || *value == 0) {
      attempt.notFinished(value ? UnfinishedReason::sizeLimit : UnfinishedReason::numberLimit,
                          matrixExtentLimit(extent));
      return Extents();
    }
    side = side * *value;
  }
  if (!SearchOutcome::permitsNodes(&outcome_, "square matrix", side * side, budget)) {
    attempt.finished();
    return Extents();
  }
  attempt.finished();
  if (!side.exceeds(1))
    return nonmatch();
  return Extents(std::move(extents));
}

mlir::FailureOr<bool> Selector::compressed(saturate::ClassId c, Frontier &out) {
  const math::MeterSite site(queries().context(),
                             {.stage = "selection", .ruleOrConstruction = "compression", .target = &match_.fixed});
  const saturate::EGraph &graph = *seeded_.graph;
  const std::optional<std::optional<std::vector<math::Integer>>> extents = squareExtents(c);
  if (!extents) {
    return mlir::failure();
  }
  if (!extents->has_value()) {
    return false;
  }
  const saturate::ENode &e = graph.node(graph.nodes(c).front());
  const MatrixType type = seeded_.terms->at(e.term).type;
  const std::optional<std::optional<Rational>> part = scalars_.part(c);
  if (!part) {
    return mlir::failure();
  }
  if (!part->has_value()) {
    return false; // no scalar part: every node the class reads leads back to it
  }
  const std::optional<Rational> &scalar = *part;
  if (scalar->is_zero() && graph.find(c) != graph.find(seeded_.root) && !siteBlocks_.contains(graph.find(c).value)) {
    // A square isometry has full rank; the c = 0 construction requires a proper subspace.
    // This existing leaf fact proves nonapplicability without evaluating or caching another matrix.
    const bool fullRank = std::ranges::any_of(out, [&](const RealizationRef &p) {
      const Realization &body = p->scalePhaseFollowsBody ? *p->parts.front() : *p;
      if (body.op != Op::leaf || (!body.leaf->isometry && !body.leaf->coisometry)) {
        return false;
      }
      return !p->scalePhaseFollowsBody ||
             match_.exact.equals(p->times, match_.exact.number(Rational(1))) == math::Truth::yes;
    });
    if (!fullRank)
      outcome_.include({.attempt = "compression", .reason = UnfinishedReason::scopeRestriction});
    return false; // the two-sided form (c = 0) at the root and at a site block only
  }
  if (scalar->is_zero()) {
    const auto width = static_cast<unsigned>(construct::unnarrowedWidthOf(**extents));
    for (const RealizationRef &member : out) {
      if (member->op == Op::leaf && member->leaf->fixedStateFactors) {
        const auto lower = construct::rankOneCompressionFloor(match_.exact, *member->leaf, width);
        if (lower) {
          MARBLE_CHECK(beaten, strictlyDominatesLowerBound(out, member->leaf->alpha, *lower));
          if (*beaten) {
            return false;
          }
        }
      }
    }
  }
  const std::optional<std::optional<construct::RMatrix>> matrix = matrixOf(c);
  if (!matrix) {
    return mlir::failure();
  }
  if (!matrix->has_value()) {
    return false; // no member of the class can be evaluated, or an entry is not rational
  }
  std::optional<std::optional<construct::Leaf>> leafOf =
      construct::compress(match_, type, **extents, **matrix, *scalar);
  if (!leafOf) {
    return mlir::failure();
  }
  if (!leafOf->has_value()) {
    return false;
  }
  MARBLE_CHECK_OK(offer(c, out, leaf(combine_, c, e.term, type, **std::move(leafOf))));
  return true;
}

mlir::LogicalResult Selector::densed(saturate::ClassId c, bool compressedBuilt, Frontier &out) {
  const math::MeterSite site(queries().context(),
                             {.stage = "selection", .ruleOrConstruction = "dense", .target = &match_.fixed});
  const saturate::EGraph &graph = *seeded_.graph;
  // Dense is tried at a block exploration gave a class of its own, a sum (merging's I_G ⊗ (A₁ + A₂) gives A₁ + A₂),
  // and, at the root and at a site block, at a written or normal sum that compression does not build (where S is the
  // whole space, nothing compresses, and the LCU's α can be far above σ₁). It is not tried at every written class: that
  // would add a candidate to each parameter-free piece of a program, as compression's two-sided form would, and its
  // work would starve the classes after it. A class with a comprehension gets its dense from Dense, and where
  // compression builds a fixed sum it does so far more cheaply.
  const bool written = graph.find(c).value < seeded_.firstExplorationClass;
  const bool outer = graph.find(c) == graph.find(seeded_.root) || siteBlocks_.contains(graph.find(c).value);
  if (written && (compressedBuilt || !outer) && graph.env(c).empty() &&
      std::ranges::any_of(graph.nodes(c),
                          [&](saturate::NodeId n) { return graph.node(n).kind == normalize::Kind::add; }) &&
      std::ranges::none_of(graph.nodes(c),
                           [&](saturate::NodeId n) { return graph.node(n).kind == normalize::Kind::comp; })) {
    outcome_.include({.attempt = "dense", .reason = UnfinishedReason::scopeRestriction});
  }
  if (!graph.env(c).empty() || (written && (compressedBuilt || !outer)) ||
      std::ranges::none_of(graph.nodes(c),
                           [&](saturate::NodeId n) { return graph.node(n).kind == normalize::Kind::add; }) ||
      std::ranges::any_of(graph.nodes(c), [&](saturate::NodeId n) {
        return graph.node(n).kind == normalize::Kind::comp; // the dense construction at the comprehension builds it
      })) {
    return mlir::success();
  }
  const saturate::ENode &e = graph.node(graph.nodes(c).front());
  const MatrixType type = seeded_.terms->at(e.term).type;
  std::optional<std::optional<std::vector<math::Integer>>> rows = fixedExtents(type.getRows());
  std::optional<std::optional<std::vector<math::Integer>>> cols = fixedExtents(type.getCols());
  if (!rows || !cols) {
    return mlir::failure();
  }
  if (!rows->has_value() || !cols->has_value() || !construct::denseWidthsIfFits(match_, **rows, **cols, "dense")) {
    return mlir::success();
  }
  const std::optional<std::optional<construct::RMatrix>> matrix = matrixOf(c);
  if (!matrix) {
    return mlir::failure();
  }
  if (!matrix->has_value()) {
    return mlir::success(); // no member of the class can be evaluated, or an entry is not rational
  }
  const auto denseBound = [&](math::XId alpha, const Inventory &lower) {
    return strictlyDominatesLowerBound(out, alpha, lower);
  };
  const bool canBound = canonical(c) == canonical(root()) && !out.empty();
  const llvm::SaveAndRestore bound(match_.dominatedInClass,
                                   canBound ? decltype(match_.dominatedInClass)(denseBound) : nullptr);
  MARBLE_CHECK(leafOf, construct::denseOf(match_, **matrix, **rows, **cols, ""));
  if (!leafOf->has_value()) {
    return mlir::success();
  }
  return offer(c, out, leaf(combine_, c, e.term, type, **std::move(leafOf)));
}

} // namespace marble::select
