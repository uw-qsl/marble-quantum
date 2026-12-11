// Test a matrix against uniform vectors on both sides, or test a row or
// column of a unit-modulus matrix against the corresponding coordinate vector.

#include "Certify/Certifier.h"

#include <array>

#include "Certify/UniformSum.h"
#include "marble/math/CompactScalar.h"
#include "marble/math/Formula.h"
#include "marble/math/Views.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::certify {

using math::FormulaOp;
using math::XId;

bool Certifier::readEntryMass(const normalize::Term &term, const normalize::Env &env, Facts &out) {
  normalize::Queries &queries = selector_.queries();
  const auto &formulas = queries.formulas();
  const auto entry = math::node(formulas, term.formula);
  const auto shape = term.type;
  if (shape.getRows().getSizes().size() != 1 || shape.getCols().getSizes().size() != 1) {
    return false;
  }
  if (math::free_bound(formulas, term.formula) != 0) {
    return false;
  }
  const auto rows = queries.extents(shape.getRows());
  const auto cols = queries.extents(shape.getCols());
  if (mlir::failed(rows) || mlir::failed(cols)) {
    return false;
  }
  const std::array extents{x_.size(rows->front()), x_.size(cols->front())};
  if (!math::reads_free(formulas, term.formula)) {
    const XId number = math::factored_scalar(x_, term.formula);
    out.rowSum = x_.mul(number, extents[1]);
    out.colSum = x_.mul(number, extents[0]);
    return false;
  }
  if (out.hasExactNormOnDomain()) {
    return false;
  }
  if (const auto exponent = math::unimodular_exponent(formulas, term.formula)) {
    const auto nonnegative = entry.op == FormulaOp::pow && math::sort(formulas, *exponent) == math::Sort::index
                                 ? queries.atLeastZero(term, env, *exponent)
                                 : mlir::FailureOr<bool>(false);
    const bool realPhase = entry.op == FormulaOp::phase && math::real_by_form(formulas, *exponent) &&
                           math::real_by_form(formulas, entry.args[1]);
    if (realPhase || (mlir::succeeded(nonnegative) && *nonnegative)) {
      XId squared = extents[0];
      if (extents[0] != extents[1]) {
        const XId row = x_.mul(extents[1], x_.positive_on_domain(extents[0]));
        const XId col = x_.mul(extents[0], x_.positive_on_domain(extents[1]));
        squared = x_.max(row, col);
      }
      const XId norm = x_.sqrt(squared);
      if (norm == XId{}) {
        return false;
      }
      out.lo.push_back({.value = norm, .rule = "a whole row or column of unit-modulus entries"});
      return true;
    }
    return false;
  }
  if (out.entrySum) {
    return false;
  }
  UniformSum entries(x_, queries, failures_, term, env, values_.names(), extents, false);
  out.entrySum = entries.sum(term.formula);
  if (out.entrySum || entry.op != FormulaOp::mul) {
    return false;
  }
  // A comprehension may give one weight on its diagonal. Its entry total
  // is the sum of the weight over the common coordinate.
  const auto weight = queries.diagonalWeight(term, env);
  if (mlir::failed(weight) || !*weight || (*weight)->size() != 1) {
    return false;
  }
  UniformSum diagonal(x_, queries, failures_, term, env, values_.names(), extents, true);
  out.entrySum = diagonal.sum((*weight)->front());
  return false;
}

void Certifier::uniformBound(saturate::ClassId c, Facts &out) {
  if (!out.entrySum || out.hasExactNormOnDomain()) {
    return;
  }
  const auto nodes = selector_.graph().nodes(c);
  if (nodes.empty()) {
    return;
  }
  const auto &graph = selector_.graph();
  auto &queries = selector_.queries();
  const auto type = queries.terms().at(graph.node(nodes.front()).term).type;
  const auto rows = queries.extents(type.getRows());
  const auto cols = queries.extents(type.getCols());
  if (mlir::failed(rows) || mlir::failed(cols)) {
    return;
  }
  llvm::SmallVector<XId> sizes;
  sizes.reserve(rows->size() + cols->size());
  for (const auto extent : *rows) {
    sizes.push_back(x_.size(extent));
  }
  // The two normalized uniform vectors give |sum of entries| / sqrt(rows·columns).
  // For matching shapes the dimensions themselves are nonnegative, so their geometric mean is their common size.
  XId normalization;
  if (*rows == *cols) {
    normalization = x_.mul(sizes);
  } else {
    for (const auto extent : *cols) {
      sizes.push_back(x_.size(extent));
    }
    normalization = x_.sqrt(x_.mul(sizes));
  }
  Bound bound{.value = x_.quotient(x_.abs(*out.entrySum), normalization),
              .rule = "the entry total between uniform vectors"};
  if (std::ranges::none_of(out.lo, [&](const Bound &known) { return dominates(values_, known, bound); })) {
    out.lo.push_back(std::move(bound));
  }
}

} // namespace marble::certify
