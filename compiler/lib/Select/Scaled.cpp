// A scale's candidates (Selection.h). Where s is closed, s·p comes from the scale combinator. Where s reads a family's
// index, the scale combinator would give an α that reads the index, which no cost may; so s·p is built as
// diag⟨s·[x = y]⟩ @ p, the diagonal a piece under the surrounding families that the catalogue or a fallback builds
// (under a family it multiplexes over the family's register, its α the bound over both).

#include "Selection.h"
#include "marble/Support/Check.h"

#include "marble/math/Formula.h"

namespace marble::select {

mlir::LogicalResult Selector::scaled(saturate::ClassId c, const normalize::Term &term,
                                     llvm::ArrayRef<RealizationRef> bodies, Frontier &out) {
  const math::Formulas &formulas = combine_.queries.formulas();
  if (!math::reads_free(formulas, term.formula) && math::free_bound(formulas, term.formula) == 0) {
    for (const RealizationRef &body : bodies) {
      std::optional<RealizationRef> p = scale(combine_, c, term.type, term.formula, body);
      if (!p || mlir::failed(keep(out, *p))) {
        return mlir::failure();
      }
    }
    return mlir::success();
  }
  normalize::Build &build = *seeded_.build;
  const ShapeType rows = term.type.getRows();
  const std::string row = build.fresh("x");
  const std::string col = build.fresh("y");
  MARBLE_CHECK(x, build.whole(row, rows));
  MARBLE_CHECK(y, build.whole(col, rows));
  MARBLE_CHECK(pin, build.pin(*x, *y)); // 1 on Unit, whose diagonal is the one entry s
  MARBLE_CHECK(weight, build.product({term.formula, *pin}));
  MARBLE_CHECK(diagonal, build.comp(build.type(rows, rows), row, col, *weight));
  const saturate::ClassId d = seeded_.graph->add(*diagonal, seeded_.graph->env(c));
  Frontier loads;
  MARBLE_CHECK_OK(leaves(d, *diagonal, loads));
  for (const RealizationRef &load : loads.members()) {
    for (const RealizationRef &body : bodies) {
      MARBLE_CHECK_OK(offer(c, out, matmul(combine_, c, term.type, load, body)));
    }
  }
  return mlir::success();
}

} // namespace marble::select
