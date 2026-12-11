// Index-map extraction: ⟦s | x:σ, y:σ′⟧ → ⟦[A − lo = k] | x:σ, k:κ⟧ @ ⟦s[A := k + lo] | k:κ, y:σ′⟧, k written y on
// the left and x on the right (Build::cut), where A is the tuple of s's maximal row-only index subformulas, one of
// them not bare (an axis times a number, plus closed formulas), and range analysis puts each A_j in
// [lo_j, lo_j + |κ_j| − 1]. An A_j that decreases (an axis times a negative number plus closed formulas: −2·x + 3) is
// measured from its high end, [hi_j − A_j = k_j] and A_j := hi_j − k_j, so that its image's closed summand is its
// own; the columns have the mirror rule. The comprehension is neither a map nor a diagonal. A value of A outside κ
// would turn its row to 0, so the range is needed; κ's sizes are the ranges' widths as formulas (formula_of), each a
// size (extent).

#include "RuleReads.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include <format>

#include "RuleBuilds.h"
#include "marble/math/Canonical.h"
#include "marble/math/Rewrite.h"

namespace marble::normalize {

namespace {

bool partsAreEveryRead(const math::Formulas &formulas, math::ExprId replaced, const std::string &side) {
  return !llvm::is_contained(math::free_variables(formulas, replaced), side);
}

} // namespace

mlir::FailureOr<bool> partsAreEveryRead(Queries &queries, const Term &comp, const Env &env,
                                        llvm::ArrayRef<math::ExprId> parts, const std::string &side) {
  MARBLE_CHECK(body, partsAsRead(queries, comp, env));
  MARBLE_CHECK(zero, FormulaBuilder(queries).integer(0)); // any image that names no axis
  std::vector<std::pair<math::ExprId, math::ExprId>> images;
  for (const math::ExprId part : parts) {
    images.emplace_back(part, *zero);
  }
  MARBLE_CHECK(rest, queries.answered(math::replace(queries.formulas(), *body, images, queries.dialect().getBudget())));
  return partsAreEveryRead(queries.formulas(), *rest, side);
}

mlir::FailureOr<PartForms> partForms(FormulaBuilder &make, const Term &term, const Env &env, math::ExprId a,
                                     const Found &e, const std::string &side, math::ExprId k) {
  Queries &queries = make.queries();
  const math::Context &ctx = queries.context();
  MARBLE_CHECK(down, decreasing(queries, term, env, a, side));
  // the end the build moves the part by: its value where it reads no parameter, and its formula
  std::optional<math::Rational> c;
  std::optional<math::ExprId> written;
  const math::FactoredInterval *const product = e.productRange.get();
  if (product != nullptr) { // a product's, kept as its factors'
    const math::FactoredEnd &end = *down ? product->hi : product->lo;
    MARBLE_CHECK(value, queries.answered(math::constant_value(ctx, end)));
    c = *value;
    written = end.form;
  } else {
    const math::Interval range = *e.range; // NOLINT(bugprone-unchecked-optional-access): the match's extent
    c = ctx.constant_value(*down ? range.hi : range.lo);
    MARBLE_CHECK(form, queries.answered(math::end_formula(ctx, queries.formulas(), range,
                                                          *down ? math::Bound::hi : math::Bound::lo,
                                                          queries.dialect().getBudget())));
    written = *form;
  }
  const bool zero = c == math::Rational(0);
  const bool below = !*down && c.has_value() && c->sign() < 0;
  MARBLE_CHECK(end, below ? make.formula(math::Formula{.op = math::FormulaOp::integer, .number = -*c})
                    : c.has_value() && product != nullptr
                        ? make.formula(math::Formula{.op = math::FormulaOp::integer, .number = *c})
                        : mlir::FailureOr<math::ExprId>(*written));
  MARBLE_CHECK(minusOne, make.integer(-1));
  const auto moved = [&](math::ExprId v, bool plus) -> mlir::FailureOr<math::ExprId> {
    if (*down) {
      return zero ? make.product({*minusOne, v})
                  : make.formula(math::Formula{.op = math::FormulaOp::sub, .args = {*end, v}});
    }
    return zero ? mlir::FailureOr<math::ExprId>(v)
                : make.formula(math::Formula{.op = plus != below ? math::FormulaOp::add : math::FormulaOp::sub,
                                             .args = {v, *end}});
  };
  MARBLE_CHECK(image, moved(k, true));
  MARBLE_CHECK(read, queries.asRead(term, env, a)); // in the map, where the other side is not
  MARBLE_CHECK(value, moved(*read, false));
  return PartForms{.value = *value, .image = *image};
}

mlir::FailureOr<TermId> buildIndexMap(Build &build, const Redex &redex, const Env &env) {
  Queries &queries = build.queries();
  const Term term = build.terms().at(redex.term);
  const bool rows = redex.positions.front() == 0;
  const std::string &side = rows ? term.row : term.col;
  const std::size_t n = redex.formulas.size();
  // The images read a name of their own until the rest is written: math::replace walks an image in turn, and one that
  // read the row itself would hold what it replaces.
  const std::string k = build.fresh("k");
  std::vector<math::ExprId> sizes;
  std::vector<math::ExprId> pins;
  std::vector<std::pair<math::ExprId, math::ExprId>> images; // A_j → k_j + lo_j
  for (std::size_t j = 0; j < n; ++j) {
    sizes.push_back(redex.found[j].exprs.front());
    MARBLE_CHECK(kj, build.variableAxis(k, j, n));
    MARBLE_CHECK(forms, partForms(build, term, env, redex.formulas[j], redex.found[j], side, *kj));
    MARBLE_CHECK(index, build.variableAxis(rows ? term.col : term.row, j, n));
    MARBLE_CHECK(pin, rows ? build.pin(forms->value, *index) : build.pin(*index, forms->value));
    pins.push_back(*pin);
    images.emplace_back(redex.formulas[j], forms->image);
  }
  MARBLE_CHECK(mapBody, build.product(pins));
  MARBLE_CHECK(body, partsAsRead(queries, term, env)); // where the match found A
  MARBLE_CHECK(replaced,
               queries.answered(math::replace(queries.formulas(), *body, images, queries.dialect().getBudget())));
  // Build::cut names the register by the side's own variable, so a read left here would be captured silently: the
  // rest reads the side through the parts alone (partsAreEveryRead).
  if (!partsAreEveryRead(queries.formulas(), *replaced, side)) {
    return reportInternalError(
        build.terms().here(), "extracting an index map",
        math::internal_error(std::format("Index-map extraction must leave no read of `{}` "
                                         "outside its parts, found one in {}",
                                         std::string_view(side), math::text(queries.formulas(), *replaced)))
            .error());
  }
  MARBLE_CHECK(rest, renamed(build, *replaced, k, side));
  const ShapeType kappa = build.shape(sizes);
  return build.cut(term, kappa, rows ? *mapBody : *rest, rows ? *rest : *mapBody);
}

// The axes of `side` that the part determines by the isolator's steps, on the register's range (where it decides a
// mod's 0 <= t < m).
mlir::FailureOr<llvm::SmallVector<std::uint32_t>> invertedAxes(Build &make, const Term &term, const Env &env,
                                                               math::ExprId part, const Found &found,
                                                               const std::string &side) {
  const bool rows = side == term.row;
  const ShapeType kappa = make.shape({found.exprs.front()});
  Term probe = term;
  probe.type = rows ? make.type(term.type.getRows(), kappa) : make.type(kappa, term.type.getCols());
  MARBLE_CHECK(k, make.variable(rows ? term.col : term.row));
  MARBLE_CHECK(forms, partForms(make, term, env, part, found, side, *k));
  const std::size_t axes = (rows ? term.type.getRows() : term.type.getCols()).getSizes().size();
  llvm::SmallVector<std::uint32_t> out;
  for (std::uint32_t d = 0; d < axes; ++d) {
    MARBLE_CHECK(x, make.variableAxis(side, d, axes));
    MARBLE_CHECK(inverse, solvedFor(make.queries(), probe, env, *x, part, forms->image));
    if (inverse->has_value()) {
      out.push_back(d);
    }
  }
  return out;
}

} // namespace marble::normalize
