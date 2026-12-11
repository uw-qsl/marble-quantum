// Reading a diagonal's weight as a function of a small register (DiagonalRegister.h). Each variable it reads (x's
// components and families' indices) is renamed to a fresh one; those over parameter-free extents are read whole, the
// one over a parametric extent is the part (DiagonalRegisterPart.cpp), and the projected weight is h.

#include "Construct/Diagonal.h"
#include "Construct/DiagonalRegister.h"
#include "Construct/Loader.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"
#include "marble/math/FormulaProjection.h"
#include "marble/math/Integer.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/StringSet.h"

namespace marble::construct {

using math::ExprId;
using math::Integer;
using math::PolyId;

mlir::FailureOr<std::optional<RegisterRead>> registerOf(MatchContext &cx, const normalize::Term &comp,
                                                        const normalize::Env &env) {
  using Out = std::optional<RegisterRead>;
  std::optional<std::optional<DiagonalWeight>> weight = diagonalOf(cx, comp, env);
  std::optional<std::vector<PolyId>> extents = cx.queries.extents(comp.type.getRows());
  if (!weight || !extents) {
    return mlir::failure();
  }
  if (!weight->has_value() || (*weight)->reading.empty()) {
    return Out();
  }
  const DiagonalWeight &w = **weight;
  math::Context &ctx = cx.queries.context();
  math::Formulas &fs = cx.queries.formulas();
  std::optional<ExprId> t = cx.build.product(w.reading);
  if (!t) {
    return mlir::failure();
  }
  // Each variable the weight reads, a component of x (y read as x, the two being one under [x = y]) or of a family's
  // index, becomes a fresh variable over its own extent, entered as a family of the scope so the queries can read it.
  struct Read {
    std::string name;
    PolyId extent;
    ExprId size;
    Whole whole;
    std::uint32_t sourceComponent;
  };
  std::vector<Read> vars;
  normalize::Env scope = env;
  std::vector<math::Substitution> renames;
  // `from`, over the extents `parts`, renamed to the fresh variables; their value, none where `from` is over Unit (no
  // axis, and nothing reads it). The fresh names are kept by position (Queries::freshAt), so that pieces alike in a
  // component (an entry's alternatives, each with one comparison opened) read it as one formula.
  const auto rename = [&](const std::string &from, const std::vector<PolyId> &parts,
                          const std::string &family) -> mlir::FailureOr<std::optional<ExprId>> {
    std::vector<ExprId> items;
    for (std::size_t k = 0; k < parts.size(); ++k) {
      const std::string fresh = cx.queries.freshAt("v", vars.size());
      mlir::FailureOr<ExprId> var = cx.build.variable(fresh);
      mlir::FailureOr<ExprId> size = mlir::failure();
      if (mlir::succeeded(var)) {
        size = cx.queries.answered(math::formula_of(ctx, fs, parts[k], cx.queries.dialect().getBudget()));
      }
      MARBLE_CHECK_OK(size);
      items.push_back(*var);
      vars.push_back(Read{.name = fresh,
                          .extent = parts[k],
                          .size = *size,
                          .whole = {.family = family, .component = k},
                          .sourceComponent = parts.size() == 1 ? 0U : static_cast<std::uint32_t>(k + 1)});
      scope.push_back(normalize::Family{.name = fresh, .shape = cx.build.shape({*size})});
    }
    MARBLE_CHECK(image, cx.build.valueOfComponents(items));
    if (image->has_value()) {
      renames.push_back(math::Substitution{.name = from, .path = {}, .image = **image});
    }
    return *image;
  };
  MARBLE_CHECK(rowImage, rename(comp.row, *extents, ""));
  if (rowImage->has_value()) {
    renames.push_back(math::Substitution{.name = comp.col, .path = {}, .image = **rowImage});
  }
  MARBLE_CHECK(families, familiesRead(cx, comp, env, *t));
  for (const std::size_t f : families->families) {
    std::optional<std::vector<PolyId>> parts = cx.queries.extents(env[f].shape);
    if (!parts || mlir::failed(rename(env[f].name, *parts, env[f].name))) {
      return mlir::failure();
    }
  }
  llvm::SmallVector<ExprId> roots{*t};
  llvm::append_range(roots, w.reading);
  MARBLE_CHECK(renamedRoots, cx.queries.answered(math::substitute_formulas(ctx, fs, roots, renames)));
  const ExprId renamed = renamedRoots->front();
  // The part is the one read variable over a parametric extent, read by bits or a residue; every other is read whole,
  // its extent parameter-free (a family's index's among them).
  const std::vector<std::string> read = math::free_variables(fs, renamed);
  const llvm::StringSet<> used(llvm::from_range, read);
  std::optional<std::size_t> part;
  std::vector<std::size_t> wholes;
  for (std::size_t i = 0; i < vars.size(); ++i) {
    if (!used.contains(vars[i].name)) {
      continue;
    }
    if (ctx.constant_value(vars[i].extent).has_value()) {
      wholes.push_back(i);
    } else if (part || !vars[i].whole.family.empty()) {
      return Out(); // two parametric reads, or a family's index over a parametric extent
    } else {
      part = i;
    }
  }
  if (families->families.empty() && !part) {
    return Out(); // a parameter-free x: the table class's
  }
  RegisterRead out{.constants = w.constants, .small = {}, .extent = std::nullopt, .reg = {}, .detail = "bits"};
  out.reg.shape = comp.type.getRows();
  for (const std::size_t i : wholes) {
    out.reg.wholes.push_back(vars[i].whole);
  }
  const std::string q = cx.queries.freshAt("p", 0);
  std::vector<ExprId> sizes; // the small register's components: the wholes', then the part's
  sizes.reserve(wholes.size() + (part ? 1 : 0));
  for (const std::size_t i : wholes) {
    sizes.push_back(vars[i].size);
  }
  const std::size_t count = wholes.size() + (part ? 1 : 0); // q's axes
  std::vector<std::pair<ExprId, ExprId>> replaced;
  std::optional<Integer> partValues;
  if (part) {
    out.reg.part = vars[*part].whole.component;
    out.extent = vars[*part].extent;
    mlir::FailureOr<ExprId> pv = cx.build.variableAxis(q, wholes.size(), count);
    mlir::FailureOr<std::optional<Integer>> got =
        mlir::failed(pv) ? mlir::FailureOr<std::optional<Integer>>(mlir::failure())
                         : partOf(cx, comp, scope, renamed, vars[*part].name, vars[*part].extent, *pv, out, replaced);
    if (mlir::failed(got) || !got->has_value()) {
      return mlir::failed(got) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
    }
    partValues = **got;
  } else {
    out.detail = "family";
  }
  if (partValues) {
    MARBLE_CHECK(extent, cx.build.integer(*partValues));
    sizes.push_back(*extent);
  }
  if (part) {
    MARBLE_CHECK(residual, cx.queries.answered(math::replace(fs, renamed, replaced)));
    renamedRoots->assign(1, *residual);
  }
  std::vector<math::Substitution> wholesTo;
  llvm::SmallVector<normalize::Queries::ProjectedAxis> projection;
  for (std::size_t k = 0; k < wholes.size(); ++k) {
    MARBLE_CHECK(c, cx.build.variableAxis(q, k, count));
    const Read &variable = vars[wholes[k]];
    wholesTo.push_back(math::Substitution{.name = variable.name, .path = {}, .image = *c});
    if (!part) {
      std::vector<std::uint32_t> path;
      if (variable.sourceComponent != 0) {
        path.push_back(variable.sourceComponent);
      }
      const std::string &source = variable.whole.family.empty() ? comp.row : variable.whole.family;
      projection.push_back({.source = {.name = source, .path = path}, .component = k});
      if (variable.whole.family.empty() && comp.col != comp.row) {
        projection.push_back({.source = {.name = comp.col, .path = std::move(path)}, .component = k});
      }
    }
  }
  MARBLE_CHECK(projected, cx.queries.answered(math::substitute_formulas(ctx, fs, *renamedRoots, wholesTo)));
  const ExprId h = projected->front();
  const std::vector<std::string> left = math::free_variables(fs, h);
  if (math::free_bound(fs, h) != 0 || std::ranges::any_of(left, [&](const std::string &n) { return n != q; })) {
    return Out();
  }
  MARBLE_CHECK(small, cx.build.diagonal(cx.build.shape(sizes), q, h));
  out.small = cx.build.terms().at(*small);
  if (!part) {
    MARBLE_CHECK_OK(cx.queries.rememberProjectedReadings(comp, out.small, env, projection, w.reading,
                                                         llvm::ArrayRef(*projected).drop_front()));
  }

  return Out(std::move(out));
}

} // namespace marble::construct
