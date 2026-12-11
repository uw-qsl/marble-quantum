// Translation maps (Assembly.h): reading a comprehension as one, and carrying affine forms through them.

#include "Assembly.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <map>

#include "Construct/Gather.h"
#include "marble/math/Canonical.h"
#include "marble/math/FormulaWalk.h"

namespace marble::select {
namespace {

using math::ExprId;
using math::FormulaOp;

bool bareComponent(const math::Formulas &formulas, ExprId v, const std::string &source) {
  const math::Formula &g = math::node(formulas, v);
  return g.op == FormulaOp::variable && g.bound == 0 && g.name == source && g.path.size() <= 1;
}

// A bare source component, (a + b) mod M of two, or (a + T[b]) mod M; or either sum with no modulus (plain). For a
// table, the sum's table read.
struct Shape {
  bool valid = false;
  std::optional<TableOffset> table; // set for a + T[b]
  bool plain = false;
};

std::size_t componentOf(const math::Formula &g) { return g.path.empty() ? 0 : g.path.front() - 1; }

Shape translation(const math::Context &ctx, const math::Formulas &formulas, ExprId e, const std::string &source,
                  const std::vector<math::PolyId> &sourceExtents) {
  if (bareComponent(formulas, e, source)) {
    return {.valid = true, .table = std::nullopt};
  }
  const math::Formula &f = math::node(formulas, e);
  const bool plain = f.op != FormulaOp::mod;
  const math::Formula &s = plain ? f : math::node(formulas, f.args[0]);
  if (s.op != FormulaOp::add || s.args.size() != 2) {
    return {};
  }
  if (bareComponent(formulas, s.args[0], source) && bareComponent(formulas, s.args[1], source)) {
    return {.valid = true, .table = std::nullopt, .plain = plain};
  }
  for (const std::size_t base : {0U, 1U}) { // a + T[b], either order
    const math::Formula &t = math::node(formulas, s.args[1 - base]);
    if (!bareComponent(formulas, s.args[base], source) || t.op != FormulaOp::lookup || t.args.size() != 1 ||
        !bareComponent(formulas, t.args[0], source)) {
      continue;
    }
    const std::size_t index = componentOf(math::node(formulas, t.args[0]));
    if (index >= sourceExtents.size()) {
      return {};
    }
    const std::optional<math::Rational> extent = ctx.constant_value(sourceExtents[index]);
    const std::optional<std::uint64_t> count =
        extent && extent->denominator() == math::Integer(1)
            ? extent->numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max())
            : std::nullopt;
    std::optional<std::vector<math::Integer>> values =
        count && *count > 0 ? constantEntries(ctx, t.name, *count) : std::nullopt;
    if (!values) {
      return {};
    }
    return {.valid = true,
            .table = TableOffset{.base = s.args[base], .index = index, .values = std::move(*values)},
            .plain = plain};
  }
  return {};
}

// Whether e reads no free variable but `target` (its components), and no bound one: a mask's bracket.
bool readsOnly(const math::Formulas &formulas, ExprId e, const std::string &target) {
  using math::AtSubformula;
  return !math::anySubformula(formulas, e, [&](const math::Formula &f) { // a subformula reading something else
    if (f.op == FormulaOp::variable) {
      return f.bound == 0 && f.name == target ? AtSubformula::notHere : AtSubformula::found;
    }
    const bool reads = f.op == FormulaOp::sum || f.op == FormulaOp::prod || f.op == FormulaOp::lookup ||
                       f.op == FormulaOp::scalar_lookup;
    return reads ? AtSubformula::found : AtSubformula::readArguments;
  });
}

// A plain sum's bound, a's extent + t̄: t = T[b] with every entry at least 0 (t̄ its largest), or a second component
// b (t̄ its extent less 1); none for an entry below 0.
mlir::FailureOr<std::optional<math::PolyId>> plainReach(normalize::Queries &queries, const math::Formulas &formulas,
                                                        ExprId sum, const Shape &shape,
                                                        const std::vector<math::PolyId> &sourceExtents) {
  math::Context &ctx = queries.context();
  const math::Formula &s = math::node(formulas, sum);
  const auto extentOf = [&](ExprId v) {
    const math::Formula &g = math::node(formulas, v);
    return sourceExtents[g.path.empty() ? 0 : g.path.front() - 1];
  };
  if (shape.table) {
    const std::optional<math::Integer> top = construct::offsetTop(shape.table->values);
    if (!top) {
      return std::optional<math::PolyId>();
    }
    return queries.answered(ctx.add(extentOf(shape.table->base), ctx.constant(math::Rational(*top))));
  }
  MARBLE_CHECK(both, queries.answered(ctx.add(extentOf(s.args[0]), extentOf(s.args[1]))));
  return queries.answered(ctx.sub(*both, ctx.constant(math::Rational(1))));
}

} // namespace

std::vector<ExprId> conjuncts(const math::Formulas &formulas, ExprId e) {
  std::vector<ExprId> out;
  llvm::SmallVector<ExprId, 8> waiting{e}; // the factors still to split, the leftmost on top: in order, at any depth
  while (!waiting.empty()) {
    const ExprId next = waiting.pop_back_val();
    const math::Formula &f = math::node(formulas, next);
    if (f.op == FormulaOp::mul || f.op == FormulaOp::logical_and) {
      waiting.append(f.args.rbegin(), f.args.rend());
    } else {
      out.push_back(next);
    }
  }
  return out;
}

std::optional<std::vector<math::Integer>> constantEntries(const math::Context &ctx, std::string_view table,
                                                          std::size_t count) {
  const math::Table *t = math::find_table(ctx, table);
  if (t == nullptr || t->sort != math::Sort::index || t->shape.size() != 1 || t->entries.size() < count) {
    return std::nullopt;
  }
  std::vector<math::Integer> out;
  for (std::size_t u = 0; u < count; ++u) {
    const std::optional<math::Rational> v = ctx.constant_value(t->entries[u]);
    if (!v || v->denominator() != math::Integer(1)) {
      return std::nullopt;
    }
    out.push_back(v->numerator());
  }
  return out;
}

mlir::FailureOr<std::optional<TranslationMap>> translationMap(normalize::Queries &queries, const normalize::Term &comp,
                                                              const normalize::Env &env, bool forward) {
  const math::Formulas &formulas = queries.formulas();
  const std::string &target = forward ? comp.row : comp.col;
  const ShapeType targetShape = forward ? comp.type.getRows() : comp.type.getCols();
  const ShapeType sourceShape = forward ? comp.type.getCols() : comp.type.getRows();
  const std::size_t width = targetShape.getSizes().size();
  TranslationMap out{.image = std::vector<ExprId>(width, ExprId(0)),
                     .mods = std::vector<std::optional<math::PolyId>>(width),
                     .tables = std::vector<std::optional<TableOffset>>(width),
                     .plain = std::vector<bool>(width, false),
                     .masks = {},
                     .target = target,
                     .source = forward ? comp.col : comp.row,
                     .sourceComponents = sourceShape.getSizes().size()};
  const auto none = [] { return std::optional<TranslationMap>(); };
  std::optional<std::vector<math::PolyId>> targetExtents = queries.extents(targetShape);
  std::optional<std::vector<math::PolyId>> sourceExtents = queries.extents(sourceShape);
  if (!targetExtents || !sourceExtents) {
    return mlir::failure();
  }
  // whether a value stays within the target's extent `t` wherever its source is: a map that narrows would drop some
  // (element, corner) pairs before a gather merges the rest, and Z's group sums would no longer cancel
  const auto within = [&](math::PolyId e, math::PolyId t) -> mlir::FailureOr<bool> {
    mlir::FailureOr<math::PolyId> slack = queries.answered(queries.context().sub(t, e));
    return mlir::failed(slack) ? mlir::FailureOr<bool>(mlir::failure()) : queries.decidedNonnegative(comp, env, *slack);
  };
  // the brackets as equations, a tuple equality one a component; a bracket that reads the target alone (and closed
  // values) a mask, and any other one no map
  std::vector<std::pair<ExprId, ExprId>> equations;
  for (const ExprId b : conjuncts(formulas, comp.formula)) {
    const math::Formula &f = math::node(formulas, b);
    const bool eq = f.op == FormulaOp::eq && f.args.size() == 2;
    const math::Formula *l = eq ? &math::node(formulas, f.args[0]) : nullptr;
    const math::Formula *r = eq ? &math::node(formulas, f.args[1]) : nullptr;
    if (eq && l->op == FormulaOp::tuple && r->op == FormulaOp::tuple && l->args.size() == r->args.size()) {
      for (std::size_t i = 0; i < l->args.size(); ++i) {
        equations.emplace_back(l->args[i], r->args[i]);
      }
    } else if (eq && !readsOnly(formulas, b, target)) {
      equations.emplace_back(f.args[0], f.args[1]);
    } else if (readsOnly(formulas, b, target)) {
      out.masks.push_back(b);
    } else {
      return none();
    }
  }
  std::vector<bool> defined(width, false);
  for (const auto &[first, second] : equations) {
    bool used = false;
    for (const auto &[side, other] : {std::pair{first, second}, std::pair{second, first}}) {
      const math::Formula &v = math::node(formulas, side);
      if (used || v.op != FormulaOp::variable || v.bound != 0 || v.name != target) {
        continue;
      }
      Shape shape = translation(queries.context(), formulas, other, out.source, *sourceExtents);
      if (!shape.valid) {
        continue;
      }
      const std::size_t k = v.path.empty() ? 0 : v.path.front() - 1;
      if (k >= width || defined[k] || (v.path.empty() && width != 1)) {
        return none();
      }
      if (const math::Formula &g = math::node(formulas, other); g.op == FormulaOp::mod) { // M closed, as a size
        mlir::FailureOr<std::vector<math::Axis>> reads = queries.reads(comp, env, g.args[1]);
        const auto scope = queries.scopeOf(comp, env);
        if (mlir::failed(reads) || mlir::failed(scope)) {
          return mlir::failure();
        }
        if (!reads->empty()) {
          return none();
        }
        mlir::FailureOr<math::PolyId> m =
            queries.answered(math::canonical(queries.context(), queries.formulas(), g.args[1], *scope));
        MARBLE_CHECK_OK(m);
        out.mods[k] = *m;
      }
      const math::Formula &bareSide = math::node(formulas, other);
      std::optional<math::PolyId> bound =
          out.mods[k] ? out.mods[k]
          : bareSide.op == FormulaOp::variable
              ? std::optional((*sourceExtents)[bareSide.path.empty() ? 0 : bareSide.path.front() - 1])
              : std::nullopt;
      if (shape.plain) { // a + t, t in [0, t̄]: below a's extent + t̄
        mlir::FailureOr<std::optional<math::PolyId>> reach =
            plainReach(queries, formulas, other, shape, *sourceExtents);
        MARBLE_CHECK_OK(reach);
        if (!reach->has_value()) {
          return none();
        }
        bound = **reach;
        out.plain[k] = true;
      }
      MARBLE_CHECK(fits, bound ? within(*bound, (*targetExtents)[k]) : mlir::FailureOr<bool>(false));
      if (!*fits) {
        return none(); // the map is not total: it narrows
      }
      defined[k] = true;
      out.tables[k] = std::move(shape.table);
      out.image[k] = other;
      used = true;
    }
    if (!used) {
      return none();
    }
  }
  return std::ranges::all_of(defined, [](bool d) { return d; }) ? std::optional(std::move(out)) : none();
}

bool isIdentity(const math::Formulas &formulas, const TranslationMap &m) {
  if (!m.masks.empty()) {
    return false; // a masked identity is a diagonal of 0s and 1s
  }
  for (std::size_t k = 0; k < m.image.size(); ++k) {
    const math::Formula &g = math::node(formulas, m.image[k]);
    const bool own = g.op == FormulaOp::variable && (g.path.empty() ? m.image.size() == 1 : g.path.front() == k + 1);
    if (!own || m.sourceComponents != m.image.size()) {
      return false;
    }
  }
  return true;
}

std::optional<std::vector<Affine>> applyMaps(const math::Formulas &formulas, std::span<const TranslationMap> parts,
                                             const std::vector<Affine> &source) {
  std::vector<Affine> out;
  std::size_t at = 0;
  // a bare component's form: the whole variable where the source has one component, else its path's
  const auto component = [&](ExprId e, std::size_t base) -> const Affine & {
    const math::Formula &g = math::node(formulas, e);
    return source[base + (g.path.empty() ? 0 : g.path.front() - 1)];
  };
  for (const TranslationMap &m : parts) {
    if (at + m.sourceComponents > source.size()) {
      return std::nullopt;
    }
    for (std::size_t k = 0; k < m.image.size(); ++k) {
      const math::Formula &g = math::node(formulas, m.image[k]);
      if (g.op != FormulaOp::mod && !m.plain[k]) {
        out.push_back(component(m.image[k], at));
        continue;
      }
      if (const std::optional<TableOffset> &t = m.tables[k]) { // a + T[b] at the corner b names
        const Affine &a = component(t->base, at);
        const Affine &z = source[at + t->index];
        const bool corner = !z.mod && std::ranges::all_of(z.cell, [](const math::Integer &c) { return c.is_zero(); });
        const std::optional<std::uint64_t> u = z.offset.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
        if (!corner || !u || *u >= t->values.size() || (a.mod && a.mod != m.mods[k])) {
          return std::nullopt; // b not a corner's constant, or under a modulus
        }
        out.push_back(Affine{.cell = a.cell, .offset = a.offset + t->values[*u], .mod = m.mods[k]});
        continue;
      }
      const math::Formula &sum = m.plain[k] ? g : math::node(formulas, g.args[0]);
      const Affine &a = component(sum.args[0], at);
      const Affine &b = component(sum.args[1], at);
      if ((a.mod && a.mod != m.mods[k]) || (b.mod && b.mod != m.mods[k])) {
        return std::nullopt; // under two moduli
      }
      Affine c{.cell = a.cell, .offset = a.offset + b.offset, .mod = m.mods[k]};
      for (std::size_t e = 0; e < c.cell.size(); ++e) {
        c.cell[e] += b.cell[e];
      }
      out.push_back(std::move(c));
    }
    at += m.sourceComponents;
  }
  return at == source.size() ? std::optional(std::move(out)) : std::nullopt;
}

std::vector<math::CellIndex> cellOf(const std::vector<std::vector<Affine>> &forms) {
  std::vector<math::CellIndex> out;
  for (const std::vector<Affine> &v : forms) {
    math::CellIndex row;
    for (const Affine &a : v) {
      (std::ranges::any_of(a.cell, [](const math::Integer &c) { return !c.is_zero(); }) ? row.corner : row.type)
          .push_back(a.offset);
    }
    out.push_back(std::move(row));
  }
  return out;
}

std::optional<std::optional<std::size_t>> carriedComponent(const Affine &a) {
  std::optional<std::size_t> one;
  for (std::size_t e = 0; e < a.cell.size(); ++e) {
    if (a.cell[e].is_zero()) {
      continue;
    }
    if (one || a.cell[e] != math::Integer(1)) {
      return std::nullopt;
    }
    one = e;
  }
  return one;
}

std::optional<FormPath> pathThrough(const math::Formulas &formulas, std::size_t d,
                                    std::span<const math::Integer> corner,
                                    std::span<const std::vector<TranslationMap>> maps, bool reversed) {
  std::vector<Affine> v;
  for (std::size_t e = 0; e < d; ++e) {
    std::vector<math::Integer> unit(d, math::Integer(0));
    unit[e] = math::Integer(1);
    v.push_back(Affine{.cell = std::move(unit), .offset = math::Integer(0), .mod = std::nullopt});
  }
  for (const math::Integer &z : corner) {
    v.push_back(Affine{.cell = std::vector<math::Integer>(d, math::Integer(0)), .offset = z, .mod = std::nullopt});
  }
  FormPath path;
  for (std::size_t k = 0; k < maps.size(); ++k) {
    const std::vector<TranslationMap> &f = maps[reversed ? maps.size() - 1 - k : k];
    std::optional<std::vector<Affine>> next = applyMaps(formulas, f, v);
    if (!next) {
      return std::nullopt;
    }
    v = *std::move(next);
    std::span<const Affine> rest(v);
    for (const TranslationMap &m : f) { // a ⊗ part's masks read its own components of the target
      if (!m.masks.empty()) {
        const std::span<const Affine> own = rest.first(m.image.size());
        path.masks.push_back(MaskedForms{.map = &m, .at = {own.begin(), own.end()}});
      }
      rest = rest.subspan(m.image.size());
    }
  }
  path.end = std::move(v);
  return path;
}

std::optional<std::vector<std::vector<std::pair<std::size_t, std::size_t>>>>
cornerPairsMeetingAtOneEntry(normalize::Queries &queries, const AssemblyPattern &pattern) {
  using Groups = std::vector<std::vector<std::pair<std::size_t, std::size_t>>>;
  math::Context &ctx = queries.context();
  const std::vector<math::PolyId> &cells = pattern.cells;
  const std::size_t d = cells.size();
  const std::size_t n = pattern.corners.size();
  std::vector<std::vector<Affine>> rows;
  std::vector<std::vector<Affine>> cols;
  for (std::size_t i = 0; i < n; ++i) {
    rows.push_back(pattern.rows[i].end);
    cols.push_back(pattern.cols[i].end);
  }
  const auto carried = [&](const Affine &form) -> std::optional<std::optional<std::size_t>> {
    const std::optional<std::optional<std::size_t>> one = carriedComponent(form);
    if (one && *one && form.mod) {
      const std::optional<math::PolyId> diff = queries.answered(ctx.sub(*form.mod, cells[**one]));
      const std::optional<math::Rational> v = diff ? ctx.constant_value(*diff) : std::nullopt;
      if (!v || !v->is_zero()) {
        return std::nullopt; // a modulus that is not the component's extent
      }
    }
    return one;
  };
  const auto structure = [&](const std::vector<Affine> &v) -> std::optional<std::vector<std::optional<std::size_t>>> {
    std::vector<std::optional<std::size_t>> out;
    for (const Affine &a : v) {
      std::optional<std::optional<std::size_t>> one = carried(a);
      if (!one) {
        return std::nullopt;
      }
      out.push_back(*one);
    }
    return out;
  };
  const std::optional<std::vector<std::optional<std::size_t>>> rowCarry = structure(rows.front());
  const std::optional<std::vector<std::optional<std::size_t>>> colCarry = structure(cols.front());
  if (!rowCarry || !colCarry) {
    return std::nullopt;
  }
  const auto sameStructure = [&](const std::vector<std::vector<Affine>> &all) {
    return std::ranges::all_of(all, [&](const std::vector<Affine> &v) {
      return v.size() == all.front().size() &&
             std::ranges::equal(v, all.front(), [](const Affine &a, const Affine &b) { return a.cell == b.cell; });
    });
  };
  std::vector<std::optional<std::size_t>> firstRow(d);
  std::vector<std::optional<std::size_t>> firstCol(d);
  for (std::size_t t = 0; t < rowCarry->size(); ++t) {
    if (const std::optional<std::size_t> e = (*rowCarry)[t]; e && !firstRow[*e]) {
      firstRow[*e] = t;
    }
  }
  for (std::size_t t = 0; t < colCarry->size(); ++t) {
    if (const std::optional<std::size_t> e = (*colCarry)[t]; e && !firstCol[*e]) {
      firstCol[*e] = t;
    }
  }
  if (!sameStructure(rows) || !sameStructure(cols) ||
      !std::ranges::all_of(firstRow, [](const auto &t) { return t.has_value(); }) ||
      !std::ranges::all_of(firstCol, [](const auto &t) { return t.has_value(); })) {
    return std::nullopt;
  }
  // (i, j)'s signature: each row form's offset less the first column form's on its component (its own where it
  // carries none), each column form's likewise against the first row form's
  std::map<std::vector<math::Integer>, std::vector<std::pair<std::size_t, std::size_t>>> meet;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      std::vector<math::Integer> key;
      for (std::size_t t = 0; t < rows[i].size(); ++t) {
        const std::optional<std::size_t> e = (*rowCarry)[t];
        key.push_back(e ? rows[i][t].offset - cols[j][*firstCol[*e]].offset : rows[i][t].offset);
      }
      for (std::size_t t = 0; t < cols[j].size(); ++t) {
        const std::optional<std::size_t> e = (*colCarry)[t];
        key.push_back(e ? rows[i][*firstRow[*e]].offset - cols[j][t].offset : cols[j][t].offset);
      }
      meet[key].emplace_back(i, j);
    }
  }
  Groups out;
  out.reserve(meet.size());
  for (auto &[key, group] : meet) {
    out.push_back(std::move(group));
  }
  return out;
}

LeastNormSummand leastNormSummandWithZeroSums(const math::Context &ctx, const AssemblyPattern &pattern,
                                              std::vector<std::vector<std::pair<std::size_t, std::size_t>>> groups,
                                              std::vector<math::Rational> moduli) {
  std::vector<std::vector<Affine>> rows;
  std::vector<std::vector<Affine>> cols;
  for (std::size_t i = 0; i < pattern.corners.size(); ++i) {
    rows.push_back(pattern.rows[i].end);
    cols.push_back(pattern.cols[i].end);
  }
  math::ZeroSummandProblem problem{
      .block = pattern.block, .moduli = std::move(moduli), .groups = std::move(groups), .cell = cellOf(rows)};
  if (problem.cell != cellOf(cols)) {
    problem.cell.clear(); // the two sides' cells differ: no parity basis of both
  }
  LeastNormSummand out;
  std::expected<math::ZeroSummand, math::Error> zero = math::zero_summand(ctx, problem);
  if (zero.has_value()) {
    out.summand = *std::move(zero);
    return out;
  }
  out.refused = zero.error();
  if (problem.moduli.size() > 1) { // a select over the phases is still made at Z = 0
    std::expected<math::Rational, math::Error> plain = math::plain_bound(ctx, problem.block, problem.moduli);
    if (plain.has_value()) {
      const std::size_t n = pattern.corners.size();
      out.summand = math::ZeroSummand{.z = std::vector(n, std::vector<math::Rational>(n, math::Rational(0))),
                                      .bound = *std::move(plain)};
    }
  }
  return out;
}

} // namespace marble::select
