// The gather's match (Gather.h). The forms: comp's
// formula the conjunction of D equations, the d-th of the narrow variable's component d (bare; the variable itself
// where D = 1) and the wide one's j.d + t_d, or (j.d + t_d) mod M_d with M_d closed, t_d the wide variable's last
// component z, on a parameter-free range c, or T_d[z] for an index table of constant entries. Side conditions, decided
// on the domain: modular, the narrow extent and e_d's both M_d, and M_d ≥ c for a z offset (each 2^b < c then is < M_d)
// or every entry in [0, M_d) for a table; plain (free boundaries, every dimension), each offset t_d in [0, t̄_d] (t̄_d =
// c − 1 for z, a table's largest entry, its entries at least 0), the narrow extent R_d ≥ m_d + t̄_d forward (every sum
// is a row), any R_d for the mirror (its flags catch e_d outside [0, m_d)).

#include "Construct/Arithmetic.h"
#include "Construct/Gather.h"
#include "Construct/Registers.h"
#include "Select/Assembly.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"

namespace marble::construct {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using math::PolyId;
using math::Rational;

// What one bracket says about its dimension.
struct Reading {
  std::size_t dim = 0;
  std::optional<ExprId> modulus;
  std::optional<std::string> table; // T of T[z], none for z itself
};

bool component(const math::Formulas &formulas, ExprId e, const std::string &name, std::uint32_t k) {
  const math::Formula &f = math::node(formulas, e);
  return f.op == FormulaOp::variable && f.bound == 0 && f.name == name && f.path == std::vector<std::uint32_t>{k};
}

// `v` the narrow variable's component d (0-based), bare where it has one component.
std::optional<std::size_t> narrowComponent(const math::Formulas &formulas, ExprId v, const std::string &name,
                                           std::size_t dims) {
  const math::Formula &f = math::node(formulas, v);
  if (f.op != FormulaOp::variable || f.bound != 0 || f.name != name || f.path.size() > 1 ||
      (f.path.empty() && dims != 1)) {
    return std::nullopt;
  }
  const std::size_t d = f.path.empty() ? 0 : f.path.front() - 1;
  return d < dims ? std::optional(d) : std::nullopt;
}

// (j.d + t) mod M or j.d + t, t = j.z or T[j.z], either order, of dimension d; z the wide variable's component D + 1.
std::optional<Reading> sumOf(const math::Formulas &formulas, ExprId e, const std::string &wide, std::size_t d,
                             std::size_t dims) {
  Reading out{.dim = d, .modulus = std::nullopt, .table = std::nullopt};
  const math::Formula *f = &math::node(formulas, e);
  if (f->op == FormulaOp::mod) {
    out.modulus = f->args[1];
    f = &math::node(formulas, f->args[0]);
  }
  if (f->op != FormulaOp::add || f->args.size() != 2) {
    return std::nullopt;
  }
  const auto z = static_cast<std::uint32_t>(dims + 1);
  for (const std::size_t first : {0U, 1U}) {
    const ExprId t = f->args[1 - first];
    if (!component(formulas, f->args[first], wide, static_cast<std::uint32_t>(d + 1))) {
      continue;
    }
    if (component(formulas, t, wide, z)) {
      return out;
    }
    const math::Formula &lookup = math::node(formulas, t);
    if (lookup.op == FormulaOp::lookup && lookup.args.size() == 1 && component(formulas, lookup.args[0], wide, z)) {
      out.table = lookup.name;
      return out;
    }
  }
  return std::nullopt;
}

// Each conjunct an equation of the narrow variable's component, every dimension once; nullopt for anything else.
std::optional<std::vector<Reading>> readDims(const math::Formulas &formulas, const normalize::Term &comp, bool mirror,
                                             std::size_t dims) {
  const std::string &narrow = mirror ? comp.col : comp.row;
  const std::string &wide = mirror ? comp.row : comp.col;
  std::vector<std::optional<Reading>> found(dims);
  const std::vector<ExprId> brackets = select::conjuncts(formulas, comp.formula);
  for (const ExprId b : brackets) {
    const math::Formula &f = math::node(formulas, b);
    if (f.op != FormulaOp::eq || f.args.size() != 2) {
      return std::nullopt;
    }
    bool used = false;
    for (const auto &[side, other] : {std::pair{f.args[0], f.args[1]}, std::pair{f.args[1], f.args[0]}}) {
      const std::optional<std::size_t> d = used ? std::nullopt : narrowComponent(formulas, side, narrow, dims);
      std::optional<Reading> r = d ? sumOf(formulas, other, wide, *d, dims) : std::nullopt;
      if (!r || found[*d]) {
        continue;
      }
      found[*d] = std::move(r);
      used = true;
    }
    if (!used) {
      return std::nullopt;
    }
  }
  std::vector<Reading> out;
  for (std::optional<Reading> &r : found) {
    if (!r) {
      return std::nullopt;
    }
    out.push_back(*std::move(r));
  }
  return out;
}

} // namespace

mlir::FailureOr<std::optional<marble::declaration::IndependentOffsets>>
readIndependentOffsets(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env) {
  const auto none = [] { return std::optional<marble::declaration::IndependentOffsets>(); };
  math::Formulas &formulas = cx.queries.formulas();
  math::Context &ctx = cx.queries.context();
  std::optional<std::vector<Reading>> readings;
  bool mirror = false;
  for (const bool m : {false, true}) {
    const std::size_t dims = (m ? comp.type.getCols() : comp.type.getRows()).getSizes().size();
    if (!readings && dims >= 1 && (m ? comp.type.getRows() : comp.type.getCols()).getSizes().size() == dims + 1) {
      readings = readDims(formulas, comp, m, dims);
      mirror = m;
    }
  }
  if (!readings) {
    return none();
  }
  marble::declaration::OffsetCoordinates data;
  data.mirror = mirror;
  data.wide = mirror ? comp.type.getRows() : comp.type.getCols();
  data.narrow = mirror ? comp.type.getCols() : comp.type.getRows();
  std::optional<std::vector<PolyId>> wide = cx.queries.extents(data.wide);
  std::optional<std::vector<PolyId>> narrow = cx.queries.extents(data.narrow);
  if (!wide || !narrow) {
    return mlir::failure();
  }
  const std::size_t dims = readings->size();
  const std::optional<Rational> count = ctx.constant_value(wide->back());
  const std::optional<std::uint64_t> c =
      count && count->denominator() == Integer(1)
          ? count->numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max())
          : std::nullopt;
  if (!count || count->denominator() != Integer(1) || count->sign() <= 0 ||
      !cx.permits(c.has_value(), "gather", select::UnfinishedReason::numberLimit)) {
    return none(); // (e, z) with z parameter-free, to x
  }
  data.modular = readings->front().modulus.has_value();
  for (const Reading &r : *readings) {
    if (r.modulus.has_value() != data.modular) {
      return none(); // all modular, or all plain
    }
  }
  // p ≥ 0 on the domain, p = a − b
  const auto atLeast = [&](PolyId a, PolyId b) -> mlir::FailureOr<bool> {
    std::optional<PolyId> d = cx.queries.answered(ctx.sub(a, b));
    if (!d) {
      return mlir::failure();
    }
    return cx.queries.decidedNonnegative(comp, env, *d);
  };
  math::ExactExprs &x = cx.exact;
  const PolyId one = ctx.constant(Rational(1));
  for (std::size_t d = 0; d < dims; ++d) {
    const Reading &r = (*readings)[d];
    marble::declaration::OffsetCoordinate dim{
        .tabled = r.table.has_value(), .offsets = {}, .modulus = x.number(Rational(0)), .width = {}};
    if (r.table) {
      std::optional<std::vector<Integer>> entries = select::constantEntries(ctx, *r.table, *c);
      if (!entries) {
        return none();
      }
      dim.offsets = *std::move(entries);
    }
    if (data.modular) {
      const auto scope = cx.queries.scopeOf(comp, env);
      std::optional<std::vector<math::Axis>> reads = cx.queries.reads(comp, env, *r.modulus);
      if (mlir::failed(scope) || !reads) {
        return mlir::failure();
      }
      std::optional<PolyId> modulus = cx.queries.answered(math::canonical(ctx, formulas, *r.modulus, *scope));
      if (!modulus) {
        return mlir::failure();
      }
      std::vector<std::pair<PolyId, PolyId>> holds{
          {*modulus, (*narrow)[d]}, {(*narrow)[d], *modulus}, {*modulus, (*wide)[d]}, {(*wide)[d], *modulus}};
      if (!r.table) {
        holds.emplace_back(*modulus, wide->back());
      }
      if (r.table) { // 0 ≤ T[u] < M
        const std::optional<Integer> top = offsetTop(dim.offsets);
        if (!top) {
          return none();
        }
        holds.emplace_back(*modulus, ctx.constant(Rational(*top + Integer(1))));
      }
      for (const auto &[a, b] : holds) {
        MARBLE_CHECK(ok, atLeast(a, b));
        if (!reads->empty() || !*ok) {
          return none(); // M closed, the narrow extent and e's both M, M ≥ c (or the entries below M)
        }
      }
      dim.modulus = x.size(*modulus);
      dim.width = x.width(dim.modulus);
    } else {
      const PolyId m = (*wide)[d];
      const PolyId rows = (*narrow)[d];
      // t̄_d: c − 1 for z, a table's largest entry
      std::optional<PolyId> most;
      if (r.table) {
        const std::optional<Integer> top = offsetTop(dim.offsets);
        if (!top) {
          return none();
        }
        most = ctx.constant(Rational(*top));
      } else {
        most = cx.queries.answered(ctx.sub(wide->back(), one));
        if (!most) {
          return mlir::failure();
        }
      }
      std::optional<PolyId> reach = cx.queries.answered(ctx.add(m, *most)); // m_d + t̄_d
      if (!reach) {
        return mlir::failure();
      }
      if (!data.mirror) { // every sum a row: R_d ≥ m_d + t̄_d
        MARBLE_CHECK(fits, atLeast(rows, *reach));
        if (!*fits) {
          return none();
        }
        dim.width = x.width(x.size(rows));
      } else { // x_d − t_d in [−t̄_d, R_d): a value below 0 wraps to 2^W − t̄_d ≥ m_d, past every e_d
        dim.width = x.max(x.width(x.size(rows)), x.width(x.add(x.size(*reach), x.number(Rational(1)))));
      }
    }
    data.dims.push_back(std::move(dim));
  }
  data.rowFlag = data.mirror && !data.modular;
  return std::optional(marble::declaration::IndependentOffsets{
      .data = std::move(data), .wide = *std::move(wide), .narrow = *std::move(narrow)});
}

} // namespace marble::construct
