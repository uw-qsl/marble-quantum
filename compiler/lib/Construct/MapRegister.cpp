// Prices the register a map step adds: for each value of the register's component, the addend the adder takes. Under
// a modulus each addend is reduced by an exact expression that holds at every size, not at one sampled size.

#include "marble/Support/Check.h"
#include <ranges>

#include "Construct/MapPricer.h"
#include "Construct/Registers.h"
#include "marble/math/Rewrite.h"

namespace marble::construct {

using math::PolyId;
using math::XId;

namespace {

// The extent of the register's component as a polynomial (a column component's or the family's); nullopt where the
// family or the component is not found.
mlir::FailureOr<std::optional<PolyId>> extentOf(const Pricer &p, const Operand &op) {
  ShapeType shape = p.comp().type.getCols();
  if (op.family) {
    const auto found = std::ranges::find_if(std::views::reverse(p.env()),
                                            [&](const normalize::Family &f) { return f.name == op.name; });
    if (found == p.env().rend()) {
      return std::optional<PolyId>();
    }
    shape = found->shape;
  }
  std::optional<std::vector<PolyId>> extents = p.cx().queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  return op.component < extents->size() ? std::optional((*extents)[op.component]) : std::nullopt;
}

// The register's function at each value u in [0, extent): a table's leading entries, or the formula evaluated at u.
// Only a numeric extent can be enumerated, so a parametric one gives nullopt, as does a table that is not a one-axis
// index table covering the extent.
mlir::FailureOr<std::optional<std::vector<PolyId>>> valuesOf(Pricer &p, const Operand &op, PolyId extent) {
  using Out = std::optional<std::vector<PolyId>>;
  const math::Context &ctx = p.cx().queries.context();
  const std::optional<math::Rational> count = ctx.constant_value(extent);
  const std::optional<std::uint64_t> values =
      count && count->denominator() == math::Integer(1)
          ? count->numerator().as_natural_at_most(std::numeric_limits<std::int64_t>::max()) // int64 indices (below)
          : std::nullopt;
  if (!count || count->denominator() != math::Integer(1) || count->sign() <= 0 ||
      !p.cx().permits(values.has_value(), "map register", select::UnfinishedReason::numberLimit)) {
    return Out();
  }
  math::Formulas &fs = p.cx().queries.formulas();
  const math::Formula &read = math::node(fs, *op.read);
  std::vector<PolyId> out;
  if (read.op == math::FormulaOp::lookup) {
    const math::Table *table = math::find_table(ctx, read.name);
    if (table == nullptr || table->sort != math::Sort::index || table->shape.size() != 1 ||
        table->entries.size() < *values) {
      return Out();
    }
    const std::optional<math::Rational> domain = ctx.constant_value(table->shape[0]);
    if (!domain || domain->numerator() < count->numerator()) {
      return Out(); // the table's domain must cover the register's values
    }
    out.assign(table->entries.begin(), table->entries.begin() + static_cast<std::ptrdiff_t>(*values));
    return std::optional(std::move(out));
  }
  const math::Formula &at = math::node(fs, op.term);
  for (std::uint64_t u = 0; u < *values; ++u) {
    MARBLE_CHECK(image, p.cx().build.integer(static_cast<std::int64_t>(u)));
    const std::vector<math::Substitution> by{math::Substitution{.name = at.name, .path = at.path, .image = *image}};
    std::optional<math::ExprId> value =
        p.cx().queries.answered(math::substitute(fs, *op.read, by, p.cx().queries.dialect().getBudget()));
    std::optional<PolyId> canonical = value ? p.canonical(*value) : std::optional<PolyId>();
    if (!canonical) {
      return mlir::failure();
    }
    out.push_back(*canonical);
  }
  return std::optional(std::move(out));
}

} // namespace

mlir::FailureOr<std::optional<XId>> residue(Pricer &p, PolyId e, PolyId modulus) {
  math::Context &ctx = p.cx().queries.context();
  math::ExactExprs &x = p.cx().exact;
  std::optional<PolyId> twice = p.cx().queries.answered(ctx.mul(ctx.constant(math::Rational(2)), modulus));
  if (!twice) {
    return mlir::failure();
  }
  std::optional<PolyId> low = p.cx().queries.answered(ctx.add(e, *twice));  // e + 2M
  std::optional<PolyId> high = p.cx().queries.answered(ctx.sub(*twice, e)); // 2M − e
  if (!low || !high) {
    return mlir::failure();
  }
  std::optional<PolyId> inside = p.cx().queries.answered(ctx.sub(*high, ctx.constant(math::Rational(1))));
  if (!inside) {
    return mlir::failure();
  }
  std::optional<bool> from = p.natural(*low);
  std::optional<bool> below = p.natural(*inside);
  if (!from || !below) {
    return mlir::failure();
  }
  if (!*from || !*below) {
    return std::optional<XId>();
  }
  const XId one = x.number(math::Rational(1));
  const XId xe = x.size(e);
  const XId xm = x.size(modulus);
  const XId past = x.positive(x.add(x.sub(xe, xm), one)); // [e ≥ M]
  const XId under = x.positive(x.neg(xe));                // [e < 0]
  const XId lower = x.positive(x.sub(x.neg(xe), xm));     // [e < −M]
  return std::optional(x.sub(xe, x.mul(xm, x.sub(past, x.add(under, lower)))));
}

mlir::FailureOr<std::optional<PricedRegister>> pricedRegister(Pricer &p, const Step &step, std::vector<XId> &widths) {
  using Out = std::optional<PricedRegister>;
  math::ExactExprs &x = p.cx().exact;
  math::Context &ctx = p.cx().queries.context();
  const Operand &op = *step.reg;
  if (step.kind == StepKind::exclusive && op.read) {
    return Out(); // y ⊕ R is CNOTs, which copy a plain register, not a function of one
  }
  std::optional<std::optional<PolyId>> extent = extentOf(p, op);
  if (!extent) {
    return mlir::failure();
  }
  if (!extent->has_value()) {
    return Out();
  }
  PricedRegister out{.operand = {.operand = op,
                                 .extent = x.size(**extent),
                                 .width = x.width(x.size(**extent)),
                                 .bits = x.number(math::Rational(0)),
                                 .lookup = std::nullopt},
                     .addends = {},
                     .exponent = std::nullopt};
  std::optional<PolyId> modulus;
  if (step.kind == StepKind::modular) {
    std::optional<PolyId> m = p.canonical(*step.modulus);
    if (!m) {
      return mlir::failure();
    }
    // Modulo a power of 2 the adder just drops the carry out of the low m bits. Any other M uses the modular register
    // adder on the low w(M) bits, which needs a plain register already in [0, M) or a function's values each reduced
    // into [0, M); at a size where M happens to be a power of 2 it is the same adder.
    out.exponent = powerOf2(x, ctx, *m);
    if (!out.exponent) {
      out.exponent = x.width(x.size(*m));
      if (!op.read) {
        std::optional<bool> below = p.atLeast(*m, **extent);
        if (!below) {
          return mlir::failure();
        }
        if (!*below) {
          return Out();
        }
        widths.push_back(out.operand.width);
        return std::optional(std::move(out));
      }
      out.operand.modular = true;
    }
    modulus = *m;
  }
  if (!op.read) {
    widths.push_back(out.operand.width);
    return std::optional(std::move(out));
  }
  mlir::FailureOr<std::optional<std::vector<PolyId>>> values = valuesOf(p, op, **extent);
  if (mlir::failed(values) || !values->has_value()) {
    return mlir::failed(values) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
  }
  for (const PolyId raw : **values) {
    std::optional<PolyId> entry = op.negative ? p.cx().queries.answered(ctx.neg(raw)) : mlir::FailureOr<PolyId>(raw);
    std::optional<PolyId> minus = entry ? mlir::FailureOr<PolyId>(p.cx().queries.answered(ctx.neg(*entry)))
                                        : mlir::FailureOr<PolyId>(mlir::failure());
    if (!entry || !minus) {
      return mlir::failure();
    }
    if (modulus.has_value()) { // the entry mod M
      std::optional<std::optional<XId>> value = residue(p, *entry, *modulus);
      if (!value) {
        return mlir::failure();
      }
      if (!value->has_value()) {
        return Out();
      }
      out.addends.push_back({.magnitude = **value, .negative = false});
      continue;
    }
    std::optional<bool> nonnegative = p.natural(*entry);
    std::optional<bool> nonpositive = p.natural(*minus);
    if (!nonnegative || !nonpositive) {
      return mlir::failure();
    }
    if (!*nonnegative && !*nonpositive) {
      return Out(); // the entry's sign is not decided
    }
    const bool negative = !*nonnegative;
    widths.push_back(p.bits(x.add(x.size(negative ? *minus : *entry), x.number(math::Rational(1)))));
    out.addends.push_back({.magnitude = x.size(negative ? *minus : *entry), .negative = negative});
  }
  return std::optional(std::move(out));
}

} // namespace marble::construct
