#include "PyPoly.h"

#include "marble/math/Sorting.h"
#include <algorithm>
#include <string>

namespace marble::bindings {

using math::Context;
using math::PolyId;

Context &context_of(nb::handle owner) { return nb::cast<Context &>(owner); }

Poly wrap(nb::handle owner, PolyId id) {
  Context &ctx = context_of(owner);
  check_internal(ctx);
  return Poly{.owner = nb::borrow(owner), .ctx = &ctx, .id = id};
}

nb::object wrapped(nb::handle owner, std::expected<PolyId, math::Error> value) {
  return result(std::move(value), [&](PolyId id) { return nb::cast(wrap(owner, id)); });
}

PolyId operand_of(Context &ctx, nb::handle other) {
  if (nb::isinstance<Poly>(other)) {
    return own(ctx, nb::cast<const Poly &>(other));
  }
  return ctx.constant(to_rational(other));
}

std::vector<PolyId> operands_of(Context &ctx, const std::vector<nb::object> &items) {
  std::vector<PolyId> out;
  out.reserve(items.size());
  for (const nb::object &item : items) {
    out.push_back(operand_of(ctx, item));
  }
  return out;
}

// {name: [extent, ...]} as a Scope. Variables are sorted by name so equal dicts give one scope, and one memo of
// canonical forms.
math::Scope scope_of(Context &ctx, const nb::handle scope) {
  if (scope.is_none()) {
    return math::Scope();
  }
  if (!nb::isinstance<nb::dict>(scope)) {
    throw nb::type_error("a scope is a dict from a variable's name to the extents of its axes");
  }
  std::vector<math::Scope::Variable> variables;
  for (const auto [name, extents] : nb::borrow<nb::dict>(scope)) {
    if (!nb::isinstance<nb::str>(name)) {
      throw nb::type_error("a scope's variable is named by a str");
    }
    std::vector<math::PolyId> ids;
    for (const nb::handle extent : extents) {
      ids.push_back(operand_of(ctx, extent));
    }
    variables.push_back({.name = nb::cast<std::string>(name), .extents = std::move(ids)});
  }
  marble::sort(variables, {}, &math::Scope::Variable::name);
  return math::Scope(std::move(variables));
}

PolyId own(const Context &ctx, const Poly &p) {
  if (p.ctx != &ctx) {
    throw nb::value_error("this polynomial belongs to another Context");
  }
  return p.id;
}

math::SymbolId symbol_of(const Poly &p) {
  const std::optional<math::SymbolId> symbol = p.ctx->as_symbol(p.id);
  if (!symbol.has_value()) {
    throw nb::value_error(("expected one symbol, not " + p.ctx->text(p.id)).c_str());
  }
  return *symbol;
}

math::OpaqueOp op_named(std::string_view name) {
  const std::optional<math::OpaqueOp> op = math::opaque_op(name);
  if (!op.has_value()) {
    throw nb::value_error(("unknown operation '" + std::string(name) + "'").c_str());
  }
  return *op;
}

} // namespace marble::bindings
