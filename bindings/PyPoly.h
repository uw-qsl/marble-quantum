#pragma once

// A Python Poly: a value of a Context, holding the Python Context alive; and the conversions of
// operands that the binding of Context and Poly share.

#include <string_view>
#include <vector>

#include "Convert.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::bindings {

struct Poly {
  nb::object owner;             // the Python Context, kept alive by this reference
  math::Context *ctx = nullptr; // owner's C++ object, not owned
  math::PolyId id;
};

math::Context &context_of(nb::handle owner);
// `id` as a Python Poly of `owner`; raises if an earlier operation broke an invariant.
Poly wrap(nb::handle owner, math::PolyId id);
// The value as a Poly, or the error as error_value gives it.
nb::object wrapped(nb::handle owner, std::expected<math::PolyId, math::Error> value);
// An operand of an operation of ctx: a Poly of ctx, an int or a Fraction.
math::PolyId operand_of(math::Context &ctx, nb::handle other);
std::vector<math::PolyId> operands_of(math::Context &ctx, const std::vector<nb::object> &items);
// {name: [extent, ...]} as a Scope, its variables by name (None: the empty scope).
math::Scope scope_of(math::Context &ctx, nb::handle scope);
// The id of a Poly that must belong to `ctx`.
math::PolyId own(const math::Context &ctx, const Poly &p);
// The symbol a one-symbol Poly is.
math::SymbolId symbol_of(const Poly &p);
math::OpaqueOp op_named(std::string_view name);

} // namespace marble::bindings
