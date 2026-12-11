#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::math {

// Evaluation at one fixed point of the scope modulo a prime. Equal canonical forms with available
// evaluations give the same value. An equal residue still needs an exact equality check.
std::expected<std::optional<std::uint64_t>, Error> value_at_scope_point(Context &ctx, Formulas &formulas, ExprId e,
                                                                        const Scope &scope = {});

} // namespace marble::math
