#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "marble/math/Context.h"

namespace marble::math {

// Whether left - right + offset stays nonnegative or strictly negative over the domain's box.
// An undecided comparison can still use the general sign decider. The operand forms and their
// values at the minima are reused without constructing a new polynomial for each comparison.
std::expected<std::optional<bool>, Error> affine_difference_nonnegative(Context &context, PolyId left, PolyId right,
                                                                        std::int64_t offset);

} // namespace marble::math
