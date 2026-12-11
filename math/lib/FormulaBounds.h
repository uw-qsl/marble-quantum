#pragma once

// Bounds what a formula's canonical form would build, before building it (FormulaBounds.cpp). A refusal ends the
// compilation (Metered.h), so as_powers makes a canonical form only where none of the limits it refuses at can be
// reached. Not installed.

#include <cstdint>

#include "marble/math/Budget.h"
#include "marble/math/Formula.h"

namespace marble::math::detail {

// Whether e's canonical form has, at every node, at most min(nodes, budget.value_size) terms, numbers of at most
// min(64 nodes, budget.number_bits) bits (64: a text node's word, Budget.h), monomials within the store's exponent and
// symbols within its depth. An upper bound read off the formula in one pass, each node once: a sound "no", a possible
// "yes".
bool canonical_within(const Formulas &formulas, ExprId e, SaturatingCount nodes, const Budget &budget);

} // namespace marble::math::detail
