#pragma once

#include "marble/math/Context.h"

#include <optional>

namespace marble::math {

// e where p is exactly 2^e: the one monomial c·(2^f)^t of an index polynomial, c = 2^k (k an integer, so 2^(n − 1) is
// one), as e = t·f + k. An index polynomial is an integer at every point of the domain by construction, and an index
// power 2^f is a monomial only where f ≥ 0 is decided on it (else it is the atom pow(2, f)), so e is a non-negative
// integer wherever p is read, and log₂ p = e exactly. nullopt for anything else (a sum, a coefficient no power of 2, a
// parameter's power, an atom), or where building t·f + k is refused. ExactExprs::width reads w(2^e) as e by it, so
// the width of 2^e codes has one spelling; a register whose extent this reads fills its e qubits (no padding).
std::optional<PolyId> exponent_of_two(Context &ctx, PolyId p);

} // namespace marble::math
