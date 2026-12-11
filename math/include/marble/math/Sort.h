#pragma once

// The sorts of the language, which formulas and polynomials carry.

#include <cstdint>

namespace marble::math {

// Index formulas say where (integers), scalar formulas say what (complex numbers), and a tuple is an explicit tuple of
// index formulas, compared componentwise. An index formula embeds in the scalars, so it stands wherever a scalar one
// does. A polynomial is index or scalar, as the operation that built it says: an index polynomial is an integer at
// every point of its Context's domain, by construction.
enum class Sort : std::uint8_t { index, tuple, scalar };

// The sort of a joint operation (+, *, and the ring operations): index when both are, else scalar.
constexpr Sort joint(Sort a, Sort b) { return a == Sort::index && b == Sort::index ? Sort::index : Sort::scalar; }

} // namespace marble::math
