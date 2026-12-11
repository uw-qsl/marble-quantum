#pragma once

// The integer operations of the language's denotation, on exact integers. They are total: every input has a value,
// an integer except pow's with a negative exponent (a fraction, so never an integer power's input). The ones whose
// result can grow without bound take a Budget and are refused over it.

#include <expected>

#include "marble/math/Budget.h"
#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::math {
class Context;
}

namespace marble::math::denotation {

// floor(a / b), rounding toward -infinity; a div 0 = 0.
Integer div(const Integer &a, const Integer &b);
// The remainder with the sign of the divisor; a mod 0 = a. For b != 0, a = (a div b) * b + a mod b.
Integer mod(const Integer &a, const Integer &b);
// Bitwise XOR and AND on two's-complement integers, unbounded.
Integer bit_xor(const Integer &a, const Integer &b);
Integer bit_and(const Integer &a, const Integer &b);
// a * 2^amount and floor(a / 2^amount); a negative amount shifts the other way.
std::expected<Integer, Error> shl(const Integer &a, const Integer &amount, const Budget &budget);
std::expected<Integer, Error> shr(const Integer &a, const Integer &amount, const Budget &budget);
// The number of 1 bits of |a|, mod 2.
Integer parity(const Integer &a);
// a^e for e >= 0 (0^0 = 1); for e < 0, 1/a^-e with 1/0 = 0: 1 for a = 1, (-1)^e for a = -1 and 0 for a = 0, and a
// convention for every other base, 0, as s / 0 = 0.
std::expected<Integer, Error> pow(const Integer &a, const Integer &e, const Budget &budget);
// The same operation, with materialization charged before constructing the power.
std::expected<Integer, Error> pow(const Integer &a, const Integer &e, const Context &context);

} // namespace marble::math::denotation
