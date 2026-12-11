#pragma once

// The sizes from which a circulant's rules hold (CertifierThresholds.cpp; CertifierSymbols.cpp reads them): where a
// modulus is divisible by 2^j (the character at a fraction p/2^j of the turn; j = 1 is π), a parameter's least value by
// its form. (Where a polynomial is at least a number is leastFrom's, Decided.h.)

#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include "Certify/Failures.h"
#include "marble/math/Context.h"
#include "marble/math/ExactExpr.h"

namespace marble::certify {

// The least value of each parameter from which a claim holds (none: on the whole domain).
using Thresholds = std::map<std::string, math::Integer>;

// From where m is divisible by 2^bits, by its terms; nullopt where a term is not shown divisible.
std::optional<Thresholds> divisibleFrom(const math::Context &ctx, math::PolyId m, std::uint32_t bits);

// [every parameter at least its threshold] as an expression: a product of the indicators [p − t + 1 ≥ 1]
// (ExactExprs::positive), 1 for none. Example: {N: 3} gives 0 at N = 2 and 1 at N = 3. None where a step could not be
// finished (a refusal): an indicator with a factor left out would claim more than was shown.
std::optional<math::XId> asIndicator(math::ExactExprs &x, Failures &failures, const Thresholds &from);
} // namespace marble::certify
