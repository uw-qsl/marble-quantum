#pragma once

// The Walsh–Hadamard transform of n = 2^k values, W[m] = Σ_j (−1)^popcount(j & m)·v_j, by the fast transform's
// n·log₂ n butterflies on a flat array: no expression per butterfly. Exactly over the integers, and over certified
// enclosures, where each output ball holds the transform of any values the input balls hold. A multiplexed rotation's
// angles are the transform of its n angles divided by n (compiler: circuit::walshAngles; ExactExprs::walsh_angles).
// Example: the integers (1, 2, 3, 4) give (10, −2, −4, 0).

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Integer.h"
#include "marble/math/RealBall.h"

namespace marble::math {

class Context;

// The operations one transform of `values` numbers of at most `bits` bits each is charged: its n·log₂ n butterflies
// and a pass over the values, values·(bit_width(values) + 1), for each 64 bits of the numbers (Cost.h's limbs).
[[nodiscard]] SaturatingCount walsh_transform_ops(std::uint64_t values, std::uint64_t bits = 0);

// The exact transform in place. An invalid length leaves the values unchanged. A stop may leave a partial
// transform, which the caller discards.
[[nodiscard]] bool walsh_transform(std::span<Integer> values, const Context &ctx);

// The transform divided by n at `bits` of precision: output m holds (1/n)·Σ_j (−1)^popcount(j & m)·v_j for every
// choice of v_j in the input balls. An invalid length or a stop yields nullopt.
[[nodiscard]] std::optional<std::vector<RealBall>> walsh_transform_divided_by_n(std::vector<RealBall> values, long bits,
                                                                                const Context &ctx);

} // namespace marble::math
