#pragma once

// The decider's answers: Tri, the three-valued answer of nonneg, and Sign, the answer of sign
// with a witness where one is known.

#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>

#include "marble/math/Assignment.h"

namespace marble::math {

// A three-valued truth value. It has no conversion to bool: `unknown` must be handled, never read as false.
enum class Tri : std::uint8_t { false_, true_, unknown };
static_assert(!std::is_convertible_v<Tri, bool>);

enum class SignKind : std::uint8_t { nonneg, neg, mixed, unknown };

struct Sign {
  SignKind kind = SignKind::unknown;
  // For `mixed`: parameter values where e < 0. Always set for `mixed`, never for the other answers.
  std::optional<Assignment> witness;
};

std::string_view name(Tri value);     // "false", "true" or "unknown"
std::string_view name(SignKind kind); // "nonneg", "neg", "mixed" or "unknown"

} // namespace marble::math
