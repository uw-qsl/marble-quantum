#pragma once

// Fault points: deliberate faults that can be switched on one at a time. In a build with MARBLE_FAULTS,
// MARBLE_MATH_FAULT=<name> in the environment turns on the one fault of that name; in every other build fault_on is a
// constant false and the fault points fold away, so they cost nothing there.

#include <cstdint>
#include <optional>
#include <string_view>

namespace marble::math {

enum class Fault : std::uint8_t {
#define MARBLE_FAULT_POINT(id, name) id,
#include "marble/math/Faults.def"
#undef MARBLE_FAULT_POINT
};

#if MARBLE_FAULTS
bool fault_on(Fault fault);
// The name of the fault MARBLE_MATH_FAULT turns on, if any. Reading it also fixes it for the rest of the process.
std::optional<std::string_view> active_fault();
#else
constexpr bool fault_on(Fault /*fault*/) { return false; }
constexpr std::optional<std::string_view> active_fault() { return std::nullopt; }
#endif

} // namespace marble::math
