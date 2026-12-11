#pragma once

// The compiler's fault points. In a build with MARBLE_FAULTS, MARBLE_COMPILER_FAULT=<name> in
// the environment turns on the one fault of that name; in every other build compilerFault is a constant false and the
// fault points fold away. marble_math's are its own (marble/math/Faults.h, MARBLE_MATH_FAULT).

#include <cstdint>

namespace marble {

enum class CompilerFault : std::uint8_t {
#define MARBLE_FAULT_POINT(id, name, ...) id,
#include "marble/Transforms/Faults.def"
#undef MARBLE_FAULT_POINT
};

#if MARBLE_FAULTS
bool compilerFault(CompilerFault fault);
#else
constexpr bool compilerFault(CompilerFault /*fault*/) { return false; }
#endif

} // namespace marble
